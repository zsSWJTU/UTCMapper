"""Regression tests for PSD file handoff and cache invalidation."""

import json
import os
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from cached_dataset import CachedGeospatialDataset
from generate_PSD_commands import generate_psd_commands
from generate_psd_csv import build_psd_csv
from prediction_paths import prediction_paths
from trainer import build_target_from_label_batch, nodata_check


def write_tile(path, values):
    values = np.atleast_3d(values).transpose(2, 0, 1).astype("uint8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=4, width=4,
        count=len(values), dtype="uint8", transform=from_origin(100, 30, 1, 1)
    ) as dst:
        dst.write(values)


class PSDPipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.images = [self.root / "shanghai_001.tif", self.root / "taizhou_zhejiang_002.tif"]
        self.original = self.root / "original.tif"
        self.mask = np.eye(4, dtype="uint8")
        write_tile(self.original, self.mask * 2)
        for image in self.images:
            write_tile(image, np.full((4, 4, 3), 100))
        self.pred = self.root / "pred"
        self.csv = self.root / "train.csv"
        self.next_csv = self.root / "next.csv"
        self.config = self.root / "config.yaml"
        self.config.write_text("{}", encoding="utf-8")
        pd.DataFrame({"image_fn": self.images, "label_fn": str(self.original)}).to_csv(
            self.csv, index=False
        )

    def dataset(self, labels, positive=2, **options):
        sampling = dict(skip_nt=True, positive_values=[positive], **options)
        return CachedGeospatialDataset(
            self.images[:len(labels)], labels, chip_size=4, num_chips_per_tile=1,
            cache_dir=self.root / "cache", verbose=False,
            nodata_check=partial(nodata_check, **sampling), sampling_options=sampling,
        )

    def test_prediction_handoff_and_second_cycle_targets(self):
        first = self.dataset([self.original, self.original])
        self.assertFalse(first.cache_hit)
        self.assertTrue(self.dataset([self.original, self.original]).cache_hit)
        predictions = prediction_paths(self.pred, self.images)
        self.assertEqual(predictions, [
            self.pred / "shanghai" / "shanghai_001_pred.tif",
            self.pred / "taizhou_zhejiang" / "taizhou_zhejiang_002_pred.tif",
        ])
        for path in predictions:
            write_tile(path, 1 - self.mask)
        for mode in ("pseudo_only", "union_original"):
            with self.subTest(mode=mode):
                build_psd_csv(
                    self.csv, self.pred, self.next_csv, config=self.config,
                    label_mode=mode, original_list=self.csv, original_positive_values=[2],
                    merged_label_folder=self.root / "union",
                )
                labels = pd.read_csv(self.next_csv).label_fn.tolist()
                second = self.dataset(labels, positive=1)
                self.assertFalse(second.cache_hit)
                args = SimpleNamespace(label=SimpleNamespace(positive_values=[1]))
                target = build_target_from_label_batch(args, second[0][1].unsqueeze(0))
                expected = 1 - self.mask if mode == "pseudo_only" else np.ones_like(self.mask)
                np.testing.assert_array_equal(target[0].numpy(), expected)
                del second  # Release Windows memmaps before rebuilding.

    def test_single_city_and_legacy_names(self):
        pd.read_csv(self.csv).iloc[:1].to_csv(self.csv, index=False)
        for name in ("shanghai_001_pred.tif", "shanghai_001.tif", "label_shanghai_001.tif"):
            path = self.pred / name
            write_tile(path, self.mask)
            build_psd_csv(self.csv, self.pred, self.next_csv)
            self.assertEqual(Path(pd.read_csv(self.next_csv).label_fn[0]), path)
            path.unlink()

    def test_configured_paths_never_fall_back_to_stale_files(self):
        self.config.write_text(
            "inference:\n  output_suffix: _custom\n  separate_by_city: false\n",
            encoding="utf-8",
        )
        for image in self.images:
            write_tile(self.pred / image.name, self.mask)
        with self.assertRaises(FileNotFoundError):
            build_psd_csv(self.csv, self.pred, self.next_csv, config=self.config)
        for image in self.images:
            write_tile(self.pred / (image.stem + "_custom.tif"), self.mask)
        build_psd_csv(self.csv, self.pred, self.next_csv, config=self.config)
        self.assertTrue(all(p.endswith("_custom.tif") for p in pd.read_csv(self.next_csv).label_fn))
        write_tile(self.pred / "shanghai_001_pred.tif", self.mask)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            build_psd_csv(self.csv, self.pred, self.next_csv)

    def test_duplicate_names_fail_before_inference(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prediction_paths(self.pred, ["a/tile.tif", "b/tile.tif"])

    def test_label_path_order_and_sampling_change(self):
        other = self.root / "other.tif"
        write_tile(other, self.mask * 2)
        self.dataset([self.original, other])
        self.assertFalse(self.dataset([other, self.original]).cache_hit)
        self.assertFalse(self.dataset([other, self.original], ignore_value=254).cache_hit)
        self.assertFalse(self.dataset([other, self.original], positive=0, ignore_value=254).cache_hit)

    def test_overwrite_label_with_same_path_size_and_time(self):
        first = self.dataset([self.original])
        before = self.original.stat()
        write_tile(self.original, (1 - self.mask) * 2)
        os.utime(self.original, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(before.st_size, self.original.stat().st_size)
        self.assertFalse(first._cache_exists_and_compatible())
        updated = self.dataset([self.original])
        self.assertFalse(updated.cache_hit)
        np.testing.assert_array_equal(updated[0][1][0].numpy(), (1 - self.mask) * 2)

    def test_old_metadata_and_truncated_cache_rebuild(self):
        db = self.dataset([self.original])
        meta = dict(db.meta)
        del meta["source_fingerprint"]
        db.meta_path.write_text(json.dumps(meta), encoding="utf-8")
        self.assertFalse(self.dataset([self.original]).cache_hit)
        db.label_cache_path.write_bytes(b"")
        self.assertFalse(self.dataset([self.original]).cache_hit)
        self.assertTrue(self.dataset([self.original]).cache_hit)

    def test_commands_refresh_intermediate_predictions_and_stop_on_failure(self):
        commands = generate_psd_commands(
            total_cycles=3, config_path=self.config, train_list_path=self.csv,
            test_list_path=self.csv, work_root=self.root / "work", prediction_root=self.pred,
            command_root=self.root,
        )
        self.assertEqual(sum("--refresh_predictions" in cmd for cmd in commands), 2)
        self.assertEqual(sum("--positive_values 1" in cmd for cmd in commands), 2)
        self.assertTrue(all(f'--config "{self.config}"' in cmd for cmd in commands))
        self.assertTrue(next(self.root.glob("*.txt")).read_text().startswith("set -e\n"))
        batch = next(self.root.glob("*.bat")).read_text(encoding="utf-8")
        self.assertEqual(batch.count("if errorlevel 1 exit /b 1"), len(commands))
