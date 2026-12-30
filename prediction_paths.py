"""Shared GeoTIFF naming and city layout for inference and PSD."""

import os
from pathlib import Path


def get_output_name(image_fn, output_suffix="_pred"):
    """
    Build output filename.

    Examples:
        xxx.tif -> xxx_pred.tif
    """
    base = os.path.basename(image_fn)
    stem, ext = os.path.splitext(base)

    if ext == "":
        ext = ".tif"

    return f"{stem}{output_suffix}{ext}"


def extract_city_from_image_fn(
    image_fn,
    multi_word_cities=None,
):
    """
    Extract city name from image basename.

    Expected basename format:
        {city}_xxx.tif

    Special cases:
        taizhou and taizhou_zhejiang are different cities.

    multi_word_cities:
        Optional list of city names that contain underscores.
        Longer names are checked first.
    """

    base = os.path.basename(
        str(image_fn)
    )

    stem = os.path.splitext(
        base
    )[0]

    if multi_word_cities is None:
        multi_word_cities = [
            "taizhou_zhejiang",
            "taizhou_zj",
            "taizhou_js",
        ]

    # --------------------------------------------------
    # Check longer city names first.
    # Otherwise taizhou_zhejiang_xxx.tif may be treated
    # as taizhou.
    # --------------------------------------------------
    multi_word_cities = sorted(
        multi_word_cities,
        key=len,
        reverse=True,
    )

    for city in multi_word_cities:
        prefix = f"{city}_"

        if stem.startswith(prefix):
            return city

    return stem.split("_")[0]


def prediction_paths(root, image_fns, inference=None):
    """Plan the entire list before writing so collisions fail early."""
    suffix = getattr(inference, "output_suffix", "_pred")
    separate = getattr(inference, "separate_by_city", True)
    multi_word = getattr(inference, "multi_word_cities", None)
    cities = [extract_city_from_image_fn(fn, multi_word) for fn in image_fns]
    use_folders = separate and len(set(cities)) > 1
    paths = []
    seen = set()
    for fn, city in zip(image_fns, cities):
        directory = Path(root)
        if use_folders:
            if not city or city in {".", ".."} or Path(city).name != city:
                raise ValueError(f"Invalid city directory for {fn}")
            directory /= city
        name = get_output_name(fn, suffix)
        if Path(name).name != name:
            raise ValueError(f"Invalid prediction name: {name}")
        path = directory / name
        if path in seen:
            raise ValueError(f"Duplicate prediction path: {path}")
        seen.add(path)
        paths.append(path)
    return paths
