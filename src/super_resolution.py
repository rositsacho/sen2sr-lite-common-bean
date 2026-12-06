"""Pretrained SEN2SR-Lite inference for the five selected acquisitions.

The module wraps the official ``SEN2SRLite_NonReference_RGBN_x4`` model
(SPAN/CNNSR architecture) and performs CPU-only, patch-based inference. The
model expects four 10 m Sentinel-2 bands in ``B04, B03, B02, B08`` order and
returns the same bands at 2.5 m.

Radiometric convention
----------------------
Earth Search GeoTIFFs store DN with ``physical = DN * 0.0001 - 0.1``. The
official model example normalises input as ``DN / 10_000`` (equivalent to
``physical + 0.1``), not as physical reflectance. The model output is in the
same normalised DN space, so reconstructed physical reflectance is
``model_output - 0.1``. The conversion is applied exactly once in each
direction.

Reconstructed pixels are model estimates, not independent measurements. No
independent high-resolution reference data were available, so no spatial
accuracy improvement is claimed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from rasterio.transform import Affine

from . import vegetation_indices as vi
from .provenance import RECONSTRUCTED_PROVENANCE_STATUS

DEFAULT_MODEL_DIR = Path("models/SEN2SRLite_NonReference_RGBN_x4")
DEFAULT_SELECTED_CSV = Path("outputs/tables/selected_acquisitions.csv")
DEFAULT_RASTER_DIR = Path("data/raw/sentinel2")
DEFAULT_OUTPUT_DIR = Path("data/processed/super_resolution")
DEFAULT_TABLE_DIR = Path("outputs/tables")
DEFAULT_METADATA = Path("outputs/super_resolution_metadata.json")
DEFAULT_KML = Path("data/raw/bean variants v1_v2.kml")

MODEL_ID = "SEN2SRLite_NonReference_RGBN_x4"
MODEL_ARCHITECTURE = "SPAN (CNNSR)"
MODEL_REPOSITORY = "https://github.com/ESAOpenSR/SEN2SR"
MODEL_CARD = "https://huggingface.co/tacofoundation/SEN2SR"
MODEL_DESCRIPTOR = (
    "https://huggingface.co/tacofoundation/SEN2SR/resolve/main/"
    "SEN2SRLite/NonReference_RGBN_x4/mlm.json"
)
MODEL_PAPER = (
    "Aybar et al. (2026), Remote Sensing of Environment 334, 115222, "
    "doi:10.1016/j.rse.2025.115222"
)
MODEL_LICENSE = "CC0-1.0"
MODEL_BANDS: tuple[str, ...] = ("B04", "B03", "B02", "B08")
PATCH_SIZE = 128
SCALE_FACTOR = 4
INPUT_RESOLUTION_M = 10.0
OUTPUT_RESOLUTION_M = 2.5
DEFAULT_OVERLAP = 32
DEFAULT_SMOKE_SCENE = "S2A_35TLG_20260610_0_L2A"
UNRESOLVED_FIELD_DATE = "2026-06-15"
DEFAULT_REFLECTANCE_SCALE = 0.0001
DEFAULT_REFLECTANCE_OFFSET = -0.1

MODEL_WEIGHTS_SHA256 = (
    "479aa796d5068d0b1206118ccbca27bd3223df0214db1a9b31a1e18349ed1c7e"
)
HARD_CONSTRAINT_SHA256 = (
    "fbad981519066387c413ead1d6af7ef3e0d2947c34147ba90163fc79ae539239"
)
MODEL_WEIGHTS_SIZE = 2_308_216
HARD_CONSTRAINT_SIZE = 1_048_656

MODEL_FILES = {
    "model.safetensor": {
        "sha256": MODEL_WEIGHTS_SHA256,
        "size": MODEL_WEIGHTS_SIZE,
    },
    "hard_constraint.safetensor": {
        "sha256": HARD_CONSTRAINT_SHA256,
        "size": HARD_CONSTRAINT_SIZE,
    },
}

MODEL_INPUT_NORMALIZATION = (
    "DN / 10_000 (equivalent to physical reflectance + 0.1); no offset "
    "applied to model input"
)
MODEL_OUTPUT_UNITS = (
    "physical reflectance = model output + offset (offset = -0.1)"
)
PROVENANCE_STATUS = RECONSTRUCTED_PROVENANCE_STATUS

LIMITATIONS = [
    "Reconstructed pixels are model estimates, not independent measurements.",
    "No independent high-resolution reference data were available; no spatial "
    "accuracy improvement is claimed.",
    "SEN2SR-Lite output can slightly exceed the physical reflectance range; "
    "values are preserved and documented, not silently clipped.",
    "SCL classes 4 and 5 and raw-data validity are applied to the "
    "reconstructed output using the native quality mask.",
    "Invalid surrounding pixels may influence reconstruction because "
    "SCL masking is applied after model inference.",
    "The selected input normalization showed better native-grid "
    "radiometric consistency than the alternative tested approach, "
    "but the original training normalization remains unconfirmed.",
    "Field-data provenance is confirmed_empirical; model-normalization and "
    "reconstructed spatial accuracy remain unconfirmed.",
    "2026-06-15 has no selected satellite acquisition; no observation was "
    "generated for that date.",
]


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_weights(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    expected: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify the official weight and hard-constraint files."""
    expected = MODEL_FILES if expected is None else expected
    directory = Path(model_dir)
    records: list[dict[str, Any]] = []
    for name, specification in expected.items():
        path = directory / name
        if not path.exists():
            raise FileNotFoundError(f"Missing model file: {path}")
        size = int(path.stat().st_size)
        digest = sha256_file(path)
        expected_size = int(specification["size"])
        expected_digest = str(specification["sha256"]).lower()
        record = {
            "file": name,
            "size_bytes": size,
            "expected_size_bytes": expected_size,
            "sha256": digest,
            "expected_sha256": expected_digest,
            "size_matches": size == expected_size,
            "sha256_matches": digest == expected_digest,
        }
        records.append(record)
    if not all(
        record["size_matches"] and record["sha256_matches"]
        for record in records
    ):
        raise ValueError("Model weight verification failed")
    return {
        "model_id": MODEL_ID,
        "model_dir": _relative_path(directory),
        "architecture": MODEL_ARCHITECTURE,
        "license": MODEL_LICENSE,
        "repository": MODEL_REPOSITORY,
        "model_card": MODEL_CARD,
        "model_descriptor": MODEL_DESCRIPTOR,
        "paper": MODEL_PAPER,
        "input_bands": list(MODEL_BANDS),
        "input_patch": [PATCH_SIZE, PATCH_SIZE],
        "output_patch": [PATCH_SIZE * SCALE_FACTOR] * 2,
        "scale_factor": SCALE_FACTOR,
        "input_resolution_m": INPUT_RESOLUTION_M,
        "output_resolution_m": OUTPUT_RESOLUTION_M,
        "input_normalization": MODEL_INPUT_NORMALIZATION,
        "output_units": MODEL_OUTPUT_UNITS,
        "cpu_supported": True,
        "files": records,
    }


def _relative_path(path: str | Path) -> str:
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return candidate.name


def _tag_float(tags: Mapping[str, Any], key: str, default: float) -> float:
    value = tags.get(key)
    if value is None or value == "":
        return float(default)
    return float(value)


def _band_values(
    value: float | Sequence[float] | Mapping[str, float],
    bands: Sequence[str],
) -> np.ndarray:
    if isinstance(value, Mapping):
        return np.asarray([float(value[band]) for band in bands], dtype=np.float64)
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size == 1:
        return np.full(len(bands), float(array[0]), dtype=np.float64)
    if array.size != len(bands):
        raise ValueError("Scale/offset count does not match the band count")
    return array


def to_model_input(
    dn: np.ndarray,
    scale: float | Sequence[float] | Mapping[str, float],
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Convert raw DN to the model's normalised input (DN * scale)."""
    values = np.asarray(dn, dtype=np.float32)
    scales = _band_values(scale, MODEL_BANDS[: values.shape[0]])
    normalised = values * scales.reshape(-1, 1, 1)
    if valid_mask is not None:
        normalised = np.where(valid_mask[None, :, :], normalised, 0.0)
    return normalised.astype(np.float32)


def to_physical_reflectance(
    dn: np.ndarray,
    scale: float | Sequence[float] | Mapping[str, float],
    offset: float | Sequence[float] | Mapping[str, float],
) -> np.ndarray:
    """Convert raw DN to Earth Search physical reflectance exactly once."""
    values = np.asarray(dn, dtype=np.float32)
    scales = _band_values(scale, MODEL_BANDS[: values.shape[0]])
    offsets = _band_values(offset, MODEL_BANDS[: values.shape[0]])
    return (
        values * scales.reshape(-1, 1, 1) + offsets.reshape(-1, 1, 1)
    ).astype(np.float32)


def physical_to_model_input(
    physical: np.ndarray,
    offset: float | Sequence[float] | Mapping[str, float],
) -> np.ndarray:
    """Undo the Earth Search offset before feeding the model."""
    values = np.asarray(physical, dtype=np.float32)
    offsets = _band_values(offset, MODEL_BANDS[: values.shape[0]])
    return (values - offsets.reshape(-1, 1, 1)).astype(np.float32)


def model_output_to_physical(
    output: np.ndarray,
    offset: float | Sequence[float] | Mapping[str, float],
) -> np.ndarray:
    """Convert normalised model output to physical reflectance."""
    values = np.asarray(output, dtype=np.float32)
    offsets = _band_values(offset, MODEL_BANDS[: values.shape[0]])
    return (values + offsets.reshape(-1, 1, 1)).astype(np.float32)


def read_scene_stack(
    scene_dir: str | Path,
    bands: Sequence[str] = MODEL_BANDS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, dict[str, Any]]]:
    """Read aligned raw DN bands and a combined validity mask."""
    directory = Path(scene_dir)
    arrays: list[np.ndarray] = []
    valid_bands: list[np.ndarray] = []
    profiles: list[dict[str, Any]] = []
    band_metadata: dict[str, dict[str, Any]] = {}
    for band in bands:
        path = directory / f"{band}.tif"
        if not path.exists():
            raise FileNotFoundError(f"Missing required band: {path}")
        with rasterio.open(path) as source:
            data = source.read(1)
            profile = {
                "width": source.width,
                "height": source.height,
                "crs": source.crs,
                "transform": source.transform,
                "nodata": source.nodata,
                "dtype": source.dtypes[0],
            }
            tags = source.tags()
            scale = _tag_float(
                tags, "reflectance_scale", DEFAULT_REFLECTANCE_SCALE
            )
            offset = _tag_float(
                tags, "reflectance_offset", DEFAULT_REFLECTANCE_OFFSET
            )
        valid = np.isfinite(data)
        nodata = profile["nodata"]
        if nodata is not None:
            valid &= data != nodata
        arrays.append(data.astype(np.float32))
        valid_bands.append(valid)
        profiles.append(profile)
        band_metadata[band] = {
            "scale": scale,
            "offset": offset,
            "dtype": profile["dtype"],
            "nodata": nodata,
            "valid_fraction": float(valid.mean()),
        }

    reference = profiles[0]
    for band, profile in zip(bands, profiles):
        for key in ("width", "height", "crs", "transform"):
            if profile[key] != reference[key]:
                raise ValueError(
                    f"Band {band} is not aligned to the {bands[0]} grid"
                )
    dn = np.stack(arrays)
    valid_mask = np.all(np.stack(valid_bands), axis=0)
    profile = {
        "width": reference["width"],
        "height": reference["height"],
        "crs": reference["crs"],
        "transform": reference["transform"],
        "nodata": reference["nodata"],
        "dtype": reference["dtype"],
    }
    return dn, valid_mask, profile, band_metadata


def field_union_mask(
    profile: Mapping[str, Any],
    kml_path: str | Path = DEFAULT_KML,
) -> np.ndarray:
    """Rasterise the V1/V2 union to the optical grid (no coordinates output)."""
    _, union = vi.load_geometries(kml_path)
    projected = vi.reproject_geometry(union, "EPSG:4326", profile["crs"])
    return vi.rasterize_polygon(
        projected,
        (int(profile["height"]), int(profile["width"])),
        profile["transform"],
    )


def select_patch(
    field_mask: np.ndarray,
    patch_size: int = PATCH_SIZE,
    margin: int = 24,
) -> tuple[int, int]:
    """Select a deterministic patch containing the field polygons and context."""
    mask = np.asarray(field_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("field_mask must be two-dimensional")
    height, width = mask.shape
    if not mask.any():
        row = max(0, (height - patch_size) // 2)
        col = max(0, (width - patch_size) // 2)
        return row, col
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    row_low = max(0, int(rows.min()) - margin)
    row_high = min(height, int(rows.max()) + 1 + margin)
    col_low = max(0, int(cols.min()) - margin)
    col_high = min(width, int(cols.max()) + 1 + margin)
    row = (row_low + row_high - patch_size) // 2
    col = (col_low + col_high - patch_size) // 2
    row = min(max(row, 0), max(height - patch_size, 0))
    col = min(max(col, 0), max(width - patch_size, 0))
    return row, col


def extract_patch(
    array: np.ndarray,
    row: int,
    col: int,
    patch_size: int = PATCH_SIZE,
) -> np.ndarray:
    """Extract a patch, padding small edges with edge values."""
    patch = np.asarray(array)[..., row : row + patch_size, col : col + patch_size]
    if patch.ndim == 3:
        pad_h = max(0, patch_size - patch.shape[-2])
        pad_w = max(0, patch_size - patch.shape[-1])
        padding = ((0, 0), (0, pad_h), (0, pad_w))
    elif patch.ndim == 2:
        pad_h = max(0, patch_size - patch.shape[0])
        pad_w = max(0, patch_size - patch.shape[1])
        padding = ((0, pad_h), (0, pad_w))
    else:
        raise ValueError("array must be two- or three-dimensional")
    if pad_h or pad_w:
        patch = np.pad(patch, padding, mode="edge")
    return patch


def load_pretrained_model(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    device: str = "cpu",
) -> Any:
    """Load the official pretrained model through MLSTAC."""
    import mlstac

    model = mlstac.load(str(model_dir)).compiled_model(device=device)
    model.eval()
    return model


def predict_patch(
    model: Any,
    patch: np.ndarray,
    device: str = "cpu",
) -> tuple[np.ndarray, float, tuple[int, ...], tuple[int, ...]]:
    """Run one 128x128 patch and return the output, time and tensor shapes."""
    if patch.shape != (len(MODEL_BANDS), PATCH_SIZE, PATCH_SIZE):
        raise ValueError(
            f"Expected patch shape {(len(MODEL_BANDS), PATCH_SIZE, PATCH_SIZE)}, "
            f"got {patch.shape}"
        )
    tensor = torch.from_numpy(np.ascontiguousarray(patch)).float()
    tensor = tensor.unsqueeze(0).to(device)
    start = time.perf_counter()
    with torch.inference_mode():
        output = model(tensor)
    elapsed = time.perf_counter() - start
    if output.ndim != 4 or output.shape[0] != 1:
        raise ValueError("Model must return a batched four-dimensional tensor")
    expected = (
        1,
        len(MODEL_BANDS),
        PATCH_SIZE * SCALE_FACTOR,
        PATCH_SIZE * SCALE_FACTOR,
    )
    if tuple(output.shape) != expected:
        raise ValueError(
            f"Unexpected model output shape {tuple(output.shape)}; "
            f"expected {expected}"
        )
    return (
        output[0].detach().cpu().numpy(),
        float(elapsed),
        tuple(tensor.shape),
        tuple(output.shape),
    )


def _define_iteration(
    dimension: tuple[int, int],
    chunk_size: int,
    overlap: int = 0,
) -> list[tuple[int, int]]:
    import itertools

    dimy, dimx = dimension
    if dimy <= 0 or dimx <= 0:
        raise ValueError("dimension must contain positive height and width")
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(overlap, int) or not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be an integer between 0 and chunk_size - 1")
    if chunk_size > max(dimx, dimy):
        return [(0, 0)]
    y_step = chunk_size - overlap
    x_step = chunk_size - overlap
    chunks = list(
        itertools.product(range(0, dimy, y_step), range(0, dimx, x_step))
    )
    fixed: list[tuple[int, int]] = []
    for row, col in chunks:
        if row + chunk_size > dimy:
            row = max(dimy - chunk_size, 0)
        if col + chunk_size > dimx:
            col = max(dimx - chunk_size, 0)
        fixed.append((row, col))
    return fixed


def predict_large(
    model: Any,
    image: np.ndarray,
    overlap: int = DEFAULT_OVERLAP,
    patch_size: int = PATCH_SIZE,
    device: str = "cpu",
) -> tuple[np.ndarray, int, float, int]:
    """Run tiled inference on a (channels, height, width) image."""
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 3 or any(size == 0 for size in array.shape):
        raise ValueError("image must be a non-empty (channels, height, width) array")
    if array.shape[0] != len(MODEL_BANDS):
        raise ValueError(f"image must have {len(MODEL_BANDS)} bands")
    tensor = torch.from_numpy(np.ascontiguousarray(array))
    height, width = tensor.shape[-2:]
    chunks = _define_iteration((height, width), patch_size, overlap)
    output: Any = None
    scale: int | None = None
    start = time.perf_counter()
    for index, (row, col) in enumerate(chunks):
        chunk = tensor[:, row : row + patch_size, col : col + patch_size]
        patch_height, patch_width = chunk.shape[-2:]
        if patch_height < patch_size or patch_width < patch_size:
            chunk = F.pad(
                chunk,
                (0, patch_size - patch_width, 0, patch_size - patch_height),
                mode="replicate",
            )
        with torch.inference_mode():
            prediction = model(chunk.unsqueeze(0).to(device))
        if prediction.ndim != 4 or prediction.shape[0] != 1:
            raise ValueError("Model must return (1, channels, height, width)")
        result = prediction[0]
        if index == 0:
            res_n, remainder = divmod(result.shape[1], patch_size)
            if (
                res_n < 1
                or remainder
                or result.shape[2] != patch_size * res_n
            ):
                raise ValueError(
                    "Model must use the same positive integer scale on both axes"
                )
            scale = int(res_n)
            output = torch.zeros(
                (result.shape[0], height * scale, width * scale),
                dtype=result.dtype,
                device="cpu",
            )
        elif scale is None or result.shape != (
            output.shape[0],
            patch_size * scale,
            patch_size * scale,
        ):
            raise ValueError(
                "Model output channels and scale must be consistent across tiles"
            )
        skip = overlap * scale // 2
        top = skip if row > 0 else 0
        left = skip if col > 0 else 0
        bottom = (
            patch_height * scale
            if row + patch_size >= height
            else patch_size * scale - skip
        )
        right = (
            patch_width * scale
            if col + patch_size >= width
            else patch_size * scale - skip
        )
        output[
            :,
            row * scale + top : row * scale + bottom,
            col * scale + left : col * scale + right,
        ] = result[:, top:bottom, left:right].detach().cpu()
    if output is None or scale is None:
        raise RuntimeError("No inference tiles were executed")
    return output.numpy(), scale, time.perf_counter() - start, len(chunks)


def output_profile(
    profile: Mapping[str, Any],
    scale: int = SCALE_FACTOR,
) -> dict[str, Any]:
    """Build the 2.5 m output GeoTIFF profile."""
    return {
        "driver": "GTiff",
        "height": int(profile["height"]) * scale,
        "width": int(profile["width"]) * scale,
        "count": len(MODEL_BANDS),
        "dtype": "float32",
        "crs": profile["crs"],
        "transform": profile["transform"] * Affine.scale(1.0 / scale),
        "nodata": np.nan,
        "compress": "deflate",
    }



def combined_scl_mask(scene_dir, valid_mask, profile):
    """Combine source validity with aligned SCL classes 4 and 5."""
    from rasterio.warp import reproject, Resampling
    from src.quality_control import classify_scl

    scl = np.zeros(valid_mask.shape, dtype=np.uint8)

    with rasterio.open(Path(scene_dir) / "SCL.tif") as src:
        reproject(
            source=src.read(1),
            destination=scl,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=profile["transform"],
            dst_crs=profile["crs"],
            dst_nodata=0,
            resampling=Resampling.nearest,
        )

    return valid_mask & classify_scl(scl, (4, 5))


def mask_invalid_output(
    output: np.ndarray,
    valid_mask: np.ndarray,
    scale: int = SCALE_FACTOR,
) -> np.ndarray:
    """Set output pixels to NaN where any source band was invalid."""
    values = np.asarray(output, dtype=np.float32).copy()
    mask = np.asarray(valid_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("valid_mask must be two-dimensional")
    expected = (mask.shape[0] * scale, mask.shape[1] * scale)
    if values.shape[-2:] != expected:
        raise ValueError(
            f"Output shape {values.shape[-2:]} does not match {expected}"
        )
    high_resolution = np.repeat(
        np.repeat(mask, scale, axis=0), scale, axis=1
    )
    if values.ndim == 2:
        values[~high_resolution] = np.nan
    else:
        values[:, ~high_resolution] = np.nan
    return values


def write_super_resolution_geotiff(
    array: np.ndarray,
    path: str | Path,
    profile: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> Path:
    """Write reconstructed bands as a private float32 GeoTIFF."""
    values = np.asarray(array, dtype=np.float32)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output_profile = dict(profile)
    output_profile.update(
        {
            "driver": "GTiff",
            "height": int(values.shape[-2]),
            "width": int(values.shape[-1]),
            "count": int(values.shape[0]) if values.ndim == 3 else 1,
            "dtype": "float32",
            "nodata": np.nan,
            "compress": "deflate",
        }
    )
    with rasterio.open(destination, "w", **output_profile) as output:
        if values.ndim == 2:
            output.write(values, 1)
        else:
            output.write(values)
            output.descriptions = tuple(MODEL_BANDS[: values.shape[0]])
        output.update_tags(
            **{key: str(value) for key, value in metadata.items()}
        )
    return destination


def _rss_mb() -> float:
    import psutil

    return float(
        psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    )


def _start_memory_sampler(interval_s: float = 0.005) -> tuple[Any, list[float], Any]:
    stop = threading.Event()
    peak = [_rss_mb()]

    def sample() -> None:
        while not stop.is_set():
            peak[0] = max(peak[0], _rss_mb())
            time.sleep(interval_s)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    return stop, peak, thread


def _band_statistics(array: np.ndarray) -> dict[str, Any]:
    values = np.asarray(array, dtype=np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {
            "min": float("nan"),
            "max": float("nan"),
            "mean": float("nan"),
            "finite_fraction": 0.0,
        }
    return {
        "min": float(finite.min()),
        "max": float(finite.max()),
        "mean": float(finite.mean()),
        "finite_fraction": float(finite.size / values.size),
    }


def run_smoke_test(
    model: Any,
    scene_id: str = DEFAULT_SMOKE_SCENE,
    raster_dir: str | Path = DEFAULT_RASTER_DIR,
    kml_path: str | Path = DEFAULT_KML,
    device: str = "cpu",
    smoke_output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run one actual 128x128 patch from the 2026-06-10 acquisition."""
    scene_dir = Path(raster_dir) / scene_id
    dn, valid_mask, profile, band_metadata = read_scene_stack(scene_dir)
    scales = {band: band_metadata[band]["scale"] for band in MODEL_BANDS}
    offsets = {band: band_metadata[band]["offset"] for band in MODEL_BANDS}
    field_mask = field_union_mask(profile, kml_path)
    row, col = select_patch(field_mask)
    model_input = to_model_input(dn, scales, valid_mask)
    patch = extract_patch(model_input, row, col)
    stop, peak, thread = _start_memory_sampler()
    rss_before = _rss_mb()
    output, elapsed, input_shape, output_shape = predict_patch(
        model, patch, device=device
    )
    stop.set()
    thread.join(timeout=1.0)
    peak_rss = max(peak[0], _rss_mb())
    physical = model_output_to_physical(output, offsets)
    nearest = np.repeat(
        np.repeat(patch, SCALE_FACTOR, axis=1),
        SCALE_FACTOR,
        axis=2,
    ) + _band_values(offsets, MODEL_BANDS).reshape(-1, 1, 1)
    red = physical[0]
    nir = physical[3]
    red_nir_present = bool(np.isfinite(red).any() and np.isfinite(nir).any())
    red_nir_differs = bool(
        np.nanmax(np.abs(physical - nearest)) > 0
    )
    warnings: list[str] = []
    if float(np.nanmin(physical)) < 0.0:
        warnings.append("Reconstructed physical reflectance contains negatives")
    if float(np.nanmax(physical)) > 1.0:
        warnings.append("Reconstructed physical reflectance exceeds 1.0")
    if not np.isfinite(physical).all():
        warnings.append("Reconstructed patch contains non-finite values")
    actual_scale = int(output_shape[-1] // input_shape[-1])
    passed = bool(
        actual_scale == SCALE_FACTOR
        and output_shape[-2:]
        == (PATCH_SIZE * SCALE_FACTOR, PATCH_SIZE * SCALE_FACTOR)
        and red_nir_present
        and red_nir_differs
    )
    record: dict[str, Any] = {
        "scene_id": scene_id,
        "model_id": MODEL_ID,
        "device": device,
        "patch_origin_row": int(row),
        "patch_origin_col": int(col),
        "input_band_order": list(MODEL_BANDS),
        "output_band_order": list(MODEL_BANDS),
        "input_shape": list(input_shape),
        "output_shape": list(output_shape),
        "actual_scale": actual_scale,
        "input_range": {
            band: [
                float(np.nanmin(patch[index])),
                float(np.nanmax(patch[index])),
            ]
            for index, band in enumerate(MODEL_BANDS)
        },
        "output_range_physical": {
            band: [
                float(np.nanmin(physical[index])),
                float(np.nanmax(physical[index])),
            ]
            for index, band in enumerate(MODEL_BANDS)
        },
        "output_statistics_physical": {
            band: _band_statistics(physical[index])
            for index, band in enumerate(MODEL_BANDS)
        },
        "red_nir_present": red_nir_present,
        "red_nir_differs_from_nearest_upsample": red_nir_differs,
        "elapsed_s": float(elapsed),
        "rss_before_mb": float(rss_before),
        "peak_rss_mb": float(peak_rss),
        "rss_delta_mb": float(peak_rss - rss_before),
        "warnings": warnings,
        "passed": passed,
    }
    if smoke_output_path is not None:
        patch_profile = dict(profile, width=PATCH_SIZE, height=PATCH_SIZE, transform=profile['transform'] * Affine.translation(col, row))
        output_profile_data = output_profile(patch_profile, actual_scale)
        quality_mask = combined_scl_mask(scene_dir, valid_mask, profile)
        patch_mask = quality_mask[row:row+PATCH_SIZE, col:col+PATCH_SIZE]
        masked_physical = mask_invalid_output(physical, patch_mask, actual_scale)
        path = write_super_resolution_geotiff(
            masked_physical,
            smoke_output_path,
            output_profile_data,
            {
                "scene_id": scene_id,
                "field_date": "2026-06-10",
                "acquisition_date": "2026-06-10",
                "model_id": MODEL_ID,
                "bands": ",".join(MODEL_BANDS),
                "scale_factor": SCALE_FACTOR,
                "output_resolution_m": OUTPUT_RESOLUTION_M,
                "input_normalization": MODEL_INPUT_NORMALIZATION,
                "output_units": MODEL_OUTPUT_UNITS,
                "smoke_test": "true",
                "provenance_status": PROVENANCE_STATUS,
            },
        )
        record["output_geotiff"] = _relative_path(path)
    return record


def run_full_inference(
    model: Any,
    selected_csv: str | Path = DEFAULT_SELECTED_CSV,
    raster_dir: str | Path = DEFAULT_RASTER_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    overlap: int = DEFAULT_OVERLAP,
    device: str = "cpu",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run all five selected scenes sequentially and save private GeoTIFFs."""
    selected = pd.read_csv(selected_csv)
    required = {"scene_id", "field_date", "acquisition_date"}
    missing = required.difference(selected.columns)
    if missing:
        raise ValueError(f"Missing selected-acquisition columns: {sorted(missing)}")
    records: list[dict[str, Any]] = []
    unresolved: list[str] = []
    for row in selected.itertuples(index=False):
        scene_id = str(row.scene_id)
        field_date = str(row.field_date)
        acquisition_date = str(row.acquisition_date)
        if field_date == UNRESOLVED_FIELD_DATE:
            unresolved.append(field_date)
            continue
        scene_dir = Path(raster_dir) / scene_id
        dn, valid_mask, profile, band_metadata = read_scene_stack(scene_dir)
        scales = {band: band_metadata[band]["scale"] for band in MODEL_BANDS}
        offsets = {band: band_metadata[band]["offset"] for band in MODEL_BANDS}
        model_input = to_model_input(dn, scales, valid_mask)
        output_norm, scale, elapsed, tiles = predict_large(
            model,
            model_input,
            overlap=overlap,
            device=device,
        )
        physical = model_output_to_physical(output_norm, offsets)
        quality_mask = combined_scl_mask(scene_dir, valid_mask, profile)
        masked = mask_invalid_output(physical, quality_mask, scale)
        profile_out = output_profile(profile, scale)
        actual_resolution = float(abs(profile_out["transform"].a))
        if not np.isclose(actual_resolution, OUTPUT_RESOLUTION_M):
            raise ValueError(
                f"Unexpected output resolution {actual_resolution} m for {scene_id}"
            )
        destination = (
            Path(output_dir) / scene_id / "super_resolved_bands.tif"
        )
        write_super_resolution_geotiff(
            masked,
            destination,
            profile_out,
            {
                "scene_id": scene_id,
                "field_date": field_date,
                "acquisition_date": acquisition_date,
                "model_id": MODEL_ID,
                "bands": ",".join(MODEL_BANDS),
                "scale_factor": scale,
                "output_resolution_m": actual_resolution,
                "input_normalization": MODEL_INPUT_NORMALIZATION,
                "output_units": MODEL_OUTPUT_UNITS,
                "nodata_handling": "raw_nodata_and_scl_4_5",
                "scl_applied": "true",
                "provenance_status": PROVENANCE_STATUS,
            },
        )
        band_records = []
        for index, band in enumerate(MODEL_BANDS):
            statistics = _band_statistics(masked[index])
            band_records.append(
                {
                    "scene_id": scene_id,
                    "field_date": field_date,
                    "acquisition_date": acquisition_date,
                    "band": band,
                    "input_shape": list(model_input.shape),
                    "output_shape": list(masked.shape),
                    "output_resolution_m": actual_resolution,
                    "scale_factor": scale,
                    "tiles": tiles,
                    "elapsed_s": float(elapsed),
                    "output_min": statistics["min"],
                    "output_max": statistics["max"],
                    "output_mean": statistics["mean"],
                    "finite_fraction": statistics["finite_fraction"],
                    "output_geotiff": _relative_path(destination),
                    "provenance_status": PROVENANCE_STATUS,
                }
            )
        records.extend(band_records)
    return records, unresolved


def _select_smoke_scene(
    selected: pd.DataFrame,
    preferred: str = DEFAULT_SMOKE_SCENE,
) -> str:
    if (selected["scene_id"].astype(str) == preferred).any():
        return preferred
    matching = selected[
        selected["acquisition_date"].astype(str).str.startswith("2026-06-10")
    ]
    if not matching.empty:
        return str(matching.iloc[0]["scene_id"])
    return str(selected.iloc[0]["scene_id"])


def run_pipeline(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    selected_csv: str | Path = DEFAULT_SELECTED_CSV,
    raster_dir: str | Path = DEFAULT_RASTER_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    table_dir: str | Path = DEFAULT_TABLE_DIR,
    metadata_path: str | Path = DEFAULT_METADATA,
    kml_path: str | Path = DEFAULT_KML,
    overlap: int = DEFAULT_OVERLAP,
    device: str = "cpu",
) -> dict[str, Any]:
    """Verify weights, run the smoke test, then process all selected scenes."""
    model_info = verify_model_weights(model_dir)
    selected = pd.read_csv(selected_csv)
    smoke_scene = _select_smoke_scene(selected)
    model = load_pretrained_model(model_dir, device=device)
    smoke_output = Path(output_dir) / f"smoke_test_{smoke_scene}.tif"
    smoke = run_smoke_test(
        model,
        scene_id=smoke_scene,
        raster_dir=raster_dir,
        kml_path=kml_path,
        device=device,
        smoke_output_path=smoke_output,
    )
    generated = datetime.now(timezone.utc).isoformat()
    if not smoke["passed"]:
        metadata = {
            "generated_utc": generated,
            "phase": 7,
            "status": "failed",
            "model": model_info,
            "smoke_test": smoke,
            "full_inference": [],
            "limitations": LIMITATIONS,
            "provenance_status": PROVENANCE_STATUS,
        }
        _write_json(metadata, metadata_path)
        raise RuntimeError("CPU smoke test failed; full inference was not started")
    records, unresolved = run_full_inference(
        model,
        selected_csv=selected_csv,
        raster_dir=raster_dir,
        output_dir=output_dir,
        overlap=overlap,
        device=device,
    )
    summary = pd.DataFrame(records)
    summary_path = Path(table_dir) / "super_resolution_summary.csv"
    smoke_path = Path(table_dir) / "super_resolution_smoke_test.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    pd.DataFrame([smoke]).to_csv(smoke_path, index=False)
    metadata = {
        "generated_utc": generated,
        "phase": 7,
        "status": "success",
        "model": model_info,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": device,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "input_preparation": {
            "earth_search_formula": "DN * 0.0001 - 0.1",
            "scale": DEFAULT_REFLECTANCE_SCALE,
            "offset": DEFAULT_REFLECTANCE_OFFSET,
            "model_input_formula": "DN * 0.0001",
            "model_output_to_physical": "model_output - 0.1",
            "double_scaling_prevented": True,
            "additional_bands": (
                "B02 and B03 were already present for all five selected scenes "
                "from Phase 4; no replacement acquisitions were selected."
            ),
        },
        "smoke_test": smoke,
        "full_inference": records,
        "unresolved_field_date": UNRESOLVED_FIELD_DATE,
        "unresolved_policy": (
            "Preserved as missing; no observation was generated for 2026-06-15"
        ),
        "outputs": {
            "smoke_geotiff": smoke.get("output_geotiff"),
            "scene_geotiffs": sorted(
                {
                    record["output_geotiff"]
                    for record in records
                }
            ),
            "summary_csv": _relative_path(summary_path),
            "smoke_csv": _relative_path(smoke_path),
            "metadata": _relative_path(metadata_path),
        },
        "limitations": LIMITATIONS,
        "provenance_status": PROVENANCE_STATUS,
    }
    _write_json(metadata, metadata_path)
    return metadata


def _write_json(metadata: Mapping[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, default=str)
    return destination


def _print_smoke(record: Mapping[str, Any]) -> None:
    print(
        "Smoke test: "
        f"input={tuple(record['input_shape'])} "
        f"output={tuple(record['output_shape'])} "
        f"scale={record['actual_scale']}x "
        f"time={record['elapsed_s']:.3f}s "
        f"peak_rss={record['peak_rss_mb']:.1f}MB "
        f"passed={record['passed']}"
    )
    if record.get("warnings"):
        for warning in record["warnings"]:
            print(f"Warning: {warning}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run pretrained SEN2SR-Lite CPU inference"
    )
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--selected-csv", default=str(DEFAULT_SELECTED_CSV))
    parser.add_argument("--raster-dir", default=str(DEFAULT_RASTER_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--table-dir", default=str(DEFAULT_TABLE_DIR))
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--kml", default=str(DEFAULT_KML))
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Run only the 2026-06-10 CPU smoke test",
    )
    args = parser.parse_args(argv)

    if args.smoke_only:
        model_info = verify_model_weights(args.model_dir)
        model = load_pretrained_model(args.model_dir, device=args.device)
        smoke = run_smoke_test(
            model,
            raster_dir=args.raster_dir,
            kml_path=args.kml,
            device=args.device,
            smoke_output_path=Path(args.output_dir)
            / f"smoke_test_{DEFAULT_SMOKE_SCENE}.tif",
        )
        _print_smoke(smoke)
        print(json.dumps(model_info, indent=2, default=str))
        return 0 if smoke["passed"] else 1

    metadata = run_pipeline(
        model_dir=args.model_dir,
        selected_csv=args.selected_csv,
        raster_dir=args.raster_dir,
        output_dir=args.output_dir,
        table_dir=args.table_dir,
        metadata_path=args.metadata,
        kml_path=args.kml,
        overlap=args.overlap,
        device=args.device,
    )
    _print_smoke(metadata["smoke_test"])
    print(
        f"Processed {len(metadata['full_inference']) // len(MODEL_BANDS)} scenes; "
        f"metadata={_relative_path(args.metadata)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
