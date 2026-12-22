"""Inspect selected MICrONS NWB ROI metadata and imaging timebases.

This is a bounded metadata-only reader. It uses HTTP range-backed HDF5 access,
does not materialize the full NWB asset, and never reads TwoPhotonSeries pixel
data. Only the requested ROI image masks and small timestamp vectors are read.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from data.empirical.microns.functional_roi_spatial import mask_geometry, pairwise_mask_relationships

from data.empirical.microns.functional_trace_acquisition import (
    DEFAULT_DANDISET_VERSION,
    DEFAULT_SUBJECT,
    DANDISET_ID,
    build_asset_path,
)


def _plain(value: Any) -> Any:
    """Convert NWB scalar values into JSON-safe Python values."""
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _json_safe(value: Any, *, path: str = "$", non_finite_paths: list[str] | None = None) -> Any:
    """Recursively convert NumPy values and non-finite floats to strict JSON values."""
    if non_finite_paths is None:
        non_finite_paths = []
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    if hasattr(value, "tolist"):
        try:
            value = value.tolist()
        except (ValueError, TypeError):
            pass
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item, path=f"{path}.{key}", non_finite_paths=non_finite_paths)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _json_safe(item, path=f"{path}[{index}]", non_finite_paths=non_finite_paths)
            for index, item in enumerate(value)
        ]
    if isinstance(value, float) and not math.isfinite(value):
        non_finite_paths.append(path)
        return None
    return value


def _timestamps(series: Any):
    import numpy as np

    values = getattr(series, "timestamps", None)
    if values is not None:
        arr = np.asarray(values[:], dtype=np.float64).reshape(-1)
        return arr, "explicit_timestamps"
    start = getattr(series, "starting_time", None)
    rate = getattr(series, "rate", None)
    if start is None or rate is None or float(rate) <= 0:
        return None, "unavailable"
    count = int(series.data.shape[0])
    return float(start) + np.arange(count, dtype=np.float64) / float(rate), "starting_time_and_rate"


def _timebase_comparison(roi_times, image_times):
    import numpy as np

    if roi_times is None or image_times is None or not len(roi_times) or not len(image_times):
        return {"available": False, "reason": "one or both timestamp vectors are unavailable"}
    image_times = np.asarray(image_times, dtype=np.float64)
    roi_times = np.asarray(roi_times, dtype=np.float64)
    if np.any(np.diff(image_times) < 0) or np.any(np.diff(roi_times) < 0):
        return {"available": False, "reason": "timestamps are not monotonic"}
    positions = np.searchsorted(image_times, roi_times)
    right = np.clip(positions, 0, len(image_times) - 1)
    left = np.clip(positions - 1, 0, len(image_times) - 1)
    nearest = np.minimum(np.abs(image_times[right] - roi_times), np.abs(image_times[left] - roi_times))
    overlap = (roi_times >= image_times[0]) & (roi_times <= image_times[-1])
    return {
        "available": True,
        "roi_timestamp_count": int(len(roi_times)),
        "two_photon_timestamp_count": int(len(image_times)),
        "roi_time_range_seconds": [float(roi_times[0]), float(roi_times[-1])],
        "two_photon_time_range_seconds": [float(image_times[0]), float(image_times[-1])],
        "roi_samples_inside_two_photon_time_range": int(overlap.sum()),
        "roi_samples_outside_two_photon_time_range": int((~overlap).sum()),
        "nearest_two_photon_timestamp_delta_seconds_median": float(np.median(nearest)),
        "nearest_two_photon_timestamp_delta_seconds_p95": float(np.percentile(nearest, 95)),
        "interpretation": "nearest-time comparison only; not proof of frame-index equivalence",
    }


def _resolve_selected_roi_positions(plane: Any, roi_table_region: Any, mask_id: int) -> tuple[int, int]:
    """Resolve a ScanUnit mask ID without converting every image mask to a DataFrame."""
    import numpy as np

    identifiers = np.asarray(plane.id[:], dtype=np.int64).reshape(-1)
    matches = np.flatnonzero(identifiers == int(mask_id))
    if len(matches) != 1:
        raise ValueError(
            f"mask_id {mask_id} must identify exactly one PlaneSegmentation row; "
            f"found {len(matches)}"
        )
    row_position = int(matches[0])
    region_data = getattr(roi_table_region, "data", None)
    if region_data is None:
        raise ValueError("RoiResponseSeries.rois has no DynamicTableRegion data")
    region_indices = np.asarray(region_data[:], dtype=np.int64).reshape(-1)
    columns = np.flatnonzero(region_indices == row_position)
    if len(columns) != 1:
        raise ValueError(
            f"PlaneSegmentation row {row_position} for mask_id {mask_id} "
            f"must occur exactly once in RoiResponseSeries.rois; found {len(columns)}"
        )
    return row_position, int(columns[0])


def inspect_nwb(nwbfile: Any, *, field: int, mask_ids: list[int]) -> dict[str, Any]:
    import numpy as np

    ophys = nwbfile.processing["ophys"].data_interfaces
    image_segmentation = ophys["ImageSegmentation"]
    fluorescence = ophys["Fluorescence"]
    plane_name = f"PlaneSegmentation{field}"
    roi_name = f"RoiResponseSeries{field}"
    if plane_name not in image_segmentation.plane_segmentations:
        raise KeyError(f"Missing {plane_name}")
    if roi_name not in fluorescence.roi_response_series:
        raise KeyError(f"Missing {roi_name}")

    plane = image_segmentation.plane_segmentations[plane_name]
    roi_series = fluorescence.roi_response_series[roi_name]
    roi_times, roi_time_source = _timestamps(roi_series)

    acquisition_name = f"TwoPhotonSeries{field}"
    two_photon = nwbfile.acquisition.get(acquisition_name)
    image_times = None
    image_time_source = "unavailable"
    two_photon_info = {"present": two_photon is not None, "name": acquisition_name}
    if two_photon is not None:
        two_photon_info["data_shape"] = list(two_photon.data.shape)
        two_photon_info["unit"] = _plain(getattr(two_photon, "unit", None))
        two_photon_info["starting_time"] = _plain(getattr(two_photon, "starting_time", None))
        two_photon_info["rate"] = _plain(getattr(two_photon, "rate", None))
        image_times, image_time_source = _timestamps(two_photon)
        two_photon_info["timestamp_source"] = image_time_source
        if image_times is not None:
            two_photon_info["timestamp_count"] = int(len(image_times))

    segmentation_images = {}
    for container_name, container in (("ophys", ophys), ("acquisition", nwbfile.acquisition)):
        for suffix in ("average", "correlation"):
            key = f"SegmentationImages{field}_{suffix}"
            if key in container:
                dataset = getattr(container[key], "data", None)
                segmentation_images[key] = {
                    "container": container_name,
                    "data_shape": list(dataset.shape) if dataset is not None else None,
                }
        candidate = container.get(f"SegmentationImages{field}")
        if candidate is not None:
            info = {}
            for suffix in ("average", "correlation"):
                item = getattr(candidate, suffix, None)
                data = getattr(item, "data", None) if item is not None else None
                info[suffix] = list(data.shape) if data is not None else None
            segmentation_images[f"SegmentationImages{field}"] = {
                "container": container_name,
                "images": info,
            }

    results = []
    selected_masks = {}
    for mask_id in mask_ids:
        row_position, column_position = _resolve_selected_roi_positions(
            plane, roi_series.rois, mask_id
        )
        mask_type_column = plane["mask_type"] if "mask_type" in plane.colnames else None
        mask_column = plane["image_mask"] if "image_mask" in plane.colnames else None
        mask_type = _plain(mask_type_column[row_position]) if mask_type_column is not None else None
        mask = mask_column[row_position] if mask_column is not None else None
        mask_array = np.asarray(mask) if mask is not None else None
        mask_summary = None
        geometry = None
        if mask_array is not None:
            selected_masks[int(mask_id)] = mask_array
            geometry = mask_geometry(mask_array)
            finite = np.isfinite(mask_array)
            mask_summary = {
                "shape": list(mask_array.shape),
                "nonzero_pixels": int(np.count_nonzero(mask_array)),
                "finite_fraction": float(finite.mean()) if finite.size else None,
                "dtype": str(mask_array.dtype),
            }
        row_fields = {}
        for field_name in (
            "cave_ids", "pt_supervoxel_id", "pt_root_id",
            "pt_x_position", "pt_y_position", "pt_z_position",
        ):
            if field_name in plane.colnames:
                row_fields[field_name] = _plain(plane[field_name][row_position])
        results.append({
            "mask_id": int(mask_id),
            "plane_row_position": int(row_position),
            "roi_column_position": int(column_position),
            "mask_type": mask_type,
            "image_mask": mask_summary,
            "geometry": geometry,
            "published_row_metadata": row_fields,
        })

    neuropil_like = [
        name for name in fluorescence.roi_response_series
        if "neuropil" in name.lower()
    ]
    return {
        "field": int(field),
        "plane_segmentation": plane_name,
        "roi_response_series": roi_name,
        "roi_series_shape_time_roi": list(roi_series.data.shape),
        "roi_timestamp_source": roi_time_source,
        "two_photon": two_photon_info,
        "two_photon_timebase_comparison": _timebase_comparison(roi_times, image_times),
        "segmentation_images": segmentation_images,
        "neuropil_named_roi_response_series": neuropil_like,
        "selected_rois": results,
        "pairwise_mask_relationships": pairwise_mask_relationships(selected_masks),
        "limitations": [
            "No TwoPhotonSeries pixel data was read.",
            "Timestamp proximity does not establish frame-index equivalence or causal alignment.",
            "A missing neuropil-named series is not proof that no neuropil contamination exists.",
            "mask_type is a dataset annotation, not an independent artifact diagnosis.",
        ],
    }


def stream_inspection(
    *, session: int, scan: int, field: int, mask_ids: list[int],
    subject: str, dandiset_version: str, output: Path,
) -> dict[str, Any]:
    from dandi.dandiapi import DandiAPIClient
    from fsspec import filesystem
    from h5py import File
    from pynwb import NWBHDF5IO

    asset_path = build_asset_path(subject, session, scan)
    with DandiAPIClient() as client:
        dandiset = client.get_dandiset(DANDISET_ID, dandiset_version)
        asset = dandiset.get_asset_by_path(asset_path)
        url = asset.get_content_url(follow_redirects=1, strip_query=True)
        asset_id = getattr(asset, "identifier", None)
        asset_size = getattr(asset, "size", None)

    fs = filesystem("http", block_size=4 * 1024 * 1024)
    remote = fs.open(url, "rb")
    try:
        h5 = File(remote, mode="r")
        try:
            with NWBHDF5IO(file=h5, mode="r", load_namespaces=True) as io:
                nwbfile = io.read()
                report = inspect_nwb(nwbfile, field=field, mask_ids=mask_ids)
                session_id = str(getattr(nwbfile, "session_id", ""))
        finally:
            h5.close()
    finally:
        remote.close()

    report.update({
        "dataset": f"DANDI:{DANDISET_ID}",
        "dandiset_version": dandiset_version,
        "asset_path": asset_path,
        "asset_id": str(asset_id) if asset_id is not None else None,
        "asset_size_bytes": int(asset_size) if asset_size is not None else None,
        "nwb_session_id": session_id,
        "streaming": {"http_range_backed": True, "full_nwb_downloaded": False, "pixel_data_read": False},
    })
    non_finite_paths: list[str] = []
    report = _json_safe(report, non_finite_paths=non_finite_paths)
    report["json_sanitization"] = {
        "non_finite_values_replaced_with_null": non_finite_paths,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=int, default=4)
    parser.add_argument("--scan", type=int, default=7)
    parser.add_argument("--field", type=int, default=4)
    parser.add_argument("--mask-ids", default="485,766,1136,1126,874,150")
    parser.add_argument("--subject", default=DEFAULT_SUBJECT)
    parser.add_argument("--dandiset-version", default=DEFAULT_DANDISET_VERSION)
    parser.add_argument("--output", type=Path, default=Path("microns-roi-metadata.json"))
    args = parser.parse_args()
    try:
        mask_ids = [int(item.strip()) for item in args.mask_ids.split(",") if item.strip()]
        if not mask_ids or len(set(mask_ids)) != len(mask_ids) or any(x < 0 for x in mask_ids):
            raise ValueError("--mask-ids must contain unique non-negative integers")
        report = stream_inspection(
            session=args.session, scan=args.scan, field=args.field, mask_ids=mask_ids,
            subject=args.subject, dandiset_version=args.dandiset_version, output=args.output,
        )
    except Exception as exc:
        parser.exit(2, f"MICrONS ROI metadata inspection failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
