"""Stream a single MICrONS calcium-imaging ROI trace from DANDI:000402.

Uses HTTP range reads through fsspec/h5py; it never downloads the full NWB
asset. A field-specific ScanUnit mask_id is resolved against the corresponding
PlaneSegmentation row before a single ROI column is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DANDISET_ID = "000402"
DEFAULT_DANDISET_VERSION = "0.230307.2132"
DEFAULT_SUBJECT = "sub-17797"
MAX_SAMPLES = 200_000
MAX_OUTPUT_BYTES = 256 * 1024 * 1024


def build_asset_path(subject: str, session: int, scan: int) -> str:
    if not re.fullmatch(r"sub-[A-Za-z0-9]+", subject):
        raise ValueError("subject must look like sub-17797")
    if session < 1 or scan < 1:
        raise ValueError("session and scan must be positive integers")
    return f"{subject}/{subject}_ses-{session}-scan-{scan}_behavior+image+ophys.nwb"


def resolve_roi_positions(
    plane_segmentation: Any, roi_table_region: Any, mask_id: int
) -> tuple[int, int]:
    """Resolve a ScanUnit mask_id to PlaneSegmentation row and signal column."""
    if mask_id < 0:
        raise ValueError("mask_id must be non-negative")
    table = plane_segmentation.to_dataframe()
    matches = [
        position for position, value in enumerate(table.index)
        if int(value) == mask_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"mask_id {mask_id} must identify exactly one PlaneSegmentation row; "
            f"found {len(matches)}"
        )
    plane_row_position = matches[0]

    # NWB DynamicTableRegion maps each RoiResponseSeries data column to a
    # PlaneSegmentation row position. The table index label is not a column index.
    region_data = getattr(roi_table_region, "data", None)
    if region_data is None:
        raise ValueError("RoiResponseSeries.rois has no DynamicTableRegion data")
    import numpy as np
    region_indices = np.asarray(region_data[:], dtype=np.int64).reshape(-1)
    column_matches = np.flatnonzero(region_indices == plane_row_position)
    if len(column_matches) != 1:
        raise ValueError(
            f"PlaneSegmentation row {plane_row_position} for mask_id {mask_id} "
            f"must occur exactly once in RoiResponseSeries.rois; "
            f"found {len(column_matches)}"
        )
    return plane_row_position, int(column_matches[0])


def _read_timestamps(series: Any, start: int, stop: int):
    import numpy as np

    timestamps = getattr(series, "timestamps", None)
    if timestamps is not None:
        values = np.asarray(timestamps[start:stop], dtype=np.float64)
        if len(values) != stop - start:
            raise ValueError("NWB timestamps length does not match requested sample window")
        return values, "explicit_timestamps"
    starting_time = getattr(series, "starting_time", None)
    rate = getattr(series, "rate", None)
    if starting_time is None or rate is None or float(rate) <= 0:
        raise ValueError("RoiResponseSeries has neither timestamps nor valid starting_time/rate")
    return (
        float(starting_time) + np.arange(start, stop, dtype=np.float64) / float(rate),
        "starting_time_and_rate",
    )


def extract_from_nwb(
    nwbfile: Any,
    *,
    field: int,
    mask_id: int,
    start_sample: int = 0,
    stop_sample: int | None = None,
    include_mask: bool = False,
) -> dict[str, Any]:
    import numpy as np

    if field < 1 or field > 8:
        raise ValueError("field must be between 1 and 8 for MICrONS PlaneSegmentation1..8")
    ophys = nwbfile.processing["ophys"].data_interfaces
    image_segmentation = ophys["ImageSegmentation"]
    fluorescence = ophys["Fluorescence"]

    plane_name = f"PlaneSegmentation{field}"
    series_name = f"RoiResponseSeries{field}"
    if plane_name not in image_segmentation.plane_segmentations:
        raise KeyError(f"Missing {plane_name}")
    if series_name not in fluorescence.roi_response_series:
        raise KeyError(f"Missing {series_name}")

    plane = image_segmentation.plane_segmentations[plane_name]
    series = fluorescence.roi_response_series[series_name]
    plane_row_position, roi_column_position = resolve_roi_positions(
        plane, series.rois, mask_id
    )
    shape = tuple(series.data.shape)
    if len(shape) != 2:
        raise ValueError(f"Expected time x ROI fluorescence array, got shape {shape}")
    if roi_column_position >= shape[1]:
        raise ValueError(
            f"mask_id {mask_id} maps to fluorescence column {roi_column_position}, "
            f"but fluorescence has only {shape[1]} ROI columns"
        )
    if start_sample < 0:
        raise ValueError("start_sample must be non-negative")
    stop = shape[0] if stop_sample is None else int(stop_sample)
    if stop - start_sample > MAX_SAMPLES:
        raise ValueError(f"Requested {stop-start_sample} samples; cap is {MAX_SAMPLES}")
    if stop <= start_sample or stop > shape[0]:
        raise ValueError(f"Invalid sample range [{start_sample}, {stop}) for {shape[0]} samples")

    # h5py-backed datasets support this selection. Only the chosen ROI column
    # and requested time window are materialized into local memory.
    trace = np.asarray(series.data[start_sample:stop, roi_column_position])
    times, time_source = _read_timestamps(series, start_sample, stop)
    if trace.ndim != 1 or len(trace) != len(times):
        raise ValueError("Selected fluorescence trace and timestamps have incompatible shapes")
    result = {
        "trace": trace,
        "timestamps_seconds": times,
        "metadata": {
            "plane_segmentation": plane_name,
            "roi_response_series": series_name,
            "field": field,
            "mask_id": mask_id,
            "plane_row_position": plane_row_position,
            "roi_column_position": roi_column_position,
            "source_shape_time_roi": list(shape),
            "sample_start": start_sample,
            "sample_stop_exclusive": stop,
            "sample_count": int(len(trace)),
            "time_source": time_source,
            "unit": getattr(series, "unit", None),
        },
    }
    if include_mask:
        masks = getattr(plane, "image_mask", None)
        if masks is None:
            raise ValueError("PlaneSegmentation has no image_mask column")
        result["image_mask"] = np.asarray(masks[plane_row_position])
    estimated = sum(
        int(value.nbytes) for value in result.values()
        if hasattr(value, "nbytes")
    )
    if estimated > MAX_OUTPUT_BYTES:
        raise ValueError(f"Selected output exceeds {MAX_OUTPUT_BYTES} bytes")
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stream_trace(
    *,
    session: int,
    scan: int,
    field: int,
    mask_id: int,
    dandiset_version: str,
    subject: str,
    start_sample: int,
    stop_sample: int | None,
    include_mask: bool,
    output: Path,
) -> dict[str, Any]:
    from dandi.dandiapi import DandiAPIClient
    from fsspec import filesystem
    from h5py import File
    from pynwb import NWBHDF5IO

    asset_path = build_asset_path(subject, session, scan)
    with DandiAPIClient() as client:
        dandiset = client.get_dandiset(DANDISET_ID, dandiset_version)
        asset = dandiset.get_asset_by_path(asset_path)
        s3_url = asset.get_content_url(follow_redirects=1, strip_query=True)
        asset_id = getattr(asset, "identifier", None)
        asset_size = getattr(asset, "size", None)

    fs = filesystem("http", block_size=4 * 1024 * 1024)
    remote_file = fs.open(s3_url, "rb")
    try:
        h5_file = File(remote_file, mode="r")
        try:
            with NWBHDF5IO(file=h5_file, mode="r", load_namespaces=True) as io:
                nwbfile = io.read()
                extracted = extract_from_nwb(
                    nwbfile,
                    field=field,
                    mask_id=mask_id,
                    start_sample=start_sample,
                    stop_sample=stop_sample,
                    include_mask=include_mask,
                )
                # Copy metadata while the streaming-backed file is open.
                nwb_session_id = str(getattr(nwbfile, "session_id", ""))
        finally:
            h5_file.close()
    finally:
        remote_file.close()

    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "trace": extracted["trace"],
        "timestamps_seconds": extracted["timestamps_seconds"],
    }
    if "image_mask" in extracted:
        arrays["image_mask"] = extracted["image_mask"]
    import numpy as np
    np.savez_compressed(output, **arrays)
    manifest = {
        "dataset": f"DANDI:{DANDISET_ID}",
        "dandiset_version": dandiset_version,
        "asset_path": asset_path,
        "asset_id": str(asset_id) if asset_id is not None else None,
        "asset_size_bytes": int(asset_size) if asset_size is not None else None,
        "nwb_session_id": nwb_session_id,
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "roi": extracted["metadata"],
        "output": {
            "file": output.name,
            "bytes": output.stat().st_size,
            "sha256": sha256_file(output),
        },
        "streaming": {
            "remote_http_range_access": True,
            "full_nwb_downloaded": False,
            "selected_roi_column_only": True,
            "selected_time_window_only": True,
            "cache_enabled": False,
        },
        "limitations": [
            "The published ScanUnit convention maps mask_id to the PlaneSegmentation row index.",
            "The NWB RoiResponseSeries DynamicTableRegion maps PlaneSegmentation row positions to signal columns; ambiguous mappings fail closed.",
            "Fluorescence is a calcium-imaging signal, not a direct electrophysiological spike train.",
            "The selected trace is not by itself proof of a causal synaptic connection.",
        ],
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--scan", type=int, required=True)
    parser.add_argument("--field", type=int, required=True)
    parser.add_argument("--mask-id", type=int, required=True)
    parser.add_argument("--subject", default=DEFAULT_SUBJECT)
    parser.add_argument("--dandiset-version", default=DEFAULT_DANDISET_VERSION)
    parser.add_argument("--start-sample", type=int, default=0)
    parser.add_argument("--stop-sample", type=int)
    parser.add_argument("--include-mask", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("microns-functional-roi.npz"))
    args = parser.parse_args()
    try:
        report = stream_trace(
            session=args.session,
            scan=args.scan,
            field=args.field,
            mask_id=args.mask_id,
            dandiset_version=args.dandiset_version,
            subject=args.subject,
            start_sample=args.start_sample,
            stop_sample=args.stop_sample,
            include_mask=args.include_mask,
            output=args.output,
        )
    except Exception as exc:
        parser.exit(2, f"MICrONS functional trace streaming failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
