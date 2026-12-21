"""Optional Allen Cell Types acquisition adapter.

The core package does not depend on AllenSDK. This module imports it only
inside the live acquisition entry point; the normalization and manifest
helpers remain testable with small mock objects.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ALLEN_SOURCE_URL = "https://celltypes.brain-map.org/"
DATASET_ID = "allen-cell-types"
SPLIT_NAMES = ("train", "validation", "test")


def _json_safe(value: Any) -> Any:
    """Convert common NumPy/scalar metadata values into JSON-safe objects."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    return str(value)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_for_sweep(specimen_id: int, sweep_number: int) -> str:
    """Stable split assignment at the complete-sweep level."""
    key = f"allen-cell-types:{int(specimen_id)}:{int(sweep_number)}".encode()
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "validation"
    return "test"


def normalize_sweep(
    sweep: dict[str, Any],
    *,
    specimen_id: int,
    sweep_number: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Convert AllenSDK sweep arrays from source SI units to pA and mV.

    AllenSDK's Cell Types sweep interface exposes stimulus in amperes and
    response in volts. Source arrays are copied and not mutated.
    """
    required = {"stimulus", "response", "sampling_rate", "index_range"}
    missing = required.difference(sweep)
    if missing:
        raise ValueError(f"sweep is missing required fields: {sorted(missing)}")

    stimulus_a = np.asarray(sweep["stimulus"], dtype=np.float64)
    response_v = np.asarray(sweep["response"], dtype=np.float64)
    if stimulus_a.ndim != 1 or response_v.ndim != 1:
        raise ValueError("stimulus and response must be one-dimensional")
    if stimulus_a.size != response_v.size:
        raise ValueError("stimulus and response lengths must match")
    sampling_rate_hz = float(sweep["sampling_rate"])
    if not math.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError("sampling_rate must be finite and positive")
    if not np.isfinite(stimulus_a).all() or not np.isfinite(response_v).all():
        raise ValueError("sweep arrays must contain only finite values")

    index_range = [int(v) for v in sweep["index_range"]]
    if len(index_range) != 2:
        raise ValueError("index_range must contain [start, end]")
    start, end = index_range
    # AllenSDK documents index_range's stop index as inclusive.
    if start < 0 or end < start or end >= stimulus_a.size:
        raise ValueError("index_range is outside the sweep arrays")

    stimulus_pa = stimulus_a[start : end + 1].copy() * 1e12
    response_mv = response_v[start : end + 1].copy() * 1e3
    if stimulus_pa.size == 0:
        raise ValueError("valid sweep sample range is empty")

    metadata = {
        "specimen_id": int(specimen_id),
        "sweep_number": int(sweep_number),
        "sampling_rate_hz": sampling_rate_hz,
        "dt_ms": 1000.0 / sampling_rate_hz,
        "source_units": {"stimulus": "A", "response": "V"},
        "derived_units": {"stimulus": "pA", "response": "mV"},
        "unit_conversion": {"A_to_pA": 1e12, "V_to_mV": 1e3},
        "original_index_range": index_range,
        "selected_index_range": [start, end],
        "sample_count": int(stimulus_pa.size),
        "split": split_for_sweep(specimen_id, sweep_number),
    }
    return metadata, stimulus_pa, response_mv


def _find_nwb_file(cache: Any, specimen_id: int, data_dir: Path) -> Path | None:
    """Best-effort locate AllenSDK's cached NWB file for provenance hashing."""
    candidates: list[Path] = [
        data_dir / "raw" / str(specimen_id) / "ephys.nwb",
        data_dir / str(specimen_id) / "ephys.nwb",
        data_dir / f"{specimen_id}.nwb",
    ]
    get_cache_path = getattr(cache, "get_cache_path", None)
    if callable(get_cache_path):
        for relative in (f"{specimen_id}/ephys.nwb", f"{specimen_id}.nwb"):
            try:
                candidates.append(Path(get_cache_path(relative)))
            except Exception:
                pass
    for candidate in candidates:
        if candidate.is_file() and candidate.suffix.lower() == ".nwb":
            return candidate
    # Search only within the caller-selected cache root; do not traverse home.
    for candidate in data_dir.glob(f"**/{specimen_id}*.nwb"):
        if candidate.is_file():
            return candidate
    return None


def acquire_specimen(
    cache: Any,
    specimen_id: int,
    output_dir: str | Path,
    *,
    mouse_specimen_ids: Iterable[int],
    specimen_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Acquire one verified mouse specimen and write derived sweep artifacts."""
    specimen_id = int(specimen_id)
    allowed_ids = {int(value) for value in mouse_specimen_ids}
    if specimen_id not in allowed_ids:
        raise ValueError(
            f"specimen {specimen_id} is not in the mouse-only AllenSDK result"
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sweep_rows = cache.get_ephys_sweeps(specimen_id)
    if sweep_rows is None:
        raise RuntimeError(f"AllenSDK returned no sweep metadata for {specimen_id}")
    sweep_rows = list(sweep_rows)
    if not sweep_rows:
        raise RuntimeError(f"specimen {specimen_id} has no available sweeps")

    raw_nwb_path = out / "raw" / str(specimen_id) / "ephys.nwb"
    raw_nwb_path.parent.mkdir(parents=True, exist_ok=True)
    nwb_data = cache.get_ephys_data(
        specimen_id, file_name=str(raw_nwb_path)
    )
    sweep_metadata: list[dict[str, Any]] = []
    skipped_sweeps: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    seen: set[int] = set()

    for row in sweep_rows:
        row = dict(row)
        if "sweep_number" not in row:
            raise ValueError("AllenSDK sweep metadata lacks sweep_number")
        sweep_number = int(row["sweep_number"])
        if sweep_number in seen:
            raise ValueError(f"duplicate sweep_number {sweep_number}")
        seen.add(sweep_number)
        try:
            raw = nwb_data.get_sweep(sweep_number)
        except KeyError as exc:
            # Allen's metadata endpoint can list sweep IDs that are absent
            # from the downloaded NWB epochs (including placeholder Sweep_0).
            # Preserve this discrepancy in provenance rather than aborting
            # the entire specimen or silently pretending it was acquired.
            skipped_sweeps.append({
                "sweep_number": sweep_number,
                "reason": "missing_nwb_epoch",
                "detail": str(exc),
                "allen_sweep_metadata": _json_safe(row),
            })
            continue
        metadata, stimulus_pa, response_mv = normalize_sweep(
            raw, specimen_id=specimen_id, sweep_number=sweep_number
        )
        metadata["allen_sweep_metadata"] = _json_safe(row)
        sweep_metadata.append(metadata)
        arrays[f"sweep_{sweep_number}_stimulus_pA"] = stimulus_pa
        arrays[f"sweep_{sweep_number}_response_mV"] = response_mv

    if not sweep_metadata:
        raise RuntimeError(
            f"specimen {specimen_id} has no sweeps present in its NWB epochs; "
            f"skipped={len(skipped_sweeps)}"
        )
    sweep_metadata.sort(key=lambda item: item["sweep_number"])
    artifact_path = out / f"specimen_{specimen_id}_derived_sweeps.npz"
    np.savez_compressed(artifact_path, **arrays)

    nwb_path = _find_nwb_file(cache, specimen_id, out)
    manifest = {
        "schema_version": "1.0",
        "dataset_id": DATASET_ID,
        "source": ALLEN_SOURCE_URL,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "specimen_id": specimen_id,
        "species_filter": "mouse",
        "specimen_metadata": _json_safe(specimen_metadata or {}),
        "allen_sdk_version": _allen_sdk_version(),
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "numpy": np.__version__,
        },
        "source_nwb": {
            "path": str(nwb_path) if nwb_path else None,
            "sha256": sha256_file(nwb_path) if nwb_path else None,
            "status": "hashed" if nwb_path else "cache_path_not_resolved",
        },
        "derived_artifact": {
            "path": artifact_path.name,
            "sha256": sha256_file(artifact_path),
            "format": "NumPy NPZ; converted valid sample ranges only",
        },
        "split_policy": {
            "unit": "complete sweep",
            "deterministic": True,
            "assignment": "sha256(specimen_id,sweep_number) modulo 100; 70/15/15",
            "counts": {
                name: sum(item["split"] == name for item in sweep_metadata)
                for name in SPLIT_NAMES
            },
        },
        "sweeps": sweep_metadata,
        "skipped_sweeps": skipped_sweeps,
        "sweep_acquisition_counts": {
            "metadata_rows": len(sweep_rows),
            "acquired": len(sweep_metadata),
            "skipped_missing_nwb_epoch": len(skipped_sweeps),
        },
        "license": {
            "status": "noncommercial_research_only_unless_written_permission",
            "terms_url": "https://alleninstitute.org/legal/terms-of-use",
            "citation_policy_url": "https://alleninstitute.org/legal/citation-policy",
            "commercial_use_authorized": False,
        },
        "limitations": [
            "This pilot is mouse electrophysiology, not human neuron data.",
            "Derived pA/mV arrays are not raw NWB source files.",
            "A missing NWB path means the raw-file checksum could not be verified.",
            "Sweep-level hashing is deterministic but does not stratify protocol classes.",
        ],
    }
    manifest_path = out / f"specimen_{specimen_id}_manifest.json"
    manifest_path.write_text(
        json.dumps(_json_safe(manifest), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _allen_sdk_version() -> str | None:
    try:
        from importlib.metadata import version
        return version("allensdk")
    except Exception:
        return None


def create_allen_cache(manifest_file: str | Path) -> tuple[Any, list[dict[str, Any]]]:
    """Create an AllenSDK cache, explicitly querying mouse specimens only."""
    try:
        from allensdk.core.cell_types_cache import CellTypesCache
        from allensdk.api.queries.cell_types_api import CellTypesApi
    except ImportError as exc:
        raise RuntimeError(
            "AllenSDK is optional; install it with: pip install allensdk"
        ) from exc
    manifest_path = Path(manifest_file)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    cache = CellTypesCache(manifest_file=str(manifest_path))
    cells = cache.get_cells(species=[CellTypesApi.MOUSE])
    return cache, list(cells)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Acquire a bounded mouse-only Allen Cell Types pilot."
    )
    parser.add_argument("--specimen-id", type=int, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/derived/allen_cell_types"))
    parser.add_argument("--cache-manifest", type=Path, default=Path("allen_cache/manifest.json"))
    parser.add_argument(
        "--acknowledge-noncommercial-terms",
        action="store_true",
        help="Required: confirm Allen Institute noncommercial-use terms.",
    )
    args = parser.parse_args(argv)
    if not args.acknowledge_noncommercial_terms:
        parser.error(
            "You must pass --acknowledge-noncommercial-terms after reviewing "
            "https://alleninstitute.org/legal/terms-of-use"
        )
    if len(set(args.specimen_id)) != len(args.specimen_id):
        parser.error("--specimen-id values must be unique")

    cache, mouse_cells = create_allen_cache(args.cache_manifest)
    mouse_ids = {int(cell["id"]) for cell in mouse_cells}
    selected = set(args.specimen_id)
    unknown = sorted(selected - mouse_ids)
    if unknown:
        parser.error(f"IDs are not in the AllenSDK mouse-only query: {unknown}")
    metadata_by_id = {int(cell["id"]): cell for cell in mouse_cells}
    for specimen_id in args.specimen_id:
        manifest = acquire_specimen(
            cache,
            specimen_id,
            args.output_dir,
            mouse_specimen_ids=mouse_ids,
            specimen_metadata=metadata_by_id[specimen_id],
        )
        print(
            f"acquired specimen={specimen_id} "
            f"sweeps={len(manifest['sweeps'])} "
            f"manifest={args.output_dir / f'specimen_{specimen_id}_manifest.json'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
