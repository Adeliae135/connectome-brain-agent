"""Bounded-memory 3D spatial density analysis for H01 C3 annotations.

Coordinates are preserved in source units. This module counts synapses in a
regular 3D grid; it does not perform atlas registration or infer cell classes.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _pearson(n, sx, sy, sxx, syy, sxy):
    if n < 2:
        return None
    vx = sxx - sx * sx / n
    vy = syy - sy * sy / n
    if vx <= 0 or vy <= 0:
        return None
    return (sxy - sx * sy / n) / math.sqrt(vx * vy)


def analyze_h01_spatial_density(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    bins: tuple[int, int, int] = (24, 24, 12),
    sample_size: int = 30000,
    seed: int = 135,
) -> dict:
    """Count valid graph synapses in a 3D grid and export a deterministic sample."""
    if len(bins) != 3 or any(not isinstance(v, int) or v <= 0 for v in bins):
        raise ValueError("bins must contain three positive integers")
    if sample_size < 0:
        raise ValueError("sample_size must be non-negative")

    source = Path(input_dir)
    annotations = source / "synapse_annotations.csv"
    if not annotations.is_file():
        raise FileNotFoundError(f"Missing annotation sidecar: {annotations}")
    out = Path(output_dir) if output_dir else source / "spatial_density"
    out.mkdir(parents=True, exist_ok=True)

    required = {"pre_id", "post_id", "location_x", "location_y", "location_z"}
    minima = [math.inf, math.inf, math.inf]
    maxima = [-math.inf, -math.inf, -math.inf]
    n_annotations = n_graph = n_valid = 0
    sums = [0.0, 0.0, 0.0]
    squares = [0.0, 0.0, 0.0]
    cross = {(0, 1): 0.0, (0, 2): 0.0, (1, 2): 0.0}
    sample = []
    rng = random.Random(seed)

    with annotations.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Annotation CSV must include columns: {sorted(required)}")
        for row in reader:
            n_annotations += 1
            if not (row.get("pre_id") or "").strip() or not (row.get("post_id") or "").strip():
                continue
            n_graph += 1
            xyz = [_finite(row.get("location_" + axis)) for axis in "xyz"]
            if any(v is None for v in xyz):
                continue
            n_valid += 1
            for i, value in enumerate(xyz):
                minima[i] = min(minima[i], value)
                maxima[i] = max(maxima[i], value)
                sums[i] += value
                squares[i] += value * value
            for (i, j) in cross:
                cross[(i, j)] += xyz[i] * xyz[j]
            if sample_size:
                item = (n_valid, xyz[0], xyz[1], xyz[2])
                if len(sample) < sample_size:
                    sample.append(item)
                else:
                    replacement = rng.randrange(n_valid)
                    if replacement < sample_size:
                        sample[replacement] = item

    if n_valid == 0:
        minima = [None, None, None]
        maxima = [None, None, None]
        occupied = {}
    else:
        # Second streaming pass: bounds are now known, so each point can be binned.
        occupied = {}
        with annotations.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if not (row.get("pre_id") or "").strip() or not (row.get("post_id") or "").strip():
                    continue
                xyz = [_finite(row.get("location_" + axis)) for axis in "xyz"]
                if any(v is None for v in xyz):
                    continue
                index = []
                for axis, value in enumerate(xyz):
                    span = maxima[axis] - minima[axis]
                    if span == 0:
                        cell = 0
                    else:
                        cell = min(bins[axis] - 1, int((value - minima[axis]) / span * bins[axis]))
                    index.append(cell)
                key = tuple(index)
                occupied[key] = occupied.get(key, 0) + 1

    density_path = out / "spatial_density_bins.csv"
    with density_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["bin_x", "bin_y", "bin_z", "synapse_count"])
        for (ix, iy, iz), count in sorted(occupied.items()):
            writer.writerow([ix, iy, iz, count])

    sample_path = out / "spatial_point_sample.csv"
    with sample_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_record_ordinal", "x", "y", "z"])
        for item in sorted(sample):
            writer.writerow(item)

    total_cells = bins[0] * bins[1] * bins[2]
    counts = list(occupied.values())
    report = {
        "schema_version": "1.0",
        "dataset_id": "h01-c3-human-cortex",
        "counts": {
            "annotation_records": n_annotations,
            "graph_eligible_records_with_both_neuron_ids": n_graph,
            "graph_eligible_records_with_valid_xyz": n_valid,
            "grid_cells_total": total_cells,
            "grid_cells_occupied": len(occupied),
            "sample_points": len(sample),
        },
        "grid": {
            "bins": list(bins),
            "coordinate_min": minima,
            "coordinate_max": maxima,
            "maximum_synapses_in_occupied_cell": max(counts) if counts else 0,
            "mean_synapses_per_occupied_cell": (sum(counts) / len(counts)) if counts else None,
        },
        "coordinate_pearson_correlations": {
            "x_y": _pearson(n_valid, sums[0], sums[1], squares[0], squares[1], cross[(0, 1)]) if n_valid else None,
            "x_z": _pearson(n_valid, sums[0], sums[2], squares[0], squares[2], cross[(0, 2)]) if n_valid else None,
            "y_z": _pearson(n_valid, sums[1], sums[2], squares[1], squares[2], cross[(1, 2)]) if n_valid else None,
        },
        "sampling": {"method": "reservoir", "seed": seed, "maximum_points": sample_size},
        "outputs": {
            "density_bins_csv": density_path.name,
            "point_sample_csv": sample_path.name,
        },
        "coordinate_semantics": "Coordinates are preserved in original H01 source units; no physical-unit conversion or atlas registration is applied.",
        "limitations": [
            "H01 C3 is an approximately 1 mm3 tissue sample, not a whole-brain connectome.",
            "Only records with both pre- and post-neuron IDs and finite XYZ coordinates contribute to density counts.",
            "Grid bins are axis-aligned subdivisions of the observed coordinate bounding box; they are not anatomical regions or atlas parcels.",
            "Source synapse type is not interpreted as excitatory or inhibitory polarity.",
            "Spatial density and coordinate correlation do not establish functional activity, causality, or cell identity.",
        ],
    }
    report_path = out / "spatial_density_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze H01 C3 synapse spatial density.")
    parser.add_argument("--input", required=True, help="Directory containing synapse_annotations.csv")
    parser.add_argument("--output", help="Output directory (default: INPUT/spatial_density)")
    parser.add_argument("--bins", nargs=3, type=int, default=(24, 24, 12), metavar=("X", "Y", "Z"))
    parser.add_argument("--sample-size", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=135)
    args = parser.parse_args(argv)
    report = analyze_h01_spatial_density(
        args.input, args.output, bins=tuple(args.bins),
        sample_size=args.sample_size, seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
