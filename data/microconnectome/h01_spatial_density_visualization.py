"""Interactive Plotly visualization for H01 C3 spatial-density outputs.

The visualization displays grid-cell counts and optional sampled synapse
coordinates. Grid cells are geometric bins, not anatomical regions.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def _load_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_h01_spatial_density_visualization(
    density_dir: str | Path,
    output_html: str | Path | None = None,
    *,
    max_sample_points: int = 10000,
) -> dict:
    """Build a self-contained HTML dashboard from spatial-density CSV/JSON files."""
    if max_sample_points < 0:
        raise ValueError("max_sample_points must be non-negative")
    source = Path(density_dir)
    bins_path = source / "spatial_density_bins.csv"
    sample_path = source / "spatial_point_sample.csv"
    report_path = source / "spatial_density_report.json"
    for path in (bins_path, report_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input: {path}")

    bins_rows = _load_rows(bins_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    grid = report.get("grid", {})
    dimensions = grid.get("bins")
    minimum = grid.get("coordinate_min")
    maximum = grid.get("coordinate_max")
    if not (
        isinstance(dimensions, list) and len(dimensions) == 3
        and isinstance(minimum, list) and len(minimum) == 3
        and isinstance(maximum, list) and len(maximum) == 3
    ):
        raise ValueError("Report must contain grid.bins and 3D coordinate bounds")
    if any(not isinstance(v, (int, float)) for v in minimum + maximum):
        raise ValueError("Coordinate bounds must be numeric")

    parsed = []
    for row in bins_rows:
        try:
            ix, iy, iz = (int(row[k]) for k in ("bin_x", "bin_y", "bin_z"))
            count = int(row["synapse_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Density CSV has invalid bin_x/bin_y/bin_z/synapse_count values") from exc
        if not (0 <= ix < dimensions[0] and 0 <= iy < dimensions[1] and 0 <= iz < dimensions[2]):
            raise ValueError("Density CSV contains a bin index outside report grid dimensions")
        if count < 0:
            raise ValueError("Synapse counts must be non-negative")
        parsed.append((ix, iy, iz, count))

    def center(axis, index):
        lo, hi, size = float(minimum[axis]), float(maximum[axis]), int(dimensions[axis])
        return lo if hi == lo else lo + (index + 0.5) * (hi - lo) / size

    xs = [center(0, r[0]) for r in parsed]
    ys = [center(1, r[1]) for r in parsed]
    zs = [center(2, r[2]) for r in parsed]
    counts = [r[3] for r in parsed]

    points = []
    if sample_path.is_file() and max_sample_points:
        points = _load_rows(sample_path)[:max_sample_points]
    point_xyz = []
    for row in points:
        try:
            xyz = tuple(float(row[k]) for k in ("x", "y", "z"))
        except (KeyError, TypeError, ValueError):
            continue
        if all(math.isfinite(v) for v in xyz):
            point_xyz.append(xyz)

    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise RuntimeError("Plotly is required; install it with: pip install plotly") from exc

    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{"type": "scene"}, {"type": "xy"}],
               [{"type": "xy"}, {"type": "xy"}]],
        subplot_titles=("3D grid-cell density", "XY projection",
                        "XZ projection", "YZ projection"),
        horizontal_spacing=0.08, vertical_spacing=0.12,
    )
    marker_sizes = [max(3, min(18, 3 + 2 * math.sqrt(v))) for v in counts]
    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs, mode="markers",
        marker={"size": marker_sizes, "color": counts, "colorscale": "Viridis",
                "showscale": True, "colorbar": {"title": "Synapses", "len": 0.55}},
        customdata=[[r[0], r[1], r[2], r[3]] for r in parsed],
        hovertemplate=("Bin (%{customdata[0]}, %{customdata[1]}, %{customdata[2]})"
                       "<br>Synapses: %{customdata[3]}<extra></extra>"),
        name="Occupied grid cells",
    ), row=1, col=1)

    def projection(a, b, row, col, title):
        aggregated = {}
        for ix, iy, iz, count in parsed:
            key = ((ix, iy, iz)[a], (ix, iy, iz)[b])
            aggregated[key] = aggregated.get(key, 0) + count
        if aggregated:
            max_a, max_b = int(dimensions[a]), int(dimensions[b])
            matrix = [[0 for _ in range(max_a)] for _ in range(max_b)]
            for (ia, ib), count in aggregated.items():
                matrix[ib][ia] = count
            fig.add_trace(go.Heatmap(
                z=matrix, colorscale="Viridis", colorbar={"title": "Synapses"},
                showscale=False, hovertemplate=f"{title} bin: %{{x}}, %{{y}}<br>Synapses: %{{z}}<extra></extra>",
                name=title,
            ), row=row, col=col)
        fig.update_xaxes(title_text=f"{title[0]} bin", row=row, col=col)
        fig.update_yaxes(title_text=f"{title[1]} bin", row=row, col=col)

    projection(0, 1, 1, 2, "XY")
    projection(0, 2, 2, 1, "XZ")
    projection(1, 2, 2, 2, "YZ")

    if point_xyz:
        px, py, pz = zip(*point_xyz)
        fig.add_trace(go.Scatter3d(
            x=px, y=py, z=pz, mode="markers",
            marker={"size": 1.5, "color": "#ff6b6b", "opacity": 0.35},
            name="Sampled synapse coordinates",
            hovertemplate="Sampled synapse<br>X=%{x}<br>Y=%{y}<br>Z=%{z}<extra></extra>",
        ), row=1, col=1)

    counts_meta = report.get("counts", {})
    fig.update_layout(
        title=("H01 C3 — 3D synapse spatial density"
               f"<br><sup>{counts_meta.get('graph_eligible_records_with_valid_xyz', 'unknown'):,} "
               "graph-eligible synapses with valid coordinates; source coordinate units</sup>"),
        height=1050, template="plotly_white",
        margin={"l": 20, "r": 20, "t": 100, "b": 30},
        scene={
            "xaxis_title": "X (source units)",
            "yaxis_title": "Y (source units)",
            "zaxis_title": "Z (source units)",
            "aspectmode": "data",
        },
        legend={"orientation": "h", "y": -0.04},
    )
    destination = Path(output_html) if output_html else source / "h01_spatial_density_3d.html"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(destination), include_plotlyjs=True, full_html=True)
    return {
        "schema_version": "1.0",
        "dataset_id": report.get("dataset_id", "h01-c3-human-cortex"),
        "output_html": str(destination),
        "occupied_grid_cells_rendered": len(parsed),
        "sample_points_rendered": len(point_xyz),
        "grid_bins": dimensions,
        "coordinate_units": "source units (unconverted)",
        "limitations": [
            "Grid cells are geometric bins, not anatomical regions or atlas parcels.",
            "Sampled points are a reservoir sample, not a complete point cloud.",
            "Coordinates remain in source units; no physical-unit conversion or atlas registration is applied.",
            "H01 C3 is an approximately 1 mm3 tissue sample, not a whole-brain connectome.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Visualize H01 C3 spatial-density analysis.")
    parser.add_argument("--input", required=True, help="Directory containing spatial-density CSV and JSON outputs")
    parser.add_argument("--output", help="Output HTML path (default: INPUT/h01_spatial_density_3d.html)")
    parser.add_argument("--max-sample-points", type=int, default=10000)
    args = parser.parse_args(argv)
    print(json.dumps(build_h01_spatial_density_visualization(
        args.input, args.output, max_sample_points=args.max_sample_points
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
