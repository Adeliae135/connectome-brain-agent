"""Spatial summaries of the H01 C3 synapse graph.

Neuron coordinates are synapse-location centroids, NOT soma positions or
morphology reconstructions. The source adapter currently exposes one location
per synapse; this module never invents separate pre/post compartment positions.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
from pathlib import Path


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def analyze_h01_spatial_network(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    max_plot_edges: int = 20000,
    max_plot_nodes: int = 50000,
) -> dict:
    """Aggregate endpoint centroids and directed-pair geometry with bounded memory."""
    if max_plot_edges < 0 or max_plot_nodes < 0:
        raise ValueError("plot limits must be non-negative")
    source = Path(input_dir)
    annotations = source / "synapse_annotations.csv"
    if not annotations.is_file():
        raise FileNotFoundError(f"Missing annotation sidecar: {annotations}")
    out = Path(output_dir) if output_dir else source / "spatial_network"
    out.mkdir(parents=True, exist_ok=True)
    work = out / ".spatial_work.sqlite"
    if work.exists():
        work.unlink()

    db = sqlite3.connect(work)
    try:
        db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE neuron_stats(
                neuron_id TEXT PRIMARY KEY,
                x_sum REAL NOT NULL, y_sum REAL NOT NULL, z_sum REAL NOT NULL,
                location_count INTEGER NOT NULL
            );
            CREATE TABLE pair_stats(
                pre_id TEXT NOT NULL, post_id TEXT NOT NULL,
                synapse_count INTEGER NOT NULL,
                PRIMARY KEY(pre_id, post_id)
            );
            CREATE TABLE distances(distance REAL NOT NULL);
        """)
        annotation_count = graph_eligible = spatial_eligible = 0
        with annotations.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"pre_id", "post_id", "location_x", "location_y", "location_z"}
            if not required.issubset(set(reader.fieldnames or [])):
                raise ValueError(f"Annotation CSV must include columns: {sorted(required)}")
            for row in reader:
                annotation_count += 1
                pre = (row.get("pre_id") or "").strip()
                post = (row.get("post_id") or "").strip()
                xyz = [_finite(row.get("location_" + axis)) for axis in "xyz"]
                valid_xyz = all(v is not None for v in xyz)
                if pre and post:
                    graph_eligible += 1
                    db.execute("""
                        INSERT INTO pair_stats VALUES (?, ?, 1)
                        ON CONFLICT(pre_id,post_id) DO UPDATE SET
                        synapse_count=synapse_count+1
                    """, (pre, post))
                if valid_xyz:
                    if pre or post:
                        spatial_eligible += 1
                    for neuron_id in {v for v in (pre, post) if v}:
                        db.execute("""
                            INSERT INTO neuron_stats VALUES (?, ?, ?, ?, 1)
                            ON CONFLICT(neuron_id) DO UPDATE SET
                              x_sum=x_sum+excluded.x_sum,
                              y_sum=y_sum+excluded.y_sum,
                              z_sum=z_sum+excluded.z_sum,
                              location_count=location_count+1
                        """, (neuron_id, *xyz))
        db.commit()

        neurons_path = out / "neuron_spatial_centroids.csv"
        with neurons_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["neuron_id", "centroid_x", "centroid_y", "centroid_z", "synapse_location_count"])
            for neuron_id, sx, sy, sz, count in db.execute(
                "SELECT neuron_id,x_sum,y_sum,z_sum,location_count FROM neuron_stats ORDER BY neuron_id"
            ):
                writer.writerow([neuron_id, sx / count, sy / count, sz / count, count])

        connections_path = out / "neuron_spatial_connections.csv"
        edge_count = 0
        edge_query = """
            SELECT p.pre_id,p.post_id,p.synapse_count,
                   a.x_sum,a.y_sum,a.z_sum,a.location_count,
                   b.x_sum,b.y_sum,b.z_sum,b.location_count
            FROM pair_stats p
            JOIN neuron_stats a ON a.neuron_id=p.pre_id
            JOIN neuron_stats b ON b.neuron_id=p.post_id
        """
        with connections_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "pre_id", "post_id", "synapse_count",
                "pre_centroid_x", "pre_centroid_y", "pre_centroid_z",
                "post_centroid_x", "post_centroid_y", "post_centroid_z",
                "centroid_distance_source_units",
            ])
            for row in db.execute(edge_query + " ORDER BY p.pre_id,p.post_id"):
                pre, post, count = row[:3]
                a = tuple(row[i] / row[6] for i in (3, 4, 5))
                b = tuple(row[i] / row[10] for i in (7, 8, 9))
                distance = math.dist(a, b)
                db.execute("INSERT INTO distances VALUES (?)", (distance,))
                writer.writerow([pre, post, count, *a, *b, distance])
                edge_count += 1
        db.commit()

        def quantile(q):
            n = db.execute("SELECT COUNT(*) FROM distances").fetchone()[0]
            if not n:
                return None
            pos = (n - 1) * q
            lo, hi = math.floor(pos), math.ceil(pos)
            vlo = db.execute("SELECT distance FROM distances ORDER BY distance LIMIT 1 OFFSET ?", (lo,)).fetchone()[0]
            if lo == hi:
                return vlo
            vhi = db.execute("SELECT distance FROM distances ORDER BY distance LIMIT 1 OFFSET ?", (hi,)).fetchone()[0]
            return vlo * (hi - pos) + vhi * (pos - lo)

        min_distance = db.execute("SELECT MIN(distance) FROM distances").fetchone()[0]
        max_distance = db.execute("SELECT MAX(distance) FROM distances").fetchone()[0]
        html_path = out / "h01_neuron_spatial_network_3d.html"
        plot_status = "not_generated"
        try:
            import plotly.graph_objects as go
            fig = go.Figure()
            edge_rows = db.execute(edge_query + " ORDER BY p.synapse_count DESC,p.pre_id,p.post_id LIMIT ?", (max_plot_edges,)).fetchall()
            if edge_rows:
                xs, ys, zs = [], [], []
                for row in edge_rows:
                    a = tuple(row[i] / row[6] for i in (3, 4, 5))
                    b = tuple(row[i] / row[10] for i in (7, 8, 9))
                    xs.extend([a[0], b[0], None])
                    ys.extend([a[1], b[1], None])
                    zs.extend([a[2], b[2], None])
                fig.add_trace(go.Scatter3d(
                    x=xs, y=ys, z=zs, mode="lines",
                    line={"width": 2}, name="Pre-to-post centroid segments",
                    hoverinfo="skip",
                ))
            node_rows = db.execute(
                "SELECT neuron_id,x_sum,y_sum,z_sum,location_count FROM neuron_stats ORDER BY neuron_id LIMIT ?",
                (max_plot_nodes,),
            ).fetchall()
            fig.add_trace(go.Scatter3d(
                x=[r[1] / r[4] for r in node_rows],
                y=[r[2] / r[4] for r in node_rows],
                z=[r[3] / r[4] for r in node_rows],
                mode="markers", marker={"size": 2},
                text=[r[0] for r in node_rows],
                name="Neuron synapse-location centroids",
                hovertemplate="Neuron %{text}<extra></extra>",
            ))
            fig.update_layout(
                title="H01 C3 neuron spatial network (synapse-location centroid proxies)",
                scene={"xaxis_title": "X (source units)", "yaxis_title": "Y (source units)", "zaxis_title": "Z (source units)"},
            )
            fig.write_html(str(html_path), include_plotlyjs=True, full_html=True)
            plot_status = "generated"
        except ImportError:
            plot_status = "plotly_missing; CSV outputs are available"

        report = {
            "schema_version": "1.0",
            "dataset_id": "h01-c3-human-cortex",
            "counts": {
                "annotation_records": annotation_count,
                "graph_eligible_records_with_both_neuron_ids": graph_eligible,
                "records_with_valid_xyz_and_at_least_one_neuron_id": spatial_eligible,
                "neurons_with_synapse_location_centroids": db.execute("SELECT COUNT(*) FROM neuron_stats").fetchone()[0],
                "directed_neuron_pairs_with_both_centroids": edge_count,
                "plot_edges_rendered": min(edge_count, max_plot_edges),
                "plot_nodes_rendered": min(db.execute("SELECT COUNT(*) FROM neuron_stats").fetchone()[0], max_plot_nodes),
            },
            "distance_source_units": {
                "min": min_distance, "median": quantile(0.5),
                "p95": quantile(0.95), "max": max_distance,
            },
            "outputs": {
                "neuron_centroids_csv": neurons_path.name,
                "connections_csv": connections_path.name,
                "interactive_3d_html": html_path.name if plot_status == "generated" else None,
            },
            "plot_status": plot_status,
            "coordinate_semantics": (
                "Each neuron coordinate is the arithmetic mean of observed synapse "
                "locations for which that neuron ID is an endpoint. This is a spatial "
                "proxy, not a soma position, neurite reconstruction, or morphology centroid."
            ),
            "connection_semantics": (
                "CSV preserves directed pre-to-post pairs. The 3D line layer displays "
                "the geometric segment between endpoint centroid proxies; it is not "
                "a reconstructed axon/dendrite path or a functional connection."
            ),
            "limitations": [
                "H01 C3 is an approximately 1 mm3 tissue sample, not a whole-brain connectome.",
                "Coordinates remain in source units; no physical-unit conversion or atlas registration is applied.",
                "The same synapse location is used as a location observation for each known endpoint; separate pre/post compartment coordinates are unavailable in this adapter.",
                "Centroid proximity does not imply functional connectivity, causality, or neuronal morphology.",
                "Plot lines connect centroid proxies and are not anatomical trajectories.",
                "Source synapse type is not interpreted as excitatory or inhibitory polarity.",
            ],
        }
        report_path = out / "spatial_network_report.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        return report
    finally:
        db.close()
        if work.exists():
            work.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build H01 C3 neuron spatial centroid and connection summaries.")
    parser.add_argument("--input", required=True, help="Directory containing synapse_annotations.csv")
    parser.add_argument("--output", help="Output directory (default: INPUT/spatial_network)")
    parser.add_argument("--max-plot-edges", type=int, default=20000)
    parser.add_argument("--max-plot-nodes", type=int, default=50000)
    args = parser.parse_args(argv)
    print(json.dumps(analyze_h01_spatial_network(
        args.input, args.output,
        max_plot_edges=args.max_plot_edges,
        max_plot_nodes=args.max_plot_nodes,
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
