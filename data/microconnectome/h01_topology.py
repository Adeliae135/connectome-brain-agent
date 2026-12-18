"""Scalable topology analysis for the H01 C3 SQLite connectome.

Degree counts are reported both as distinct directed neuron-pair counts and
synapse multiplicity. PageRank and undirected label propagation operate on
the directed pre->post graph without assigning E/I polarity.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
from pathlib import Path


def analyze_h01_topology(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    pagerank_iterations: int = 30,
    pagerank_damping: float = 0.85,
    community_iterations: int = 10,
    top_k: int = 100,
) -> dict:
    """Analyze degrees, PageRank, reciprocity and weak communities disk-backed."""
    if pagerank_iterations < 0 or community_iterations < 0 or top_k < 0:
        raise ValueError("iteration counts and top_k must be non-negative")
    if not 0.0 < pagerank_damping < 1.0:
        raise ValueError("pagerank_damping must be between 0 and 1")
    root = Path(input_dir)
    source_db = root / "connectome.sqlite"
    if not source_db.is_file():
        raise FileNotFoundError(f"Missing canonical graph database: {source_db}")
    out = Path(output_dir) if output_dir else root / "topology"
    out.mkdir(parents=True, exist_ok=True)
    work = out / ".topology_work.sqlite"
    if work.exists():
        work.unlink()

    src = sqlite3.connect(f"file:{source_db.resolve()}?mode=ro", uri=True)
    db = sqlite3.connect(work)
    try:
        tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"nodes", "edges"}.issubset(tables):
            raise ValueError("connectome.sqlite must contain nodes and edges tables")
        edge_columns = {r[1] for r in src.execute("PRAGMA table_info(edges)")}
        required = {"pre_id", "post_id", "synapse_count"}
        if not required.issubset(edge_columns):
            raise ValueError(f"edges table must include {sorted(required)}")
        db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE nodes(
                node_id TEXT PRIMARY KEY,
                in_pairs INTEGER NOT NULL DEFAULT 0,
                out_pairs INTEGER NOT NULL DEFAULT 0,
                in_synapses INTEGER NOT NULL DEFAULT 0,
                out_synapses INTEGER NOT NULL DEFAULT 0,
                pagerank REAL NOT NULL DEFAULT 0,
                next_rank REAL NOT NULL DEFAULT 0,
                label TEXT
            );
            CREATE TABLE edges(
                pre_id TEXT NOT NULL,
                post_id TEXT NOT NULL,
                synapse_count INTEGER NOT NULL,
                PRIMARY KEY(pre_id,post_id)
            );
            CREATE TABLE contributions(node_id TEXT PRIMARY KEY, value REAL NOT NULL);
            CREATE TABLE votes(node_id TEXT NOT NULL, label TEXT NOT NULL);
            CREATE INDEX votes_node_idx ON votes(node_id);
        """)
        db.executemany("INSERT INTO nodes(node_id) VALUES (?)",
                       src.execute("SELECT node_id FROM nodes"))
        # Aggregate polarity-specific rows to one directed pair. The graph is
        # treated as a structural directed graph; polarity is not interpreted.
        db.execute("""
            INSERT INTO edges
            SELECT pre_id, post_id, SUM(synapse_count)
            FROM edges_source GROUP BY pre_id, post_id
        """) if False else None
        db.executemany(
            "INSERT INTO edges VALUES (?,?,?)",
            src.execute("""
                SELECT pre_id,post_id,SUM(synapse_count)
                FROM edges GROUP BY pre_id,post_id
            """),
        )
        db.commit()
        node_count = db.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        pair_count = db.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        synapse_count = int(db.execute("SELECT COALESCE(SUM(synapse_count),0) FROM edges").fetchone()[0])
        if node_count == 0:
            raise ValueError("The graph contains no nodes")

        # Index before correlated degree aggregation: without these indexes the
        # update would scan the full edge table once per neuron.
        db.execute("CREATE INDEX edges_pre_idx ON edges(pre_id)")
        db.execute("CREATE INDEX edges_post_idx ON edges(post_id)")
        db.execute("""
            UPDATE nodes SET
              out_pairs=COALESCE((SELECT COUNT(*) FROM edges e WHERE e.pre_id=nodes.node_id),0),
              out_synapses=COALESCE((SELECT SUM(synapse_count) FROM edges e WHERE e.pre_id=nodes.node_id),0),
              in_pairs=COALESCE((SELECT COUNT(*) FROM edges e WHERE e.post_id=nodes.node_id),0),
              in_synapses=COALESCE((SELECT SUM(synapse_count) FROM edges e WHERE e.post_id=nodes.node_id),0)
        """)
        db.execute("CREATE INDEX nodes_out_idx ON nodes(out_synapses)")
        db.execute("CREATE INDEX nodes_in_idx ON nodes(in_synapses)")
        db.commit()

        # Weighted PageRank: each pair's transition weight is its synapse count.
        # Dangling rank is redistributed uniformly on every iteration.
        base = (1.0 - pagerank_damping) / node_count
        db.execute("UPDATE nodes SET pagerank=?", (1.0 / node_count,))
        for _ in range(pagerank_iterations):
            dangling = db.execute(
                "SELECT COALESCE(SUM(pagerank),0) FROM nodes WHERE out_synapses=0"
            ).fetchone()[0]
            db.execute("DELETE FROM contributions")
            db.execute("""
                INSERT INTO contributions
                SELECT e.post_id, SUM(n.pagerank * e.synapse_count / o.out_synapses)
                FROM edges e
                JOIN nodes n ON n.node_id=e.pre_id
                JOIN nodes o ON o.node_id=e.pre_id
                GROUP BY e.post_id
            """)
            db.execute("""
                UPDATE nodes SET next_rank=? + ? + ? * COALESCE(
                    (SELECT value FROM contributions c WHERE c.node_id=nodes.node_id),0)
            """, (base, pagerank_damping * dangling / node_count, pagerank_damping))
            db.execute("UPDATE nodes SET pagerank=next_rank")
        db.commit()

        # Deterministic synchronous label propagation on the undirected view.
        # This yields structural communities, not anatomical or functional areas.
        db.execute("UPDATE nodes SET label=node_id")
        for _ in range(community_iterations):
            db.execute("DELETE FROM votes")
            db.execute("""
                INSERT INTO votes
                SELECT e.pre_id,n.label FROM edges e JOIN nodes n ON n.node_id=e.post_id
                UNION ALL
                SELECT e.post_id,n.label FROM edges e JOIN nodes n ON n.node_id=e.pre_id
            """)
            db.execute("DROP TABLE IF EXISTS next_labels")
            db.execute("""
                CREATE TABLE next_labels(node_id TEXT PRIMARY KEY,label TEXT NOT NULL)
            """)
            db.execute("""
                INSERT INTO next_labels
                SELECT node_id,label FROM (
                    SELECT node_id,label,
                           ROW_NUMBER() OVER(PARTITION BY node_id ORDER BY votes DESC,label ASC) AS rank
                    FROM (SELECT node_id,label,COUNT(*) AS votes
                          FROM votes GROUP BY node_id,label)
                ) WHERE rank=1
            """)
            db.execute("""
                INSERT OR IGNORE INTO next_labels
                SELECT node_id,label FROM nodes
            """)
            db.execute("""
                UPDATE nodes SET label=(SELECT label FROM next_labels n
                                        WHERE n.node_id=nodes.node_id)
            """)
            db.commit()
        community_count = db.execute("SELECT COUNT(DISTINCT label) FROM nodes").fetchone()[0]

        reciprocity = db.execute("""
            SELECT COUNT(*) FROM edges e
            WHERE EXISTS (SELECT 1 FROM edges r
                          WHERE r.pre_id=e.post_id AND r.post_id=e.pre_id)
        """).fetchone()[0]
        self_pairs = db.execute("SELECT COUNT(*) FROM edges WHERE pre_id=post_id").fetchone()[0]
        isolates = db.execute(
            "SELECT COUNT(*) FROM nodes WHERE in_pairs=0 AND out_pairs=0"
        ).fetchone()[0]

        node_csv = out / "neuron_topology_metrics.csv"
        with node_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "neuron_id", "in_degree_pairs", "out_degree_pairs",
                "in_degree_synapses", "out_degree_synapses",
                "total_degree_pairs", "total_degree_synapses",
                "pagerank", "weak_community_label",
            ])
            for row in db.execute("""
                SELECT node_id,in_pairs,out_pairs,in_synapses,out_synapses,
                       pagerank,label FROM nodes ORDER BY node_id
            """):
                node, ip, op, ins, outs, rank, label = row
                writer.writerow([node, ip, op, ins, outs, ip + op, ins + outs, rank, label])

        def top_rows(column: str):
            return [
                {"neuron_id": r[0], "value": r[1], "in_degree_pairs": r[2],
                 "out_degree_pairs": r[3], "in_degree_synapses": r[4],
                 "out_degree_synapses": r[5]}
                for r in db.execute(f"""
                    SELECT node_id,{column},in_pairs,out_pairs,in_synapses,out_synapses
                    FROM nodes ORDER BY {column} DESC,node_id LIMIT ?
                """, (top_k,))
            ]

        community_csv = out / "community_summary.csv"
        with community_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["community_label", "neuron_count"])
            writer.writerows(db.execute("""
                SELECT label,COUNT(*) FROM nodes
                GROUP BY label ORDER BY COUNT(*) DESC,label
            """))

        report = {
            "schema_version": "1.0",
            "dataset_id": "h01-c3-human-cortex",
            "counts": {
                "neurons": node_count,
                "unique_directed_neuron_pairs": pair_count,
                "synapse_records": synapse_count,
                "isolated_neurons": isolates,
                "self_loop_directed_pairs": self_pairs,
                "reciprocal_directed_pairs_including_both_directions": int(reciprocity),
                "weak_communities_label_propagation": community_count,
            },
            "degree": {
                "in_degree_pairs": {
                    "min": db.execute("SELECT MIN(in_pairs) FROM nodes").fetchone()[0],
                    "max": db.execute("SELECT MAX(in_pairs) FROM nodes").fetchone()[0],
                },
                "out_degree_pairs": {
                    "min": db.execute("SELECT MIN(out_pairs) FROM nodes").fetchone()[0],
                    "max": db.execute("SELECT MAX(out_pairs) FROM nodes").fetchone()[0],
                },
                "in_degree_synapses": {
                    "min": db.execute("SELECT MIN(in_synapses) FROM nodes").fetchone()[0],
                    "max": db.execute("SELECT MAX(in_synapses) FROM nodes").fetchone()[0],
                },
                "out_degree_synapses": {
                    "min": db.execute("SELECT MIN(out_synapses) FROM nodes").fetchone()[0],
                    "max": db.execute("SELECT MAX(out_synapses) FROM nodes").fetchone()[0],
                },
            },
            "reciprocity": {
                "directed_pairs_with_reverse_pair": int(reciprocity),
                "fraction_of_directed_pairs": reciprocity / pair_count if pair_count else None,
                "self_loop_pairs": self_pairs,
            },
            "pagerank": {
                "iterations": pagerank_iterations,
                "damping": pagerank_damping,
                "top": top_rows("pagerank"),
            },
            "hubs": {
                "top_in_degree_pairs": top_rows("in_pairs"),
                "top_out_degree_pairs": top_rows("out_pairs"),
                "top_in_degree_synapses": top_rows("in_synapses"),
                "top_out_degree_synapses": top_rows("out_synapses"),
            },
            "community_detection": {
                "method": "deterministic synchronous label propagation on undirected projection",
                "iterations": community_iterations,
                "community_count": community_count,
                "summary_csv": community_csv.name,
            },
            "outputs": {"neuron_metrics_csv": node_csv.name,
                        "community_summary_csv": community_csv.name},
            "limitations": [
                "H01 C3 is an approximately 1 mm3 tissue sample, not a whole-brain connectome.",
                "Pair degree counts distinct directed neuron pairs; synapse degree sums synapse multiplicity. Both are reported separately.",
                "PageRank is weighted by synapse multiplicity and describes structural graph position, not neural influence or activity.",
                "Communities are label-propagation groups on an undirected projection; they are not anatomical regions or functional modules.",
                "Betweenness centrality is not computed because exact all-source computation is costly at this graph scale.",
                "Source synapse type is not interpreted as excitatory/inhibitory polarity; no E/I inference is performed.",
                "EM connectivity does not establish functional activity, causality, or direction of information flow.",
            ],
        }
        report_path = out / "topology_report.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        return report
    finally:
        src.close()
        db.close()
        if work.exists():
            work.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze H01 C3 connectome topology.")
    parser.add_argument("--input", required=True, help="Directory containing connectome.sqlite")
    parser.add_argument("--output", help="Output directory (default: INPUT/topology)")
    parser.add_argument("--pagerank-iterations", type=int, default=30)
    parser.add_argument("--pagerank-damping", type=float, default=0.85)
    parser.add_argument("--community-iterations", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=100)
    args = parser.parse_args(argv)
    print(json.dumps(analyze_h01_topology(
        args.input, args.output,
        pagerank_iterations=args.pagerank_iterations,
        pagerank_damping=args.pagerank_damping,
        community_iterations=args.community_iterations,
        top_k=args.top_k,
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
