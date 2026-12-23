"""Verify author-published human L1 Patch-seq processed multimodal linkage.

No R execution, controlled sequences, donor/clinical analysis, or raw records
in output. Only explicitly selected scientific columns and aggregate summaries.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import tempfile
from urllib.parse import quote
from urllib.request import build_opener, HTTPRedirectHandler

import numpy as np

REPO = "AllenInstitute/patchseq_human_L1"
COMMIT = "7777857c1b89b19735e45fd9c9bd7493cc1d805c"
PINS = Path(__file__).with_name("source_pins.json")
STRICT = "data/human_l1_dataset_strict.csv"
MORPH = "data/RawFeatureWide_human+derivatives.csv"
EXPR = "data/ps_human.RData"
PATHS = (STRICT, MORPH, EXPR)
MAX_FILE = 15_000_000
MAX_TOTAL = 16_000_000
EPHYS = ("input_resistance", "tau", "rheobase_i")
SHAPES = ("axon_total_length", "basal_dendrite_total_length")
STRICT_COLS = ("spec_id", "sample_id", "species", "t-type", "tx_qc", "has_ephys",
               "has_morph", "failed_qc", "failed_fx_long_squares", "l1_type", *EPHYS, *SHAPES)
MARKERS = ("GAD1", "GAD2", "SLC32A1", "SLC17A7", "LAMP5", "VIP", "PAX6", "MC4R", "SST")


def require(condition, message):
    if not condition:
        raise ValueError(message)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("unexpected redirect from pinned source")


def verify_pins(pins):
    require(pins.get("repository") == REPO and pins.get("commit") == COMMIT
            and pins.get("paper_doi") == "10.1126/science.adf0805"
            and pins.get("data_scope") == "noncommercial_public_processed_analysis_only",
            "unexpected source identity or scope")
    files = pins["files"]
    require(set(files) == set(PATHS), "unexpected file selection")
    for p in files.values():
        require(type(p["bytes"]) is int and 0 < p["bytes"] <= MAX_FILE
                and re.fullmatch(r"[0-9a-f]{40}", p["git_blob_sha1"])
                and re.fullmatch(r"[0-9a-f]{64}", p["sha256"]), "invalid file pin")
    require(sum(p["bytes"] for p in files.values()) <= MAX_TOTAL, "total acquisition budget exceeded")


def verify_bytes(raw, pin):
    require(len(raw) == pin["bytes"], "pinned source size differs")
    require(hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            == pin["git_blob_sha1"], "Git blob identity differs")
    require(hashlib.sha256(raw).hexdigest() == pin["sha256"], "SHA-256 differs")


def fetch(path, pin):
    require(path in PATHS, "unapproved public data path")
    url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/" + quote(path, safe="/")
    with build_opener(NoRedirect()).open(url, timeout=60) as r:
        require(r.geturl() == url, "unexpected source URL")
        raw = r.read(pin["bytes"] + 1)
    verify_bytes(raw, pin)
    return raw


def select_csv(raw, fields):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames)
            and set(fields) <= set(reader.fieldnames), "CSV schema differs")
    records = []
    for row in reader:
        require(None not in row and all(row[c] is not None for c in fields), "malformed CSV row")
        # Do not retain other metadata (including demographics or clinical fields).
        records.append({c: row[c] for c in fields})
        require(len(records) <= 2_000, "too many selected CSV rows")
    return records


def unique(rows, field):
    index = {}
    for r in rows:
        key = r[field]
        require(isinstance(key, str) and bool(key) and key not in index, f"invalid or duplicate {field}")
        index[key] = r
    return index


def numeric(value):
    if value == "":
        return None
    x = float(value)
    require(math.isfinite(x) and x > 0, "nonpositive or nonfinite scientific feature")
    return x


def validate_linkage(strict, morph, expression, genes, samples, annotations):
    """Match both public sample and specimen IDs; never infer near-matches."""
    strict_by_sample = unique(strict, "sample_id")
    strict_by_spec = unique(strict, "spec_id")
    ann_by_sample = unique(annotations, "sample_id")
    ann_by_spec = unique(annotations, "spec_id")
    morph_by_spec = unique(morph, "specimen_id")
    require(all(r["species"] == "human" and r["tx_qc"] == "True" for r in strict),
            "strict cohort species or transcriptomic QC differs")
    require(samples == [a["sample_id"] for a in annotations], "expression axis/annotation order differs")
    require(len(set(genes)) == len(genes) and all(genes), "invalid gene identifiers")
    require(expression.ndim == 2 and expression.shape == (len(genes), len(samples))
            and 0 < len(genes) <= 60_000 and 0 < len(samples) <= 1_000
            and np.issubdtype(expression.dtype, np.number), "invalid expression matrix shape")
    require(np.isfinite(expression).all() and (expression >= 0).all(), "invalid FPKM matrix")
    require(all(genes.count(g) == 1 for g in MARKERS), "marker gene axis differs")
    matched = []
    for cell in strict:
        sid, spec = cell["sample_id"], cell["spec_id"]
        if sid in ann_by_sample or spec in ann_by_spec:
            require(sid in ann_by_sample and spec in ann_by_spec
                    and ann_by_sample[sid]["spec_id"] == spec
                    and ann_by_spec[spec]["sample_id"] == sid, "sample/specimen linkage conflict")
            matched.append(cell)
        require(cell["has_morph"] in {"True", "False"} and cell["has_ephys"] in {"True", "False"}
                and cell["failed_qc"] in {"True", "False", ""}
                and cell["failed_fx_long_squares"] in {"True", "False", ""}, "unrecognized QC flag")
        if cell["has_morph"] == "True":
            require(spec in morph_by_spec, "source morphology flagged but absent")
            for key in SHAPES:
                x, y = numeric(cell[key]), numeric(morph_by_spec[spec][key])
                require(x is not None and y is not None and math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-6),
                        "same-cell morphology feature disagreement")
        else:
            require(spec not in morph_by_spec, "source morphology unflagged but present")
    require(bool(matched), "no exact dual-ID linkage")
    ephys = [c for c in matched if c["has_ephys"] == "True" and c["failed_qc"] == "False"
             and c["failed_fx_long_squares"] == "False"]
    tri = [c for c in ephys if c["has_morph"] == "True"]
    require(bool(ephys) and bool(tri), "missing QC-qualified multimodal cohort")
    index = {s: i for i, s in enumerate(samples)}
    selected_indices = [index[c["sample_id"]] for c in matched]
    marker_summary = {}
    for name in MARKERS:
        values = expression[genes.index(name), selected_indices]
        marker_summary[name] = {"detected_fpkm_gt_zero": int(np.count_nonzero(values > 0)),
                                "median_fpkm": round(float(np.median(values)), 9)}
    def summary(rows, key):
        v = [numeric(x[key]) for x in rows]
        present = [x for x in v if x is not None]
        return {"present": len(present), "missing": len(v)-len(present),
                "median_source_units": round(float(np.median(present)), 9) if present else None}
    return {"strict_rows": len(strict_by_sample), "expression_samples": len(ann_by_sample),
            "gene_features": len(genes), "expression_values_verified": int(expression.size),
            "exact_sample_and_specimen_matches": len(matched),
            "matched_expression_values": len(matched)*len(genes),
            "strict_unmatched": len(strict_by_spec)-len(matched), "expression_not_in_strict": len(samples)-len(matched),
            "matched_source_t_types": len({c["t-type"] for c in matched}),
            "source_morphology_rows": len(morph_by_spec),
            "strict_morphology_exact_feature_matches": sum(c["has_morph"]=="True" for c in strict),
            "matched_morphology_exact_feature_matches": sum(c["has_morph"]=="True" for c in matched),
            "matched_qc_long_square_ephys": len(ephys), "matched_qc_ephys_and_morphology": len(tri),
            "marker_summary": marker_summary,
            "ephys_feature_summary": {k:summary(ephys,k) for k in EPHYS},
            "tri_morphology_feature_summary": {k:summary(tri,k) for k in SHAPES}}


def parse_expression(raw):
    # rdata parses R serialization, not R code. Only pinned source objects.
    import rdata
    with tempfile.TemporaryDirectory(prefix="human-l1-") as tmp:
        path = Path(tmp)/"ps_human.RData"
        path.write_bytes(raw)
        objects = rdata.read_rda(path)
    require(set(objects) == {"datPS", "annoPS"}, "RData object names differ")
    matrix = objects["datPS"]
    require(tuple(matrix.dims) == ("dim_0", "dim_1"), "unexpected matrix axes")
    genes = [str(x) for x in matrix.coords["dim_0"].values]
    samples = [str(x) for x in matrix.coords["dim_1"].values]
    ann = objects["annoPS"][["sample_id", "spec_id_label"]]
    require(not ann.isna().any().any(), "missing annotation identity")
    annotations = [{"sample_id": str(s), "spec_id": str(i)} for s,i in
                   zip(ann["sample_id"], ann["spec_id_label"])]
    return matrix.values, genes, samples, annotations


def run(*, noncommercial_research=False):
    require(noncommercial_research is True, "explicit noncommercial processed-data scope required")
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    verify_pins(pins)
    f = pins["files"]
    strict = select_csv(fetch(STRICT,f[STRICT]), STRICT_COLS)
    morph = select_csv(fetch(MORPH,f[MORPH]), ("specimen_id", *SHAPES))
    expression, genes, samples, annotations = parse_expression(fetch(EXPR,f[EXPR]))
    return {"source_commit": COMMIT, "paper_doi": pins["paper_doi"],
            "source_bytes_verified": sum(p["bytes"] for p in f.values()),
            "expression_units": "FPKM (author preparation script)",
            **validate_linkage(strict,morph,expression,genes,samples,annotations),
            "limitations": ["Author-derived features and processed expression, not raw sequencing, NWB or SWC.",
                            "QC flags are source-reported; missing values and unmatched cells are not imputed.",
                            "No donor independence established, no donor/clinical fields analyzed or redistributed.",
                            "Marker detection is not neurotransmitter release or a model parameter.",
                            "Noncommercial research; no simulator integration or promotion."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--noncommercial-research",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=run(noncommercial_research=a.noncommercial_research)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
