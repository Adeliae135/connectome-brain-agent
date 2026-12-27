"""Aggregate-only analysis of pinned, public author-processed human L1 CSVs.

Local files only; no downloader, no RData parsing, no row-level output.
Previous expression-linked result is not reproduced by this calculation.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import unittest

import numpy as np
from scipy.stats import spearmanr

PINS = {
    "data/human_l1_dataset_strict.csv": {
        "bytes": 1142487,
        "git_blob_sha1": "796ec3113f7a07c4e65f49df8866ccff64876f34",
        "sha256": "506e860b2301081edc2276c3c709f7b4566008225004babca92da99e11083cca"
    },
    "data/RawFeatureWide_human+derivatives.csv": {
        "bytes": 50249,
        "git_blob_sha1": "84d565c3fcfd58678e085e0ff8e9171c62a5b94d",
        "sha256": "f2a9db64c19de7fbd26ccfe28a2ffa003f2581650ea0ca5f155f7306cb0139d7"
    },
    "data/ps_human.RData": {
        "bytes": 12520495,
        "git_blob_sha1": "f2f8a6de0db52b48f06383533c35758a72bbd6ef",
        "sha256": "e1da2c32e40665f046c93753c9453e780a043ae740720f4127dfadf3339fa28d"
    }
}
SOURCE_COMMIT = "7777857c1b89b19735e45fd9c9bd7493cc1d805c"
STRICT, MORPH, EXPR = tuple(PINS)
EPHYS = ("input_resistance", "tau", "rheobase_i")
SHAPES = ("axon_total_length", "basal_dendrite_total_length")
STRICT_COLS = ("spec_id","sample_id","species","t-type","tx_qc","has_ephys",
               "has_morph","failed_qc","failed_fx_long_squares","l1_type",*EPHYS,*SHAPES)
MIN_STRATUM = 10


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def verify_blob(raw, pin):
    require(len(raw) == pin["bytes"], "source size mismatch")
    require(hashlib.sha256(raw).hexdigest() == pin["sha256"], "source hash mismatch")
    require(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
            == pin["git_blob_sha1"], "source Git blob mismatch")


def select_csv(raw, fields):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames)
            and set(fields) <= set(reader.fieldnames), "CSV schema differs")
    rows = []
    for row in reader:
        require(None not in row and all(row[c] is not None for c in fields), "malformed CSV")
        rows.append({c:row[c] for c in fields})
        require(len(rows) <= 2000, "bounded source row limit")
    return rows


def unique(rows, field):
    keys = {}
    for r in rows:
        key = r[field]
        require(isinstance(key,str) and bool(key) and key not in keys, "duplicate or absent identity")
        keys[key] = r
    return keys


def numeric(x):
    if x == "":
        return None
    value = float(x)
    require(math.isfinite(value) and value > 0, "nonpositive/invalid scientific feature")
    return value


def summarize(rows):
    """Source units; complete case for correlation, available case for quantiles."""
    require(bool(rows),"empty scientific group")
    values = np.array([[numeric(r[k]) if r[k] != "" else np.nan for k in EPHYS] for r in rows])
    complete = np.isfinite(values).all(axis=1)
    result = {"n":len(rows),"joint_complete":int(complete.sum()),"features":{}}
    for i,key in enumerate(EPHYS):
        v = values[np.isfinite(values[:,i]),i]
        result["features"][key] = {"present":len(v),"missing":len(rows)-len(v),
                                  "q25_median_q75":[float(x) for x in np.percentile(v,[25,50,75])] if len(v) else None}
    if complete.sum() >= 5:
        ordered = values[complete]
        result["complete_spearman"] = {
            f"{EPHYS[i]}__{EPHYS[j]}":float(spearmanr(ordered[:,i],ordered[:,j]).statistic)
            if np.ptp(ordered[:,i]) > 0 and np.ptp(ordered[:,j]) > 0 else None
            for i in range(3) for j in range(i+1,3)}
    return result


def aggregate(strict,morph):
    unique(strict,"sample_id")
    unique(strict,"spec_id")
    morphspec = unique(morph,"specimen_id")
    require(all(r["species"]=="human" and r["tx_qc"]=="True" for r in strict),
            "strict species/QC mismatch")
    for cell in strict:
        require(cell["has_morph"] in {"True","False"} and cell["has_ephys"] in {"True","False"}
                and cell["failed_qc"] in {"True","False",""}
                and cell["failed_fx_long_squares"] in {"True","False",""},
                "unrecognized source QC flag")
        spec = cell["spec_id"]
        if cell["has_morph"] == "True":
            require(spec in morphspec,"flagged morphology missing")
            for key in SHAPES:
                x,y = numeric(cell[key]),numeric(morphspec[spec][key])
                require(x is not None and y is not None
                        and math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-6),
                        "same-cell morphology disagreement")
        else:
            require(spec not in morphspec,"unexpected morphology")
    ephys = [c for c in strict if c["has_ephys"]=="True" and c["failed_qc"]=="False"
             and c["failed_fx_long_squares"]=="False"]
    require(bool(ephys),"no author QC-qualified rows")
    out = {
        "strict_rows":len(strict),
        "morphology_source_rows":len(morph),
        "author_qc_long_square_rows":len(ephys),
        "author_qc_morphology_matched":sum(r["has_morph"]=="True" for r in ephys),
        "strict_ephys":summarize(ephys),
        "type_summaries":{},
        "suppressed_type_count":0,
        "suppressed_rows":0,
        "unknown_type_rows":0,
        "unknown_type_summary":None,
    }
    for typ in sorted({r["t-type"] for r in ephys}):
        selected = [r for r in ephys if r["t-type"]==typ]
        complete = sum(all(r[k]!="" for k in EPHYS) for r in selected)
        if not typ:
            out["unknown_type_rows"] = len(selected)
            if len(selected)>=MIN_STRATUM and complete>=MIN_STRATUM:
                out["unknown_type_summary"] = summarize(selected)
        elif len(selected)>=MIN_STRATUM and complete>=MIN_STRATUM:
            out["type_summaries"][typ] = summarize(selected)
        else:
            out["suppressed_type_count"] += 1
            out["suppressed_rows"] += len(selected)
    require(sum(v["n"] for v in out["type_summaries"].values())
            +out["unknown_type_rows"]+out["suppressed_rows"]==len(ephys),"strata accounting")
    return out


def run(source_root):
    """Require exact three public source byte pins; never decode expression data."""
    payloads = {}
    for path,pin in PINS.items():
        with (source_root/path).open("rb") as fp:
            raw = fp.read(pin["bytes"]+1)
        verify_blob(raw,pin)
        if path != EXPR:
            payloads[path] = raw
    strict = select_csv(payloads[STRICT],STRICT_COLS)
    morph = select_csv(payloads[MORPH],("specimen_id",*SHAPES))
    require(len(strict)==272 and len(morph)==86,"source inventory mismatch")
    return {
        "kind":"human_l1_author_processed_strict_cohort_descriptive_v1",
        "source_commit":SOURCE_COMMIT,
        "reference_manifest_git_blob":"e2aa28d40f72de74ed260f249b7f90cbe917b727",
        "source_files":PINS,
        "total_verified_bytes":sum(p["bytes"] for p in PINS.values()),
        "expression_matching_performed":False,
        "scope":"noncommercial author-published processed feature CSV; all three file bytes and Git/SHA256 pins reverified; expression data NOT decoded",
        **aggregate(strict,morph),
        "unit_status":"source units retained; generic IPFX official definitions may suggest MΩ/seconds/pA but exact export transformation chain unverified",
        "limits":[
            "No biological timing fit or new raw electrophysiology",
            "No expression dual-ID reproduction or verified cross-release cell/donor independence",
            "No clinical/demographic analysis or individual row disclosure",
            "No imputation; complete case correlations descriptive",
            "Small named strata suppressed; blank type kept unknown",
            "No model integration or promotion",
        ],
    }


class Synthetic(unittest.TestCase):
    @staticmethod
    def row(n,typ="Type A"):
        return {"spec_id":"toy-spec-"+str(n),"sample_id":"toy-sample-"+str(n),
                "species":"human","t-type":typ,"tx_qc":"True","has_ephys":"True",
                "has_morph":"False","failed_qc":"False","failed_fx_long_squares":"False",
                "l1_type":"toy","input_resistance":str(100+n),"tau":str(.01+n/10000),
                "rheobase_i":str(100-n),"axon_total_length":"","basal_dendrite_total_length":""}

    def test_exact_bytes(self):
        raw = b"toy\n"
        pin={"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),
             "git_blob_sha1":hashlib.sha1(b"blob 4\0"+raw).hexdigest()}
        verify_blob(raw,pin)
        with self.assertRaises(ValueError):
            verify_blob(b"TOY\n",pin)

    def test_joint_missing_and_rank(self):
        rows=[self.row(i) for i in range(12)]
        rows[0]["input_resistance"]=""
        r=summarize(rows)
        self.assertEqual(r["joint_complete"],11)
        self.assertEqual(r["features"]["input_resistance"]["missing"],1)
        self.assertEqual(r["features"]["tau"]["missing"],0)
        self.assertAlmostEqual(r["complete_spearman"]["input_resistance__rheobase_i"],-1.)

    def test_small_and_unknown_strata(self):
        rows=[self.row(i) for i in range(10)]
        rows.extend(self.row(i,"") for i in range(10,20))
        rows.extend(self.row(i,"suppressed") for i in range(20,23))
        result=aggregate(rows,[])
        self.assertEqual(list(result["type_summaries"]),["Type A"])
        self.assertEqual(result["unknown_type_rows"],10)
        self.assertEqual(result["suppressed_rows"],3)
        self.assertEqual(result["suppressed_type_count"],1)
        self.assertNotIn("toy-spec",json.dumps(result))
        self.assertNotIn("toy-sample",json.dumps(result))

    def test_morphology_qc_and_identity(self):
        rows=[self.row(i) for i in range(10)]
        rows[0].update(has_morph="True",axon_total_length="1",basal_dendrite_total_length="2")
        morph=[{"specimen_id":rows[0]["spec_id"],"axon_total_length":"1","basal_dendrite_total_length":"2"}]
        rows[1]["failed_fx_long_squares"]="True"
        result=aggregate(rows,morph)
        self.assertEqual(result["author_qc_long_square_rows"],9)
        self.assertEqual(result["author_qc_morphology_matched"],1)
        morph[0]["axon_total_length"]="3"
        with self.assertRaises(ValueError):
            aggregate(rows,morph)
        with self.assertRaises(ValueError):
            aggregate(rows+[rows[0]],morph)

    def test_constant_correlation_no_nan(self):
        rows=[self.row(i) for i in range(10)]
        for r in rows:
            r["tau"]="0.02"
        result=summarize(rows)
        self.assertIsNone(result["complete_spearman"]["input_resistance__tau"])
        json.dumps(result,allow_nan=False)

    def test_csv_drops_nonrequested_fields(self):
        result=select_csv(b"a,b,unused\n1,2,never-emit\n",("a","b"))
        self.assertEqual(result,[{"a":"1","b":"2"}])
        with self.assertRaises(ValueError):
            select_csv(b"a,a\n1,2\n",("a",))


if __name__ == "__main__":
    import sys
    if sys.argv[1:]==["--self-test"]:
        unittest.main(argv=[sys.argv[0]])
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument("--source-root",type=Path,required=True)
        args=p.parse_args()
        print(json.dumps(run(args.source_root),indent=2,allow_nan=False))
