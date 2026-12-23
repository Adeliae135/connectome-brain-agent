"""Execute the frozen inward-current comparison on unseen 000630 source groups."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from . import discover_l1_prospective as discovery
from . import prospective_001625 as frozen
from .acquire import _require, acquire_asset

COHORT = Path(__file__).with_name("l1_prospective_inward_cohort.json")


def resolve_manifest():
    """Require the entire immutable metadata-only discovery to reproduce."""
    pins = json.loads(COHORT.read_text(encoding="utf-8"))
    _require(pins["status"] == "metadata_pins_ready" and pins["raw_bytes_downloaded"] == 0
             and pins["dataset_id"] == "000630" and pins["version"] == "0.230915.2257"
             and pins["selected_groups"] == len(pins["assets"]) == 5
             and pins["planned_bytes"] == 223787784
             and sum(a["bytes"] for a in pins["assets"]) == pins["planned_bytes"], "unexpected prospective pin scope")
    _require(discovery.discover() == pins, "immutable metadata and source selection differ")
    return pins


def summarize(pins, cells):
    _require(len(cells) == len(pins["assets"]) and
             [{k:c[k] for k in ("asset_id","bytes","sha256")} for c in cells] == pins["assets"],
             "source result pins differ")
    valid = [c for c in cells if c["source_status"] == "verified"]
    _require(all(c["source_status"] in {"verified","invalid_source_inventory"} for c in cells), "unexpected source status")
    keys = ("clamp_pair_inventory","current_clamp_pairs","voltage_clamp_pairs","paired_samples","candidate_count")
    totals = {"bytes":sum(a["bytes"] for a in cells),"verified_files":len(valid),
              "source_invalid_files":len(cells)-len(valid),
              **{k:sum(a["source_inventory"][k] for a in valid) for k in keys},
              "rejected_pairs":sum(sum(a["source_inventory"]["rejected_pair_counts"].values()) for a in valid),
              "prospective_dropout_rejections":sum(x["status"]=="suspected_zero_flatline_through_recovery"
                        for a in valid for x in a["active_preflight"]["positive_sweeps"])}
    _require(totals["current_clamp_pairs"]+totals["voltage_clamp_pairs"]+totals["rejected_pairs"]==totals["clamp_pair_inventory"],
             "source pair accounting differs")
    m, v, inward = frozen.m, frozen.voltage, frozen.inward
    return {"dataset_id":"DANDI:000630","version":pins["version"],"doi":pins["doi"],"license":pins["license"],
            "cells":cells,"totals":totals,
            "policy":{"seed":m.SEED,"search_count":m.SEARCH_COUNT,"refine_count":m.REFINE_COUNT,
                      "dt_ms":m.DT_MS,"voltage_weight":v.VOLTAGE_WEIGHT,"latency_weight":v.LATENCY_WEIGHT,
                      "inward_conductance_bounds_nS":[0.,2.],"reversal_mV":inward.REVERSAL_MV,
                      "activation_half_mV":inward.HALF_MV,"activation_slope_mV":inward.SLOPE_MV,
                      "model_promotion":False},
            "limitations":["Source path groups disjoint from previous 000630 cohorts, not proof of cross-release donor independence.",
                           "Frozen within-cell heldout current comparison, not an identified ion-channel model.",
                           "No source or model failures omitted; no runtime or parameter promotion."]}


def run(cache_dir):
    pins = resolve_manifest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cells = []
    for asset in pins["assets"]:
        # Shared original numerical and source-quality code, no new fit logic.
        c = frozen.evaluate_file(acquire_asset(asset,cache_dir),asset)
        cells.append(c)
        print(c["asset_id"][:8],c["source_status"],c["active_comparison"]["status"],flush=True)
    return summarize(pins,cells)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.cache_dir:
        result=run(a.cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="human-l1-prospective-inward-") as d:
            result=run(Path(d))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"totals":result["totals"],"cells":{
        c["asset_id"][:8]:{"source_status":c["source_status"],"passive":c.get("passive",{}).get("status"),
                         "active":c["active_comparison"]} for c in result["cells"]}},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
