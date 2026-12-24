"""Same-runner historical vs current default full-circuit performance comparison."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics

OLD="12a9b6b8a041d5c2ffc2e244b44926ab8f53eec7"
CURRENT="efd923cd5680d6f34add9689894744f889315d80"
EXPECTED={(65536,m,c) for m in ("fixed","competitive") for c in (8,16)}


def indexed(report,sha):
    if report["benchmark_kind"]!="heterogeneous_realtime_profile_v1":
        raise ValueError("unexpected benchmark")
    env=report["environment"]
    if env.get("github_sha")!=sha:
        raise ValueError("checkout identity differs")
    c=report["config"]
    if (c["steps"],c["dt_ms"],c["batch"],c["dtype"],c["edges_per_cell"],c["substeps"],c["runs"])!=(16,.2,1,"float32",16,2,3):
        raise ValueError("benchmark configuration differs")
    rows={(x["neurons"],x["mode"],x["chunk"]):x for x in report["results"]}
    if len(report["results"])!=len(rows) or set(rows)!=EXPECTED:
        raise ValueError("incomplete matched conditions")
    for key,x in rows.items():
        p=x["parity"]
        if x["edges"]!=1048576 or p["spike_mismatches"]!=0 or p["full_trace_and_final_checkpoint"]!="passed":
            raise ValueError("failed full circuit parity")
        if key[-1]==8 and p["restored_continuation"]!="passed":
            raise ValueError("failed checkpoint continuation")
        samples=x["timing"]["samples_seconds"]
        if len(samples)!=3 or not all(math.isfinite(v) and v>0 for v in samples):
            raise ValueError("invalid timing samples")
    return rows


def compare(old_reports,current_reports,*,device,chip):
    if len(old_reports)!=2 or len(current_reports)!=2:
        raise ValueError("require counterbalanced two repetitions")
    all_reports=[*old_reports,*current_reports]
    config=all_reports[0]["config"]
    env=all_reports[0]["environment"]
    for r in all_reports:
        if r["config"]!=config:
            raise ValueError("nonidentical workload configuration")
        e=r["environment"]
        for k in ("pytorch","python","platform","machine","logical_cpu_count","torch_num_threads","device_type","github_run_id"):
            if e.get(k)!=env.get(k):
                raise ValueError("runner or software environment changed")
        if e["device_type"]!=device or (device=="mps" and not e["mps_available"]):
            raise ValueError("requested device was not used")
    a=[indexed(x,OLD) for x in old_reports]
    b=[indexed(x,CURRENT) for x in current_reports]
    rows=[]
    for key in sorted(EXPECTED):
        x,y=[z[key] for z in a],[z[key] for z in b]
        for r in (*x,*y):
            if r["activity"]!=x[0]["activity"]:
                raise ValueError("same workload activity differed")
        old_samples=[v for r in x for v in r["timing"]["samples_seconds"]]
        new_samples=[v for r in y for v in r["timing"]["samples_seconds"]]
        old_s,new_s=16/statistics.median(old_samples),16/statistics.median(new_samples)
        pair_ratios=[statistics.median(v["timing"]["samples_seconds"])/statistics.median(w["timing"]["samples_seconds"]) for v,w in zip(x,y,strict=True)]
        rows.append({"neurons":key[0],"mode":key[1],"chunk":key[2],"old_steps_s":old_s,"current_steps_s":new_s,
                     "current_over_old":new_s/old_s,"paired_speed_ratios":pair_ratios,
                     "old_samples_seconds":old_samples,"current_samples_seconds":new_samples,"activity":x[0]["activity"],
                     "parity":"all_full_circuit_reference_checks_passed",
                     "consistent_regression":all(v<.95 for v in pair_ratios),
                     "consistent_improvement":all(v>1.05 for v in pair_ratios)})
    return {"benchmark_kind":"historical_peak_same_runner_v1","historical_sha":OLD,"current_sha":CURRENT,
            "device":device,"runner_chip":chip,"environment":env,"config":config,
            "order":["old","current","current","old"],"rows":rows,
            "limitations":["Same free runner and matched historical default stress path, not CUDA or all opt-in modes.",
                           "Two counterbalanced executions, each three warm runs; timing variability remains.",
                           "Both independently checked against their own reference and identical observed activity; no production changes."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","mps"),required=True)
    p.add_argument("--chip",required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    def read(stem): return json.loads((a.directory/(stem+".json")).read_text())
    r=compare([read("old-a"),read("old-b")],[read("current-a"),read("current-b")],device=a.device,chip=a.chip)
    out=json.dumps(r,indent=2,allow_nan=False)
    a.output.write_text(out+"\n",encoding="utf-8")
    print(out)


if __name__=="__main__":
    main()
