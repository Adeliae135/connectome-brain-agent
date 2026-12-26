"""Same-runner baseline/candidate comparison, no speed guarantee from noisy timings."""
import argparse
import json
import math
from pathlib import Path


def compare(baseline, candidate, *, reduction_modes=("fixed", "pair", "reward", "competitive"),
            exact_scalar_reads=False):
    if not reduction_modes or len(set(reduction_modes)) != len(reduction_modes) or any(
            mode not in ("fixed", "pair", "reward", "competitive") for mode in reduction_modes):
        raise ValueError("invalid scalar-read reduction modes")
    if baseline["config"] != candidate["config"]:
        raise ValueError("profile configurations differ")
    for name in ("device_type", "pytorch", "machine", "torch_num_threads"):
        if baseline["environment"][name] != candidate["environment"][name]:
            raise ValueError(f"profile environment differs: {name}")
    def index(report):
        rows = report["results"]
        indexed = {(r["neurons"], r["mode"], r["chunk"]): r for r in rows}
        if len(indexed) != len(rows) or len(rows) != 32:
            raise ValueError("expected 32 distinct rows")
        return indexed
    old, new = index(baseline), index(candidate)
    if old.keys() != new.keys():
        raise ValueError("profile coverage differs")
    rows = []
    for key in sorted(old):
        a, b = old[key], new[key]
        # Both profiles independently compare full trace/learning/checkpoint
        # against the reference. Also require identical activity and coverage.
        if a["activity"] != b["activity"] or a["edges"] != b["edges"]:
            raise ValueError("activity or connectivity mismatch")
        for r in (a, b):
            p = r["parity"]
            if p["full_trace_and_final_checkpoint"] != "passed" or p["spike_mismatches"] != 0:
                raise ValueError("reference parity failed")
            expected = "passed" if r["chunk"] < 16 else "not_applicable_single_chunk"
            if p["restored_continuation"] != expected:
                raise ValueError("checkpoint continuation not validated")
        x, y = (r["realtime"]["steps_per_second"] for r in (a, b))
        if not (math.isfinite(x) and math.isfinite(y) and min(x,y)>0):
            raise ValueError("invalid timings")
        row = dict(neurons=key[0],mode=key[1],chunk=key[2],baseline_steps_s=x,candidate_steps_s=y,speedup=y/x)
        if key[2] == 8:
            ai, bi = (r["instrumentation"]["operator_profile"] for r in (a,b))
            if ai["status"] == bi["status"] == "measured_host_only":
                before, after = (i["selected_operators"]["aten::item"]["calls"] for i in (ai,bi))
                row.update(baseline_scalar_reads=before,candidate_scalar_reads=after)
                if exact_scalar_reads:
                    row["scalar_read_requirement"] = "exact_equality"
                    if after != before:
                        raise ValueError(f"scalar read count changed in exact relocation: {key}")
                elif key[1] in reduction_modes:
                    row["scalar_read_requirement"] = "strict_reduction"
                    if after >= before:
                        raise ValueError(f"scalar read reduction not demonstrated: {key}")
                else:
                    row["scalar_read_requirement"] = "nonincrease"
                    if after > before:
                        raise ValueError(f"scalar read regression: {key}")
            else:
                if exact_scalar_reads:
                    raise ValueError(f"scalar read equality not measured: {key}")
                row["scalar_read_comparison"] = "unavailable"
        rows.append(row)
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--baseline-sha",required=True)
    p.add_argument("--candidate-sha",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reduction-modes",nargs="+",choices=("fixed","pair","reward","competitive"),
                   default=("fixed","pair","reward","competitive"))
    p.add_argument("--exact-scalar-reads", action="store_true",
                   help="Require exact scalar counts for verified byte-identical layout moves.")
    a=p.parse_args()
    baseline=json.loads(a.baseline.read_text())
    candidate=json.loads(a.candidate.read_text())
    rows=compare(baseline,candidate,reduction_modes=a.reduction_modes,
                 exact_scalar_reads=a.exact_scalar_reads)
    a.output.write_text(json.dumps({"baseline_sha":a.baseline_sha,"candidate_sha":a.candidate_sha,
        "config":candidate["config"],"environment":candidate["environment"],"rows":rows,
        "scalar_read_reduction_modes": [] if a.exact_scalar_reads else a.reduction_modes,
        "exact_scalar_reads":a.exact_scalar_reads,
        "limitations":"Baseline then candidate on same runner; runtime variation is not excluded. CPU host reads, not GPU kernel timings."},indent=2))
    print("Matched rows:",len(rows))
    for row in rows:
        if row["neurons"]==65536 and row["chunk"] in (1,8,16):
            print(row)


if __name__=="__main__":
    main()
