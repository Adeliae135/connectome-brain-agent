"""Bounded mandatory actual CPU screen (ordinary pytest, no Torch skip)."""
import json
from scripts import quiet_span_opportunity_cpu as screen


def test_actual_quiet_span_opportunity(capsys):
    report=screen.suite()
    # Existing pytest -q captures success output by default. Emit report
    # rows through pytest's own capture API; no workflow or external writes.
    with capsys.disabled():
        for row in report["cases"]:
            print("QUIET_SPAN_ACTUAL_CPU_CASE "+json.dumps(row,sort_keys=True,allow_nan=False),flush=True)
        meta={k:v for k,v in report.items() if k!="cases"}
        print("QUIET_SPAN_ACTUAL_CPU_SUMMARY "+json.dumps(meta,sort_keys=True,allow_nan=False),flush=True)
    assert len(report["cases"])==len(screen.PLAN)
    assert report["failed_cases"]==0
    # A time budget interruption is explicitly incomplete, never a speed
    # qualification. Numerical/non-vacuity failures cannot be skipped.
    if report["all_cases_complete"]:
        assert all(r["actual_bitwise_parity"] and r["actual_checkpoint_restore_reentry_parity"]
                   for r in report["cases"])
    else:
        assert report["verdict"]=="budget_incomplete_no_qualification"
