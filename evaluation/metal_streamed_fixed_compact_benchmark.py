"""Exact 262K streamed fixed inference with bounded 32/16 live tiles.

This is an isolated benchmark process, not a runtime backend or a default
change. Reuse the validated #498 runner unchanged; only its explicit
experimental size/chunk/tile selection and corresponding flag reserve differ.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

import torch
from evaluation import metal_streamed_fixed_scale_benchmark as baseline

N=262144
STEPS=512
CHUNK=32
TILE=16
FLAG_RESERVE=2*CHUNK*4
REGIMES=("sparse","stress")
_LOCK=RLock()


@contextmanager
def compact_configuration(regime=None):
    """Scope the experimental constants and restore even on failure."""
    if regime is not None and regime not in REGIMES:
        raise ValueError("unsupported regime")
    with _LOCK:
        old=(baseline.SIZES,baseline.CHUNK,baseline.TILE,baseline.FLAG_RESERVE,baseline.REGIMES)
        if baseline.STEPS!=STEPS or baseline.DEGREE!=16 or baseline.LOCAL_VALUES!=32:
            raise RuntimeError("verified streamed benchmark condition changed")
        try:
            baseline.SIZES=(N,)
            baseline.CHUNK=CHUNK
            baseline.TILE=TILE
            baseline.FLAG_RESERVE=FLAG_RESERVE
            baseline.REGIMES=REGIMES if regime is None else (regime,)
            yield
        finally:
            baseline.SIZES,baseline.CHUNK,baseline.TILE,baseline.FLAG_RESERVE,baseline.REGIMES=old


def compact_memory_plan(slots):
    with compact_configuration():
        return baseline.construction_plan(N,slots)


def validate_compact_report(report,regime=None):
    with compact_configuration(regime):
        baseline.validate_report(report,N)
    assert report["condition"]==dict(neurons=N,edges=N*16,steps=STEPS,chunk=CHUNK,degree=16)
    assert report["graph_preflight"]["max_generated_drive_bytes"]==4*N*CHUNK
    if report["threshold"]:
        assert set(report["threshold"])=={"base","split"}
        assert report["threshold"]["base"]==report["threshold"]["split"]
        th=report["threshold"]["base"]
        assert th["reference_spikes"]==th["native_spikes"]==116508
        assert th["spike_mismatches"]==th["outside_voltage_tolerance"]==0


def run(output,regime=None):
    with compact_configuration(regime):
        baseline.run(N,output)
    import json
    validate_compact_report(json.loads(output.read_text()),regime)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--regime",choices=REGIMES)
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.output.exists():
        raise FileExistsError("refuse to overwrite measurement evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    run(a.output,a.regime)


if __name__=="__main__":
    main()
