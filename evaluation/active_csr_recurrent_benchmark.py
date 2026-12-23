"""Matched opt-in outgoing projection candidates vs dense prepared recurrent AdEx.

The simulation still evaluates neuron and learning state for all configured
neurons and edges. Active CSR selects outgoing rows; fused dense combines group reductions.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit, PreparedLearningCircuit
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _prepare, _ref, _measure
from evaluation.heterogeneous_realtime_profile import activity, parity, STEPS
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata

SIZES=(4096,65536)
MODES=("fixed","competitive")
PATTERNS=("silent","sparse_pulses","stress")
CHUNKS=(8,16)


def prepared_projection(cfg, mode):
    if cfg.plasticity_parameters is not None:
        return PreparedLearningCircuit(cfg, projection_mode=mode).simulate
    runtime=PreparedFixedCircuit(cfg, projection_mode="active_csr")
    return lambda current, initial_state=None, modulator=None: runtime.simulate(current,initial_state=initial_state)


def prepared_csr(cfg):
    return prepared_projection(cfg, 'active_csr')


def pattern_drive(original, pattern):
    if pattern=="stress":
        return original
    drive=torch.zeros_like(original)
    if pattern=="sparse_pulses":
        for step in range(0,drive.shape[0],3):
            drive[step,0,(step//3)%97::97]=100_000.
    elif pattern!="silent":
        raise ValueError("unknown input pattern")
    return drive


def run(device, *, sizes=SIZES, modes=MODES, patterns=PATTERNS, runs=2, chunks=CHUNKS, projection_mode='active_csr'):
    if projection_mode not in ('active_csr','fused_dense'):
        raise ValueError('invalid candidate projection mode')
    if not sizes or len(sizes)>2 or any(n<1 or n>65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not modes or any(m not in MODES for m in modes) or not patterns or any(p not in PATTERNS for p in patterns):
        raise ValueError("invalid workload")
    if not 1<=runs<=3 or not chunks or any(c not in CHUNKS for c in chunks):
        raise ValueError("invalid bounded repetitions/chunks")
    if (device.type=="cuda" and not torch.cuda.is_available()) or (device.type=="mps" and not torch.backends.mps.is_available()):
        raise RuntimeError("requested accelerator unavailable; no fallback")
    rows=[]
    prefix="csr" if projection_mode=="active_csr" else "fused"
    report={"benchmark_kind":projection_mode+"_recurrent_v1","environment":_metadata(device),
            "config":{"sizes":list(sizes),"modes":list(modes),"patterns":list(patterns),"chunks":list(chunks),
                      "steps":STEPS,"dt_ms":.2,"substeps":2,"batch":1,"edges_per_cell":16,"runs":runs,"projection_mode":projection_mode},
            "rows":rows,"limitations":["Synthetic input patterns, actual event fraction measured.",
            "Dense learning and intermediate validation remain; only outgoing conductance projection changes.",
            "Preparation is measured separately; timed passes include dynamic selection, sorting and synchronization.",
            "Float reconciliation uses existing reference tolerances; exact spikes and restored checkpoints required.",
            "Opt-in experiment; no claim of speed gain or biological validity."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        base,original,rewards,budget=learning_workload(n,STEPS,device)
        for mode in modes:
            cfg,signal=condition(base,rewards,budget,mode)
            _sync(device); t=time.perf_counter(); dense=_prepare(cfg); _sync(device); dense_prep=time.perf_counter()-t
            _sync(device); t=time.perf_counter(); csr=prepared_projection(cfg,projection_mode); _sync(device); csr_prep=time.perf_counter()-t
            for pattern in patterns:
                drive=pattern_drive(original,pattern)
                reference=_ref(cfg)(drive,modulator=signal)
                act=activity(cfg,reference,STEPS)
                checks={c:{"dense":parity(cfg,reference,dense,drive,signal,c),
                           projection_mode:parity(cfg,reference,csr,drive,signal,c)} for c in chunks}
                del reference
                for chunk in chunks:
                    a=_measure(dense,drive,signal,chunk,runs)
                    b=_measure(csr,drive,signal,chunk,runs)
                    row={"neurons":n,"edges":cfg.connectivity.edge_count,"mode":mode,"pattern":pattern,"chunk":chunk,
                        "activity":act,"parity":checks[chunk],"dense_preparation_seconds":dense_prep,f"{prefix}_preparation_seconds":csr_prep,
                        "dense_timing":a,f"{prefix}_timing":b,f"{prefix}_speedup":a["median_seconds"]/b["median_seconds"],
                        "dense_steps_s":STEPS/a["median_seconds"],f"{prefix}_steps_s":STEPS/b["median_seconds"]}
                    rows.append(row)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=SIZES)
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    p.add_argument("--patterns",nargs="+",choices=PATTERNS,default=PATTERNS)
    p.add_argument("--chunks",nargs="+",type=int,default=CHUNKS)
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--projection-mode",choices=("active_csr","fused_dense"),default="active_csr")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    report=run(torch.device(a.device),sizes=a.sizes,modes=a.modes,patterns=a.patterns,runs=a.runs,chunks=a.chunks,projection_mode=a.projection_mode)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
