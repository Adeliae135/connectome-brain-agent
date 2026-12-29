"""Frozen, prospective 2,048-neuron continuation design. Pure stdlib."""
import hashlib
import json
import statistics
from pathlib import Path
from evaluation.prepared_delay_max_cache_measurement_plan import (
    SOURCE_BLOBS as HISTORICAL_PINS, BASELINE, CANDIDATE, ordered_pairs,
)

N=2048
E=32768
PREFIX=8
H=64
W=2
R=6
ROWS=(("stress",8),("sparse",32),("stress",32),("sparse",8))
ARMS=(BASELINE,CANDIDATE)
PHASES=("warmed","fresh")
INTERNAL=180
EXTERNAL=240
MAX_RSS=2*1024**3
TOTAL=10016
MAIN="e75df528c0aff4bd3f27536afc09725d1eefae4f"
SCHEMA="own_dot_cpu_delay_cache_chunk_prep_2048_v1"
PINS={**HISTORICAL_PINS,
      "evaluation/prepared_delay_max_cache_measurement.py":"9ede58231080a13c63afc844c76b1d9ce2088922",
      "evaluation/prepared_delay_max_cache_measurement_plan.py":"82ce5e51dd14689c50c931e81471f471e885c8d6",
      "evaluation/prepared_delay_max_cache_measurement_receipt.py":"85b8dcf268da535821cdfc40d8de19d58b8be588",
      "evaluation/learning_dynamics.py":"973c47cc080af9ecdba48254c414062305d0462c",
      "evaluation/task_benchmark.py":"b632c49cd2b15d4300268aaa0e1b1eab58ee4249"}
NEW_FILES=("prepared_delay_max_cache_chunk_plan.py","prepared_delay_max_cache_chunk_measurement.py",
           "prepared_delay_max_cache_chunk_receipt.py")
ENV_LOCK="65bb776dd153179c784f7483867c246ef2cc1c7735ccd2a2bb2e2c158068a14f"
STORAGE={"group_projection":0,"global_projection":4*(2*E+N+1),
         "graph_guard_and_sign":22*E,"canonical_graph":21*E,
         "four_category_subtotal":4*(2*E+N+1)+43*E}
REWARD_POS=[13,21,29,37,45,53,61,69]
REWARD_VAL=[-1,1,-1,1,-1,1,-1,1]

def require(ok,message):
    if not ok: raise ValueError(message)

def boundaries(c):
    require(type(c) is int and c in (8,32),"unfrozen chunk")
    return list(range(PREFIX+c,PREFIX+H+1,c))

def row_steps():
    return PREFIX+H+6*H+4*(W+R)*H

def order(index,phase,count):
    require(type(index) is int and 0<=index<len(ROWS) and phase in PHASES,"unfrozen row/phase")
    return [list(p) for p in ordered_pairs(count,(index+int(phase=="fresh"))%2)]

def phase_order(index):
    require(type(index) is int and 0<=index<len(ROWS),"unfrozen row")
    return list(PHASES if index<2 else PHASES[::-1])

def positive_ns(n):
    return type(n) is int and 0<n<=INTERNAL*10**9

def distribution(a,b):
    require(type(a) is list and type(b) is list and len(a)==len(b)==R and
            all(positive_ns(t) for t in a+b),"invalid retained paired durations")
    def one(v):
        med=statistics.median(v)
        return {"samples_ns":v,"median_ns":med,"min_ns":min(v),"max_ns":max(v),
                "median_absolute_deviation_ns":statistics.median(abs(x-med) for x in v),
                "median_steps_per_second":H*1e9/med}
    ratios=[x/y for x,y in zip(a,b,strict=True)]
    return {BASELINE:one(a),CANDIDATE:one(b),"paired_ratios":ratios,
            "paired_median_ratio":statistics.median(ratios),
            "candidate_wins":sum(x>y for x,y in zip(a,b,strict=True)),
            "candidate_slower":sum(x<y for x,y in zip(a,b,strict=True)),
            "ties":sum(x==y for x,y in zip(a,b,strict=True))}

def verify_pins(root):
    require(len(PINS)==60,"unexpected source count")
    for name,expected in PINS.items():
        raw=(Path(root)/name).read_bytes()
        require(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==expected,
                "source pin differs: "+name)

def new_hashes(root):
    return {name:hashlib.sha256((Path(root)/"evaluation"/name).read_bytes()).hexdigest()
            for name in NEW_FILES}
