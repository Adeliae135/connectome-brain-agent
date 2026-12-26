"""Small research-only voltage-valued LIF experiment on source-pinned topology.

Independent discrete event schedule using the source model's numerical
parameters and coupled linear subthreshold equations. Not a Brian2 parity
claim: deterministic direct stimulation and arrival order are stated here.
No claim of measured conductance, biological dynamics, or actual behaviour.
"""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np

SUBSET_SHA="5f4700a8de1e00d9d715178709dc40986411e765f48c2fa4b839cbe5774e84b9"
PARAMS=dict(rest_mV=-52.,reset_mV=-52.,threshold_mV=-45.,membrane_tau_ms=20.,
            synaptic_tau_ms=5.,weight_mV_per_signed_count=.275,dt_ms=.1,delay_steps=18,refractory_steps=22)

def load_actual(path):
    d=json.loads(path.read_text())
    s=d["induced_subset"]
    assert d["kind"]=="flywire_shiu_v783_structural_audit_v1"
    raw=json.dumps(s,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if hashlib.sha256(raw).hexdigest()!=SUBSET_SHA:raise ValueError("source subset digest mismatch")
    return s

def validate_graph(n,rows):
    if type(n) is not int or not 1<=n<=257 or type(rows) is not list or len(rows)>n*n:raise ValueError("graph bounds")
    last=(-1,-1)
    for r in rows:
        if type(r) is not list or len(r)!=5 or any(type(x) is not int for x in r):raise ValueError("invalid graph row")
        i,j,count,sign,signed=r
        if not 0<=i<n or not 0<=j<n or not 1<=count<=1000000 or sign not in (-1,1) or count*sign!=signed or (i,j)<=last:raise ValueError("invalid/duplicate graph edge")
        last=(i,j)

def run(n,rows,pulses,*,steps=4000,dense=False,disable_recurrence=False):
    validate_graph(n,rows)
    if type(steps) is not int or not 1<=steps<=100000 or steps*n>4_000_000:raise ValueError("step bound")
    if any(type(t) is not int or not 0<=t<steps or type(i) is not int or not 0<=i<n for t,i in pulses):raise ValueError("invalid pulse")
    p=PARAMS;delay=p["delay_steps"];ring=np.zeros((delay+1,n),dtype=np.int64)
    w=np.zeros((n,n),np.int64);out=[[] for _ in range(n)]
    for i,j,_,_,signed in rows:
        w[i,j]=signed;out[i].append((j,signed))
    v=np.full(n,p["rest_mV"]);g=np.zeros(n);remaining=np.zeros(n,np.int64)
    a=math.exp(-p["dt_ms"]/p["membrane_tau_ms"]);b=math.exp(-p["dt_ms"]/p["synaptic_tau_ms"])
    coeff=p["synaptic_tau_ms"]/(p["synaptic_tau_ms"]-p["membrane_tau_ms"])*(b-a)
    impulse={}
    for t,i in pulses:impulse.setdefault(t,[]).append(i)
    spikes=[];voltage=[];currents=[]
    for t in range(steps):
        slot=t%(delay+1)
        g+=ring[slot]*p["weight_mV_per_signed_count"];ring[slot].fill(0)
        # deterministic pulse directly raises membrane potential, not learned weights
        for i in impulse.get(t,()):v[i]+=10.
        active=remaining==0
        v[active]=p["rest_mV"]+(v[active]-p["rest_mV"])*a+g[active]*coeff
        g[active]*=b
        fired=active&(v>p["threshold_mV"])
        remaining=np.maximum(remaining-1,0)
        v[fired]=p["reset_mV"];g[fired]=0.;remaining[fired]=p["refractory_steps"]
        if not disable_recurrence:
            target=(t+delay)%(delay+1)
            if dense:ring[target]+=fired.astype(np.int64)@w
            else:
                for i in np.flatnonzero(fired):
                    for j,count in out[i]:ring[target,j]+=count
        spikes.append(fired.copy());voltage.append(v.copy());currents.append(g.copy())
    return np.stack(spikes),np.stack(voltage),np.stack(currents)

def benchmark(s):
    n=s["node_count"];rows=s["model_rows"]
    degree=np.bincount([r[0] for r in rows],minlength=n)
    source=int(np.argmax(degree))
    positive=np.zeros(n,np.int64)
    for i,j,c,sign,_ in rows:
        if sign==1:positive[i]+=c
    # Predefined structural strata, not selected on output scores.
    if not positive.any():raise ValueError("positive model source absent")
    cases={"highest_induced_degree":(source,),
           "highest_positive_multiplicity":(int(np.argmax(positive)),),
           "all_positive_sources":tuple(np.flatnonzero(positive).tolist())}
    result={}
    for name,sources in cases.items():
        pulses=[(t,i) for t in range(0,4000,100) for i in sources]
        sparse=run(n,rows,pulses);dense=run(n,rows,pulses,dense=True)
        assert all(np.array_equal(a,b) for a,b in zip(sparse,dense,strict=True))
        no_edges=run(n,rows,pulses,disable_recurrence=True)
        no_stim=run(n,rows,[])
        def metrics(out):
            f=out[0];stim=int(f[:,sources].sum())
            return dict(spikes=int(f.sum()),active_neurons=int(f.any(axis=0).sum()),
                stimulus_neuron_spikes=stim,other_neuron_spikes=int(f.sum()-stim),
                silent_steps=int((~f.any(axis=1)).sum()))
        result[name]=dict(sources=list(sources),pulse_count=len(pulses),exact_sparse_dense=True,
            stimulated=metrics(sparse),no_recurrence=metrics(no_edges),no_stimulation=metrics(no_stim))
    digest=hashlib.sha256(json.dumps(s,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    return dict(kind="shiu_v783_subset_voltage_lif_v1",subset_sha256=digest,
        neurons=n,directed_pairs=len(rows),steps=4000,parameters=PARAMS,cases=result)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    a.output.write_text(json.dumps(benchmark(load_actual(a.audit)),sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
