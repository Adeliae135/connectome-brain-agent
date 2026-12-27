"""Frozen new synthetic held-out inputs; no Torch or timings in this producer."""
from hashlib import sha256
import numpy as np

N=1024
E=16*N
STEPS=16
CHUNK=8
SEED=20261229
PROFILES=("mixed_hub_cold","mixed_burst_quiet","sparse_control","stress_control")
RULES=("fixed","competitive")
MODES=tuple((rule,case) for rule in RULES for case in PROFILES)
PAIRS=5
SOFT_SECONDS=28.
THRESHOLD_DENOMINATOR=16
# Balanced across cases; every label precedes/follows each other label and
# sample orders are fixed before execution (five consecutive permutations).
ORDERS=(("csr","mask","mixed"),("mask","mixed","csr"),
        ("mixed","csr","mask"),("csr","mixed","mask"),
        ("mixed","mask","csr"),("mask","csr","mixed"))


def digest(x):
    x=np.ascontiguousarray(x)
    return sha256((str(x.dtype)+"\0"+str(tuple(x.shape))+"\0").encode()+x.tobytes()).hexdigest()


def _cluster(c,lo,hi):
    return np.arange(c*128+lo,c*128+hi,dtype=np.int64)


def _two(c,lo,hi):
    return np.concatenate((_cluster(c,lo,hi),_cluster(c+1,lo,hi)))


def inputs(case):
    """Generate one fixed graph, drive and reward; no measurement/selection."""
    index=PROFILES.index(case)
    rng=np.random.Generator(np.random.PCG64(SEED+index))
    sources=np.arange(N,dtype=np.int64)
    intra=sources%128
    degree=np.where(intra<16,64,np.where(intra<32,10,9))
    pre=np.repeat(sources,degree)
    cluster=pre//128
    intra_post=(np.arange(E)%4)!=3
    outside=(cluster+1+rng.integers(0,7,E,dtype=np.int64))%8
    post=(np.where(intra_post,cluster,outside)*128+
          rng.integers(0,128,E,dtype=np.int64))
    delay=rng.integers(1,5,E,dtype=np.int64)
    perm=rng.permutation(E)
    pre,post,delay=pre[perm],post[perm],delay[perm]
    inh=pre%5==0
    weight=np.full(E,.25,dtype=np.float32)
    drive=np.full((STEPS,1,N),50.,dtype=np.float32)
    selected={}
    if case=="mixed_hub_cold":
        for k,c in enumerate((0,2,4)):
            selected[2+6*k]=_two(c,0,16)   # 32 hubs, 2,048 edges
            # Equal 32 source count, just 288 outgoing rows.
            selected[4+6*k if k<2 else 15]=_two(c,64,80)
            selected[6*k]=_cluster(c,96,100)
    elif case=="mixed_burst_quiet":
        for k,c in enumerate((0,2,4,6)):
            selected[k]=np.concatenate((_two(c,0,16),_two(c,32,64)))
            selected[9+k]=_two(c,80,96)
        # Steps 4–8,13–15 contain no explicit high-current pulse.
    elif case=="sparse_control":
        for k,t in enumerate((0,3,6,9,12,15)):
            c=(2*k+index)%8
            selected[t]=_cluster(c,64+4*(k//4),68+4*(k//4))
    elif case=="stress_control":
        for k,t in enumerate(range(0,STEPS,2)):
            selected[t]=_two(2*(k%4),0,128)
    else:
        raise ValueError("unknown frozen workload")
    for t,ids in selected.items():
        if not len(np.unique(ids))==len(ids):raise ValueError("duplicate drive source")
        drive[t,0,ids]=100000.
    reward=np.zeros((STEPS,1),dtype=np.float32)
    reward[5::8]=1.
    reward[13::16]=-1.
    return {"pre":pre,"post":post,"delay":delay,"inhibitory":inh,"weight":weight,"drive":drive,"reward":reward}


def logical_route(active,total,edges):
    if not active or total==0:return "none"
    if not 0<total<=edges:raise ValueError("invalid active edge count")
    return "mask" if THRESHOLD_DENOMINATOR*total>=edges else "csr"


def frozen_workload_record(case):
    x=inputs(case)
    degree=np.bincount(x["pre"],minlength=N)
    pulses=x["drive"][:,0,:]>50.
    counts=[int(degree[p].sum()) for p in pulses]
    return {"case":case,"seed":SEED+PROFILES.index(case),"tensor_sha256":{k:digest(v) for k,v in x.items()},
            "neurons":N,"edges":E,"degree_histogram":{str(k):int((degree==k).sum()) for k in (9,10,64)},
            "intra_cluster_edge_count":int((x["pre"]//128==x["post"]//128).sum()),
            "pulse_sources":[int(p.sum()) for p in pulses],"pulse_outgoing_edges":counts,
            "pulse_predicted_routes":[logical_route(int(p.sum()),n,E) for p,n in zip(pulses,counts)]}
