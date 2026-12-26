"""Non-saturated controlled spike discrimination, actual output not stimulus labels."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from core.memory.context_sequence_memory import ContextSequenceConfig
from core.contextual_recurrent_circuit import ContextualRecurrentCircuit
from core.recurrent_predictive_conductance_circuit import RecurrentPredictiveConductanceCircuit
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.sparse_connectivity import SparseConnectivity
from core.predictive_sparse_runtime import PredictiveSparseConfig
from core.adaptive_dynamics import ConductanceSynapseParameters

def make(depth):
    n=8
    def graph(pre,post,weights):
        return SparseConnectivity(pre_indices=torch.tensor(pre,dtype=torch.int64),post_indices=torch.tensor(post,dtype=torch.int64),
             weights_nS=torch.tensor(weights,dtype=torch.float32),is_inhibitory=torch.zeros(len(pre),dtype=torch.bool),n_pre=n,n_post=n)
    p=ThreeFactorSTDPParameters(weight_max=200.)
    c=RecurrentPredictiveConductanceCircuit(graph(list(range(n)),list(range(n)),[25.]*n),
       graph(list(range(n)),[(i+1)%n for i in range(n)],[0.5]*n),recurrent_delay_steps=2,
       routing_config=PredictiveSparseConfig(threshold=1e12),
       synapse_parameters=ConductanceSynapseParameters(excitatory_decay_ms=1.,inhibitory_decay_ms=5.),
       sensory_plasticity_parameters=p,recurrent_plasticity_parameters=p)
    return ContextualRecurrentCircuit(c,ContextSequenceConfig(n+1,depth,n,4096,2,.6))

def run():
    # Alternating 3-frame sequences with a shared stimulus component; nerve
    # outputs are observed, never assumed to equal input. No future lookup.
    schedule=(0,1,2,None,3,1,4,None)
    train,test=80,80
    report={"kind":"contextual_spike_discrimination_v1","neurons":8,"train_steps":train,"test_steps":test,"schedule":list(schedule),"afferent_nS":25.0,"recurrent_nS":0.5,"excitatory_decay_ms":1.0,"routing_threshold":1e12,"rows":{}}
    traces={}
    for depth in (1,2):
        m=make(depth);s=m.initial_state(1);trace=[]
        hits=accepted=accepted_hits=known=0;residual_sum=0.
        for t in range(train+test):
            inp=torch.zeros((1,8),dtype=torch.float32)
            source=schedule[t%len(schedule)]
            mask=torch.zeros_like(inp,dtype=torch.bool)
            if source is not None:inp[0,source]=1.;mask[0,source]=True
            s,out=m.step(inp,s,step_index=t,dt_ms=5.,learn_context=t<train,mandatory_mask=mask)
            pat=out.patterns[0];trace.append(pat)
            if t==train-1:rows=s.contexts[0].rows
            if t>=train:
                o=out.observations[0];p=o.prediction;known+=bool(p.outcomes)
                hit=bool(p.outcomes) and p.outcomes[0][0]==pat
                hits+=hit;accepted+=p.accepted;accepted_hits+=p.accepted and hit
                if o.residual is not None:residual_sum+=sum(abs(v) for _,v in o.residual)
        assert s.contexts[0].rows==rows
        traces[depth]=trace
        report["rows"][str(depth)]={"known":known,"forced_correct":hits,"accepted":accepted,"accepted_correct":accepted_hits,
              "forced_accuracy":hits/test,"coverage":accepted/test,"accepted_accuracy":accepted_hits/accepted if accepted else None,
              "mean_accepted_abs_residual":residual_sum/accepted if accepted else None,
              "learned_transitions":len(rows),"observed_spike_steps":sum(p!=(m.neurons,) for p in trace),
              "observed_distinct_patterns":len(set(trace)),
              "test_distinct_patterns":len(set(trace[train:])),"test_silent_steps":sum(x==(m.neurons,) for x in trace[train:]),
              "test_full_population_steps":sum(x==tuple(range(m.neurons)) for x in trace[train:])}
    assert traces[1]==traces[2]
    report["same_spike_trace"]=True
    # Gate informativeness independent of relative accuracy. Report negative
    # cases honestly; a saturated trace cannot support contextual benefit.
    q=report["rows"]["2"]
    report["informative_trace"]=q["test_distinct_patterns"]>=3 and q["test_full_population_steps"]<test and q["test_silent_steps"]<test
    report["observed_patterns"]=[list(p) for p in traces[1]]
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(run(),sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
