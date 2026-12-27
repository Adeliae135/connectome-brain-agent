"""Prospective isolated serial split-key Metal test; 4K correctness, 65K timing.

Frozen matched workload, exact #535 contiguous-budget baseline on both sides.
No actual Metal execution or performance claim in the CPU review packet.
"""
import argparse
import hashlib
import math
import statistics
import time
from pathlib import Path

import torch
from evaluation.native_metal_contiguous_budget import NativeMetalContiguousBudgetCircuit
from evaluation.native_metal_serial_split_projection import NativeMetalSerialSplitProjectionCircuit
from evaluation.metal_serial_split_learning_projection import verify_sources
from evaluation.native_metal_vector_output import exact_signed
from evaluation.native_metal_launch_geometry import paired_selection,sample_orders
from evaluation.native_metal_tiled_horizon import planning_tiled,preflight_tiled
from evaluation.heterogeneous_learning_benchmark import condition
from evaluation.native_metal_combined_scale import expected_calls
from evaluation.native_metal_streamed_drive import create_streamed_workload,make_chunk,stream_generated
from evaluation.native_metal_gpu_drive import prepare_gpu_base,gpu_chunks
from evaluation.native_metal_tiled_validation import check_tiled_chunks,cpu_sections,assert_exact_sections
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata

N=65536
STEPS=1024
CHUNK=512
TILE=64
NAMES=("base","split")
SOURCE_SHA256 = {
    "core/__init__.py": "ff3c54ed3ba22926143ef9d1056ec6c6ee9fb88a24c6781152f60f234a25b792",
    "core/_legacy/delayed_pair_stdp.py": "19e86a015bfcf3eb6de2004b768b3056fa0bc6374c3dcd0a4b99412af1bfe849",
    "core/_legacy/delayed_three_factor_stdp.py": "3563a3b9136590ca1494d0c73090783ca60e8aaf9041249c5eeb3f41769c594f",
    "core/_legacy/heterogeneous_adex_circuit.py": "b0263aeee443184bb08ac66bd9fa8b49de2ac3bde22a4fba6777cd9855d1c980",
    "core/_legacy/prepared_heterogeneous_circuit.py": "06e42f639cb05e9901653a6f0f6dabccb902c58e6d97dd6780732614d80fbb3c",
    "core/connectivity/sparse_connectivity.py": "3263d27be789448cea3a35eba486a9e752561185fd804f2a505e9dd87f38e05f",
    "core/dynamics/adaptive_dynamics.py": "71828349d3927f8a1e23d73a9eb377eef96aaba09762db5a7a8655ced074ad9d",
    "core/dynamics/heterogeneous_adex_circuit.py": "8a4c1d6b631e41ae2641cb55a0962eebf0aacd5c99630b817240c41241c740e2",
    "core/execution/prepared_heterogeneous_circuit.py": "9dcc0e05b4e9193ddc504217d5db40324a642092739d25e0670ca9b1cdc0e762",
    "core/plasticity/delayed_pair_stdp.py": "bdfaf645baccdc156fc26d927ded561a99a2f99a42bddd7db0e7b93b4f8d368d",
    "core/plasticity/delayed_three_factor_stdp.py": "2094665ef10e0a6af16fbaac8e22d6df0b948336977bcc78cc1b8364414a285e",
    "evaluation/heterogeneous_circuit_benchmark.py": "e524dc6b812a9dfd01ac35f7220f21fbbc22606051db70fd6d89c49aec5f0197",
    "evaluation/heterogeneous_learning_benchmark.py": "39323c7a57e7f557a7783536b152dad2d87134d4a6da870733e6e563fa05b816",
    "evaluation/heterogeneous_learning_scaling.py": "c16383a6e203b9e41171165235bddb1d8cddbd80c341891e70d9a194d70339ea",
    "evaluation/matched_neural_step_benchmark.py": "30c4f5035c04537ea5bdd0fbe7a67dba338d83d33482d2854467e6a83e8e92d1",
    "evaluation/metal_contiguous_budget.py": "f05bbb001e932a4d805773c04d71842a0374d6fe7010dca86dc81d9290a09264",
    "evaluation/metal_serial_split_learning_projection.py": "f345a168bc24763ad65610672b44b7f673e71ad5b11e0b2f305dc719ccb3eb4f",
    "evaluation/native_cuda_dynamic_projection.py": "49903c704995ec62938eea90a199048979d3357e94f6613efd591b31909c5bac",
    "evaluation/native_cuda_learning_chunk.py": "bf885e16a29d522f063117f1083de36665579089e83f529135a7c189b2bcc0da",
    "evaluation/native_cuda_learning_scale_benchmark.py": "0635429b3884fe789678ebc3e2c6e532fa268356ab767d98d0a6e090f1c041d8",
    "evaluation/native_cuda_scaled_shard.py": "d49792629468c79bf9478ebf14ee6962e37f95ce90e9a32b15b9ef07ef562ffb",
    "evaluation/native_incoming_circuit.py": "c71c45b5a40651a386d8769b8342aea144ba1b77999cd32191276a0f15bcbf93",
    "evaluation/native_metal_combined_scale.py": "80ae86c69b1f00ea4eceac88882b0eabda5b2074fd0896b11e030e5a61ccd6ac",
    "evaluation/native_metal_contiguous_budget.py": "5824b4c1411b001ad4c31df4e26494aae85a83c5f7fb582416c3d278ad64dec6",
    "evaluation/native_metal_contiguous_budget_benchmark.py": "de1293ccef24c585c73a925447825a90903c82361a0e994b61851e25984cf559",
    "evaluation/native_metal_gpu_drive.py": "8a4927804d758511f35644e95b95d8da89ea272d1ecf634947fdccb8f1193c86",
    "evaluation/native_metal_launch_geometry.py": "db950a61fe0a5996886810bc703d36fc4d997f60e705c9eeaa6fc7b3487242a8",
    "evaluation/native_metal_learning_chunk.py": "1f7a21e3d818f28e33472a9baeabdd792dbaecf8dbac3e7c71eed4295cc5550c",
    "evaluation/native_metal_learning_profile.py": "fc9d46e39ac251d317f876f9bcab5ba8c4744497f96ff47c269cf8b3fe64e226",
    "evaluation/native_metal_serial_split_projection.py": "60fe1ee2861bd22da671650544c152ca323486a8cdd0654d995100220a60af19",
    "evaluation/native_metal_streamed_drive.py": "7c2402203ae123a8e44e59857e6de765811ded5af6b5d8684d09e6dda7bb1e75",
    "evaluation/native_metal_tiled_horizon.py": "6635539a344fb7fee2972138a64ccd213433933cddb7755cc75c0e10f6c94ec2",
    "evaluation/native_metal_tiled_validation.py": "ee9fa8864ded84268a719dc5838170840c8d35ac7d4e2c57a4b163316b519c0f",
    "evaluation/native_metal_vector_output.py": "8c714a001811692e9a056c9213ab562b1ae26155a578dbd9318c4a11e902d110"
}

def verify_benchmark_sources(root=None):
    root=Path(__file__).resolve().parents[1] if root is None else Path(root)
    verify_sources(root)
    for path,expected in SOURCE_SHA256.items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest()!=expected:
            raise RuntimeError("serial split benchmark source drift: "+path)

def condition_report(n):
    if type(n) is not int or n not in (4096,N):raise ValueError("unsupported serial split scale")
    return {"neurons":n,"edges":n*16,"edges_per_neuron":16,"steps":STEPS,"chunk":CHUNK,"reference_tile":TILE,"learning":"competitive"}

def planning_serial_split(n):
    condition_report(n)
    p=planning_tiled(n,STEPS,(CHUNK,CHUNK),TILE)
    e=n*16
    pmax=2*e
    # Retain every original matched #535 reserve re-evaluated at the longer
    # locked 1024/512 workload, and the prior full (non-tiled) required bound.
    extra=4*(5*40+4*n)
    ledger=dict(p["ledger"],two_intrinsic_dictionaries_and_guards=extra,
                second_static_layout_reserve=max(128*1024**2,n*2048),
                identity_row_cpu_proof_reserve=e*4+65536*8)
    baseline_required=max(p["old_required_bytes"],
        max(p["floor_bytes"],sum(ledger.values()))+p["extra_headroom_bytes"])
    # Candidate keeps original packed key and all old guards. New device
    # planes/endpoints plus clones and conservative independent CPU
    # vectorized reconstruction/transfer coexistence are additional.
    added_resident=2*(3*pmax+8*n)
    proof_reserve=256*e+32*pmax+64*n
    ledger.update(split_key_and_group_end_guard_reserve=added_resident,
                  split_cpu_proof_and_transfer_reserve=proof_reserve)
    required=baseline_required+added_resident+proof_reserve
    return dict(p,ledger=ledger,estimate_bytes=required-p["extra_headroom_bytes"],
                required_bytes=required,baseline_required_bytes=baseline_required,
                max_padded_slots=pmax,max_additional_resident_bytes=added_resident,
                additional_cpu_proof_reserve=proof_reserve)


def preflight_serial_split(n):
    p=preflight_tiled(n,STEPS,(CHUNK,CHUNK),TILE)
    p.update(planning_serial_split(n))
    p["allowed"]=p["state_allowed"] and min(p["host_available_bytes"],
        p["mps_recommended_bytes"]-p["mps_driver_allocated_bytes"])>=p["required_bytes"]
    return p


def validate_layout_stats(stats,n):
    e=n*16;p=stats["padded_slots"]
    assert type(p) is int and e<=p<=2*e
    assert type(stats["max_degree"]) is int and 1<=stats["max_degree"]<=255
    assert stats==dict(padded_slots=p,max_degree=stats["max_degree"],
        old_key_bytes=4*p,split_key_bytes=3*p,packed_group_end_bytes=8*n,
        extra_resident_with_guard_bytes=2*(3*p+8*n),
        logical_old_live_key_bytes_per_step=4*e,
        logical_new_live_key_and_end_bytes_per_step=3*e+8*n)


def validate_report(d,n):
    if not __debug__:raise RuntimeError("benchmark validation requires normal Python assertions")
    assert d["benchmark_kind"]=="native_metal_serial_split_projection_v1" and d["status"]=="complete"
    assert d["environment"]["device_type"]=="mps" and d["environment"]["mps_available"]
    assert d["condition"]==condition_report(n) and d["geometry"]==[128,256]
    assert d["split_profiles"]=={"base":False,"split":True}
    assert d["contiguous_budget_both"] is True
    assert d["scope"]==("correctness_only" if n==4096 else "matched_timing")
    assert d["default_change"] is False and d["source_sha256"]==SOURCE_SHA256
    validate_layout_stats(d["split_layout"],n)
    assert d["private_extra_guard"]=="passed"
    assert d["intrinsic_table"]=={"original_bytes":40*n,"dictionary_bytes":5*40+4*n,"unique_rows":5,"original_table_retained":True}
    p=d["preflight"];assert p["allowed"] and all(p[k]==v for k,v in planning_serial_split(n).items())
    assert min(p["host_available_bytes"],p["mps_recommended_bytes"]-p["mps_driver_allocated_bytes"])>=p["required_bytes"]
    assert d["input_exact"]=={"drive_positions":n*STEPS,"reward_positions":STEPS,"positive":64,"negative":64}
    for field in ("exact_native","independent_parity","threshold"):
        assert set(d[field])==set(NAMES)
    for k in NAMES:
        p=d["exact_native"][k]
        assert p["full_outputs"]==p["checkpoint"]=="passed" and p["spike_positions"]==n*STEPS and p["analog_positions"]==4*n*STEPS
        assert p["native_calls"]==expected_calls(STEPS,CHUNK,1)
        if n==N:
            t=d["timing"][k];v=t["samples_seconds"]
            assert len(v)==5 and all(math.isfinite(x) and x>0 for x in v)
            assert math.isclose(t["median_seconds"],statistics.median(v)) and math.isclose(t["steps_s"],STEPS/statistics.median(v))
            assert math.isclose(t["neuron_steps_s"],n*t["steps_s"])
            assert d["native_calls"][k]==expected_calls(STEPS,CHUNK,6)
        p=d["independent_parity"][k]
        assert p["full_checkpoint_parity"]==p["checkpoint_restore_continuation"]=="passed"
        assert p["spike_mismatches"]==0 and p["spikes"]>0 and p["changed_batch_edges"]>0
        assert p["compared_spike_positions"]==n*STEPS and p["compared_analog_positions"]==4*n*STEPS
        assert p["native_chunks"]==2 and p["reference_tiles"]==16
        assert p["max_native_trace_bytes"]==n*CHUNK*17 and p["max_reference_trace_bytes"]==n*TILE*17
        assert p["max_simultaneous_trace_bytes"]==n*(CHUNK+TILE)*17
        th=d["threshold"][k]
        assert th["spikes"]=={4096:1820,N:29126}[n] and th["spike_mismatches"]==0
        assert th["max_abs_voltage_error"]==0 and th["checkpoint"]=="passed"
    if n==N:
        assert set(d["timing"])==set(d["native_calls"])==set(NAMES)
        assert d["sample_orders"]==sample_orders(NAMES)
        pairs,selection=paired_selection(d["timing"],NAMES)
        assert selection["min_gain"]==1.05 and selection["min_wins"]==4
        assert d["paired"]==pairs and d["selection"]==selection
    else:
        assert not any(k in d for k in ("timing","native_calls","paired","sample_orders"))
        assert d["selection"]=={"selected":"base","qualified":False,"reason":"correctness_only"}
    a,b=(d["independent_parity"][k] for k in NAMES)
    assert all(a[k]==b[k] for k in ("spikes","changed_batch_edges","compared_spike_positions","compared_analog_positions","checkpoint_tensor_bytes"))
    assert d["native_exact_checkpoint"]=="passed"

@torch.no_grad()
def run(output,n=N):
    if not __debug__:raise RuntimeError("benchmark requires normal Python assertions")
    cond=condition_report(n)
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    dev=torch.device("mps")
    verify_benchmark_sources()
    report={"benchmark_kind":"native_metal_serial_split_projection_v1","environment":_metadata(dev),"status":"in_progress",
            "condition":cond,"geometry":[128,256],"split_profiles":{"base":False,"split":True},
            "contiguous_budget_both":True,"scope":"correctness_only" if n==4096 else "matched_timing",
            "default_change":False,"source_sha256":SOURCE_SHA256,
            "intrinsic_table":{"original_bytes":40*n,"dictionary_bytes":5*40+4*n,"unique_rows":5,"original_table_retained":True},
            "limitations":["Both paths use #535 exact contiguous budget and original dynamic learning/order; only serial emission layout/traversal changes.",
                           "Original packed key and guards retained; added memory admitted. Logical metadata load bytes are not physical bandwidth. No biological or default claim."],
            "exact_native":{}}
    def publish():write_report(output,report)
    report["preflight"]=preflight_serial_split(n);publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("unchanged-plus-conservative split memory admission refused")
    cfg,base,budget=create_streamed_workload(n,dev);cfg,_=condition(cfg,None,budget,"competitive")
    gpu=prepare_gpu_base(base,dev)
    circuits={"base":NativeMetalContiguousBudgetCircuit(cfg),
              "split":NativeMetalSerialSplitProjectionCircuit(cfg)}
    report["split_layout"]=circuits["split"].serial_split_stats
    validate_layout_stats(report["split_layout"],n)
    assert report["split_layout"]["extra_resident_with_guard_bytes"]<=report["preflight"]["max_additional_resident_bytes"]

    # Both new metadata tensors must be compared by the unchanged parent
    # guard before entering the native chunk. Mutate one candidate word at
    # a time, require failure with no dispatch/counter change, then restore.
    candidate=circuits["split"]
    tiny,signal=make_chunk(base,0,1,dev)
    for tensor in candidate._projection_group_tensors:
        flat=tensor.reshape(-1)
        saved=flat[0].clone()
        before=(candidate.native_steps,candidate.native_chunk_calls)
        try:
            flat[0]=flat[0]^1
            try:
                candidate.simulate(tiny,modulator=signal)
            except ValueError as error:
                if "target-major layout corrupted" not in str(error):raise
            else:raise AssertionError("corrupted new metadata was accepted")
            assert before==(candidate.native_steps,candidate.native_chunk_calls)
        finally:flat[0]=saved
    del tiny,signal
    report["private_extra_guard"]="passed"
    publish()

    for k,c in circuits.items():
        assert c._contiguous_budget_rows and getattr(c,"_serial_split_projection",False)==(k=="split")
        table,ids=c._intrinsic_table_tensors
        assert table.shape==(10,5) and ids.shape==(n,)
        assert table.numel()*table.element_size()+ids.numel()*ids.element_size()==5*40+4*n
    assert torch.equal(circuits["base"]._intrinsic_table_tensors[0],circuits["split"]._intrinsic_table_tensors[0])
    assert torch.equal(circuits["base"]._intrinsic_table_tensors[1],circuits["split"]._intrinsic_table_tensors[1])
    counts={k:dict(steps=0,chunks=0,last_dispatches=0) for k in NAMES}
    def execute_chunk(k,current,signal,state):
        c=circuits[k];start=(c.native_steps,c.native_chunk_calls)
        trace=c.simulate(current,initial_state=state,modulator=signal)
        for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            value=getattr(trace,field)
            assert value.shape==(CHUNK,1,n) and value.stride(-1)==1
        counts[k]["steps"]+=c.native_steps-start[0];counts[k]["chunks"]+=c.native_chunk_calls-start[1]
        counts[k]["last_dispatches"]=c.last_native_dispatches
        return trace
    state=None;count=reward_count=pos=neg=0
    for end,current,signal in gpu_chunks(gpu,STEPS,CHUNK,dev):
        expected,reward=make_chunk(base,end-CHUNK,CHUNK,dev)
        assert torch.equal(current,expected) and torch.equal(signal,reward)
        count+=current.numel();reward_count+=signal.numel()
        pos+=int((signal>0).sum());neg+=int((signal<0).sum());del expected,reward
        before=cpu_sections(state.to_sections(cfg)) if state is not None else None
        a=execute_chunk("base",current,signal,state)
        b=execute_chunk("split",current,signal,state)
        exact_signed(cfg,a,b)
        assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),cpu_sections(b.final_state.to_sections(cfg)))
        if before is not None:assert_exact_sections(before,cpu_sections(state.to_sections(cfg)))
        state=a.final_state
        del a,b,current,signal,before
    del state
    assert (count,reward_count,pos,neg)==(n*STEPS,STEPS,64,64)
    report["input_exact"]={"drive_positions":count,"reward_positions":reward_count,"positive":pos,"negative":neg}
    for k,v in counts.items():
        assert v==expected_calls(STEPS,CHUNK,1)
        report["exact_native"][k]={"full_outputs":"passed","checkpoint":"passed","spike_positions":count,"analog_positions":4*count,"native_calls":v}
    publish()
    if n==N:
        calls={k:dict(steps=0,chunks=0,last_dispatches=0) for k in NAMES}
        def execute(k):
            c=circuits[k];start=(c.native_steps,c.native_chunk_calls)
            result=stream_generated(c.simulate,gpu_chunks(gpu,STEPS,CHUNK,dev));torch.mps.synchronize()
            delta={"steps":c.native_steps-start[0],"chunks":c.native_chunk_calls-start[1],"last_dispatches":c.last_native_dispatches}
            assert delta==expected_calls(STEPS,CHUNK,1)
            calls[k]["steps"]+=delta["steps"];calls[k]["chunks"]+=delta["chunks"];calls[k]["last_dispatches"]=delta["last_dispatches"]
            del result
        for k in NAMES:execute(k)
        orders=sample_orders(NAMES);samples={k:[] for k in NAMES}
        for order in orders:
            for k in order:
                torch.mps.synchronize();start=time.perf_counter();execute(k)
                elapsed=time.perf_counter()-start;assert math.isfinite(elapsed) and elapsed>0;samples[k].append(elapsed)
        report["timing"]={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
           "steps_s":STEPS/statistics.median(v),"neuron_steps_s":n*STEPS/statistics.median(v)} for k,v in samples.items()}
        report["sample_orders"]=orders;report["native_calls"]=calls
        report["paired"],report["selection"]=paired_selection(report["timing"],NAMES);publish()
    else:
        report["selection"]={"selected":"base","qualified":False,"reason":"correctness_only"}
        publish()
    report["independent_parity"]={};report["threshold"]={};final=None
    for k,c in circuits.items():
        report["threshold"][k]=threshold(cfg,{"native":c},dev)["native"]
        parity,state=check_tiled_chunks(cfg,gpu_chunks(gpu,STEPS,CHUNK,dev),STEPS,n*STEPS,TILE,_ref(cfg),c.simulate,lambda:None)
        sections=cpu_sections(state.to_sections(cfg));del state
        if final is None:final=sections
        else:assert_exact_sections(final,sections)
        report["independent_parity"][k]=parity;publish()
    report["native_exact_checkpoint"]="passed";report["status"]="complete"
    validate_report(report,n);publish()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--neurons",type=int,choices=(4096,N),default=N)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError("refuse to overwrite evidence")
    args.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);run(args.output,args.neurons)
if __name__=="__main__":main()
