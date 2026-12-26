"""CPU-only bounded long-screen admission, report and optional count gates."""
import copy
import ast
from pathlib import Path
from types import SimpleNamespace
import hashlib
import unittest

from evaluation.native_cuda_budget_long_plan import (
    N65,N131,NAMES,FIELDS,TILE,GIB,REPEATS,WRAPPER_BLOB,BASE_NAME,IDENTITY_NAME,
    condition_spec,deadline_limit,admission,timing_summary,validate_report,wrapper_blob,
)


def old_plan(s):
    n,e,t,c=(s[k] for k in ("neurons","edges","steps","chunk"))
    count=3*e+5*n
    return {"native_state_elements":count,"native_state_limit":10000000,
            "state_allowed":count<=10000000,
            "host_estimate_bytes":n*t*12+n*c*17*4+e*256+512*1024**2,
            "device_estimate_bytes":n*t*8+n*c*17*4+e*192+512*1024**2}


def fixture(profile=False,neurons=N65,steps=1024,large=False):
    s=condition_spec(neurons,steps,large)
    n,e,t,c=(s[k] for k in ("neurons","edges","steps","chunk"))
    p=admission(s,old_plan(s),12*GIB,12*GIB,16*GIB)
    report={"kind":"native_cuda_budget_identity_long_v1","status":"complete","condition":s,
            "wrapper_blob":WRAPPER_BLOB,"native_modules":{"base":BASE_NAME,"identity":IDENTITY_NAME},
            "environment":{"device_type":"cuda","cuda_available":True},"deadline_seconds":deadline_limit(s),
            "preflight":p,"profile_requested":profile,
            "threshold":{k:{"spikes":1,"spike_mismatches":0,"checkpoint":"passed"} for k in NAMES},
            "validation":{"compared_spike_positions":n*t,"compared_analog_positions":4*n*t,
             "native_chunks":t//c,"reference_tiles":t//TILE,"native_signed_outputs_and_checkpoint":"passed",
             "base_restore":"passed","identity_restore":"passed","independent_reference":"passed",
             "candidate_reference_via_exact_native":"passed","spike_mismatches":0,"spikes":47,
             "changed_batch_edges":17,"checkpoint_tensor_bytes":128,
             "max_abs_trace_errors":dict.fromkeys(FIELDS,0.0),
             "max_native_pair_trace_bytes":2*n*c*17,"max_native_reference_trace_bytes":n*(c+TILE)*17},
            "native_calls":{k:{"steps":REPEATS*t,"chunks":REPEATS*(t//c),"last_dispatches":4*c+c//8,
                               "host_calls":1} for k in NAMES},
            "sample_orders":[list(NAMES if r%2==0 else NAMES[::-1]) for r in range(REPEATS)],
            "samples_seconds":{"base":[1.0]*REPEATS,"identity":[0.9]*REPEATS}}
    report.update(timing_summary(report["samples_seconds"],t))
    if profile:
        rows=[{"step":j,"identity_targets":n//2,"scaled_targets":n-n//2,
               "identity_edges":e//3,"scaled_edges":e-e//3} for j in range(5,t,8)]
        report["diagnostic_preflight"]=copy.deepcopy(p)
        report["budget_profile"]={"chunk_steps":32,"rewarded_steps":rows,
            "bitwise_full_output_and_checkpoint":"passed","checkpoint_restore":"passed",
            "long_partition_boundary_checkpoints":"passed",
            "identity_target_fraction":0.5,"identity_edge_fraction":(e//3)/e}
    return report


class BudgetLongPlanTests(unittest.TestCase):
    def test_only_one_bounded_scale_and_horizon(self):
        a=condition_spec()
        self.assertEqual((a["neurons"],a["steps"],a["chunk"],a["reference_tile"]),(N65,1024,512,64))
        self.assertEqual(condition_spec(N65,512)["chunk"],256)
        self.assertEqual(condition_spec(N131,512,True)["chunk"],256)
        for args in ((N131,1024,True),(N131,512,False),(N65,1024,True),
                     (262144,512,True),(N65,256,False),(True,512,False),(N65,512,1)):
            with self.assertRaises(ValueError):condition_spec(*args)
        self.assertEqual(deadline_limit(a),900)
        self.assertEqual(deadline_limit(condition_spec(N131,512,True)),600)
        for limit in (True,0,59,901):
            with self.assertRaises(ValueError):deadline_limit(a,limit)
        with self.assertRaises(ValueError):deadline_limit(condition_spec(N131,512,True),601)

    def test_free_bytes_and_existing_state_cap_never_relaxed(self):
        s=condition_spec()
        old=old_plan(s)
        p=admission(s,old,20*GIB,12*GIB,16*GIB)
        self.assertTrue(p["allowed"])
        self.assertGreater(p["host_required_bytes"],old["host_estimate_bytes"])
        self.assertGreater(p["cuda_required_bytes"],old["device_estimate_bytes"])
        self.assertFalse(admission(s,old,p["host_required_bytes"]-1,12*GIB,16*GIB)["allowed"])
        self.assertFalse(admission(s,old,20*GIB,p["cuda_required_bytes"]-1,16*GIB)["allowed"])
        self.assertTrue(admission(s,old,p["host_required_bytes"],p["cuda_required_bytes"],16*GIB)["allowed"])
        for bad in (dict(old,native_state_limit=10000001),dict(old,host_estimate_bytes=1),
                    dict(old,native_state_elements=0),dict(old,state_allowed=False)):
            with self.assertRaises(ValueError):admission(s,bad,20*GIB,12*GIB,16*GIB)
        q=condition_spec(N131,512,True)
        self.assertEqual(admission(q,old_plan(q),20*GIB,12*GIB,16*GIB)["additional_reserve"]["strict_headroom"],2*GIB)
        with self.assertRaises(ValueError):admission(s,old,12*GIB,17*GIB,16*GIB)

    def test_actual_wrapper_hash_algorithm(self):
        self.assertEqual(wrapper_blob(b"hello\n"),hashlib.sha1(b"blob 6\0hello\n").hexdigest())
        self.assertEqual(WRAPPER_BLOB,"230c1a831b5d4b47cf229a6de1998c5031e1eba5")

    def test_qualification_fails_on_noise_or_insufficient_gain(self):
        a=timing_summary({"base":[1]*5,"identity":[0.9]*5},1024)
        self.assertTrue(a["screen_qualified"])
        b=timing_summary({"base":[1]*5,"identity":[0.99]*5},1024)
        self.assertFalse(b["screen_qualified"])
        c=timing_summary({"base":[1]*5,"identity":[0.9,0.9,0.9,1.1,1.1]},1024)
        self.assertFalse(c["screen_qualified"])
        for bad in ([0.9]*4,[float("inf")]*5,[0]*5,[True]*5):
            with self.assertRaises(ValueError):timing_summary({"base":[1]*5,"identity":bad},1024)

    def test_completed_report_gates_and_refusal_tampering(self):
        for args in ((False,N65,1024,False),(True,N65,512,False),(False,N131,512,True)):
            self.assertTrue(validate_report(fixture(*args)))
        baseline=fixture()
        mutations=[
            lambda d:d.update(status="blocked_time_budget"),
            lambda d:d.update(wrapper_blob="0"*40),
            lambda d:d["native_modules"].update(identity=IDENTITY_NAME+"_emit_four_delay"),
            lambda d:d["validation"].update(compared_analog_positions=1),
            lambda d:d["validation"].update(reference_tiles=1),
            lambda d:d["validation"].update(identity_restore="failed"),
            lambda d:d["validation"].update(candidate_reference_via_exact_native="failed"),
            lambda d:d["validation"].update(changed_batch_edges=0),
            lambda d:d["native_calls"]["identity"].update(last_dispatches=1),
            lambda d:d["preflight"].update(cuda_free_bytes=1),
            lambda d:d.update(screen_qualified=False),
            lambda d:d.update(samples_seconds={"base":[1]*5,"identity":[0.1]*5}),
            lambda d:d["threshold"]["identity"].update(spike_mismatches=1),
        ]
        for mut in mutations:
            d=copy.deepcopy(baseline);mut(d)
            with self.assertRaises(ValueError):validate_report(d)

    def test_small_mock_only_one_chronological_reference_and_both_restores(self):
        # Exercise the actual validation control flow without Torch/GPU.
        # Mock outputs are not a biological or performance measurement.
        import numpy as np
        class A(np.ndarray):
            def __new__(cls,x):return np.asarray(x).view(cls)
            def numel(self):return self.size
            def abs(self):return np.abs(self)
            def count_nonzero(self):return np.count_nonzero(self)

        class State:
            def __init__(self,end,kind):
                self.end=end;self.kind=kind
                self.plasticity=SimpleNamespace(weights_nS=A([[end/10,2.0]]))
            def to_sections(self,cfg):
                return {"logical_step":self.end,"weights":self.plasticity.weights_nS.tolist()}

        def exact(a,b):
            if isinstance(a,dict):
                self.assertEqual(a,b)
            else:
                np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(np.signbit(a),np.signbit(b))

        def close(a,b,rtol,atol):np.testing.assert_allclose(a,b,rtol=rtol,atol=atol)

        restores=[];calls={"base":[],"identity":[],"reference":[]}
        def restore(state,sections,cfg,end):
            self.assertEqual(state.to_sections(cfg),sections)
            restores.append((state.kind,end))
            return State(end,state.kind)

        class Circuit:
            def __init__(self,kind,corrupt=False):self.kind=kind;self.corrupt=corrupt
            def simulate(self,current,*,initial_state,modulator):
                start,end=current[0],current[-1]+1
                calls[self.kind].append((None if initial_state is None else initial_state.end,start,end))
                self_kind=self.kind
                if initial_state is not None:
                    if (initial_state.kind,initial_state.end)!=(self_kind,start):
                        raise AssertionError("cross-circuit/leaking state")
                elif start:
                    raise AssertionError("reference restarted")
                x=A(np.asarray(current,dtype=np.float32)[:,None,None]+np.arange(3,dtype=np.float32)[None,None,:])
                spike=A(x%2==0)
                trace=SimpleNamespace(**{k:A(x.copy()) for k in FIELDS},spikes=spike,final_state=State(end,self_kind))
                if self.corrupt:
                    if self.kind=="identity":trace.voltage_mV[0,0,0]+=1
                    if self.kind=="reference":trace.spikes[0,0,0]=not trace.spikes[0,0,0]
                return trace

        cfg=SimpleNamespace(connectivity=SimpleNamespace(weights_nS=A([[0.,2.]]),
                is_inhibitory=np.asarray([False,True])))
        reference=Circuit("reference")
        ns={"FIELDS":FIELDS,"ALL_FIELDS":(*FIELDS,"spikes"),"TILE":2,
            "assert_exact_sections":exact,"_assert_sections":lambda a,b,**_:exact(a,b),
            "cpu_sections":copy.deepcopy,"_tensor_bytes":lambda _:8,
            "trace_bytes":lambda t:t.spikes.numel()*17,"_ref":lambda _:reference.simulate,
            "exact_restore":restore,"torch":SimpleNamespace(
                testing=SimpleNamespace(assert_close=close),equal=np.array_equal,any=np.any)}
        source=Path(__file__).resolve().parents[1]/"evaluation/native_cuda_budget_long_benchmark.py"
        tree=ast.parse(source.read_text())
        fun=[node for node in tree.body if isinstance(node,ast.FunctionDef)
             and node.name in ("equal_outputs","validate_trajectory")]
        exec(compile(ast.Module(body=fun,type_ignores=[]),"checked-long-validation-flow","exec"),ns)
        run=ns["validate_trajectory"]
        report={"profile_requested":True}
        args=(cfg,list(range(8)),list(range(8)),{"base":Circuit("base"),"identity":Circuit("identity")},
              {"neurons":3,"steps":8,"chunk":4},SimpleNamespace(check=lambda _:None),report,lambda:None)
        result,boundaries=run(*args)
        self.assertEqual(calls["base"],[(None,0,4),(4,4,8)])
        self.assertEqual(calls["identity"],calls["base"])
        self.assertEqual(calls["reference"],[(None,0,2),(2,2,4),(4,4,6),(6,6,8)])
        self.assertEqual(restores,[("base",4),("identity",4)])
        self.assertEqual(set(boundaries),{4,8})
        self.assertEqual(result["compared_spike_positions"],24)
        self.assertEqual(result["compared_analog_positions"],96)
        self.assertEqual(result["reference_tiles"],4)
        self.assertEqual(result["max_native_pair_trace_bytes"],2*3*4*17)
        self.assertEqual(result["changed_batch_edges"],1)
        # Independent reference and native-vs-native mismatches each fail.
        bad=list(args);bad[3]={"base":Circuit("base"),"identity":Circuit("identity",True)}
        with self.assertRaises(AssertionError):run(*bad)
        reference.corrupt=True
        with self.assertRaises(AssertionError):run(*args)

    def test_optional_profile_fractions_long_partition_and_admission(self):
        a=fixture(True);self.assertTrue(validate_report(a))
        for mut in (lambda d:d["budget_profile"]["rewarded_steps"].pop(),
                    lambda d:d["budget_profile"]["rewarded_steps"][0].update(identity_edges=0),
                    lambda d:d["budget_profile"].update(identity_target_fraction=1.0),
                    lambda d:d["budget_profile"].update(long_partition_boundary_checkpoints="failed"),
                    lambda d:d["diagnostic_preflight"].update(allowed=False)):
            d=copy.deepcopy(a);mut(d)
            with self.assertRaises(ValueError):validate_report(d)


if __name__=="__main__":
    unittest.main()
