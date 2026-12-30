"""Pure standard-library tests for preregistration and static isolation.

The fabricated report below tests validation logic, not benchmark evidence.
No import of a CUDA/torch candidate or resource provisioning. The plan
itself uses only the standard library; a normal checkout's evaluation
package initializer imports torch through task_benchmark.
"""
import ast
import copy
import hashlib
import unittest
from pathlib import Path

from evaluation.native_cuda_budget_long_plan import admission
from evaluation.native_cuda_target_major_learning_plan import (
    SPEC,KINDS,MODULES,ADAPTERS,SOURCE_BLOBS,SOURCE_PIN_COMMIT,additional_admission,
    extra_reserve_bytes,worst_extra_reserve_bytes,timing_summary,validate_report,
)

ROOT = Path(__file__).resolve().parents[1]


def artificial_guard_fixture():
    n,t,c,e=(SPEC[k] for k in ("neurons","steps","chunk","edges"))
    old=dict(native_state_elements=3*e+5*n,native_state_limit=10000000,
             state_allowed=True,host_estimate_bytes=n*t*12+n*c*17*4+e*256+512*1024**2,
             device_estimate_bytes=n*t*8+n*c*17*4+e*192+512*1024**2)
    p=admission(SPEC,old,16*1024**3,16*1024**3,16*1024**3)
    slots=2*e
    worst=worst_extra_reserve_bytes(n,e)
    extra=extra_reserve_bytes(n,e,slots)
    def receipt(needed):
        return dict(host_available_bytes=16*1024**3,cuda_free_bytes=16*1024**3,
                    cuda_total_bytes=16*1024**3,additional_required_bytes=needed)
    r=dict(kind="native_cuda_target_major_learning_long_v1",status="complete",
           condition=SPEC,source_pin_commit=SOURCE_PIN_COMMIT,source_blobs=SOURCE_BLOBS,native_modules=MODULES,
           adapters=ADAPTERS,shared_native_binary=True,profile_requested=False,
           environment=dict(device_type="cuda",cuda_available=True,cuda_device_name="unit-test fixture"),
           deadline_seconds=900,preflight=p,private_layout_slots=slots,
           worst_extra_admission=additional_admission(p,n,e,32*e),
           actual_slot_admission=additional_admission(p,n,e,slots),
           construction_worst_admission=receipt(worst),construction_actual_admission=receipt(extra),
           locality_proxy=dict(canonical_equal=1,private_equal=e-n,adjacent_pairs=e-1),
           retained_private_tensors=dict(canonical_guard_bytes=10,private_bytes=20,private_guard_bytes=20),
           logical_boundary_reorder=dict(fp32_positions_per_chunk=6*e,fp32_read_write_payload_bytes=48*e,
                     bool_positions_per_chunk=2*e,bool_read_write_payload_bytes=4*e),
           validation=dict(compared_spike_positions=n*t,compared_analog_positions=4*n*t,
               native_chunks=2,reference_tiles=16,native_signed_outputs_and_checkpoint="passed",
               base_restore="passed",target_major_restore="passed",independent_reference="passed",
               candidate_reference_via_exact_native="passed",spike_mismatches=0,spikes=1,
               changed_batch_edges=1,checkpoint_tensor_bytes=1,
               max_native_pair_trace_bytes=2*n*c*17,max_native_reference_trace_bytes=n*(c+64)*17,
               max_abs_trace_errors=dict(voltage_mV=0.,adaptation_pA=0.,
                         excitatory_current_pA=0.,inhibitory_current_pA=0.)),
           threshold={k:dict(spikes=1,spike_mismatches=0,checkpoint="passed") for k in KINDS},
           native_calls={k:dict(steps=5*t,chunks=10,last_dispatches=4*c+c//8,host_calls=1) for k in KINDS},
           sample_orders=[list(KINDS if j%2==0 else KINDS[::-1]) for j in range(5)],
           samples_seconds=dict(base=[1.04]*5,target_major=[1.]*5))
    r.update(timing_summary(r["samples_seconds"]))
    return copy.deepcopy(r)


class PlanTests(unittest.TestCase):
    def test_nonqualified_even_with_five_wins_and_exact_receipts(self):
        r=artificial_guard_fixture()
        self.assertTrue(validate_report(r))
        self.assertFalse(r["screen_qualified"])
        self.assertEqual(sum(x>1 for x in r["paired_ratios"]),5)
        r["screen_qualified"]=True
        with self.assertRaises(ValueError):
            validate_report(r)

    def test_strict_paired_screen_and_finite(self):
        self.assertTrue(timing_summary(dict(base=[1.05]*4+[0.9],target_major=[1.]*5))["screen_qualified"])
        self.assertFalse(timing_summary(dict(base=[1.1]*3+[0.9]*2,target_major=[1.]*5))["screen_qualified"])
        for bad in (float("nan"),float("inf"),0,-1,True):
            with self.assertRaises(ValueError):
                timing_summary(dict(base=[1.]*4+[bad],target_major=[1.]*5))

    def test_reject_history_integrity_and_resource_mutations(self):
        for path,value in (
            (("shared_native_binary",),False), (("adapters","base"),"stacked"),
            (("source_pin_commit",),"0"*40),
            (("source_blobs","evaluation/native_cuda_scaled_shard.py"),"0"*40),
            (("validation","spike_mismatches"),1), (("validation","target_major_restore"),"failed"),
            (("preflight","original_plan","native_state_limit"),10000001),
            (("worst_extra_admission","allowed"),False),
            (("construction_actual_admission","cuda_free_bytes"),1),
            (("locality_proxy","private_equal"),1),
            (("native_calls","base","last_dispatches"),1),
            (("logical_boundary_reorder","fp32_read_write_payload_bytes"),1),
            (("native_modules","target_major"),"new_kernel"),
        ):
            with self.subTest(path=path):
                r=artificial_guard_fixture();loc=r
                for key in path[:-1]:
                    loc=loc[key]
                loc[path[-1]]=value
                with self.assertRaises(ValueError):
                    validate_report(r)

    def test_exact_checkout_dependency_pins(self):
        # Independently verify raw checkout source bytes, including the
        # actual imported compatibility aliases and reference validators.
        self.assertEqual(SOURCE_PIN_COMMIT,"f80da7119d4e30c9d3bc522e1e6ff789448a37d9")
        self.assertEqual(len(SOURCE_BLOBS),52)
        for path,expected in SOURCE_BLOBS.items():
            with self.subTest(path=path):
                p=ROOT/path
                self.assertTrue(p.is_file() and not p.is_symlink())
                raw=p.read_bytes()
                actual=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
                self.assertEqual(actual,expected)

    def test_static_candidate_never_builds_a_new_extension(self):
        for name in ("native_cuda_target_major_learning_layout.py",
                     "native_cuda_target_major_learning_circuit.py",
                     "native_cuda_target_major_learning_plan.py",
                     "native_cuda_target_major_learning_benchmark.py"):
            tree=ast.parse((ROOT/"evaluation"/name).read_text(encoding="utf8"))
            for node in ast.walk(tree):
                if isinstance(node,ast.Call):
                    fn=node.func
                    label=fn.id if isinstance(fn,ast.Name) else getattr(fn,"attr","")
                    self.assertNotIn(label,{"load_inline","compile","exec","eval","system","popen","subprocess"})
        circ=ast.parse((ROOT/"evaluation"/"native_cuda_target_major_learning_circuit.py").read_text())
        calls=[node for node in ast.walk(circ) if isinstance(node,ast.Call)
                and isinstance(node.func,ast.Attribute) and node.func.attr=="__init__"]
        self.assertEqual(len(calls),1)
        flags={k.arg:k.value.value for k in calls[0].keywords if isinstance(k.value,ast.Constant)}
        self.assertEqual(flags,dict(skip_inactive_projection=True,compact_indices=False,
                                    four_delay_projection=False,budget_identity=False,budget_identity_profile=False))


if __name__=="__main__":
    unittest.main()
