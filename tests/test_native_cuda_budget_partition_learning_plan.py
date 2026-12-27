"""Evidence gates for the isolated native budget-partition; no hardware claims from fixtures."""
import copy
from pathlib import Path
import unittest

from evaluation.native_cuda_budget_long_plan import admission
from evaluation.native_cuda_budget_partition_learning_builder import git_blob
from evaluation.native_cuda_budget_partition_learning_plan import (
    SPEC, KINDS, SOURCE_BLOBS, MODULES, timing_summary, validate_report, partition_admission,
)


def fixture():
    plan=dict(native_state_elements=3473408,native_state_limit=10000000,state_allowed=True,
              host_estimate_bytes=3892314112,device_estimate_bytes=3556769792)
    p=admission(SPEC,plan,11811897344,15527116800,15637086208)
    v=dict(compared_spike_positions=67108864,compared_analog_positions=268435456,
           native_chunks=2,reference_tiles=16,native_signed_outputs_and_checkpoint="passed",
           base_restore="passed",budget_partition_restore="passed",independent_reference="passed",
           candidate_reference_via_exact_native="passed",spike_mismatches=0,spikes=12,
           changed_batch_edges=11,checkpoint_tensor_bytes=100,
           max_native_pair_trace_bytes=1140850688,max_native_reference_trace_bytes=641728512,
           max_abs_trace_errors=dict(voltage_mV=0.,adaptation_pA=0.,excitatory_current_pA=0.,inhibitory_current_pA=0.))
    d=dict(kind="native_cuda_budget_partition_learning_long_v1",status="complete",condition=SPEC,
           source_blobs=SOURCE_BLOBS,native_modules=MODULES,profile_requested=False,deadline_seconds=900,
           environment=dict(device_type="cuda",cuda_available=True,cuda_device_name="fixture-only"),
           preflight=p,validation=v,partition_admission=partition_admission(p),logical_rewarded_budget_rows=dict(inhibitory=200000,excitatory=848576,rewarded_steps=128,first_pass_each=1048576,base_second_pass_each=1048576,candidate_second_pass_each=848576,logical_second_pass_visits_avoided=25600000),
           threshold={k:dict(spikes=1,spike_mismatches=0,checkpoint="passed") for k in KINDS},
           native_calls={k:dict(steps=5120,chunks=10,last_dispatches=2112,host_calls=1) for k in KINDS},
           sample_orders=[list(KINDS if i%2==0 else KINDS[::-1]) for i in range(5)],
           samples_seconds=dict(base=[2.]*5,budget_partition=[1.8]*5))
    d.update(timing_summary(d["samples_seconds"]))
    return d


class TestIsolatedBudgetPartitionPlan(unittest.TestCase):
    def test_exact_pins(self):
        root=Path(__file__).resolve().parents[1]/"evaluation"
        self.assertEqual({p:git_blob(root/p) for p in SOURCE_BLOBS},SOURCE_BLOBS)

    def test_complete_fixture_and_independence_gates(self):
        self.assertTrue(validate_report(fixture()))
        for field,replacement in (("status","in_progress"),("profile_requested",True),
                                  ("deadline_seconds",901),("screen_qualified",False)):
            d=fixture();d[field]=replacement
            with self.assertRaises(ValueError):validate_report(d)
        for field,key,replacement in (("native_modules","budget_partition","connectome_native_cuda_learning_chunk_v1_active_budget_identity"),
                                      ("source_blobs","native_cuda_learning_chunk.py","tampered"),
                                      ("preflight","cuda_free_bytes",1),
                                      ("validation","budget_partition_restore","failed"),
                                      ("validation","spike_mismatches",1),
                                      ("logical_rewarded_budget_rows","candidate_second_pass_each",10),
                                      ("partition_admission","allowed",False)):
            d=copy.deepcopy(fixture());d[field][key]=replacement
            with self.assertRaises(ValueError):validate_report(d)

    def test_timing_refuses_synthetic_noisy_or_partial_claim(self):
        # Timings are artificial regression inputs, not a CUDA result.
        self.assertTrue(timing_summary(dict(base=[1.]*5,budget_partition=[.9]*5))["screen_qualified"])
        self.assertFalse(timing_summary(dict(base=[1.]*5,budget_partition=[.99]*5))["screen_qualified"])
        self.assertFalse(timing_summary(dict(base=[1.]*5,budget_partition=[.9,.9,.9,1.1,1.1]))["screen_qualified"])
        for invalid in ([.9]*4,[0.]*5,[float("nan")]*5,[True]*5):
            with self.assertRaises(ValueError):
                timing_summary(dict(base=[1.]*5,budget_partition=invalid))


if __name__=="__main__":
    unittest.main()
