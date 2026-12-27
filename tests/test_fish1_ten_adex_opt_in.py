"""Small synthetic CI adapter contract; never uses or publishes Fish1 edges."""
import unittest

from scripts import fish1_ten_adex_opt_in as a
from scripts import fish1_ten_recurrent_reference as s


class TestTenAdexOptInSynthetic(unittest.TestCase):
    def test_exact_model_edge_mapping_and_provenance(self):
        import torch
        g=s.Graph(3,((0,1,7),(0,2,9),(1,2,4),(2,0,5)))
        p=a.configuration(g,1,"unrelated-synthetic-fixture")
        n=a.configuration(g,-1,"unrelated-synthetic-fixture")
        self.assertEqual(p.connectivity.pre_indices.tolist(),[0,0,1,2])
        self.assertEqual(p.connectivity.post_indices.tolist(),[1,2,2,0])
        self.assertEqual(p.connectivity.weights_nS.tolist(),[2.0]*4)
        self.assertEqual(n.connectivity.weights_nS.tolist(),[2.0]*4)
        self.assertEqual(p.connectivity.is_inhibitory.tolist(),[False]*4)
        self.assertEqual(n.connectivity.is_inhibitory.tolist(),[True]*4)
        self.assertEqual(p.delay_steps,(1,)*4)
        self.assertEqual(p.connectivity.dtype,torch.float64)
        self.assertNotEqual(p.fingerprint(),n.fingerprint())
        alternative=s.Graph(3,((0,1,70),(0,2,90),(1,2,40),(2,0,50)))
        other=a.configuration(alternative,1,"unrelated-synthetic-fixture")
        self.assertTrue(torch.equal(p.connectivity.weights_nS,other.connectivity.weights_nS))
        self.assertNotEqual(p.provenance_fingerprint,other.provenance_fingerprint)
        self.assertIsNone(p.plasticity_parameters)

    def test_synthetic_cpu_reference_dense_sparse_restore_and_controls(self):
        import torch
        g=s.Graph(3,((0,1,7),(0,2,9),(1,2,4),(2,0,5)))
        old=torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            results=a.probe_all(g,"unrelated-synthetic-fixture")
        finally:
            torch.set_num_threads(old)
        self.assertEqual(set(results),{"selected","feedback_cut_dag","disconnected"})
        for name, scenarios in results.items():
            self.assertEqual(set(scenarios),{"all_positive_modeled","all_negative_modeled"})
            for r in scenarios.values():
                self.assertIs(r["actual_engine_executed"],True)
                self.assertEqual(r["vertices"],3)
                self.assertEqual(r["pulsed_batches"],3)
                self.assertEqual(r["silent_batches"],1)
                self.assertEqual(r["initial_pulse_spikes"],3)
                self.assertEqual(r["exact_full_trace_tensor_checks"],30)
                self.assertEqual(r["section_restore_cross_mode_checks"],4)
                self.assertIs(r["delayed_current_nonzero"],name!="disconnected")
                self.assertIs(r["physiological_validation"],False)
                self.assertIs(r["runtime_changed"],False)
