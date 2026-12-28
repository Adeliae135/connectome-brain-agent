import copy,hashlib,importlib.util,json,pathlib,unittest
R=pathlib.Path(__file__).resolve().parents[1]
P=R/'data'/'empirical'/'human_patchseq'/'native_stochastic_synthetic_numerics_qc.json'
spec=importlib.util.spec_from_file_location('guard',R/'scripts'/'validate_native_stochastic_synthetic_numerics.py');g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
a=json.loads(P.read_text(encoding='utf-8'))
class Historical(unittest.TestCase):
    def change(self,path,value):
        c=copy.deepcopy(a);q=c
        for k in path[:-1]:q=q[k]
        q[path[-1]]=value;return c
    def test_actual(self):self.assertTrue(g.validate(a))
    def test_exact_historical_bytes(self):
        self.assertEqual(len(P.read_bytes()),6431)
        self.assertEqual(hashlib.sha256(P.read_bytes()).hexdigest(),'ef2cb4fb1f8294efe53507c745ebbf81a57aa3e6828c70d560f84f7f77fb9600')
    def test_wrong_ratio(self):
        with self.assertRaises(ValueError):g.validate(self.change(['ratios','measured_end_to_end_wall_old_over_new'],3))
    def test_count_F1_recompute(self):
        with self.assertRaises(ValueError):g.validate(self.change(['richer_guard','path_aggregate_results',0,'event_f1_0_1ms'],.751))
        with self.assertRaises(ValueError):g.validate(self.change(['richer_guard','new_paired_pass'],8))
    def test_incorrect_path_failure_flags(self):
        with self.assertRaises(ValueError):g.validate(self.change(['richer_guard','path_aggregate_results',0,'failures'],[]))
    def test_misleading_speedup_and_time_grid(self):
        with self.assertRaises(ValueError):g.validate(self.change(['ratios','same_dt_kernel_speedup_claim'],True))
        with self.assertRaises(ValueError):g.validate(self.change(['new_native_compiled','primary_dt_ms'],.1))
    def test_resource_cap(self):
        with self.assertRaises(ValueError):g.validate(self.change(['new_native_compiled','peak_RSS_KiB'],131073))
    def test_no_source_or_holdout(self):
        with self.assertRaises(ValueError):g.validate(self.change(['claims','source_or_observed_waveform_values_read'],1))
        with self.assertRaises(ValueError):g.validate(self.change(['claims','source_identifier'],'private'))
    def test_no_false_qualification_or_promotion(self):
        with self.assertRaises(ValueError):g.validate(self.change(['claims','strict_numerical_qualification'],True))
        with self.assertRaises(ValueError):g.validate(self.change(['synthetic_selection','synthetic_candidate_selected'],True))
if __name__=='__main__':unittest.main(verbosity=2)
