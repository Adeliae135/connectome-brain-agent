import copy,hashlib,importlib.util,json,pathlib,unittest
R=pathlib.Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('archive_guard',R/'scripts'/'validate_training_only_negative_archive.py');g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
RECEIPT=R/'data'/'empirical'/'human_patchseq'/'human_noise_training_negative_aggregate.json'
origin=json.loads(RECEIPT.read_text(encoding='utf-8'))
class Guard(unittest.TestCase):
    def changed(self,path,value):
        v=copy.deepcopy(origin);target=v
        for key in path[:-1]:target=target[key]
        target[path[-1]]=value;return v
    def test_canonical(self):self.assertTrue(g.validate(origin))
    def test_exact_historical_aggregate_bytes(self):
        self.assertEqual(len(RECEIPT.read_bytes()),7042)
        self.assertEqual(hashlib.sha256(RECEIPT.read_bytes()).hexdigest(),
                         "07f3b6c4a07a24a58e1d945e0be2647f47f858fa82744a9895282c412622ab8e")
    def test_computed_contradiction(self):
        f=g.compute_epoch_feasibility([9,10,13,14])
        self.assertEqual(f['intervals'],[[7,11],[8,12],[11,15],[12,16]])
        self.assertFalse(f['intersection_exists'])
        self.assertEqual(f['max_count_pass'],3)
        self.assertEqual(f['max_joint_presence_count_pass'],3)
        f2=g.compute_epoch_feasibility([0,0,2,3])
        self.assertEqual(f2['max_presence_pass'],2)
        self.assertEqual(f2['max_joint_presence_count_pass'],2)
    def test_altered_synthetic_profiles_no_false_impossibility(self):
        f=g.compute_epoch_feasibility([10,10,10,10])
        self.assertTrue(f['intersection_exists']);self.assertEqual(f['max_joint_presence_count_pass'],4)
        f2=g.compute_epoch_feasibility([0,0,1,1])
        self.assertTrue(f2['intersection_exists'])
        self.assertEqual(f2['max_count_pass'],4)
        self.assertEqual(f2['max_joint_presence_count_pass'],2)
        # rational 20% boundary at multiples of five
        self.assertEqual(g.compute_epoch_feasibility([15])['intervals'],[[12,18]])
    def test_holdout_access(self):
        with self.assertRaises(ValueError):g.validate(self.changed(['actual_training','holdout_values_read'],1))
    def test_candidate_scope(self):
        with self.assertRaises(ValueError):g.validate(self.changed(['candidate_selection','full_strict_waveform_voltage_screened_candidates'],37))
    def test_private_identifier(self):
        with self.assertRaises(ValueError):g.validate(self.changed(['actual_training','source_id'],'specimen'))
    def test_impossible_gate_misrepresentation(self):
        with self.assertRaises(ValueError):g.validate(self.changed(['failure_analysis','epoch3_count_intersection_exists'],True))
    def test_false_biological_validation(self):
        with self.assertRaises(ValueError):g.validate(self.changed(['claims','biological_validation'],True))
    def test_inaccurate_negative(self):
        with self.assertRaises(ValueError):g.validate(self.changed(['model_aggregates','selected_objective_candidate','strict_pass'],12))
    def test_resource_overrun(self):
        with self.assertRaises(ValueError):g.validate(self.changed(['resource_limits','peak_rss_KiB'],131073))
if __name__=='__main__':unittest.main(verbosity=2)
