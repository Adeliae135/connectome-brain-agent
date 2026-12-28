import unittest
import numpy as np
from data.empirical.human_patchseq import additional_active as legacy
from scripts import human_supra_joint_training_diagnostic as joint

V=np.full(legacy.N_STEPS,-65.)
def score(actual,pred,level=100000,observed=V,predicted=V,**kw):
    args={"level_key":level,"role":"train","origin":"synthetic"};args.update(kw)
    return joint.synthetic_trial_score(actual,pred,observed,predicted,**args)
class JointTrainingTests(unittest.TestCase):
    def test_equal_count_shifted_timing_fails(self):
        good=score([10.,30.],[10.,30.]).score
        bad=score([10.,30.],[40.,60.]).score
        self.assertEqual(good["objective"],0.)
        self.assertEqual(bad["terms"]["normalized_count"],0.)
        self.assertEqual(bad["event_f1_5ms"],0.)
        self.assertGreater(bad["objective"],0.)
        self.assertFalse(bad["joint_training_checks"])
    def test_silence_and_count_presence_guard(self):
        silent=score([],[]).score
        under=score([10.],[]).score
        extra=score([],[10.]).score
        self.assertEqual(silent["objective"],0.)
        self.assertFalse(under["presence_ok"] or extra["presence_ok"])
        self.assertEqual(under["terms"]["first_term"],10.)
        self.assertEqual(extra["terms"]["first_term"],10.)
    def test_observed_only_mask_does_not_hide_predicted_spikes(self):
        changed=V.copy();changed[500:550]=20.
        exact=score([10.],[10.]).score
        wrong=score([10.],[10.,50.],predicted=changed).score
        self.assertEqual(exact["coverage"],wrong["coverage"])
        self.assertGreater(wrong["subthreshold_rmse_mV"],0.)
        self.assertLess(wrong["event_f1_5ms"],1.)
        allup=np.full(V.shape,-10.)
        z=score([],[],observed=allup).score
        self.assertFalse(z["coverage_ok"] or z["joint_training_checks"])
        self.assertIsNone(z["objective"])
    def test_group_balance_nonvacuity_and_lock(self):
        rows=[score([],[],100000),score([10.],[10.],300000)]
        a=joint.summarize_candidate(rows,locked_train_levels=(100000,300000),
                                    locked_high_train_levels=(300000,))
        self.assertTrue(a["all_joint_training_checks"])
        self.assertFalse(a["original_validation_pass"])
        b=joint.summarize_candidate([rows[0]]*3+[rows[1]],locked_train_levels=(100000,300000),
                                    locked_high_train_levels=(300000,))
        self.assertEqual(a["group_balanced_objective"],b["group_balanced_objective"])
        z=joint.summarize_candidate([rows[0],score([],[],300000)],
                                    locked_train_levels=(100000,300000),locked_high_train_levels=(300000,))
        self.assertFalse(z["all_joint_training_checks"])
        with self.assertRaisesRegex(ValueError,"missing_locked_training_group"):
            joint.summarize_candidate([rows[0]],locked_train_levels=(100000,300000),
                                       locked_high_train_levels=(300000,))
    def test_real_holdout_invalid_axis_refused(self):
        for kw in ({"origin":"actual"},{"role":"heldout"}):
            with self.assertRaisesRegex(ValueError,"nontraining_or_real_source_not_qualified"):
                score([],[],**kw)
        with self.assertRaises(ValueError):score([float("nan")],[])
        with self.assertRaises(ValueError):score([0.],[])
        with self.assertRaises(ValueError):score([1000.],[])
        with self.assertRaises(ValueError):score([],[],observed=V[:-1])
    def test_fixed_bank_exact_original_seed_and_bounds(self):
        rng=np.random.default_rng(legacy.SEED)
        p=np.vstack([legacy.DEFAULT,rng.uniform(legacy.LOW,legacy.HIGH,
                  (legacy.SEARCH_COUNT,len(legacy.NAMES)))])
        np.testing.assert_array_equal(joint.fixed_global_bank(),p)
        center=p[12]
        noise=rng.uniform(-.15,.15,(legacy.REFINE_COUNT,len(legacy.NAMES)))*(legacy.HIGH-legacy.LOW)
        local=np.vstack([center,np.clip(center+noise,legacy.LOW+1e-8,legacy.HIGH-1e-8)])
        np.testing.assert_array_equal(joint.fixed_refine_bank(center),local)
    def test_coarse_and_final_guard_abstention(self):
        p=joint.fixed_global_bank();local=joint.fixed_refine_bank(p[2])
        base={"group_balanced_objective":2.,"count_presence_coverage_guard":False,
              "training_high_spiking":1,"training_silent":1,
              "all_joint_training_checks":False}
        m=[dict(base) for _ in p]
        self.assertIsNone(joint.coarse_center(p,m))
        m[2].update(count_presence_coverage_guard=True,group_balanced_objective=1.8)
        self.assertEqual(joint.coarse_center(p,m),2)
        allp=np.vstack([p,local]);allm=m+[dict(base) for _ in local]
        self.assertIsNone(joint.final_selection(allp,allm,2.)["index"])
        allm[2].update(all_joint_training_checks=True,group_balanced_objective=1.)
        self.assertIsNone(joint.final_selection(allp,allm,0.)["index"])
        self.assertEqual(joint.final_selection(allp,allm,2.)["index"],2)
        allp[2]=legacy.LOW
        self.assertIsNone(joint.final_selection(allp,allm,2.)["index"])
if __name__=="__main__":
    unittest.main()
