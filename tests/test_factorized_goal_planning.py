"""Bounded fabricated planner mechanics; historical full screen retained separately."""
import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest
from evaluation import factorized_goal_planning as p

class GoalPlanningTests(unittest.TestCase):
    def test_planner_mechanics_and_task_manifest(self):
        self.assertTrue(p.selftest())
        tasks=p.taskset(p.TASK_SEEDS[0])
        self.assertEqual(len(tasks),184)
        self.assertEqual(len({x.tid for x in tasks}),184)
        self.assertEqual(len([x for x in tasks if x.family=='joint_dual_change']),48)
    def test_bad_receipt_refused_without_task_execution(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'bad.json';f.write_text('{}')
            with self.assertRaises(p.Refuse):p.run(f,'0'*64,'0'*64)
    def test_prior_synthetic_receipt_blob(self):
        root=Path(__file__).resolve().parents[1]
        rel='evaluation/results/factorized_predictive_recombination_v1.json'
        raw=(root/rel).read_bytes()
        if (root/'.git').exists():
            canonical=subprocess.check_output(['git','show','HEAD:'+rel],cwd=root)
            self.assertNotIn(b'\r',canonical)
            self.assertTrue(raw==canonical or raw==canonical.replace(b'\n',b'\r\n'))
        else:canonical=raw
        self.assertEqual(hashlib.sha256(canonical).hexdigest(),'c1e591d526f3cfda3cc32ca0599342b03ef04cc9d401cd37017cc208df5d97c8')
