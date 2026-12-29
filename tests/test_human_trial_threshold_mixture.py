"""Fabricated mechanism controls only. Pinned reference functions never read data."""
import ast
from dataclasses import dataclass, field, replace
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from data.empirical.human_patchseq import trial_threshold_mixture as m


ACTIVE = "data/empirical/human_patchseq/additional_active.py"
ANCHOR = "scripts/human_multiprotocol_anchor_diagnostic.py"
ATP = "bb6b15afc97e8516ae1d06f8b1acd501cce7a962"
ANP = "17e6875d37fb41af3b078994a8342aac9563f9e6"
CELL = m.Cell((50., 3., -65.), (-50., 2., -65., 2., 100., 20.), -65., 0.)


def source_bytes(path):
    return (Path(__file__).resolve().parents[1] / path).read_bytes()


def reference_functions(path, pin, funcs, assignments, env):
    b = source_bytes(path)
    wire = b"blob " + str(len(b)).encode() + b"\0" + b
    if hashlib.sha1(wire).hexdigest() != pin:
        raise AssertionError("reference source changed: " + path)
    tree = ast.parse(b.decode("utf-8"))
    tree.body = [node for node in tree.body if
                 isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in funcs
                 or isinstance(node, ast.Assign) and len(node.targets) == 1 and
                 isinstance(node.targets[0], ast.Name) and node.targets[0].id in assignments]
    exec(compile(tree, path, "exec"), env)
    if not (set(funcs) | set(assignments)) <= env.keys():
        raise AssertionError("reference missing a symbol")
    return SimpleNamespace(**env)


def frozen_fixture():
    cmd = m.Command((75.,)*1500 + (0.,)*700 + (120.,)*1600
                    + (0.,)*800 + (95.,)*1300, .1,
                    ((0,7500), (11000,19000), (23000,29500)))
    bank = m.forecast_bank(CELL, cmd)
    return cmd, bank


class TrialThreshold(unittest.TestCase):
    def test_fabricated_spread_and_null_fits(self):
        cmd, bank = frozen_fixture()
        p, q = bank[1.]
        self.assertNotEqual(p, q)
        x = m.fit_train(CELL, cmd, (p,q,p,q), role="TRAIN")
        self.assertEqual(x["scale_mV"], 1.)
        self.assertLess(x["mean_joint_scores"][1.], x["mean_joint_scores"][0.])
        y = m.fit_train(CELL, cmd, bank[0.]*4, role="TRAIN")
        self.assertEqual(y["scale_mV"], 0.)
        self.assertEqual(y["mean_joint_scores"][0.], 0.)

    def test_fold_does_not_select_on_scored_repeat(self):
        cmd, bank = frozen_fixture()
        p, q = bank[1.]
        rows = (p,q,p,q)
        baseline = m.fit_train(CELL, cmd, rows, role="TRAIN")
        alternate = m.fit_train(CELL, cmd, (bank[2.][0], *rows[1:]), role="TRAIN")
        self.assertEqual(baseline["train_folds"][0]["scale_mV"],
                         alternate["train_folds"][0]["scale_mV"])
        horizons = (150.,160.,130.)
        self.assertEqual(baseline["train_folds"][0]["empirical"],
                         m.energy_score(rows[1:], p, horizons))

    def test_all_silent_exact_tie(self):
        cmd = m.Command((0.,)*50, .1, ((0,250),))
        silent = (m.Endpoint(0,None),)
        r = m.fit_train(CELL, cmd, (silent,)*4, role="TRAIN")
        self.assertEqual(r["scale_mV"], 0.)
        self.assertEqual(set(r["mean_joint_scores"].values()), {0.})

    def test_joint_score_sees_correlated_path(self):
        s,f = m.Endpoint(0,None),m.Endpoint(1,0.)
        actual = ((s,s),(f,f))
        independent = ((s,s),(f,s),(s,f),(f,f))
        def risk(law):
            return sum(m.energy_score(law,y,(10.,10.)) for y in actual) / 2
        self.assertLess(risk(actual), risk(independent))
        self.assertGreater(m.energy_score(((s,),),(f,),(10.,)), 0.)

    def test_native_half_open_boundaries_and_gap(self):
        cell = m.Cell((1.,.1,-65.), (-50.,2.,-65.,0.,100.,0.), -65.,0.)
        # Exact t=.1 belongs to the second window [0.1,0.3). t=.5 at
        # the final stop is excluded. Do not use the preceding delivery bin.
        cmd = m.Command((5000.,)*5, .1, ((0,5),(5,15),(20,25)))
        self.assertEqual(m.forecast_bank(cell,cmd)[0.][0],
                         (m.Endpoint(0,None),m.Endpoint(2,0.),m.Endpoint(1,0.)))

    def test_native_reference_grid_and_clock_rounding(self):
        # Absolute floating comparisons must match the original summary,
        # even when nominally equal coarse and native clocks differ by a ULP.
        cell = m.Cell((1.,.1,-65.), (-50.,2.,-65.,0.,100.,0.), -65.,0.)
        for dt,n in ((.1,100),(.02,500)):
            t = (np.arange(n)+1)*dt
            windows = ((10,15),(15,30),(30,494))
            cmd = m.Command((5000.,)*n, dt, windows)
            paths = m.forecast_bank(cell,cmd)
            for s, branches in paths.items():
                for branch in branches:
                    for out,(a,b) in zip(branch,windows):
                        ev=t[(t>=a*.02)&(t<b*.02)]-a*.02
                        self.assertEqual(out.count,len(ev))
                        self.assertEqual(out.first_ms,None if not len(ev) else float(ev[0]))

    def test_audit_matches_ordinary_path_and_cannot_change_dynamics(self):
        cmd,bank = frozen_fixture()
        counts,previous = [], []
        def read(k,v,w,hit):
            if not previous:
                self.assertEqual((k,v,w,hit),(0,-65.,0.,False))
            else:
                self.assertEqual(k,previous[0]+1)
            previous[:] = [k]
            if hit: counts.append(k)
        self.assertEqual(m.audit_member(CELL,cmd,-1.,read),bank[1.][0])
        self.assertEqual(previous,[len(cmd.current_pA)])
        self.assertGreater(len(counts),0)
        with self.assertRaises(ValueError):
            m.audit_member(CELL,cmd,3.,read)

    def test_gaps_carry_hidden_current_and_spike_state(self):
        # Whole command starts with high drive vs otherwise-identical late probe.
        # Compare reported tail with a model started *at* the tail.
        command = (200.,)*1200 + (0.,)*20 + (100.,)*900
        tail = m.Command(command, .1, ((6100,10600),))
        reset_model = m.Command(command[1220:], .1, ((0,4500),))
        self.assertNotEqual(m.forecast_bank(CELL,tail)[0.],
                            m.forecast_bank(CELL,reset_model)[0.])

    def test_rejects_invalid_inputs(self):
        cmd, bank = frozen_fixture()
        s = (m.Endpoint(0,None),)*3
        for args in [(CELL, replace(cmd, native_windows=((2,20),(19,30)))),
                     (CELL, replace(cmd, current_pA=(float("nan"),))),
                     (CELL, replace(cmd, dt_ms=True)),
                     (replace(CELL, active=(-61.,*CELL.active[1:])), cmd),
                     (replace(CELL, w0_pA=float("inf")), cmd)]:
            with self.subTest(kind=str(args[0].active[0])), self.assertRaises(ValueError):
                m.forecast_bank(*args)
        for role in ("HOLD","unassigned"):
            with self.assertRaises(ValueError):
                m.fit_train(CELL,cmd,(s,)*4,role=role)
        for bad in [m.Endpoint(0,0.), m.Endpoint(1,None), m.Endpoint(1,10.), m.Endpoint(1,11.),
                    m.Endpoint(True,1.), m.Endpoint(-1,None)]:
            with self.assertRaises(ValueError):
                m.energy_score(((m.Endpoint(0,None),),),(bad,),(10.,))
        with self.assertRaises(ValueError):
            m.fit_train(CELL,cmd,(s,)*3,role="TRAIN")

    def test_pinned_square_null_and_nonzero_members(self):
        ref = reference_functions(ACTIVE, ATP, {"simulate"},
            {"NAMES","THRESHOLD_MV","N_STEPS","DT_MS","DURATION_MS","PASSIVE"},
            {"np":np,"_require":m.require})
        rows = [SimpleNamespace(holding_pA=0., level_key=i*1000, initial_mV=-65.)
                for i in (75,100,120)]
        params = np.asarray([(CELL.active[0]+d,*CELL.active[1:]) for d in (0.,-1.,1.)])
        counts, times, _, _, _ = ref.simulate(params,rows,passive=CELL.passive)
        for j, i in enumerate((75,100,120)):
            cmd = m.Command((float(i),)*10000, .1, ((0,50000),))
            bank = m.forecast_bank(CELL,cmd)
            actual = (bank[0.][0],*bank[1.])
            for k, path in enumerate(actual):
                self.assertEqual(path[0].count, counts[k,j])
                self.assertEqual(path[0].first_ms, None if np.isnan(times[k,j])
                                 else float(times[k,j]))

    def test_pinned_variable_command_first_event(self):
        known = reference_functions(ACTIVE, ATP, set(),
            {"NAMES","THRESHOLD_MV","DT_MS","LOW","HIGH"}, {"np":np})
        src = reference_functions(ANCHOR, ANP, {"require","Command",
            "first_event_bank"}, {"MAX_ENSEMBLE"}, {"np":np, "math":math,
            "model":known, "dataclass":dataclass,"field":field})
        cmd, _ = frozen_fixture()
        arr = np.asarray(cmd.current_pA)
        one = m.Command(cmd.current_pA,.1,((0,5*len(arr)),))
        ref = src.Command("ramp",.1,"synthetic-fixture",arr,arr,len(arr)*.1,
                          float(arr.sum()*.1),origin="synthetic")
        params = np.asarray([(CELL.active[0]+d,*CELL.active[1:])
                             for d in (0.,-1.,1.)])
        expected = src.first_event_bank(ref,params,passive=CELL.passive,
                                        initial_mV=CELL.v0_mV)
        bank = m.forecast_bank(CELL,one)
        for i, path in enumerate((bank[0.][0], *bank[1.])):
            self.assertEqual(path[0].first_ms,
                             None if np.isnan(expected[i]) else float(expected[i]))


if __name__ == "__main__":
    unittest.main()
