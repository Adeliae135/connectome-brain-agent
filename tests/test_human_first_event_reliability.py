"""Synthetic fixtures only; never load data or fit a model."""
from copy import deepcopy
from fractions import Fraction
import json
import unittest

from data.empirical.human_patchseq import first_event_forecast as f
from data.empirical.human_patchseq import first_event_reliability as r


def distribution(p):
    return f.Distribution(((1000.0, p),) if p else (), 1.0-p)


def forecast(p, *, dense=True):
    return {"status": "forecast", "dense_near_onset_training_bracket": dense,
            "forecasts": {method: distribution(p) for method in r.METHODS}}


def cell(records):
    predictions, observations = {}, []
    for i, (level, p, fired, dense) in enumerate(records):
        predictions[i] = level, forecast(p, dense=dense)
        observations.append(f.TrainingFirstEvent(level, i, 1000.0 if fired else None, 1000.0))
    return predictions, observations


class EndpointReliabilityTests(unittest.TestCase):
    def test_unequal_repeats_equal_cells_and_levels(self):
        a = cell([(1000,.25,True,True), (2000,.75,False,True),
                  (2000,.75,True,True), (2000,.75,False,True)])
        b = cell([(1000,1.,True,True),(1000,1.,False,True)])
        records = {"private-A": a, "private-B": b}
        original = deepcopy(records)
        out = r.endpoint_reliability(tuple(records), records)
        self.assertEqual(records, original)
        self.assertNotIn("private-", json.dumps(out))
        for scope in r.SCOPES:
            report = out["scopes"][scope]
            self.assertEqual((report["scorable_files"], report["scored_levels"], report["scored_sweeps"]), (2,3,6))
            self.assertTrue(report["limited_coverage"])
            for method in r.METHODS:
                m = report["methods"][method]
                self.assertAlmostEqual(m["endpoint_brier"], float(Fraction(47,96)))
                bins = m["bins"]
                self.assertEqual((bins[1]["sweep_count"], bins[1]["cell_level_count"], bins[1]["cell_count"]), (1,1,1))
                self.assertAlmostEqual(bins[1]["weight"], .25)
                self.assertEqual(bins[1]["mean_predicted_probability"], .25)
                self.assertEqual(bins[1]["observed_event_fraction"], 1.)
                self.assertEqual((bins[3]["sweep_count"],bins[3]["cell_level_count"],bins[3]["cell_count"]),(5,2,2))
                self.assertAlmostEqual(bins[3]["weight"], .75)
                self.assertAlmostEqual(bins[3]["mean_predicted_probability"], 11/12)
                self.assertAlmostEqual(bins[3]["observed_event_fraction"], 4/9)
                for i in (0,2):
                    self.assertEqual(bins[i]["sweep_count"], 0)
                    self.assertEqual(bins[i]["weight"], 0.)
                    self.assertIsNone(bins[i]["mean_predicted_probability"])
                    self.assertIsNone(bins[i]["observed_event_fraction"])

    def test_exact_boundaries_and_endpoint(self):
        data = {"a": cell([(1000,0.,False,True),(1000,.25,True,True),
                          (1000,.5,True,True),(1000,.75,False,True),(1000,1.,True,True)])}
        out = r.endpoint_reliability(data, data)
        b = out["scopes"]["all_bracketed"]["methods"]["deterministic_adex"]["bins"]
        self.assertEqual([x["sweep_count"] for x in b], [1,1,1,2])
        self.assertEqual([x["upper_inclusive"] for x in b], [False,False,False,True])
        self.assertEqual(b[0]["observed_event_fraction"], 0.)
        self.assertEqual(b[1]["observed_event_fraction"], 1.)

    def test_scope_abstention_and_ineligible_all_kept(self):
        p, o = cell([(1000,.5,True,True),(2000,.25,False,False)])
        p[2] = 3000, {"status": "out_of_bracket", "forecasts": {}}
        o.append(f.TrainingFirstEvent(3000,2,None,1000))
        data = {"a": (p,o), "b": None}
        out = r.endpoint_reliability(data, data)
        self.assertEqual(out["pinned_files"], 2)
        self.assertEqual(out["qc_or_identity_ineligible_files"], 1)
        self.assertEqual(out["heldout_sweeps_in_eligible_files"], 3)
        self.assertEqual(out["out_of_bracket_sweeps"], 1)
        self.assertEqual(out["scopes"]["all_bracketed"]["scored_sweeps"], 2)
        self.assertEqual(out["scopes"]["dense_near_onset"]["scored_sweeps"], 1)
        self.assertTrue(out["scopes"]["dense_near_onset"]["limited_coverage"])
        p = {0: (1000,{"status":"out_of_bracket","forecasts":{}})}
        out = r.endpoint_reliability(["a"], {"a": (p,[f.TrainingFirstEvent(1000,0,None,1000)])})
        self.assertEqual(out["scopes"]["all_bracketed"]["files_without_scored_scope"], 1)
        self.assertIsNone(out["scopes"]["all_bracketed"]["methods"]["deterministic_adex"]["endpoint_brier"])

    def test_all_silent_and_all_firing_are_descriptive(self):
        for fired in (True,False):
            data = {str(i):cell([(1000,.5,fired,True)]) for i in range(3)}
            m = r.endpoint_reliability(data,data)["scopes"]["all_bracketed"]
            self.assertTrue(m["limited_coverage"])
            self.assertNotIn("decision", m)
            self.assertEqual(m["event_contributing_files"], 3 if fired else 0)
            self.assertEqual(m["silent_contributing_files"], 0 if fired else 3)

    def test_reject_wrong_or_incomplete_observations(self):
        p,o = cell([(1000,.5,True,True)])
        for rows in ([], o+o, [f.TrainingFirstEvent(2000,0,None,1000)],
                     [f.TrainingFirstEvent(1000,0,None,999.9)],
                     [f.TrainingFirstEvent(1000,0,float("inf"),1000)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                r.endpoint_reliability(["a"], {"a":(p,rows)})
        for ids in ([], ["a","a"], ["a","b"]):
            with self.assertRaises(ValueError):
                r.endpoint_reliability(ids,{"a":(p,o)})

    def test_reject_invalid_forecast_records(self):
        p,o = cell([(1000,.5,True,True)])
        bad = deepcopy(p)
        bad[0][1]["forecasts"].pop(r.METHODS[0])
        with self.assertRaises(ValueError):
            r.endpoint_reliability(["a"], {"a":(bad,o)})
        for status,dense in (("unknown",True),("forecast",1),("out_of_bracket",True)):
            bad = deepcopy(p)
            bad[0][1]["status"] = status
            bad[0][1]["dense_near_onset_training_bracket"] = dense
            with self.assertRaises(ValueError):
                r.endpoint_reliability(["a"], {"a":(bad,o)})

    def test_order_invariance_and_original_pairing(self):
        a=cell([(1000,.25,True,True),(2000,.75,False,False),(2000,.5,True,False)])
        b=cell([(1000,.75,False,True),(1000,1.,True,True)])
        data = {"a":a,"b":b}
        reverse={name:(dict(reversed(tuple(p.items()))),list(reversed(o))) for name,(p,o) in reversed(tuple(data.items()))}
        left=r.endpoint_reliability(data,data)
        right=r.endpoint_reliability(reverse,reverse)
        self.assertEqual(left,right)
    def test_methods_are_not_pooled(self):
        p, o = cell([(1000, .5, True, True)])
        p[0][1]["forecasts"] = {
            r.METHODS[0]: distribution(0.),
            r.METHODS[1]: distribution(.25),
            r.METHODS[2]: distribution(1.),
        }
        data = {"a": (p,o)}
        methods = r.endpoint_reliability(data,data)["scopes"]["all_bracketed"]["methods"]
        self.assertEqual([methods[m]["endpoint_brier"] for m in r.METHODS], [1., .5625, 0.])
        self.assertEqual([next(i for i,b in enumerate(methods[m]["bins"]) if b["sweep_count"])
                          for m in r.METHODS], [0,1,3])
