"""Portable, fabricated-only convergence unit tests. No source downloads or reads."""

import io
import unittest
from unittest.mock import patch

from evaluation import hemibrain_convergence as ev


def roster_text(labels=None):
    if labels is None:
        labels = (["PAM-a"]*4 + ["PPL1-a"]*4 + ["KC-a", "KC-b", "MBON-a",
                                                 "", "pam-lowercase", "other"])
    return "bodyId,type,instance\n"+"".join(f"{i},{label},fixture\n"
                                           for i,label in enumerate(labels,1))


ROWS = [(1,12,2),(2,12,4),(3,12,1),(5,12,3),(6,12,5),
        (4,13,7),(7,14,8),(1,11,9),(8,9,10),(6,10,2),
        (9,12,1),(11,12,1),(13,14,2),(5,1,4),(2,8,1)]


def direction_text(rows):
    return "bodyId_pre,bodyId_post,weight\n"+"".join(f"{a},{b},{v}\n" for a,b,v in rows)


def run(rows=ROWS, roster=None, **overrides):
    args = dict(expected_vertices=14, expected_kc=2, expected_mbon=1,
                expected_directions=len(rows), expected_contacts=sum(row[2] for row in rows))
    args.update(overrides)
    return ev.convergence(io.StringIO(roster_text() if roster is None else roster),
                          io.StringIO(direction_text(rows)), **args)


class PortableConvergenceFixtures(unittest.TestCase):
    def test_counts_contact_multiplicity_and_exact_exclusion(self):
        r = run()
        self.assertEqual(r["roster"], {
            "all_vertices":14,"PAM_prefix":4,"PPL1_prefix":4,
            "excluded_KC_prefix":2,"excluded_MBON_prefix":1,
            "eligible_non_KC_MBON_targets":11,"other_non_KC_MBON":3})
        self.assertEqual(r["source_direction_rows"],15)
        self.assertEqual(r["source_contacts"],60)
        self.assertEqual(r["eligible_positive_directions"],9)
        self.assertEqual(r["strata"], {
            "PAM":{"eligible_pairs":5,"eligible_contacts":15,
                   "excluded_KC_MBON_pairs":1,"excluded_KC_MBON_contacts":9,
                   "distinct_source_vertices_with_eligible_support":4},
            "PPL1":{"eligible_pairs":4,"eligible_contacts":20,
                    "excluded_KC_MBON_pairs":2,"excluded_KC_MBON_contacts":12,
                    "distinct_source_vertices_with_eligible_support":3}})
        self.assertEqual(r["non_KC_MBON_targets"],{
            "PAM_only":2,"PPL1_only":2,"both":1,"neither_positive_observed":6})
        self.assertEqual(r["cross_class_source_pair_target_incidences"],6)
        self.assertEqual(r["common_targets_with_at_least_two_each"],1)
        self.assertEqual(r["independent_target_count_set_comparisons"],11)
        self.assertEqual(r["graph_parse_passes"],1)
        for n in ("source_provenance_verified","biological_validation","model_promotion",
                  "physiological_sign_or_weight_qualified","actual_biological_convergence_function_qualified"):
            self.assertIs(r[n],False)

    def test_empty_graph_retains_all_eligible_targets(self):
        r = run([])
        self.assertEqual(r["eligible_positive_directions"],0)
        self.assertEqual(r["non_KC_MBON_targets"],
                         {"PAM_only":0,"PPL1_only":0,"both":0,"neither_positive_observed":11})
        self.assertEqual(r["cross_class_source_pair_target_incidences"],0)
        self.assertEqual(r["common_targets_with_at_least_two_each"],0)

    def test_roster_gate_precedes_direction_iterator(self):
        def forbidden():
            raise AssertionError("direction rows must not be read after roster refusal")
            yield ""
        wrong = roster_text().replace("1,PAM-a", "1,pam-a")
        with self.assertRaisesRegex(ValueError,"source cohort"):
            ev.convergence(io.StringIO(wrong),forbidden(),
                expected_vertices=14,expected_kc=2,expected_mbon=1,
                expected_directions=0,expected_contacts=0)

    def test_malformed_rosters_refused(self):
        for text in (roster_text().replace("14,other", "13,other"),
                     roster_text().replace("1,PAM-a","01,PAM-a"),
                     roster_text().replace("bodyId,type","invalid,type"),
                     roster_text().replace("10,KC-b","10,unknown")):
            with self.subTest(text_kind=text.splitlines()[0]), self.assertRaises(ValueError):
                run(roster=text)

    def test_duplicate_eligible_and_bad_endpoints_refused(self):
        for pair in ((1,12,1),(1,1,1),(30,12,1),(1,30,1),("01",2,1),(1,2,0)):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                run(ROWS+[pair])

    def test_denominators_and_caps_refused(self):
        for kw in ({"expected_contacts":59},{"expected_contacts":61},{"expected_directions":14},
                   {"expected_vertices":25_001},{"expected_kc":-1},{"expected_contacts":True},
                   {"expected_directions":3_550_404}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                run(**kw)
        with patch.object(ev,"MAX_ELIGIBLE_DIRECTIONS",8):
            with self.assertRaisesRegex(ValueError,"direction cap"):
                run()

    def test_wall_deadline(self):
        for invalid in (0,-1,float("nan"),float("inf"),121):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                run(wall_seconds=invalid)
        with patch.object(ev.time,"monotonic",side_effect=[0.0,2.0]):
            with self.assertRaisesRegex(ValueError,"wall-time cap"):
                run(wall_seconds=1.0)


if __name__ == "__main__":
    unittest.main()
