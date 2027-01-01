"""Source-label-only fixture tests, with no empirical density payload."""

import unittest
from collections import Counter

from data import human_sensory_receptor_context as c


def describe(area, assay="AMPA", stratum="supragranular", **source):
    return c.describe_native_sensory_key(
        source_namespace=source.get("source_namespace", c.SOURCE_NAMESPACE),
        species=source.get("species", c.SOURCE_SPECIES),
        native_area=area, printed_assay=assay, printed_stratum=stratum,
    )


class NativeSensoryContextTests(unittest.TestCase):
    def test_scope_disjoint_and_complete(self):
        eligible = {tag.native_label for tag in c.NATIVE_SENSORY_AREAS}
        held = set(c.HELD_NATIVE_AREAS)
        self.assertEqual((len(eligible), len(held)), (17, 27))
        self.assertEqual(len(c.NATIVE_SENSORY_AREAS), len(eligible))
        self.assertEqual(len(c.HELD_NATIVE_AREAS), len(held))
        self.assertFalse(eligible & held)
        self.assertEqual(Counter(a.modality for a in c.NATIVE_SENSORY_AREAS),
                         {"visual": 9, "auditory": 2, "somatosensory": 6})
        self.assertEqual({a.native_label for a in c.NATIVE_SENSORY_AREAS
                          if a.tier == "primary_core"}, {"V1", "41", "3b"})

    def test_all_exact_keys_distinct_without_density(self):
        tags = [describe(a.native_label, r.exact_label, s.exact_label)
                for a in c.NATIVE_SENSORY_AREAS
                for r in c.NATIVE_ASSAYS for s in c.NATIVE_STRATA]
        self.assertEqual(len(set(tags)), 1020)
        self.assertEqual({tag.density_unit for tag in tags}, {"fmol/mg protein"})
        self.assertEqual(sum(tag.stratum.whole_depth_summary for tag in tags), 255)
        self.assertFalse(any(hasattr(tag, "density") or hasattr(tag, "weight")
                             or hasattr(tag, "synaptic_sign") for tag in tags))

    def test_exact_native_assays_are_distinct(self):
        a = describe("41", "GABAᴀ").assay
        bz = describe("41", "GABAᴀ/BZ").assay
        self.assertNotEqual(a, bz)
        self.assertEqual(a.transmitter_family, bz.transmitter_family)
        self.assertEqual(len({r.exact_label for r in c.NATIVE_ASSAYS}), 15)
        for alias in ("GABAA", "GABA_A", "GABA A/BZ", "kainate ", "M1", "5-HT1A"):
            with self.subTest(alias=alias), self.assertRaises(ValueError):
                describe("41", alias)

    def test_strata_are_not_interchangeable(self):
        self.assertEqual([s.layer_extent for s in c.NATIVE_STRATA],
                         ["I-III", "IV", "V-VI", "I-VI whole-depth summary"])
        self.assertNotEqual(describe("V1", stratum="all_layers").stratum,
                            describe("V1", stratum="granular").stratum)
        for alias in ("IV", "layer_4", "whole", "All_layers"):
            with self.subTest(alias=alias), self.assertRaises(ValueError):
                describe("V1", stratum=alias)

    def test_ambiguity_foreign_scope_and_held_areas_refused(self):
        for name in c.HELD_NATIVE_AREAS + ("A1", "S1", "V2", "BA17", "BA41",
                                             "v1", "V1_L", "rh.V1", "V1 "):
            with self.subTest(name=name), self.assertRaises(ValueError):
                describe(name)
        for foreign in ({"species": "mouse"}, {"species": "Human"},
                        {"source_namespace": "desikan-killiany"},
                        {"source_namespace": "MICrONS"}):
            with self.subTest(foreign=foreign), self.assertRaises(ValueError):
                describe("V1", **foreign)

    def test_nonbuiltin_strings_refused_before_comparison(self):
        class MaliciousLabel(str):
            def __eq__(self, other):
                raise AssertionError("overridden comparison must not run")

        for call in (lambda: describe(MaliciousLabel("V1")),
                     lambda: describe("V1", MaliciousLabel("AMPA")),
                     lambda: describe("V1", stratum=MaliciousLabel("granular")),
                     lambda: describe("V1", species=MaliciousLabel("human")),
                     lambda: describe("V1", source_namespace=MaliciousLabel(c.SOURCE_NAMESPACE)),
                     lambda: describe(41)):
            with self.assertRaises(TypeError):
                call()


if __name__ == "__main__":
    unittest.main()
