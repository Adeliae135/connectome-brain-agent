"""Fabricated convergence fixture; no raw data or empirical simulation."""
from dataclasses import replace
import importlib.util
import unittest

from core.anatomy.observed_motif_fixture import (
    BoundaryObservation, Direction, EdgeAssumption, FabricatedScenario,
    ObservedMotif, Origin, PairObservation, compile_fabricated_fixture,
    projection_plan,
)


def fixture():
    # Exact V-shaped engineering fixture. Cross directions are not inferred.
    pairs = (
        PairObservation(0, 1, Direction.NO_POSITIVE, 0, "fixture-qualified-01"),
        PairObservation(0, 2, Direction.POSITIVE, 2, "fixture-positive-02"),
        PairObservation(1, 0, Direction.UNKNOWN, None, "fixture-unqualified-10"),
        PairObservation(1, 2, Direction.POSITIVE, 3, "fixture-positive-12"),
        PairObservation(2, 0, Direction.UNKNOWN, None, "fixture-unqualified-20"),
        PairObservation(2, 1, Direction.NO_POSITIVE, 0, "fixture-qualified-21"),
    )
    # outside pairs, outside contacts, all admitted pairs, all admitted contacts
    boundary = (
        BoundaryObservation(0, "incoming", "fixture-bound-0i", None, None, None, None),
        BoundaryObservation(0, "outgoing", "fixture-bound-0o", 2, 4, 3, 6),
        BoundaryObservation(1, "incoming", "fixture-bound-1i", 0, 0, 0, 0),
        BoundaryObservation(1, "outgoing", "fixture-bound-1o", 1, 1, 2, 4),
        BoundaryObservation(2, "incoming", "fixture-bound-2i", 3, 6, 5, 11),
        BoundaryObservation(2, "outgoing", "fixture-unknown-2o", None, None, None, None),
    )
    return ObservedMotif(Origin.FABRICATED, "fabricated-no-organism",
                         "fixture-source", "fixture-v1", "1" * 64, "2" * 64,
                         "only fixture admitted positive directions", 3, pairs, boundary)


def scenario(motif):
    return FabricatedScenario(motif.fingerprint, "fabricated_engineering_assumptions",
                              "closed_observed_positive_projection", (
        EdgeAssumption(0, 2, 1, 0.25, 1),
        EdgeAssumption(1, 2, -1, 0.125, 3),
    ))


class TestAnatomyManifest(unittest.TestCase):
    def test_unknown_direction_and_physiology_remain_explicit(self):
        m = fixture()
        original = m.to_dict()
        self.assertEqual(m.positive_pairs, ((0, 2), (1, 2)))
        self.assertEqual([p["source_contacts"] for p in original["pairs"]], [0, 2, None, 3, None, 0])
        for p in original["pairs"]:
            self.assertIsNone(p["sign"])
            self.assertIsNone(p["weight_nS"])
            self.assertIsNone(p["delay_ms"])
        self.assertIsNone(original["boundary"][0]["outside_pairs"])
        self.assertEqual(original["boundary"][2]["outside_pairs"], 0)  # known scoped zero
        p = projection_plan(m, scenario(m))
        self.assertEqual(p["pre"], (0, 1))
        self.assertEqual(p["post"], (2, 2))
        self.assertEqual(p["weight_nS"], (0.25, 0.125))  # no multiplicity->weight conversion
        self.assertEqual(p["inhibitory"], (False, True))
        self.assertEqual(p["delay_steps"], (1, 3))
        self.assertEqual(m.to_dict(), original)

    def test_requires_every_direction_once_and_canonicalizes_order(self):
        m = fixture()
        self.assertEqual(m.fingerprint, replace(m, pairs=m.pairs[::-1],
                                                 boundary=m.boundary[::-1]).fingerprint)
        for pairs in (m.pairs[:-1], m.pairs[:-1] + m.pairs[:1],
                      m.pairs[:-1] + (PairObservation(0, 3, Direction.UNKNOWN, None, "bad"),)):
            with self.assertRaises(ValueError):
                replace(m, pairs=pairs)

    def test_unqualified_and_no_positive_are_not_interchangeable(self):
        for state, value in ((Direction.UNKNOWN, 0), (Direction.NO_POSITIVE, None),
                             (Direction.POSITIVE, 0), (Direction.POSITIVE, True),
                             (Direction.NO_POSITIVE, False)):
            with self.subTest(state=state, value=value), self.assertRaises(ValueError):
                PairObservation(0, 1, state, value, "fixture")

    def test_boundary_accounting_and_unknowns(self):
        m = fixture()
        with self.assertRaises(ValueError):
            BoundaryObservation(0, "incoming", "mixed", 0, None, 0, 0)
        with self.assertRaises(ValueError):
            BoundaryObservation(0, "incoming", "contacts-without-directions", 0, 1, 0, 1)
        with self.assertRaises(ValueError):
            replace(m, boundary=m.boundary[1:])
        with self.assertRaises(ValueError):
            replace(m, boundary=m.boundary[:-1] + m.boundary[:1])
        bad = replace(m.boundary[1], admitted_total_contacts=7)
        with self.assertRaisesRegex(ValueError, "conservation"):
            replace(m, boundary=(m.boundary[0], bad) + m.boundary[2:])

    def test_changed_receipt_binds_even_if_directed_graph_identical(self):
        m = fixture()
        s = scenario(m)
        original = projection_plan(m, s)
        edited_boundary = (replace(m.boundary[0], receipt_ref="different-boundary-receipt"),) + m.boundary[1:]
        for changed in (replace(m, boundary=edited_boundary),
                        replace(m, source_sha256="3" * 64),
                        replace(m, selection_receipt_sha256="4" * 64),
                        replace(m, pairs=(replace(m.pairs[0], state=Direction.UNKNOWN,
                                                    source_contacts=None),) + m.pairs[1:])):
            self.assertEqual(m.positive_pairs, changed.positive_pairs)
            with self.assertRaisesRegex(ValueError, "receipt mismatch"):
                projection_plan(changed, s)
            altered = projection_plan(changed, scenario(changed))
            self.assertNotEqual(original["provenance_fingerprint"], altered["provenance_fingerprint"])

    def test_no_assumption_for_unobserved_direction_or_missing_positive(self):
        m = fixture()
        s = scenario(m)
        for assumptions in (s.edge_assumptions[:1],
                            s.edge_assumptions + (EdgeAssumption(1, 0, 1, 1., 2),),
                            s.edge_assumptions + (EdgeAssumption(0, 1, 1, 1., 2),),
                            s.edge_assumptions + s.edge_assumptions[:1]):
            with self.assertRaises(ValueError):
                projection_plan(m, replace(s, edge_assumptions=assumptions))

    def test_explicit_no_default_and_real_source_refusal(self):
        m = fixture()
        real = replace(m, origin=Origin.OBSERVED_SOURCE, species_label="Drosophila melanogaster")
        with self.assertRaisesRegex(ValueError, "not enabled"):
            projection_plan(real, scenario(real))
        with self.assertRaises(TypeError):
            compile_fabricated_fixture(m, scenario(m))
        with self.assertRaises(TypeError):
            EdgeAssumption(0, 2)
        for sign, weight, delay in ((None, 1., 1), (True, 1., 1),
                                    (1, None, 1), (1, 0., 1), (1, float("nan"), 1),
                                    (1, 1., None), (1, 1., 0), (1, 1., True)):
            with self.assertRaises(ValueError):
                EdgeAssumption(0, 2, sign, weight, delay)
        with self.assertRaises(ValueError):
            replace(scenario(m), boundary_policy="implicit")
        with self.assertRaises(ValueError):
            replace(scenario(m), basis="measured")
        with self.assertRaises(ValueError):
            compile_fabricated_fixture(real, scenario(real), neuron_parameters=(),
                                       conductance=None, dt_ms=0.2, substeps=4, dtype=None)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "Torch unavailable")
class TestExistingSNNFixture(unittest.TestCase):
    def test_exact_runtime_edges_and_boundary_bound_restore(self):
        import torch
        from core.dynamics.adaptive_dynamics import AdExParameters, ConductanceSynapseParameters
        from core.dynamics.heterogeneous_adex_circuit import (
            HeterogeneousCircuitState, simulate_heterogeneous_circuit,
        )

        m = fixture()
        args = {"neuron_parameters": (AdExParameters(),) * 3,
                "conductance": ConductanceSynapseParameters(),
                "dt_ms": 0.2, "substeps": 4, "dtype": torch.float64}
        runtime = compile_fabricated_fixture(m, scenario(m), **args)
        conn = runtime.connectivity
        self.assertEqual((conn.n_pre, conn.n_post, conn.edge_count), (3, 3, 2))
        self.assertEqual(conn.pre_indices.tolist(), [0, 1])
        self.assertEqual(conn.post_indices.tolist(), [2, 2])
        self.assertEqual(conn.weights_nS.tolist(), [0.25, 0.125])
        self.assertEqual(conn.is_inhibitory.tolist(), [False, True])
        self.assertEqual(runtime.delay_steps, (1, 3))
        changed = replace(m, boundary=(replace(m.boundary[0], receipt_ref="changed"),) + m.boundary[1:])
        other = compile_fabricated_fixture(changed, scenario(changed), **args)
        self.assertNotEqual(runtime.fingerprint(), other.fingerprint())
        state = simulate_heterogeneous_circuit(runtime, torch.zeros((2, 1, 3), dtype=torch.float64)).final_state
        sections = state.to_sections(runtime)
        restored = HeterogeneousCircuitState.from_sections(sections, runtime)
        self.assertEqual(restored.config_fingerprint, runtime.fingerprint())
        with self.assertRaises(ValueError):
            HeterogeneousCircuitState.from_sections(sections, other)


if __name__ == "__main__":
    unittest.main()
