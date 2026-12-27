"""Synthetic controls for offline human CNG cable-path topology contraction."""
from dataclasses import replace
import json
import math
import unittest
from unittest.mock import patch

from scripts import human_morphology_cable_path as cable
from data.empirical.human_morphology import verify_swc as verifier


def curved_tree():
    return b"""# SCALE 1 1 1
1 1 0 0 0 1 -1
2 3 1 0 0 .5 1
3 3 1 1 0 .5 2
4 3 2 1 0 .4 3
5 3 3 1 0 .3 4
6 3 4 1 0 .3 5
7 4 2 2 0 .3 4
8 1 -1 0 0 1 1
9 2 -2 0 0 .2 8
10 2 -3 0 0 .2 9
11 2 -4 0 0 .2 10
"""


class HumanMorphologyCablePathTest(unittest.TestCase):
    def test_exact_retained_boundary_and_source_edge_partition(self):
        nodes, prior = cable.parse_tree(curved_tree())
        reduced = cable.contract(nodes)
        self.assertEqual(reduced.kept,(1,2,4,6,7,8,9,11))
        self.assertEqual(prior["neurite_branch_nodes"],1)
        self.assertEqual(prior["neurite_terminal_nodes"],3)
        self.assertEqual(prior["neurite_type_transitions"],1)
        paths = {(c.parent,c.child):c.source_edge_children for c in reduced.chains}
        self.assertEqual(paths[(2,4)],(3,4))
        self.assertEqual(paths[(4,6)],(5,6))
        self.assertEqual(paths[(4,7)],(7,))
        self.assertEqual(paths[(9,11)],(10,11))
        all_edges = [k for c in reduced.chains for k in c.source_edge_children]
        self.assertEqual(len(all_edges),len(set(all_edges)))
        self.assertEqual(set(all_edges),set(nodes)-{1})
        v = cable.verify_contraction(nodes,reduced)
        self.assertTrue(v["retained_branch_terminal_and_soma_degrees_exact"])
        self.assertTrue(v["root_to_retained_paths_within_tolerance"])
        self.assertEqual(v["source_edges_partitioned_exactly_once"],10)

    def test_arc_vs_chord_and_no_electrical_equivalence(self):
        nodes, prior = cable.parse_tree(curved_tree())
        x = cable.summarize(nodes,prior)
        self.assertEqual(x["original_nodes"],11)
        self.assertEqual(x["reduced_topological_vertices"],8)
        self.assertEqual(x["removed_degree_one_sample_vertices"],3)
        self.assertEqual(x["contracted_neurite_chains_with_multiple_edges"],3)
        self.assertEqual(x["contracted_chains_with_chord_deficit_above_tolerance"],1)
        self.assertEqual(x["contracted_neurite_arc_um"],6)
        self.assertAlmostEqual(x["contracted_neurite_endpoint_chord_um"],4+math.sqrt(2))
        self.assertAlmostEqual(x["max_contracted_chain_arc_minus_chord_um"],2-math.sqrt(2))
        self.assertFalse(x["original_raw_geometry_reconstructible_from_summary"])
        self.assertFalse(x["electrical_or_neuronal_equivalence_established"])
        self.assertTrue(x["type_arc_lengths_within_tolerance"])
        json.dumps(x,allow_nan=False)

    def test_zero_length_chains_are_preserved_not_divided(self):
        raw=b"# SCALE 1 1 1\n1 1 0 0 0 1 -1\n2 3 0 0 0 .5 1\n3 3 0 0 0 .4 2\n4 3 0 0 0 .3 3\n"
        nodes, prior = cable.parse_tree(raw)
        x=cable.summarize(nodes,prior)
        self.assertEqual(x["source_zero_length_edges"],3)
        self.assertEqual(x["reduced_topological_vertices"],3)
        self.assertEqual(x["zero_arc_contracted_neurite_chains"],1)
        self.assertIsNone(x["max_contracted_chain_relative_chord_deficit"])
        self.assertTrue(x["root_to_retained_paths_within_tolerance"])

    def test_one_long_chain_has_no_recursion_or_geometry_claim(self):
        lines=["# SCALE 1 1 1","1 1 0 0 0 1 -1"]
        for i in range(2,1001):
            lines.append(f"{i} 3 {i-1} 0 0 .5 {i-1}")
        nodes, prior=cable.parse_tree(("\n".join(lines)+"\n").encode())
        x=cable.summarize(nodes,prior)
        self.assertEqual(x["original_nodes"],1000)
        self.assertEqual(x["reduced_topological_vertices"],3)
        self.assertEqual(x["removed_degree_one_sample_vertices"],997)
        self.assertEqual(x["contracted_max_source_edge_count"],998)
        self.assertFalse(x["original_raw_geometry_reconstructible_from_summary"])

    def test_invalid_tree_and_exact_parent_refused(self):
        valid=curved_tree()
        for bad in (valid.replace(b"# SCALE 1 1 1",b"# SCALE 2 1 1"),
                    valid.replace(b"3 3 1 1 0 .5 2",b"3 3 1 1 0 .5 4"),
                    valid.replace(b"3 3 1 1 0 .5 2",b"3 3 1 1 0 .5 11"),
                    valid.replace(b"8 1 -1 0 0 1 1",b"8 1 -1 0 0 1 4"),
                    valid.replace(b"3 3 1 1 0 .5 2",b"3 3 1 1 0 NaN 2"),
                    valid.replace(b"3 3 1 1 0 .5 2",b"2 3 1 1 0 .5 2")):
            with self.assertRaises(ValueError):
                cable.parse_tree(bad)
        nodes,_=cable.parse_tree(valid)
        for invalid in (True,1.0):
            x=dict(nodes);x[2]=replace(x[2],parent=invalid)
            with self.assertRaises(ValueError):
                cable.contract(x)

    def test_corrupted_partition_arc_and_boundary_refusal(self):
        nodes,_=cable.parse_tree(curved_tree())
        c=cable.contract(nodes)
        ix=next(i for i,chain in enumerate(c.chains) if len(chain.source_edge_children)>1)
        chain=c.chains[ix]
        for changed in (replace(chain,source_edge_children=(chain.child,chain.child)),
                        replace(chain,arc_um=chain.arc_um+0.001),
                        replace(chain,chord_um=chain.chord_um+0.001),
                        replace(chain,child_kind=2)):
            cs=list(c.chains);cs[ix]=changed
            with self.assertRaises(ValueError):
                cable.verify_contraction(nodes,replace(c,chains=tuple(cs)))
        with self.assertRaises(ValueError):
            cable.verify_contraction(nodes,replace(c,kept=c.kept[1:]))
        with self.assertRaises(ValueError):
            cable.verify_contraction(nodes,replace(c,chains=c.chains[:-1]))

    def test_deterministic_order_and_type_lengths(self):
        raw=curved_tree()
        lines=raw.splitlines()
        other=lines[:1]+list(reversed(lines[1:]))
        n1,p1=cable.parse_tree(raw)
        n2,p2=cable.parse_tree(b"\n".join(other)+b"\n")
        self.assertEqual(cable.contract(n1),cable.contract(n2))
        x=cable.summarize(n1,p1)
        self.assertEqual(x,cable.summarize(n2,p2))
        for value in x["length_by_source_child_type"].values():
            self.assertTrue(cable.close(value["original_arc_um"],value["reduced_arc_um"]))

    def test_offline_scope_and_exact_pin_admission(self):
        with patch.object(verifier,"fetch",side_effect=AssertionError("network forbidden")):
            with self.assertRaises(ValueError):
                cable.run([],cohort_path="x",pilot_path="y",noncommercial_research=False)
            with self.assertRaises(ValueError):
                cable.read_originals([],{"assets":[{}]*4})
        raw=curved_tree()
        import hashlib
        pin={"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
        verifier.verify_bytes(raw,pin)
        with self.assertRaises(ValueError):
            verifier.verify_bytes(raw+b"x",pin)

    def test_aggregate_only_offline_pilot_harness(self):
        raw=curved_tree()
        with patch.object(verifier,"fetch",side_effect=AssertionError("network forbidden")), \
             patch.object(cable,"load_cohort",return_value={"assets":[{}]*4}), \
             patch.object(cable,"read_originals",return_value=(raw,)*4), \
             patch.object(cable,"check_pilot"):
            x=cable.run(["a","b","c","d"],cohort_path="synthetic",
                        pilot_path="synthetic",noncommercial_research=True)
        self.assertEqual(x["cohort_aggregate"]["original_nodes"],44)
        self.assertEqual(x["cohort_aggregate"]["reduced_topological_vertices"],32)
        self.assertEqual(x["verified_local_files"],4)
        self.assertFalse(x["cross_cell_or_synapse_graph_created"])
        self.assertFalse(x["electrical_or_neuronal_equivalence_established"])
        self.assertFalse(x["runtime_or_model_default_changed"])
        self.assertTrue(x["no_model_training"])
        self.assertTrue(x["no_raw_publication"])
        json.dumps(x,allow_nan=False)


if __name__ == "__main__":
    unittest.main()
