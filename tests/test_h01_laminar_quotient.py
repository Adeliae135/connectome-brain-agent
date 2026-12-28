"""In-memory tests for exact public H01 aggregate evidence-only quotient."""
from copy import deepcopy
from dataclasses import replace
import json
import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch
from data.microconnectome import h01_laminar_quotient as q

ROOT=Path(__file__).resolve().parents[1]

class QuotientProof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folds,cls.excluded=q.build_verified(ROOT)
        cls.report,cls.spatial,cls.intake=(json.loads((ROOT/p).read_bytes()) for p in
                                           (q.LAYER_REPORT,q.SPATIAL_REPORT,q.INTAKE_REPORT))
    def reject(self, change):
        r,s,i=deepcopy(self.report),deepcopy(self.spatial),deepcopy(self.intake)
        change(r,s,i)
        with self.assertRaises(q.Refusal):
            q._build_from_validated_aggregate(r,s,i)
    def test_exact_source_and_totals(self):
        a,b=self.folds
        self.assertEqual((a.fold,b.fold),("A","B"))
        self.assertEqual((a.participating_segments,b.participating_segments),(513,486))
        self.assertEqual((a.unassigned_layer_segments,b.unassigned_layer_segments),(13,9))
        self.assertEqual(sum(f.total_directions for f in self.folds),543)
        self.assertEqual(sum(f.total_records for f in self.folds),554)
        self.assertEqual(sum(sum(x[1] for x in f.layer_coverage[1:]) for f in self.folds),19)
        self.assertEqual(sum(sum(x[2] for x in f.layer_coverage[1:]) for f in self.folds),19)
        self.assertEqual(sum(q._total(f.fine_directions) for f in self.folds),524)
        self.assertEqual(sum(q._total(f.fine_records) for f in self.folds),535)
        self.assertEqual(sum(x[1] for x in self.excluded)+543,1067)
        self.assertEqual(sum(x[2] for x in self.excluded)+554,1085)
    def test_explicit_many_to_one_quotient(self):
        bins=((0,),(1,2),(3,),(4,),(5,))
        for f in self.folds:
            for x,y in ((f.fine_directions,f.coarse_directions),(f.fine_records,f.coarse_records)):
                reference=tuple(tuple(sum(x[i][j] for i in group_a for j in group_b)
                                 for group_b in bins) for group_a in bins)
                self.assertEqual(y,reference)
                self.assertEqual(q._total(x),q._total(y))
            self.assertEqual(f.coarse_segments,tuple(sum(f.fine_segments[i] for i in b) for b in bins))
            self.assertEqual(f.fine_directions,tuple(tuple(r) for r in self.report["folds"][f.fold]["directions_matrix_pre_rows_post_columns_L1_to_L6"]))
        self.assertEqual(tuple(len(f.evidence_spec.connections) for f in self.folds),(11,14))
    def test_typed_view_unknowns_only(self):
        for f in self.folds:
            d=f.evidence_spec.to_dict()
            self.assertEqual(len(d["populations"]),4)
            self.assertTrue(all(p["cell_class"]=="unknown" and p["polarity"]=="unknown" and
                                p["cortical_area"] is None and p["subtype"] is None and
                                p["projection_class"] is None and p["cortical_layer"]!="L1"
                                for p in d["populations"]))
            for edge in d["connections"]:
                self.assertTrue(all(edge[k] is None for k in (
                    "synapse_count","connection_probability","weight_nS","delay_ms","synapse_class","receptor_class")))
                self.assertEqual(edge["evidence"][0]["evidence_class"],"derived")
            self.assertEqual(len(d["connections"]),sum(v>0 for row in f.coarse_directions for v in row))
            self.assertTrue(all("h01-"+f.fold in edge["pre_population_id"] and
                                "h01-"+f.fold in edge["post_population_id"] for edge in d["connections"]))
            self.assertFalse(f.summary()["runtime_activated"])
            self.assertFalse(f.summary()["population_sizes_assigned"])
    def test_actual_spec_fingerprint_invariant(self):
        for f in self.folds:
            s=f.evidence_spec
            t=replace(s,populations=tuple(reversed(s.populations)),connections=tuple(reversed(s.connections)))
            self.assertEqual(s.fingerprint,t.fingerprint)
    def test_internal_key_order_invariant(self):
        r=deepcopy(self.report)
        r["folds"]={k:r["folds"][k] for k in reversed(tuple(r["folds"]))}
        a,b=q._build_from_validated_aggregate(r,self.spatial,self.intake)
        self.assertEqual([f.summary() for f in self.folds],[f.summary() for f in a])
        self.assertEqual(b,self.excluded)
    def test_tampered_published_bytes_refused(self):
        old=Path.read_bytes
        target=ROOT/q.LAYER_REPORT
        def modified(path):
            data=old(path)
            return data+b" " if path==target else data
        with patch.object(Path,"read_bytes",modified):
            with self.assertRaises(q.Refusal):
                q.build_verified(ROOT)
    def test_tampered_schema_bytes_refused(self):
        old=Path.read_bytes
        target=ROOT/"core/anatomy/biological_circuit.py"
        def modified(path):
            data=old(path)
            return data+b" " if path==target else data
        with patch.object(Path,"read_bytes",modified):
            with self.assertRaises(q.Refusal):
                q.build_verified(ROOT)
    def test_full_summary_denominators(self):
        result=q.summarize_verified(ROOT)
        self.assertEqual(result["totals"]["within_fold_directed_pairs"],543)
        self.assertEqual(result["totals"]["within_fold_site_pair_records"],554)
        self.assertEqual(result["totals"]["unknown_endpoint_layer_directed_pairs"],19)
        self.assertEqual(result["totals"]["unknown_endpoint_layer_site_pair_records"],19)
        self.assertFalse(result["qualification"]["runtime_activated"])
        self.assertFalse(result["qualification"]["population_sizes_assigned"])
    def test_duplicate_json_key_refused(self):
        with self.assertRaises(q.Refusal):
            q._unique_json(b'{"a":1,"a":2}')
    def test_negative_and_bool_counts_refused(self):
        for v in [-1,True,1.0]:
            self.reject(lambda r,s,i:r["folds"]["A"]["directions_matrix_pre_rows_post_columns_L1_to_L6"][1].__setitem__(1,v))
    def test_canonical_actual_receipt_digest(self):
        b=(json.dumps(q.summarize_verified(ROOT),sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
        self.assertEqual(hashlib.sha256(b).hexdigest(),"2cb7e9a3dd3dc226e95703c73fd0a77232bc6d04d36c4e2993f7e5b20eb5fa41")
    def test_inconsistent_multiplicity_refused(self):
        self.reject(lambda r,s,i:r["folds"]["A"]["records_matrix_pre_rows_post_columns_L1_to_L6"][1].__setitem__(1,1))
        self.reject(lambda r,s,i:r["folds"]["A"]["records_matrix_pre_rows_post_columns_L1_to_L6"][0].__setitem__(0,1))
    def test_missing_coverage_refused(self):
        self.reject(lambda r,s,i:r["folds"]["A"]["layer_coverage"]["neither_known"].__setitem__("directions",0))
    def test_unobserved_layer_direction_refused(self):
        def bad(r,s,i):
            f=r["folds"]["A"]
            f["directions_matrix_pre_rows_post_columns_L1_to_L6"][0][0]=1
            f["records_matrix_pre_rows_post_columns_L1_to_L6"][0][0]=1
        self.reject(bad)
    def test_fold_or_region_promotion_refused(self):
        self.reject(lambda r,s,i:r.__setitem__("between_fold_vertex_overlap",1))
        self.reject(lambda r,s,i:r["qualification"].__setitem__("atlas_region_assigned",True))
        self.reject(lambda r,s,i:s["qualification"].__setitem__("physical_distances_verified",True))
        self.reject(lambda r,s,i:i["qualification"].__setitem__("runtime_activated",True))
    def test_excluded_denominator_refused(self):
        self.reject(lambda r,s,i:r["cross_fold_excluded"].__setitem__("directed_segment_pairs",495))
