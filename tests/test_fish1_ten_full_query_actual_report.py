"""Receipt-only Fish1 TEN actual evidence archive tests (portable stdlib).

No source archive, raw/private IDs, NumPy/Torch, historical code import,
runtime invocation, or inference. Exact historical bytes and pooled arithmetic
are checked independently of the original supervisor. A receipt is not a
repeat empirical experiment or biological validation.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import unittest

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/empirical/fish1_static"
REPORT=DATA/"ten_full_query_sensitivity_actual.json"
ARCHIVE=DATA/"ten_full_query_research_archive"
REPORT_SHA="dc1e59600cbade3d588b6ebfb1d6b5c438ec7a06b0b75fa7be2d9871a6c91e03"
ARCHIVE_PINS={
    "PROTOCOL.md":(19417,"8f6f1b7454087c1feac88491dcf6c5f384deddaf12d2935a11a9391e9c3db955"),
    "fish1_ten_full_query_sensitivity.py.txt":(30549,"ba90a22f5bc861f1315fa5b250ecd52643c35e60a7e65a1613cd6be6e783533a"),
    "test_fish1_ten_full_query_sensitivity.py.txt":(8342,"d58859a1939154251045d5278abe3b14326791a9ff1a2e6c7e8d867ea5a15dc6"),
}
ALLOWED_PUBLIC_HEX={
    "166cb0b9705673fc4a9ce993e08cc5cacf51b5c94a67f7f395ea36c61167a72d",
    "42a8f08458d3fc698cc77a18680862f9c040843101e17486263a43e9a27619a5",
    "5de22d2fa547f7898b873ffdf4aa18a71f349587",
    "6002f29765e5bc1a3be4a1b92ed56b64968a0fecba73e7f81cd536d0c40f4fa3",
    "6a5fbbbd6ccb4bedd34782730dd78cb840429a82e2f69e55390af1b51bf7999b",
    "8f6f1b7454087c1feac88491dcf6c5f384deddaf12d2935a11a9391e9c3db955",
    "ac90a994678616346852fc495a154e351832198199a0e921c9e8f4b372b28e82",
    "d7a4e02a30f9ea60edb809cc2ed730b6",
    "d98e3cc57253f7f8c6ca4f5b775a4747815edc9b1bcd5295c9dacc3c8d49c7b0",
    "fa18e512cdf4eaceb195ae0ee4b9812ec0c85b3a0a20969a085ac38b2da4fe92",
    "ffa91f4fb142089dcfe1b2b874ce8641ef1a6f55c2505b8a81ca687ed7b8e796",
}
N=720


def need(ok,message):
    if not ok:raise ValueError(message)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def no_duplicates(pairs):
    result={}
    for k,v in pairs:
        need(k not in result,"duplicate receipt field")
        result[k]=v
    return result


def parse(raw):
    return json.loads(raw,object_pairs_hook=no_duplicates,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite receipt")))


def exact_bytes(raw,length,digest):
    need(len(raw)==length and sha(raw)==digest,"exact byte pin")


def tally(d):
    need(type(d) is dict and set(d)=={"pairs","outgoing_entries","size_rows"},"tally schema")
    v=tuple(d[k] for k in ("pairs","outgoing_entries","size_rows"))
    need(all(type(i) is int and i>=0 for i in v),"negative or non-integral tally")
    return v


def plus(*items):return tuple(sum(v[i] for v in items) for i in range(3))


def validate_privacy(report):
    encoded=json.dumps(report,sort_keys=True,allow_nan=False)
    seen=set(re.findall(r"\b[0-9a-f]{32,64}\b",encoded))
    need(seen==ALLOWED_PUBLIC_HEX,"unexpected private/source digest")
    forbidden=("private_source_receipt","private_result_manifest","source_binding_sha256",
               "immutable_transport_bindings","positive_distance_matrix_sha256",
               "source_ids_decimal","vertex_slot","raw_ids","source_ids",
               "/workspace/","Adelie-brain-source-checkpoint")
    need(not any(s in encoded for s in forbidden),"private source binding must stay private")
    def walk(v):
        if isinstance(v,dict):
            for k,x in v.items():
                need(isinstance(k,str),"nonstring key");walk(x)
        elif isinstance(v,list):raise ValueError("per-row arrays not admitted")
        elif isinstance(v,(str,bool,int,float)):pass
        else:raise ValueError("unexpected datum")
    walk(report)


def validate_scope(s):
    need((s["vertices"],s["query_rows"],s["missing_or_ineligible_queries"])==(N,809,89),"eligible scope")
    need(s["ordered_internal_pairs"]==N*N and s["ordered_internal_nonself_pairs"]==N*(N-1),"internal denominator")
    i=s["internal"]
    eq=tally(i["both_positive_equal"]);neq=tally(i["both_positive_unequal"])
    need(eq==(1411,2101,2101) and neq==(37,69,123),"equal/unequal positive counts")
    need(tally(i["both_positive_size_larger"])==neq and tally(i["both_positive_outgoing_larger"])==(0,0,0),
         "unequal positive direction")
    outonly=tally(i["outgoing_only_positive"]);sizeonly=tally(i["size_only_positive"])
    need(outonly==(0,0,0) and sizeonly==(698,0,909),"single-view positives")
    need(i["neither_positive_observed"]==516254 and eq[0]+neq[0]+outonly[0]+sizeonly[0]+i["neither_positive_observed"]==N*N,
         "ordered pair partition")
    need(i["self_pair_observation"]=={"ordered_pairs":N,"both_positive":0,"outgoing_only_positive":0,
         "size_only_positive":0,"neither_positive_observed":N},"self pair observation")
    need(tally(s["strict_both_equal"])==eq and tally(s["support_both_positive"])==plus(eq,neq)==(1448,2170,2224),
         "strict/support strata")
    need(s["lacks_both_positive_support"]==sizeonly[0]+i["neither_positive_observed"]==516952,"support denominator")
    inner=tally(s["outgoing_positive_internal"]);boundary=tally(s["outgoing_positive_boundary"])
    need(inner==(1448,2170,2224) and boundary==(10721,15550,15680),"boundary counts")
    need(tally(s["outgoing_positive_total"])==plus(inner,boundary)==(12169,17720,17904),"outgoing total")
    missing=tally(s["outgoing_positive_boundary_to_missing_query"]);unlisted=tally(s["outgoing_positive_boundary_to_unlisted_query"])
    need(missing==(189,309,315) and unlisted==(10532,15241,15365) and plus(missing,unlisted)==boundary,
         "missing/unlisted boundary partition")
    need(tally(s["outgoing_positive_boundary_both_supported"])==boundary and
         tally(s["outgoing_positive_boundary_lacks_size_support"])==(0,0,0),"boundary support partition")
    need(s["size_only_rows_do_not_enter_graph"] is True and s["unknown_or_unobserved_is_not_anatomical_absence"] is True,
         "nonimputation and observation flag")


def integer_histogram(d):
    need(type(d) is dict and all(type(k) is str and k.isdecimal() and str(int(k))==k and
         1<=int(k)<=N and type(v) is int and v>0 for k,v in d.items()),"invalid histogram")
    return {int(k):v for k,v in d.items()}


def validate_arm(a,strict):
    expected=((1411,628,90,96,44464,44368,3804,15216) if strict else
              (1448,618,95,106,48623,48517,3881,15524))
    need(tuple(a[k] for k in ("directed_pairs","strong_components","max_scc","positive_return_vertices",
       "positive_reachable_ordered_pairs","positive_reachable_nonself_pairs","frontier_expansions",
       "method_comparisons"))==expected,"actual arm counters")
    need(a["vertices"]==a["seeds_checked"]==N and a["self_edges"]==0 and
         a["reciprocal_directed_nonself_edges"]==24,"actual arm extent")
    sc=integer_histogram(a["scc_size_histogram"])
    need(sc==({1:624,2:3,90:1} if strict else {1:614,2:2,7:1,95:1}),"actual component sizes")
    need(sum(sc.values())==a["strong_components"] and sum(k*v for k,v in sc.items())==N and
         max(sc)==a["max_scc"] and sum(v for k,v in sc.items() if k>1)==a["nontrivial_sccs"]==4,
         "component partition arithmetic")
    need(sum(k*v for k,v in sc.items() if k>1)==a["positive_return_vertices"],"nontrivial SCC return arithmetic")
    h=integer_histogram(a["positive_hop_histogram"])
    need(sum(h.values())==a["positive_reachable_ordered_pairs"] and h[1]==a["directed_pairs"] and
         max(h)==a["max_positive_shortest_hops"]==18,"positive shortest hop arithmetic")
    need(a["positive_reachable_ordered_pairs"]==a["positive_reachable_nonself_pairs"]+a["positive_return_vertices"]
        and a["positive_reachable_ordered_pairs"]+a["no_observed_positive_path_ordered_pairs"]==N*N
        and a["positive_reachable_nonself_pairs"]+a["no_observed_positive_path_nonself_pairs"]==N*(N-1),
        "positive path denominator")
    waves=a["frontier_expansions"]
    need(a["method_comparisons"]==4*waves and N<=waves<=N*N and
        0<=a["frontiers_with_convergent_pair_visits"]<=waves and
        0<=a["frontiers_with_empty_destination"]<=waves and 0<=a["outdegree_zero_observed"]<=N,
        "transport accounting")
    need(a["method_mismatches"]==0 and all(a[k] is True for k in
        ("empty_full_disconnected_controls_exact","transpose_reference_exact","scc_reference_exact")),
        "transport and structural references exact")


def validate_sensitivity(d,a,b):
    need(d["strict_sccs_not_split"] is True and d["strict_positive_paths_nested"] is True,
         "monotone structure evidence")
    need(d["new_positive_reachable_pairs"]==b["positive_reachable_ordered_pairs"]-a["positive_reachable_ordered_pairs"]==4159,
         "new positive reachability")
    need(d["new_positive_reachable_nonself_pairs"]==b["positive_reachable_nonself_pairs"]-a["positive_reachable_nonself_pairs"]==4149
        and d["new_positive_returns"]==b["positive_return_vertices"]-a["positive_return_vertices"]==10
        and d["new_positive_reachable_nonself_pairs"]+d["new_positive_returns"]==d["new_positive_reachable_pairs"],
        "positive path delta partition")
    need(d["common_reachable_positive_pairs"]==a["positive_reachable_ordered_pairs"]==44464
        and d["common_pairs_shorter_positive_hops"]==2602 and d["common_pairs_equal_positive_hops"]==41862
        and d["common_pairs_longer_positive_hops"]==0
        and d["common_pairs_shorter_positive_hops"]+d["common_pairs_equal_positive_hops"]==d["common_reachable_positive_pairs"],
        "nested shortest positive hops")
    need(d["strict_sccs_participating_in_merges"]==12 and d["supported_sccs_containing_multiple_strict_sccs"]==2
        and 12-2==a["strong_components"]-b["strong_components"] and
        d["new_vertices_in_nontrivial_sccs"]==d["new_positive_returns"] and
        d["max_scc_size_change"]==b["max_scc"]-a["max_scc"]==5,
        "component merge arithmetic")


def validate_report(r):
    need(r["status"]=="actual_structural_transport_completed" and
         r["kind"]=="fish1_ten_full_query_structural_sensitivity_v1","actual status")
    need(r["base_commit"]=="5de22d2fa547f7898b873ffdf4aa18a71f349587" and
         r["protocol_sha256"]==ARCHIVE_PINS["PROTOCOL.md"][1] and
         r["prior_report_sha256"]=="166cb0b9705673fc4a9ce993e08cc5cacf51b5c94a67f7f395ea36c61167a72d",
         "source/selection pin")
    need(r["source_archive"]=={"generation":"1777086199106112","size":3487626,
        "md5":"d7a4e02a30f9ea60edb809cc2ed730b6",
        "sha256":"fa18e512cdf4eaceb195ae0ee4b9812ec0c85b3a0a20969a085ac38b2da4fe92"},"source archive pin")
    need(r["source"]=="https://fish1-release.storage.googleapis.com/paper.html" and
         r["source_policy"]=="https://fish1-release.storage.googleapis.com/data_policy.html" and
         r["paper"]=="https://doi.org/10.1101/2025.06.10.658982","publisher attribution")
    validate_privacy(r);validate_scope(r["scope"])
    a,b=r["strict"],r["supported"]
    validate_arm(a,True);validate_arm(b,False);validate_sensitivity(r["sensitivity"],a,b)
    res=r["resource_receipt"]
    need(res["expansions"]==a["frontier_expansions"]+b["frontier_expansions"]==7685 and
         res["method_comparisons"]==a["method_comparisons"]+b["method_comparisons"]==30740 and
         res["control_comparisons"]==2*(N+2)*4==5776,"total transport comparisons")
    need(type(res["wall_seconds"]) in (int,float) and math.isfinite(res["wall_seconds"]) and
         0<res["wall_seconds"]<=res["wall_cap_seconds"]==180 and
         0<res["peak_rss_bytes"]<=res["rss_cap_bytes"]==1073741824 and res["as_cap_bytes"]==2147483648,
         "bounded CPU receipt")
    need(r["qualification"]=={"actual_source_executed":True,"complete_anatomical_graph":False,
        "functional_integration_ready":False,"independent_biological_confirmation":False,
        "independent_numerical_checks":True,"model_promotion":False,"neuronal_dynamics_run":False,
        "physiological_sign_weight_delay_qualified":False,"runtime_default_changed":False,
        "source_view_same_archive":True,"speed_claim":False,
        "units":"abstract positive hop length on observed binary directed support","unknown_pairs_imputed":False},
        "scope not promoted")


class TestFish1TenFullQueryActualArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=REPORT.read_bytes();cls.report=parse(cls.raw)

    def test_exact_byte_pins_and_inert_archive(self):
        exact_bytes(self.raw,8089,REPORT_SHA)
        for path,(length,digest) in ARCHIVE_PINS.items():
            exact_bytes((ARCHIVE/path).read_bytes(),length,digest)
        self.assertEqual(set(p.name for p in ARCHIVE.iterdir()),set(ARCHIVE_PINS))
        # No import/execution of these historical text files.

    def test_actual_pooled_arithmetic_and_nonpromotion(self):
        validate_report(self.report)

    def test_scope_and_nested_mutations_refused(self):
        for group,key,value in (("scope","vertices",719),("strict","seeds_checked",719),
            ("supported","method_mismatches",1),("sensitivity","common_pairs_longer_positive_hops",1),
            ("qualification","independent_biological_confirmation",True)):
            report=deepcopy(self.report);report[group][key]=value
            with self.subTest(k=key),self.assertRaises(ValueError):validate_report(report)

    def test_privacy_and_byte_mutations_refused(self):
        report=deepcopy(self.report);report["source_binding_sha256"]="0"*64
        with self.assertRaises(ValueError):validate_privacy(report)
        report=deepcopy(self.report);report["source_ids"]=[1,2]
        with self.assertRaises(ValueError):validate_privacy(report)
        with self.assertRaises(ValueError):exact_bytes(self.raw+b"\n",8089,REPORT_SHA)
        with self.assertRaises(ValueError):parse(b'{"a":1,"a":2}')


if __name__=="__main__":
    unittest.main()
