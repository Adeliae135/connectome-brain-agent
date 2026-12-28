"""Immutable actual small CPU scratch receipt; stdlib-only, no engine imports."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results"
RAW = "compact_graph_guard_scratch_screen_52404625866.json"
META = "compact_graph_guard_scratch_screen_52404625866_provenance.json"
RAW_SHA = "75aa62c799d33239925ff2c9ecbc24452d98f3af6068cee1410685b8f60fe23a"
META_SHA = "eeb32769607684b5df30f48243199e1dc226021c99941b84cf466cd7b8de13cf"
RAW_BYTES, META_BYTES = 45078, 3321
BASE, TREE = "1c67e182d15a371e0573d0d7ec51956d20c50f7a", "d0128a796e17fe79acaca7b211fca89db5ae7d38"
CHECKOUT, CHECKOUT_TREE = "732ddff3d9739aaaa582eba84fa7473d333e8894", "f71c149122e145315a2d8b72e787faf4557a8944"
WORKFLOW, WORKFLOW_BLOB = "e22a9d06b9d80010049047f67fd1d785618d4570", "5303e029185c51a13cac64a99bb575de9d7d0ca8"
SOURCES = {
    "compact_graph_guard_scratch_measurement.py": "0d12769a0b192453e3f323130b2ff6eb75e7b246b390309baac48d511177bee3",
    "compact_graph_guard_scratch_measurement_plan.py": "9492470ff00283950c04a20584652486482d6f7d01a5fab5b52ddc81385c1709",
    "compact_graph_guard_scratch_measurement_receipt.py": "049062d20eb751c027ed0cdc61b69815cf67442790456049f097527ae45f92c3",
}
PIN_MAP_SHA = "4e5f77790b989d3f7ad004be6905eeda230c6f35fe38bb00dd2b40127609be26"
ARMS = {"baseline": "CompactGraphGuardLearningCPU", "candidate": "ReusedScratchGraphGuardLearningCPU"}
SIZES, REGIMES, STEPS, REPEATS, TILE = (128, 1024), ("stress", "sparse"), 16, 6, 4096
ACTIVITY = {
    (128, "stress"): (214, 1615, 2048, 128, 1615, 5.5),
    (128, "sparse"): (10, 22, 232, 16, 24, 5.5),
    (1024, "stress"): (1707, 13148, 16384, 1024, 13148, 6.75),
    (1024, "sparse"): (55, 88, 1307, 88, 99, 6.75),
}
EXPECTED_WINS = (2, 4, 3, 3)
EXPECTED_RATIOS = (0.9851904894923842, 1.0018497105491548, 0.9998397178791838, 0.9956748041572112)
EXPECTED_SCOPE = [
    "Only compact guard baseline versus reused scratch subclass in the same mode.",
    "Four retained backing categories only; no added retained scratch; no allocator, RSS, peak or traffic claim.",
    "Dedicated untimed graph guard source-path instrumentation; never timed or included in paired durations.",
    "Source-level widening backing requests, not allocator calls; actual equal operand widths and scratch requests.",
    "Whole warmed public CPU full-learning continuation; preparation single sample separately.",
    "Same-mode exact full traces, checkpoints and cross-restores; independent reference existing float tolerances.",
    "No default, promotion threshold, pooling, biological equivalence, large-scale or GPU claim.",
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def typed_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(typed_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(typed_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def same(a, b, message):
    require(typed_equal(a, b), message)


def keys(d, expected):
    require(type(d) is dict and set(d) == set(expected), "unexpected archive fields")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def ordinary_bytes(path, cap):
    require(path.is_file() and not path.is_symlink(), "missing or nonregular archive evidence")
    with path.open("rb") as handle:
        raw=handle.read(cap+1)
    require(len(raw)<=cap, "archive evidence exceeds byte cap")
    return raw


def strict_pairs(pairs):
    d={}
    for k,v in pairs:
        require(k not in d,"duplicate archive key")
        d[k]=v
    return d


def reject_constant(_):
    raise ValueError("nonfinite archive constant")


def finite_float(raw):
    val=float(raw)
    require(math.isfinite(val),"nonfinite archive number")
    return val


def decode(raw):
    return json.loads(raw.decode("utf-8"),object_pairs_hook=strict_pairs,
                      parse_constant=reject_constant,parse_float=finite_float)


def read_archive(raw, meta):
    require(len(raw)==RAW_BYTES and sha(raw)==RAW_SHA,"immutable actual receipt changed")
    require(len(meta)==META_BYTES and sha(meta)==META_SHA,"immutable public provenance changed")
    return decode(raw),decode(meta)


def digest(val):
    return type(val) is str and len(val)==64 and all(c in "0123456789abcdef" for c in val)


def distribution(samples):
    require(type(samples) is list and len(samples)==REPEATS
            and all(type(t) is int and t>0 for t in samples),"incomplete actual duration samples")
    med=statistics.median(samples)
    return {"samples_ns":samples,"median_ns":med,"min_ns":min(samples),"max_ns":max(samples),
            "median_absolute_deviation_ns":statistics.median(abs(t-med) for t in samples),
            "median_steps_per_second":STEPS*1e9/med}


def paired(a, b):
    ratios=[x/y for x,y in zip(a,b,strict=True)]
    return {"baseline":distribution(a),"candidate":distribution(b),"paired_baseline_over_candidate":ratios,
            "paired_median_ratio":statistics.median(ratios),
            "candidate_wins":sum(x>y for x,y in zip(a,b,strict=True)),
            "candidate_slower":sum(x<y for x,y in zip(a,b,strict=True)),
            "ties":sum(x==y for x,y in zip(a,b,strict=True))}


def orders(count, offset):
    return [["baseline","candidate"] if (i+offset)%2==0 else ["candidate","baseline"]
            for i in range(count)]


def retained(n,e):
    amounts={"group_projection":0,"global_projection":4*(2*e+n+1),
             "graph_guard_and_sign":14*e,"canonical_graph":21*e}
    amounts["four_category_subtotal"]=sum(amounts.values())
    return amounts


def compact_receipt(n,e):
    return {"n_pre":n,"n_post":n,"edges":e,"tile":TILE,"canonical_graph_bytes":21*e,
            "old_guard_bytes":22*e,"new_guard_bytes":14*e,"removed_guard_bytes":8*e,
            "old_graph_plus_guard_bytes":43*e,"new_graph_plus_guard_bytes":35*e,
            "max_single_int64_widen_tile_logical_bytes":8*min(TILE,e),
            "source_and_new_endpoint_guard_coexistence_bytes":30*e,
            "actual_old_unique_guard_bytes":22*e,"actual_new_unique_guard_bytes":14*e,
            "actual_unique_canonical_graph_bytes":21*e,"actual_removed_unique_guard_bytes":8*e,
            "array_allocator_memory_measured":False,"preparation_peak_measured":False,
            "runtime_throughput_measured":False}


def guard_diagnostic(e,arm):
    scratch=arm=="candidate" and e>TILE
    widths=[min(TILE,e-i) for i in range(0,e,TILE)]
    converts=0 if scratch else 2*len(widths)
    scratch_count=2 if scratch else 0
    backing=[8*TILE]*len(widths) if scratch else [8*w for w in widths]
    return {"dedicated_untimed_guard_checks":1,
            "helper_calls":{"baseline_original":2 if arm=="baseline" else 0,
                "candidate_original_fallback":2 if arm=="candidate" and not scratch else 0,
                "candidate_scratch":2 if scratch else 0},
            "observed_int64_equal_widths_per_endpoint":[widths.copy(),widths.copy()],
            "observed_equal_right_backing_bytes_per_endpoint":[backing.copy(),backing.copy()],
            "observed_explicit_scratch_empty_requests":scratch_count,
            "observed_explicit_scratch_backing_bytes":[8*TILE]*scratch_count,
            "observed_scratch_reuse_per_endpoint":[True,True] if scratch else [],
            "scratch_tensor_objects_released":scratch_count,
            "source_level_conversion_requests":converts,
            "source_level_widen_backing_requests":converts+scratch_count,
            "logical_widen_payload_bytes":16*e,"modeled_two_chunk_guard_checks":4,
            "modeled_two_chunk_source_widen_backing_requests":4*(converts+scratch_count),
            "modeled_two_chunk_logical_widen_payload_bytes":64*e,
            "guard_and_graph_bytes_unchanged":True,"retained_storage_unchanged":True}


def verify_report(d):
    keys(d,("schema","status","profile","timing_measurement_claim_allowed","source_base_commit",
            "source_base_tree","measurement_source_sha256","existing_source_blob_pins","runtime",
            "configuration","scope","rows"))
    same(d["schema"],"compact_graph_guard_scratch_measurement_v1","actual schema differs")
    same(d["status"],"completed","actual result incomplete")
    same(d["profile"],"screen","actual profile differs")
    require(d["timing_measurement_claim_allowed"] is True,"actual timed result missing")
    same([d["source_base_commit"],d["source_base_tree"]],[BASE,TREE],"historical source bounds differ")
    same(d["measurement_source_sha256"],SOURCES,"measurement source hashes differ")
    pins=d["existing_source_blob_pins"]
    require(type(pins) is dict and len(pins)==55
            and all(type(k) is str and type(v) is str and len(v)==40
                    and all(c in "0123456789abcdef" for c in v) for k,v in pins.items())
            and sha(json.dumps(pins,sort_keys=True,separators=(",",":")).encode())==PIN_MAP_SHA,
            "historical exact 55-file pin map changed")
    same(d["runtime"],{"python":"3.12.16","torch":"2.16.0+cpu","system":"Linux",
                       "release":"7.0.0-1024-azure","machine":"x86_64","processor":"unknown",
                       "cpu_threads":1,"torch_interop_threads":2,"device":"cpu","dtype":"float32",
                       "cuda_build":None,"hip_build":None},"actual CPU metadata differs")
    same(d["configuration"],{"seed":20261223,"prefix_steps":8,"timed_steps":16,"chunk_steps":8,
          "dt_ms":.2,"substeps":2,"batch":1,"edges_per_neuron":16,"sizes":[128,1024],
          "regimes":["stress","sparse"],"rule":"competitive","warmups_per_arm":2,
          "repeats_per_arm":6,"guard_tile":4096,"all_simulated_outer_steps":1376,
          "internal_deadline_seconds":180},"actual fixed condition differs")
    same(d["scope"],EXPECTED_SCOPE,"actual measurement scope differs")
    expected=[(n,regime) for n in SIZES for regime in REGIMES]
    require(type(d["rows"]) is list and len(d["rows"])==len(expected)==4,"incomplete actual rows")
    spike_checks=analog_checks=pair_count=duration_count=0
    inputs={}
    for index,(r,(n,regime)) in enumerate(zip(d["rows"],expected,strict=True)):
        e=16*n
        keys(r,("neurons","edges","stimulus_profile","comparison","own_original_projection_mode",
                "arms","never_combined","input_and_start_pins","storage","guard_diagnostic",
                "public_parity_endpoint_call_counts","parity","single_preparation_ns_not_distribution",
                "preparation_order","warmup_order_discarded","measured_pair_order",
                "every_stream_full_final_and_start_checkpoint_exact","timing"))
        same([r["neurons"],r["edges"],r["stimulus_profile"],r["comparison"],r["own_original_projection_mode"]],
             [n,e,regime,"compact_guard_reused_widen_scratch","fused_active_csr_i32"],"row scope differs")
        same(r["arms"],ARMS,"actual arm identity differs")
        require(r["never_combined"] is True and r["every_stream_full_final_and_start_checkpoint_exact"] is True,
                "unstacked exact stream gate missing")
        p=r["input_and_start_pins"]
        keys(p,("configuration_fingerprint","full_stimulus_sha256","full_reward_sha256",
                "timed_stimulus_sha256","timed_reward_sha256","start_checkpoint_sha256"))
        require(all(digest(v) for v in p.values()),"invalid input hashes")
        inputs[n,regime]=p
        q=r["parity"]
        gates=("full_same_mode_trace_and_checkpoint_exact","full_independent_reference_existing_tolerances",
               "split_checkpoint_exact","cross_restore_exact","inhibitory_weights_unchanged")
        keys(q,(*gates,"spike_comparisons_same_mode","analog_comparisons_same_mode",
                "middle_checkpoint_sha256","final_checkpoint_sha256","measured_activity"))
        require(all(q[k] is True for k in gates) and digest(q["middle_checkpoint_sha256"])
                and digest(q["final_checkpoint_sha256"]),"actual trace or checkpoint gate missing")
        same(q["spike_comparisons_same_mode"],STEPS*n,"actual spike denominator differs")
        same(q["analog_comparisons_same_mode"],4*STEPS*n,"actual analog denominator differs")
        spike_checks+=q["spike_comparisons_same_mode"];analog_checks+=q["analog_comparisons_same_mode"]
        spikes,learned,arrival,post,elig,budget=ACTIVITY[n,regime]
        same(q["measured_activity"],{"emitted_spikes":spikes,"spike_fraction":spikes/(STEPS*n),
             "changed_batch_edges_from_start":learned,"nonzero_arrival_trace_final":arrival,
             "nonzero_post_trace_final":post,"nonzero_eligibility_final":elig,
             "configured_budget_nS":budget,"reward_nonzero_steps":2},"actual learning activity differs")
        require(0<spikes<=STEPS*n and 0<learned<=e and 0<arrival<=e and 0<post<=n
                and 0<elig<=e,"actual learning nonvacuity differs")
        same(r["storage"],{"baseline":retained(n,e),"candidate":retained(n,e),
             "actual_removed_unique_backing_bytes":0,
             "both_compact_receipts":{"baseline":compact_receipt(n,e),"candidate":compact_receipt(n,e)},
             "both_removed_original_endpoint_references_released":True,
             "canonical_and_guard_values_exact":True},"actual equal retained storage/receipt differs")
        same(r["guard_diagnostic"],{arm:guard_diagnostic(e,arm) for arm in ARMS},
             "actual untimed guard observations or modeled source requests differ")
        same(r["public_parity_endpoint_call_counts"],{"baseline_original":12,
             "candidate_original_fallback":12 if e<=TILE else 0,
             "candidate_scratch":12 if e>TILE else 0},"actual public path differs")
        prep=r["single_preparation_ns_not_distribution"]
        keys(prep,("baseline","candidate"))
        require(all(type(v) is int and v>0 for v in prep.values()),"invalid preparation sample")
        same(r["preparation_order"],orders(2,index%2)[0],"preparation order differs")
        same(r["warmup_order_discarded"],orders(2,index%2),"warmup order differs")
        same(r["measured_pair_order"],orders(REPEATS,index%2),"retained pair order differs")
        t=r["timing"]
        a,b=t["baseline"]["samples_ns"],t["candidate"]["samples_ns"]
        same(t,paired(a,b),"actual paired distribution differs")
        same(t["candidate_wins"],EXPECTED_WINS[index],"actual candidate win count differs")
        same(t["ties"],0,"actual tie count differs")
        same(t["paired_median_ratio"],EXPECTED_RATIOS[index],"actual paired ratio differs")
        pair_count+=len(a);duration_count+=len(a)+len(b)
    same([spike_checks,analog_checks,pair_count,duration_count],[36864,147456,24,48],
         "actual full trace or timing coverage changed")
    for n in SIZES:
        a,b=inputs[n,"stress"],inputs[n,"sparse"]
        require(all(a[k]==b[k] for k in ("configuration_fingerprint","full_reward_sha256","timed_reward_sha256"))
                and a["full_stimulus_sha256"]!=b["full_stimulus_sha256"]
                and a["timed_stimulus_sha256"]!=b["timed_stimulus_sha256"]
                and ACTIVITY[n,"sparse"][0]<ACTIVITY[n,"stress"][0]
                and ACTIVITY[n,"sparse"][-1]==ACTIVITY[n,"stress"][-1],"actual same-size contrast differs")


class CompactScratchScreen52404625866Archive(unittest.TestCase):
    def setUp(self):
        self.raw=ordinary_bytes(RESULTS/RAW,RAW_BYTES)
        self.meta=ordinary_bytes(RESULTS/META,META_BYTES)
        self.report,self.provenance=read_archive(self.raw,self.meta)

    def test_immutable_public_provenance(self):
        p=self.provenance
        keys(p,("kind","workflow","checkout","capture","limitations"))
        same(p["kind"],"compact_graph_guard_scratch_screen_52404625866_public_provenance_v1","provenance kind differs")
        same(p["workflow"],{"id":472212336,"path":".github/workflows/compact-guard-scratch-cpu-screen.yml",
             "source_git_blob":WORKFLOW_BLOB,"commit":WORKFLOW,"ref":"refs/heads/main",
             "run_id":52404625866,"run_number":1,"run_attempt":1,"event":"workflow_dispatch",
             "conclusion":"success","profile":"compact_cpu_guard_scratch_screen",
             "successful_job_id":162101415828,"successful_job":"compact-guard-scratch-screen",
             "completed_job_count":1,"runner_label_from_workflow":"ubuntu-latest",
             "receipt_done_marker_utc":"2026-12-28T23:03:54.5769599Z"},"actual public run identity differs")
        same(p["checkout"],{"commit":CHECKOUT,"tree":CHECKOUT_TREE,"source_base_commit":BASE,
             "source_base_tree":TREE,"measurement_source_sha256":SOURCES,
             "source_pin_map_canonical_sha256":PIN_MAP_SHA},"actual checkout provenance differs")
        same(p["capture"],{"raw":{"bytes":RAW_BYTES,"sha256":RAW_SHA},
             "gzip":{"bytes":7157,"sha256":"383d300c0faaa60d7be918a2390416312eeb365d749d5afa3b501604f0affe73"},
             "marker_excerpt":{"bytes":12517,"sha256":"cadc066ac25050985da90eb44c4062bb40f103971b21c9ba0615e784a450f9e0"},
             "base64":{"characters":9544,"chunks":19,
                       "sha256":"74a7d2243daf0e185d94d740dbe6162c9813e82a77c9cd3f0e5b493ad4b4e91e"},
             "stdout":{"bytes":40,"sha256":sha(b"completed screen 4 scratch matched rows\n")},
             "stderr":{"bytes":0,"sha256":sha(b"")},"exit":0,"done":"completed_small_scratch_screen",
             "numpy_distribution":"2.6.0","artifact_uploaded_by_screen":False,
             "raw_transport_verified":True,"typed_receipt_validated_in_pure_namespace":True},
             "actual raw capture provenance differs")
        attributes=(ROOT/".gitattributes").read_text(encoding="utf-8").splitlines()
        for name in (RAW,META):
            self.assertIn(f"evaluation/results/{name} -text",attributes)

    def test_actual_four_unstacked_scratch_learning_rows(self):
        verify_report(self.report)

    def test_immutable_bytes_and_independent_failed_gates_reject(self):
        with self.assertRaises(ValueError):
            read_archive(self.raw+b" ",self.meta)
        with self.assertRaises(ValueError):
            read_archive(self.raw,self.meta+b" ")
        mutations=(
            (("rows",0,"parity","cross_restore_exact"),False),
            (("rows",1,"parity","measured_activity","configured_budget_nS"),99.0),
            (("rows",2,"storage","candidate","canonical_graph"),1),
            (("rows",2,"guard_diagnostic","candidate","scratch_tensor_objects_released"),0),
            (("rows",3,"public_parity_endpoint_call_counts","candidate_scratch"),0),
            (("rows",3,"timing","baseline","samples_ns"),[1,2]),
            (("rows",2,"timing","paired_median_ratio"),1.5),
        )
        for path,new in mutations:
            x=decode(self.raw);target=x
            for name in path[:-1]:target=target[name]
            target[path[-1]]=new
            with self.subTest(path=path),self.assertRaises(ValueError):
                verify_report(x)


if __name__=="__main__":
    unittest.main()
