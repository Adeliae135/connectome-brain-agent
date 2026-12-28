"""Immutable actual small CPU result, stdlib-only. No runtime/source imports."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results"
RAW = "compact_cpu_storage_screen_225.json"
META = "compact_cpu_storage_screen_225_provenance.json"
RAW_SHA = "f197f6aee53aa4a70191bb1adbaf5944dbf544819463da1a1868a37756616879"
META_SHA = "b5d91b40161e260fa6a173e49dfad3a5cabec4e04534004ba4ae59fecac5810a"
META_BYTES = 2956
BASE, TREE = "2a043b0dfacc6fdaedbf4d11f4bf13fd9993fa38", "5275b2bb8c0910653ecee6d274f54fb69ef3a895"
CHECKOUT = "f3be3255ca226292880d81f9d44a09de18045c69"
CHECKOUT_TREE = "12b77af7a4290c634683e837492d86cbd81278a3"
WORKFLOW = "29b90ff23591d304e9fb92ca3fcfa9619a9fc227"
WORKFLOW_BLOB = "ac3964ab59fe26482b88ee6789e2c77eac882cfa"
SOURCES = {
    "compact_cpu_storage_measurement.py": "9818494c73e01d8a39cd466472fe522e4f9519c545f921d69f7a41bbfd1c3513",
    "compact_cpu_storage_measurement_plan.py": "6a31e42c4b22588b2c4f0fad3887ef0ed21d5fe4196a0fc570873046b042ffc4",
}
PIN_MAP_SHA = "46599e9568d84bd592f0d88cfac7cf39ce34d4413f7c9278e41dfbec068a6098"
MODES = (
    ("active_csr_group_copies", "active_csr", 12),
    ("fused_i32_endpoint_guards", "fused_active_csr_i32", 8),
)
SIZES, REGIMES, STEPS, REPEATS = (128, 1024), ("stress", "sparse"), 16, 6
CATEGORIES = ("group_projection", "global_projection", "graph_guard_and_sign", "canonical_graph")
EXPECTED_ACTIVITY = {
    (128, "stress"): (214, 1615, 2048, 128, 1615, 5.5),
    (128, "sparse"): (10, 22, 232, 16, 24, 5.5),
    (1024, "stress"): (1707, 13148, 16384, 1024, 13148, 6.75),
    (1024, "sparse"): (55, 88, 1307, 88, 99, 6.75),
}
EXPECTED_WINS = (4, 0, 1, 1, 3, 0, 2, 1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def ordinary_bytes(path):
    require(path.is_file() and not path.is_symlink(), "missing/nonregular archived evidence")
    return path.read_bytes()


def strict_pairs(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "duplicate evidence key")
        out[k] = v
    return out


def reject_constant(_):
    raise ValueError("nonfinite JSON constant")


def finite_float(value):
    number = float(value)
    require(math.isfinite(number), "nonfinite JSON number")
    return number


def decode(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=strict_pairs,
                      parse_constant=reject_constant, parse_float=finite_float)


def read_archive(raw, meta):
    require(len(raw) == 48572 and sha(raw) == RAW_SHA, "immutable actual report changed")
    require(len(meta) == META_BYTES and sha(meta) == META_SHA, "immutable provenance changed")
    return decode(raw), decode(meta)


def digest(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def distribution(samples):
    require(len(samples) == REPEATS and all(type(t) is int and t > 0 for t in samples),
            "incomplete actual samples")
    median = statistics.median(samples)
    return {"samples_ns": samples, "median_ns": median, "min_ns": min(samples),
            "max_ns": max(samples), "median_absolute_deviation_ns":
            statistics.median(abs(t-median) for t in samples),
            "median_steps_per_second": STEPS*1e9/median}


def paired(a, b):
    ratios = [x/y for x, y in zip(a, b, strict=True)]
    return {"baseline": distribution(a), "candidate": distribution(b),
            "paired_baseline_over_candidate": ratios,
            "paired_median_ratio": statistics.median(ratios),
            "candidate_wins": sum(x > y for x, y in zip(a, b, strict=True)),
            "candidate_slower": sum(x < y for x, y in zip(a, b, strict=True)),
            "ties": sum(x == y for x, y in zip(a, b, strict=True))}


def orders(count, offset):
    return [["baseline", "candidate"] if (i+offset) % 2 == 0 else
            ["candidate", "baseline"] for i in range(count)]


def verify_report(d):
    require(d["schema"] == "compact_cpu_storage_measurement_v1" and d["status"] == "completed"
            and d["profile"] == "screen" and d["timing_measurement_claim_allowed"] is True,
            "not the actual completed small screen")
    require(d["source_base_commit"] == BASE and d["source_base_tree"] == TREE
            and d["measurement_source_sha256"] == SOURCES, "historical source bound differs")
    pins = d["existing_source_blob_pins"]
    require(len(pins) == 51 and all(type(k) is str and type(v) is str and len(v) == 40
            and all(c in "0123456789abcdef" for c in v) for k, v in pins.items())
            and sha(json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()) == PIN_MAP_SHA,
            "historical 51-file source pins changed")
    require(d["runtime"] == {"python": "3.12.16", "torch": "2.16.0+cpu",
            "system": "Linux", "release": "7.0.0-1021-aws", "machine": "x86_64",
            "processor": "unknown", "cpu_threads": 1, "torch_interop_threads": 2,
            "device": "cpu", "dtype": "float32"}, "actual CPU environment differs")
    require(d["configuration"] == {"seed": 20261223, "prefix_steps": 8, "timed_steps": 16,
            "chunk_steps": 8, "dt_ms": .2, "substeps": 2, "batch": 1, "edges_per_neuron": 16,
            "sizes": [128, 1024], "regimes": ["stress", "sparse"], "rule": "competitive",
            "warmups_per_arm": 2, "repeats_per_arm": 6, "guard_tile": 4096,
            "all_simulated_outer_steps": 2656, "internal_deadline_seconds": 180},
            "actual frozen condition differs")
    expected = [(n, regime, name, mode, drop) for n in SIZES for regime in REGIMES
                for name, mode, drop in MODES]
    require(len(d["rows"]) == len(expected) == 8, "missing independent rows")
    shared, spike_checks, analog_checks = {}, 0, 0
    for i, (r, (n, regime, name, mode, drop)) in enumerate(zip(d["rows"], expected, strict=True)):
        e = 16*n
        require((r["neurons"], r["edges"], r["stimulus_profile"], r["comparison"],
                 r["own_original_projection_mode"]) == (n, e, regime, name, mode)
                and r["never_combined"] is True and r["every_stream_full_final_and_start_checkpoint_exact"] is True,
                "matched unstacked condition differs")
        inputs = r["input_and_start_pins"]
        require(set(inputs) == {"configuration_fingerprint", "full_stimulus_sha256", "full_reward_sha256",
                                 "timed_stimulus_sha256", "timed_reward_sha256", "start_checkpoint_sha256"}
                and all(digest(v) for v in inputs.values())
                and shared.setdefault((n, regime), inputs) == inputs, "actual shared input pins differ")
        q = r["parity"]
        require(all(q[k] is True for k in ("full_same_mode_trace_and_checkpoint_exact",
                  "full_independent_reference_existing_tolerances", "split_checkpoint_exact",
                  "cross_restore_exact", "inhibitory_weights_unchanged"))
                and digest(q["middle_checkpoint_sha256"]) and digest(q["final_checkpoint_sha256"])
                and q["spike_comparisons_same_mode"] == STEPS*n
                and q["analog_comparisons_same_mode"] == 4*STEPS*n, "actual parity/coverage differs")
        spike_checks += q["spike_comparisons_same_mode"]
        analog_checks += q["analog_comparisons_same_mode"]
        s, learned, arrival, post, elig, budget = EXPECTED_ACTIVITY[n, regime]
        require(q["measured_activity"] == {"emitted_spikes": s, "spike_fraction": s/(STEPS*n),
                "changed_batch_edges_from_start": learned, "nonzero_arrival_trace_final": arrival,
                "nonzero_post_trace_final": post, "nonzero_eligibility_final": elig,
                "configured_budget_nS": budget, "reward_nonzero_steps": 2}
                and 0 < s <= STEPS*n and 0 < learned <= e and 0 < arrival <= e
                and 0 < post <= n and 0 < elig <= e, "actual activity/learning differs")
        storage = r["storage"]
        group = name == "active_csr_group_copies"
        category = "group_projection" if group else "graph_guard_and_sign"
        a = dict(group_projection=36*e+8*8*(n+1) if group else 0,
                 global_projection=0 if group else 4*(2*e+n+1),
                 graph_guard_and_sign=22*e, canonical_graph=21*e)
        b = dict(a)
        b[category] -= drop*e
        for x in (a, b):
            x["four_category_subtotal"] = sum(x[k] for k in CATEGORIES)
        require(storage["baseline"] == a and storage["candidate"] == b
                and storage["removed_category"] == category
                and storage["actual_removed_unique_backing_bytes"] == drop*e,
                "actual four-category storage/accounting differs")
        receipt = storage["candidate_existing_receipt"]
        require(receipt["preparation_peak_measured"] is False, "unexpected peak claim")
        if group:
            require(receipt["groups"] == 8 and receipt["actual_before_unique_storage_bytes"] == a[category]
                    and receipt["actual_after_unique_storage_bytes"] == b[category]
                    and receipt["actual_removed_unique_storage_bytes"] == drop*e
                    and receipt["allocator_memory_measured"] is False, "actual group receipt differs")
        else:
            require(receipt["actual_old_unique_guard_bytes"] == a[category]
                    and receipt["actual_new_unique_guard_bytes"] == b[category]
                    and receipt["actual_removed_unique_guard_bytes"] == drop*e
                    and receipt["array_allocator_memory_measured"] is False
                    and receipt["runtime_throughput_measured"] is False, "actual guard receipt differs")
        offset = ((i//2)+(i%2))%2
        prep = r["single_preparation_ns_not_distribution"]
        require(set(prep) == {"baseline", "candidate"} and all(type(v) is int and v > 0 for v in prep.values())
                and r["preparation_order"] == orders(2, offset)[0]
                and r["warmup_order_discarded"] == orders(2, offset)
                and r["measured_pair_order"] == orders(REPEATS, offset), "actual timing schedule differs")
        t = r["timing"]
        require(t == paired(t["baseline"]["samples_ns"], t["candidate"]["samples_ns"])
                and t["candidate_wins"] == EXPECTED_WINS[i] and t["ties"] == 0,
                "actual paired distribution differs")
    require((spike_checks, analog_checks) == (73728, 294912), "full pair trace coverage changed")
    require(all(EXPECTED_ACTIVITY[n, "sparse"][0] < EXPECTED_ACTIVITY[n, "stress"][0] for n in SIZES),
            "actual sparse/stress contrast missing")


class CompactCPUStorageScreen225Archive(unittest.TestCase):
    def setUp(self):
        self.raw = ordinary_bytes(RESULTS / RAW)
        self.meta = ordinary_bytes(RESULTS / META)
        self.report, self.provenance = read_archive(self.raw, self.meta)

    def test_immutable_public_provenance(self):
        p = self.provenance
        self.assertEqual(p["kind"], "compact_cpu_storage_screen_225_public_provenance_v1")
        self.assertEqual(p["workflow"], {"id": 460532285, "path": ".github/workflows/repository-module-benchmarks.yml",
            "source_git_blob": WORKFLOW_BLOB, "commit": WORKFLOW, "ref": "refs/heads/main",
            "run_id": 52381068572, "run_number": 225, "run_attempt": 1, "event": "workflow_dispatch",
            "conclusion": "success", "profile": "compact_cpu_storage_screen",
            "successful_job_id": 162021480571, "successful_job": "compact-cpu-storage-screen",
            "skipped_job_id": 162021483694, "skipped_job": "cpu-benchmark",
            "runner_label_from_workflow": "ubuntu-latest",
            "created_at": "2026-12-28T20:39:32Z", "run_updated_at": "2026-12-28T20:40:35Z"})
        self.assertEqual(p["checkout"], {"commit": CHECKOUT, "tree": CHECKOUT_TREE,
                         "source_base_commit": BASE, "source_base_tree": TREE,
                         "measurement_source_sha256": SOURCES, "source_pin_map_canonical_sha256": PIN_MAP_SHA})
        self.assertEqual(p["capture"]["raw"], {"bytes": 48572, "sha256": RAW_SHA})
        self.assertEqual(p["capture"]["gzip"], {"bytes": 7612, "sha256": "8a578c56a003646313925da42e0ca0ec6ed9ee81d378cb589736fd99df444143"})
        self.assertEqual(p["capture"]["marker_excerpt"], {"bytes": 12833, "sha256": "665a45618fce9cb6132d415ebd4fa2ec768427813057612c14b058a5943dc85a"})
        self.assertEqual(p["capture"]["base64"], {"characters": 10152, "chunks": 20, "sha256": "d2ff274b58e947776c05235dec05479cd41245898aac5814f8cba95404f77257"})
        self.assertEqual(p["capture"]["stdout"], {"bytes": 44, "sha256": sha(b"completed screen 8 independent matched rows\n")})
        self.assertEqual(p["capture"]["stderr"], {"bytes": 0, "sha256": sha(b"")})
        self.assertEqual(p["capture"]["exit"], 0)
        self.assertEqual(p["capture"]["done"], "completed_small_screen")
        self.assertEqual(p["capture"]["numpy_distribution"], "2.6.0")
        self.assertFalse(p["capture"]["artifact_uploaded_by_screen"])
        self.assertTrue(p["capture"]["raw_transport_verified"])
        attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
        for name in (RAW, META):
            self.assertIn(f"evaluation/results/{name} -text", attributes.splitlines())

    def test_actual_eight_independent_full_learning_rows(self):
        verify_report(self.report)

    def test_immutable_bytes_and_failed_gate_reject(self):
        with self.assertRaises(ValueError):
            read_archive(self.raw+b" ", self.meta)
        with self.assertRaises(ValueError):
            read_archive(self.raw, self.meta+b" ")
        # Independent gate (not only the immutable byte hash).
        altered = decode(self.raw)
        altered["rows"][0]["parity"]["cross_restore_exact"] = False
        with self.assertRaises(ValueError):
            verify_report(altered)
        altered = decode(self.raw)
        altered["rows"][3]["storage"]["candidate"]["canonical_graph"] -= 1
        with self.assertRaises(ValueError):
            verify_report(altered)
        altered = decode(self.raw)
        altered["rows"][7]["timing"]["baseline"]["samples_ns"].pop()
        with self.assertRaises(ValueError):
            verify_report(altered)


if __name__ == "__main__":
    unittest.main()
