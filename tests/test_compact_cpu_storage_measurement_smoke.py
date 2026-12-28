"""Mandatory bounded child smoke; never infer a timing benefit."""
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from evaluation.compact_cpu_storage_measurement_plan import (
    BASE_COMMIT, BASE_TREE, BASELINE, CANDIDATE, CHUNK, COMPARISONS,
    EDGES_PER_CELL, PREFIX, SEED, STEPS, THREADS, TILE, ordered_pairs,
    paired_distribution, plan,
)

ROOT=Path(__file__).resolve().parents[1]
RUNNER=ROOT/"evaluation/compact_cpu_storage_measurement.py"
PLAN=ROOT/"evaluation/compact_cpu_storage_measurement_plan.py"
SMOKE_TIMEOUT_SECONDS=110
MAX_SMOKE_JSON_BYTES=256*1024


def _no_duplicate_keys(pairs):
    out={}
    for k,v in pairs:
        if k in out:
            raise ValueError("duplicate smoke JSON key")
        out[k]=v
    return out


def _no_nonfinite_constant(value):
    raise ValueError("nonfinite smoke JSON constant: "+value)


def _finite_float(value):
    number=float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite smoke JSON number")
    return number


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_blob_pins():
    # Inspect the exact staged runner as inert AST; do not import Torch or
    # execute the runner in the pytest parent process.
    tree=ast.parse(RUNNER.read_bytes())
    matches=[n.value for n in tree.body if isinstance(n,ast.Assign)
             and any(isinstance(k,ast.Name) and k.id=="SOURCE_BLOBS" for k in n.targets)]
    if len(matches)!=1:
        raise ValueError("runner source pin declaration missing or ambiguous")
    value=ast.literal_eval(matches[0])
    if type(value) is not dict or len(value)!=51:
        raise ValueError("unexpected runner source pin map")
    for path,expected in value.items():
        if type(path) is not str or type(expected) is not str or len(expected)!=40:
            raise ValueError("unexpected source pin form")
    return value


class CompactCPUStorageMeasurementSmoke(unittest.TestCase):
    def test_actual_two_unstacked_matching_modes(self):
        p=plan("smoke")
        self.assertLess(SMOKE_TIMEOUT_SECONDS,120)
        self.assertTrue(sys.executable)
        with tempfile.TemporaryDirectory(prefix="compact-cpu-storage-smoke-") as directory:
            output=Path(directory)/"smoke.json"
            self.assertFalse(output.exists())
            # Direct child, no shell or recursion. subprocess.run kills and
            # waits for this child if the timeout expires. No Torch import or
            # actual circuit invocation in the parent test process.
            try:
                result=subprocess.run(
                    [sys.executable,"-m","evaluation.compact_cpu_storage_measurement",
                     "--profile","smoke","--output",str(output)],
                    cwd=ROOT,capture_output=True,timeout=SMOKE_TIMEOUT_SECONDS,check=False,
                )
            except subprocess.TimeoutExpired:
                self.fail("mandatory compact CPU smoke exceeded 110s child-process timeout")
            self.assertEqual(result.returncode,0,
                             "smoke child exited nonzero: "+
                             result.stderr.decode("utf-8",errors="replace")[-2000:])
            self.assertEqual(result.stdout.splitlines(),[b"completed smoke 2 independent matched rows"])
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size,0)
            self.assertLessEqual(output.stat().st_size,MAX_SMOKE_JSON_BYTES)
            raw=output.read_bytes()
            report=json.loads(raw.decode("utf-8"),object_pairs_hook=_no_duplicate_keys,
                              parse_constant=_no_nonfinite_constant,parse_float=_finite_float)

        self.assertEqual(report["schema"],"compact_cpu_storage_measurement_v1")
        self.assertEqual(report["status"],"completed")
        self.assertEqual(report["profile"],"smoke")
        self.assertIs(report["timing_measurement_claim_allowed"],False)
        self.assertEqual(report["source_base_commit"],BASE_COMMIT)
        self.assertEqual(report["source_base_tree"],BASE_TREE)
        self.assertEqual(report["existing_source_blob_pins"],_source_blob_pins())
        self.assertEqual(report["measurement_source_sha256"],{
            RUNNER.name:_sha256(RUNNER), PLAN.name:_sha256(PLAN)})
        self.assertEqual(report["runtime"]["device"],"cpu")
        self.assertEqual(report["runtime"]["dtype"],"float32")
        self.assertEqual(report["runtime"]["cpu_threads"],THREADS)
        self.assertGreater(report["runtime"]["torch_interop_threads"],0)
        self.assertEqual(report["configuration"],{
            "seed":SEED,"prefix_steps":PREFIX,"timed_steps":STEPS,"chunk_steps":CHUNK,
            "dt_ms":.2,"substeps":2,"batch":1,"edges_per_neuron":EDGES_PER_CELL,
            "sizes":list(p.sizes),"regimes":list(p.regimes),"rule":"competitive",
            "warmups_per_arm":p.warmups,"repeats_per_arm":p.repeats,"guard_tile":TILE,
            "all_simulated_outer_steps":p.max_simulated_outer_steps,
            "internal_deadline_seconds":p.internal_seconds})

        rows=report["rows"]
        self.assertEqual(len(rows),2)
        self.assertEqual([r["comparison"] for r in rows],[c[0] for c in COMPARISONS])
        self.assertEqual(rows[0]["input_and_start_pins"],rows[1]["input_and_start_pins"])
        pins=rows[0]["input_and_start_pins"]
        self.assertEqual(set(pins),{"configuration_fingerprint","full_stimulus_sha256",
                                  "full_reward_sha256","timed_stimulus_sha256",
                                  "timed_reward_sha256","start_checkpoint_sha256"})
        for digest in pins.values():
            self.assertRegex(digest,r"^[0-9a-f]{64}$")
        for i,(row,(comparison,mode,bytes_per_edge)) in enumerate(zip(rows,COMPARISONS,strict=True)):
            with self.subTest(comparison=comparison):
                n=p.sizes[0]; edges=n*EDGES_PER_CELL
                self.assertEqual(row["neurons"],n)
                self.assertEqual(row["edges"],edges)
                self.assertEqual(row["stimulus_profile"],"stress")
                self.assertEqual(row["own_original_projection_mode"],mode)
                self.assertIs(row["never_combined"],True)
                self.assertIs(row["every_stream_full_final_and_start_checkpoint_exact"],True)
                parity=row["parity"]
                for k in ("full_same_mode_trace_and_checkpoint_exact",
                          "full_independent_reference_existing_tolerances",
                          "split_checkpoint_exact","cross_restore_exact","inhibitory_weights_unchanged"):
                    self.assertIs(parity[k],True)
                self.assertRegex(parity["middle_checkpoint_sha256"],r"^[0-9a-f]{64}$")
                self.assertRegex(parity["final_checkpoint_sha256"],r"^[0-9a-f]{64}$")
                self.assertEqual(parity["spike_comparisons_same_mode"],STEPS*n)
                self.assertEqual(parity["analog_comparisons_same_mode"],4*STEPS*n)
                for k in ("emitted_spikes","changed_batch_edges_from_start",
                          "nonzero_arrival_trace_final","nonzero_post_trace_final",
                          "nonzero_eligibility_final"):
                    self.assertGreater(parity["measured_activity"][k],0)

                storage=row["storage"]
                self.assertEqual(storage["actual_removed_unique_backing_bytes"],bytes_per_edge*edges)
                drop="group_projection" if comparison=="active_csr_group_copies" else "graph_guard_and_sign"
                self.assertEqual(storage["removed_category"],drop)
                a,b=storage[BASELINE],storage[CANDIDATE]
                categories=("group_projection","global_projection","graph_guard_and_sign","canonical_graph")
                self.assertEqual(a["canonical_graph"],21*edges)
                self.assertEqual(b["canonical_graph"],21*edges)
                self.assertEqual(a["graph_guard_and_sign"],22*edges)
                for k in categories:
                    self.assertEqual(a[k]-b[k],bytes_per_edge*edges if k==drop else 0)
                self.assertEqual(a["four_category_subtotal"],sum(a[k] for k in categories))
                self.assertEqual(b["four_category_subtotal"],sum(b[k] for k in categories))
                self.assertEqual(a["four_category_subtotal"]-b["four_category_subtotal"],bytes_per_edge*edges)
                receipt=storage["candidate_existing_receipt"]
                self.assertIs(receipt["preparation_peak_measured"],False)
                if comparison=="active_csr_group_copies":
                    self.assertEqual(a["global_projection"],0)
                    self.assertEqual(b["global_projection"],0)
                    self.assertIs(receipt["allocator_memory_measured"],False)
                    self.assertEqual(receipt["actual_before_unique_storage_bytes"],a[drop])
                    self.assertEqual(receipt["actual_after_unique_storage_bytes"],b[drop])
                    self.assertEqual(receipt["actual_removed_unique_storage_bytes"],bytes_per_edge*edges)
                else:
                    self.assertEqual(a["group_projection"],0)
                    self.assertEqual(b["group_projection"],0)
                    self.assertEqual(a["global_projection"],4*(2*edges+n+1))
                    self.assertEqual(b["global_projection"],a["global_projection"])
                    self.assertIs(receipt["array_allocator_memory_measured"],False)
                    self.assertIs(receipt["runtime_throughput_measured"],False)
                    self.assertEqual(receipt["actual_old_unique_guard_bytes"],a[drop])
                    self.assertEqual(receipt["actual_new_unique_guard_bytes"],b[drop])
                    self.assertEqual(receipt["actual_removed_unique_guard_bytes"],bytes_per_edge*edges)
                self.assertEqual(row["preparation_order"],list(ordered_pairs(2,i)[0]))
                prep=row["single_preparation_ns_not_distribution"]
                self.assertEqual(set(prep),{BASELINE,CANDIDATE})
                for duration in prep.values():
                    self.assertIs(type(duration),int)
                    self.assertGreater(duration,0)
                self.assertEqual(row["warmup_order_discarded"],[list(x) for x in ordered_pairs(p.warmups,i)])
                self.assertEqual(row["measured_pair_order"],[list(x) for x in ordered_pairs(p.repeats,i)])
                timing=row["timing"]
                samples_a=timing[BASELINE]["samples_ns"]
                samples_b=timing[CANDIDATE]["samples_ns"]
                self.assertEqual(len(samples_a),p.repeats)
                self.assertEqual(len(samples_b),p.repeats)
                self.assertEqual(timing,paired_distribution(samples_a,samples_b))
                self.assertEqual(len(timing["paired_baseline_over_candidate"]),p.repeats)
                # No assertion about speed ratio, wins, or ranking.


if __name__=="__main__":
    unittest.main()
