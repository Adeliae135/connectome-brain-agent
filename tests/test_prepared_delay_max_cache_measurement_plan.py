"""Frozen delay-cache measurement arithmetic and fabricated receipt rejection only."""
from copy import deepcopy
import hashlib
import json
import unittest

from evaluation.prepared_delay_max_cache_measurement_plan import (
    ARMS, BASE_COMMIT, BASE_TREE, BASELINE, CANDIDATE, COMPARISON, EDGES_PER_CELL,
    MAX_RAW_BYTES, MEASUREMENT_FILES, MODE, SCHEMA, SCOPE, SEED, SOURCE_BLOBS, STEPS,
    configuration, exact_equal, expected_budget_nS, expected_diagnostic,
    expected_storage, ordered_pairs, paired_distribution, plan, retained_storage,
    row_outer_steps,
)
from evaluation.prepared_delay_max_cache_measurement_receipt import validate_receipt

# These are fabricated typed records, not runtime samples or results.
SYNTHETIC_HASHES={name:hashlib.sha256(name.encode()).hexdigest() for name in MEASUREMENT_FILES}


def _hash(label):
    return hashlib.sha256(label.encode()).hexdigest()


def _wire(value):
    return json.dumps(value,allow_nan=False,separators=(",",":")).encode("utf-8")


def fabricated(profile):
    p=plan(profile)
    rows=[]
    for n in p.sizes:
        for regime in p.regimes:
            index=len(rows);e=n*EDGES_PER_CELL
            a=[1_000_000+1000*i for i in range(p.repeats)]
            b=[1_001_000-100*i for i in range(p.repeats)]
            stress=regime=="stress";spikes=10 if stress else 2
            activity={"emitted_spikes":spikes,"spike_fraction":spikes/(STEPS*n),
                      "changed_batch_edges_from_start":3 if stress else 1,
                      "nonzero_arrival_trace_final":2,"nonzero_post_trace_final":1,
                      "nonzero_eligibility_final":2,"configured_budget_nS":expected_budget_nS(n),
                      "reward_nonzero_steps":2}
            pins={"start_checkpoint_sha256":_hash(f"prefix{n}{regime}"),
                  "middle_checkpoint_sha256":_hash(f"middle{n}{regime}"),
                  "final_checkpoint_sha256":_hash(f"final{n}{regime}"),
                  "graph_guard_digest_sha256":_hash(f"graph{n}")}
            rows.append({"neurons":n,"edges":e,"stimulus_profile":regime,
                         "comparison":COMPARISON,"own_original_projection_mode":MODE,
                         "arms":dict(ARMS),"never_combined":True,
                         "input_and_start_pins":{
                             "configuration_fingerprint":_hash(f"cfg{n}"),
                             "full_stimulus_sha256":_hash(f"all-drive{n}{regime}"),
                             "full_reward_sha256":_hash(f"all-reward{n}"),
                             "timed_stimulus_sha256":_hash(f"timed-drive{n}{regime}"),
                             "timed_reward_sha256":_hash(f"timed-reward{n}"),
                             "start_checkpoint_sha256":_hash(f"prefix{n}{regime}")},
                         "storage":expected_storage(n),
                         "delay_diagnostic":{arm:expected_diagnostic(n,arm,pins)
                                             for arm in (BASELINE,CANDIDATE)},
                         "exact_original_engine_and_binding_checks":True,
                         "graph_guard_digest_sha256":pins["graph_guard_digest_sha256"],
                         "parity":{"full_same_mode_trace_and_checkpoint_exact":True,
                                   "full_independent_reference_existing_tolerances":True,
                                   "split_checkpoint_exact":True,"cross_restore_exact":True,
                                   "inhibitory_weights_unchanged":True,
                                   "middle_checkpoint_sha256":_hash(f"middle{n}{regime}"),
                                   "final_checkpoint_sha256":_hash(f"final{n}{regime}"),
                                   "spike_comparisons_same_mode":STEPS*n,
                                   "analog_comparisons_same_mode":4*STEPS*n,
                                   "measured_activity":activity},
                         "single_preparation_ns_not_distribution":{BASELINE:100_000,CANDIDATE:110_000},
                         "preparation_order":list(ordered_pairs(2,index%2)[0]),
                         "warmup_order_discarded":[list(x) for x in ordered_pairs(p.warmups,index%2)],
                         "measured_pair_order":[list(x) for x in ordered_pairs(p.repeats,index%2)],
                         "every_stream_full_final_and_start_checkpoint_exact":True,
                         "timing":paired_distribution(a,b)})
    return {"schema":SCHEMA,"status":"completed","profile":profile,
            "timing_measurement_claim_allowed":p.measurement_claim_allowed,
            "source_base_commit":BASE_COMMIT,"source_base_tree":BASE_TREE,
            "existing_source_blob_pins":dict(SOURCE_BLOBS),
            "measurement_source_sha256":dict(SYNTHETIC_HASHES),
            "runtime":{"python":"3.12.16","torch":"2.16.0+cpu","numpy":"2.6.0","system":"Linux",
                       "release":"fabricated","machine":"x86_64","processor":"unknown",
                       "cpu_threads":1,"torch_interop_threads":2,"device":"cpu","dtype":"float32",
                       "cuda_build":None,"hip_build":None},
            "configuration":configuration(p,p.max_simulated_outer_steps),
            "rows":rows,"scope":list(SCOPE)}


def _mt19937_words(seed):
    # Independent standard MT19937 32-bit reference calculation, not
    # Python random.seed (whose initialization differs) or a Torch import.
    state=[seed & 0xffffffff]
    for i in range(1,624):
        previous=state[-1]
        state.append((1812433253*(previous^(previous>>30))+i)&0xffffffff)
    while True:
        for i in range(624):
            combined=(state[i]&0x80000000)|(state[(i+1)%624]&0x7fffffff)
            state[i]=state[(i+397)%624]^(combined>>1)^(0x9908b0df if combined&1 else 0)
        for word in state:
            word^=word>>11
            word^=(word<<7)&0x9d2c5680
            word^=(word<<15)&0xefc60000
            word^=word>>18
            yield word & 0xffffffff


def _derive_budget(n):
    # Tagged v2.16.0 CPU serial randint consumes one uint32 word per
    # draw for these small ranges; transform is modulo range. The two
    # contiguous arrays are generated pre first, post second.
    rng=_mt19937_words(SEED+n)
    pre=[next(rng)%n for _ in range(n*EDGES_PER_CELL)]
    incoming=[0]*n
    excitatory=0
    for source in pre:
        target=next(rng)%n
        if source%5!=0:
            incoming[target]+=1
            excitatory+=1
    return excitatory,max(incoming),.25*max(incoming)


class DelayCacheMeasurementPlanTests(unittest.TestCase):
    def test_frozen_budget_independent_uint32_rng_derivation(self):
        rng=_mt19937_words(5489)
        self.assertEqual([next(rng) for _ in range(5)],
                         [3499211612,581869302,3890346734,3586334585,545404204])
        frozen={32:(397,19,4.75),128:(1615,22,5.5),1024:(13148,27,6.75)}
        for n,value in frozen.items():
            with self.subTest(n=n):
                self.assertEqual(_derive_budget(n),value)
                self.assertIs(type(expected_budget_nS(n)),float)
                self.assertEqual(expected_budget_nS(n),value[2])
        for n in (True,0,1025):
            with self.subTest(n=n),self.assertRaises(ValueError):
                expected_budget_nS(n)

    def test_frozen_work_and_pair_schedules(self):
        screen=plan("screen");smoke=plan("smoke")
        self.assertEqual((screen.sizes,screen.regimes,screen.warmups,screen.repeats,
                          screen.max_simulated_outer_steps,screen.internal_seconds),
                         ((128,1024),("stress","sparse"),2,6,1504,180))
        self.assertEqual((smoke.sizes,smoke.regimes,smoke.warmups,smoke.repeats,
                          smoke.max_simulated_outer_steps,smoke.internal_seconds),
                         ((32,),("stress",),2,2,248,90))
        self.assertEqual(row_outer_steps(screen),376);self.assertEqual(row_outer_steps(smoke),248)
        self.assertEqual(configuration(screen,1504)["outer_deadline_seconds"],240)
        self.assertEqual(configuration(smoke,248)["outer_deadline_seconds"],110)
        self.assertEqual(sum(16*n*2 for n in screen.sizes),36864)
        self.assertEqual(4*sum(16*n*2 for n in screen.sizes),147456)
        self.assertEqual(set(screen.sizes),{128,1024})
        self.assertIs(screen.measurement_claim_allowed,True)
        self.assertIs(smoke.measurement_claim_allowed,False)
        self.assertEqual(len(SOURCE_BLOBS),55)
        for count in (2,6):
            for offset in (0,1):
                pairs=ordered_pairs(count,offset)
                self.assertEqual(sum(a==BASELINE for a,b in pairs),count//2)
                self.assertTrue(all(set(pair)=={BASELINE,CANDIDATE} for pair in pairs))
        for profile in ("large","",None,True):
            with self.subTest(profile=profile),self.assertRaises(ValueError):
                plan(profile)
        for count in (0,True,1503,1504.0):
            with self.subTest(count=count),self.assertRaises(ValueError):
                configuration(screen,count)

    def test_exact_storage_and_configuration_scans_not_traffic_or_timing(self):
        self.assertEqual(retained_storage(32),{"group_projection":0,"global_projection":4228,
                         "graph_guard_and_sign":11264,"canonical_graph":10752,"four_category_subtotal":26244})
        self.assertEqual(retained_storage(128),{"group_projection":0,"global_projection":16900,
                         "graph_guard_and_sign":45056,"canonical_graph":43008,"four_category_subtotal":104964})
        self.assertEqual(retained_storage(1024),{"group_projection":0,"global_projection":135172,
                         "graph_guard_and_sign":360448,"canonical_graph":344064,"four_category_subtotal":839684})
        pins={k:"a"*64 for k in ("start_checkpoint_sha256","middle_checkpoint_sha256",
                                 "final_checkpoint_sha256","graph_guard_digest_sha256")}
        for n in (32,128,1024):
            old=expected_diagnostic(n,BASELINE,pins);new=expected_diagnostic(n,CANDIDATE,pins)
            self.assertEqual(old["observed_configuration_tuple_scans_per_chunk"],[6,6])
            self.assertEqual(new["observed_configuration_tuple_scans_per_chunk"],[0,0])
            self.assertEqual(old["observed_candidate_cache_hits_per_chunk"],[0,0])
            self.assertEqual(new["observed_candidate_cache_hits_per_chunk"],[6,6])
            self.assertEqual(old["source_level_logical_tuple_entries_visited"],12*n*EDGES_PER_CELL)
            self.assertEqual(new["source_level_logical_tuple_entries_visited"],0)
            self.assertEqual(expected_storage(n)["actual_removed_unique_backing_bytes"],0)
            self.assertEqual(expected_storage(n)[BASELINE],expected_storage(n)[CANDIDATE])
            self.assertFalse(expected_storage(n)["allocator_rss_peak_or_traffic_measured"])
        self.assertEqual(expected_diagnostic(1024,BASELINE,pins)["modeled_original_tuple_entries_per_two_chunk_stream"],196608)
        self.assertFalse(exact_equal(True,1));self.assertFalse(exact_equal(1,1.0))
        for n in (0,True,1025,4096):
            with self.subTest(n=n),self.assertRaises(ValueError):
                expected_storage(n)

    def test_fabricated_complete_receipt_accepted_for_both_profiles(self):
        for profile in ("smoke","screen"):
            d=fabricated(profile)
            with self.subTest(profile=profile):
                self.assertEqual(validate_receipt(_wire(d),profile,SYNTHETIC_HASHES),d)
        for system,torch,cuda in (("Linux","2.16.0+cu132","13.2"),
                                 ("Windows","2.16.0+cpu",None),("Darwin","2.16.0",None)):
            d=fabricated("smoke")
            d["runtime"].update(system=system,torch=torch,cuda_build=cuda,python="3.11.18")
            with self.subTest(system=system):
                validate_receipt(_wire(d),"smoke",SYNTHETIC_HASHES)

    def test_fabricated_malformed_receipt_fails_closed(self):
        base=fabricated("screen")
        mutations=(
            ("schema",("schema",),"old_schema"),
            ("incomplete",("status",),"partial"),
            ("wrong_profile",("profile",),"smoke"),
            ("wrong_claim",("timing_measurement_claim_allowed",),False),
            ("extra_top",("unexpected",),True),
            ("wrong_commit",("source_base_commit",),"0"*40),
            ("wrong_tree",("source_base_tree",),"0"*40),
            ("wrong_blob",("existing_source_blob_pins","evaluation/compact_graph_guard_storage.py"),"0"*40),
            ("wrong_source_hash",("measurement_source_sha256",MEASUREMENT_FILES[0]),"0"*64),
            ("unknown_torch",("runtime","torch"),"2.16.0+unreviewed"),
            ("cuda_build",("runtime","cuda_build"),"13.2"),
            ("wrong_system",("runtime","system"),"Windows"),
            ("wrong_machine",("runtime","machine"),"arm64"),
            ("bool_threads",("runtime","cpu_threads"),True),
            ("zero_interop",("runtime","torch_interop_threads"),0),
            ("wrong_steps",("configuration","all_simulated_outer_steps"),1503),
            ("float_steps",("configuration","all_simulated_outer_steps"),1504.0),
            ("wrong_outer_cap",("configuration","outer_deadline_seconds"),241),
            ("missing_rows",("rows",),base["rows"][:-1]),
            ("wrong_size",("rows",0,"neurons"),129),
            ("wrong_numpy",("runtime","numpy"),"2.5.0"),
            ("wrong_mode",("rows",0,"own_original_projection_mode"),"active_csr"),
            ("wrong_arm",("rows",0,"arms",CANDIDATE),"PreparedLearningCircuit"),
            ("mixed",("rows",0,"never_combined"),False),
            ("wrong_pin",("rows",0,"input_and_start_pins","start_checkpoint_sha256"),"bad"),
            ("contrast_config",("rows",1,"input_and_start_pins","configuration_fingerprint"),"0"*64),
            ("same_drive",("rows",1,"input_and_start_pins","timed_stimulus_sha256"),
                          base["rows"][0]["input_and_start_pins"]["timed_stimulus_sha256"]),
            ("retained_delta",("rows",0,"storage","actual_removed_unique_backing_bytes"),1),
            ("storage_bool",("rows",0,"storage",BASELINE,"group_projection"),False),
            ("storage_traffic_claim",("rows",0,"storage","allocator_rss_peak_or_traffic_measured"),True),
            ("wrong_base_scan",("rows",0,"delay_diagnostic",BASELINE,"observed_configuration_tuple_scans_per_chunk"),[6,5]),
            ("candidate_scanned",("rows",0,"delay_diagnostic",CANDIDATE,"observed_configuration_tuple_scans_per_chunk"),[0,1]),
            ("candidate_vacuous",("rows",2,"delay_diagnostic",CANDIDATE,"observed_candidate_cache_hits_per_chunk"),[0,0]),
            ("bool_counts",("rows",2,"delay_diagnostic",CANDIDATE,"observed_configuration_tuple_scans_per_chunk"),[False,False]),
            ("wrong_start",("rows",2,"delay_diagnostic",CANDIDATE,"chunk_start_logical_steps"),[8,8]),
            ("wrong_chunks",("rows",2,"delay_diagnostic",BASELINE,"continued_chunk_steps"),[16]),
            ("incorrect_max",("rows",2,"delay_diagnostic",CANDIDATE,"observed_max_delay"),5),
            ("wrong_middle_digest",("rows",2,"delay_diagnostic",CANDIDATE,"middle_checkpoint_sha256"),"0"*64),
            ("wrong_final_digest",("rows",2,"delay_diagnostic",BASELINE,"final_checkpoint_sha256"),"0"*64),
            ("wrong_guard_digest",("rows",2,"delay_diagnostic",CANDIDATE,"graph_guard_digest_sha256"),"0"*64),
            ("patch_retained",("rows",2,"delay_diagnostic",CANDIDATE,"patches_removed_after_each_chunk"),False),
            ("wrong_binding",("rows",0,"exact_original_engine_and_binding_checks"),False),
            ("wrong_logical_scan_entries",("rows",0,"delay_diagnostic",CANDIDATE,"source_level_logical_tuple_entries_visited"),1),
            ("bool_parity_gate",("rows",2,"parity","cross_restore_exact"),1),
            ("miss_trace",("rows",2,"parity","spike_comparisons_same_mode"),1),
            ("no_stress_learning",("rows",2,"parity","measured_activity","changed_batch_edges_from_start"),0),
            ("no_sparse_learning",("rows",1,"parity","measured_activity","nonzero_eligibility_final"),0),
            ("out_of_range_activity",("rows",2,"parity","measured_activity","nonzero_post_trace_final"),1025),
            ("wrong_fraction",("rows",2,"parity","measured_activity","spike_fraction"),0.),
            ("wrong_reward",("rows",2,"parity","measured_activity","reward_nonzero_steps"),1),
            ("bool_budget",("rows",2,"parity","measured_activity","configured_budget_nS"),True),
            ("int_budget_99",("rows",2,"parity","measured_activity","configured_budget_nS"),99),
            ("float_budget_99",("rows",2,"parity","measured_activity","configured_budget_nS"),99.0),
            ("large_finite_budget",("rows",2,"parity","measured_activity","configured_budget_nS"),1e100),
            ("wrong_same_size_budget",("rows",1,"parity","measured_activity","configured_budget_nS"),6.75),
            ("prep_zero",("rows",0,"single_preparation_ns_not_distribution",BASELINE),0),
            ("warmup_order",("rows",0,"warmup_order_discarded"),[[BASELINE,CANDIDATE]]*2),
            ("pair_order",("rows",0,"measured_pair_order"),[[BASELINE,CANDIDATE]]*6),
            ("false_final",("rows",0,"every_stream_full_final_and_start_checkpoint_exact"),False),
            ("timing_zero",("rows",0,"timing",BASELINE,"samples_ns",0),0),
            ("timing_bool",("rows",0,"timing",BASELINE,"samples_ns",0),True),
            ("timing_count",("rows",0,"timing",BASELINE,"samples_ns"),[1,2]),
            ("recomputed_ratio",("rows",0,"timing","paired_median_ratio"),10.),
            ("scope_extra",("scope",),list(SCOPE)+["unsupported speed promotion"]),
        )
        for label,path,replacement in mutations:
            d=deepcopy(base); x=d
            for key in path[:-1]: x=x[key]
            x[path[-1]]=deepcopy(replacement)
            with self.subTest(case=label),self.assertRaises(ValueError):
                validate_receipt(_wire(d),"screen",SYNTHETIC_HASHES)
        # A coherent but non-distinct sparse activity regime is also invalid.
        d=deepcopy(base)
        for i in (1,3):
            d["rows"][i]["parity"]["measured_activity"]["emitted_spikes"]=10
            d["rows"][i]["parity"]["measured_activity"]["spike_fraction"]=10/(STEPS*d["rows"][i]["neurons"])
        with self.assertRaises(ValueError): validate_receipt(_wire(d),"screen",SYNTHETIC_HASHES)
        # A coherent but different same-size graph guard cannot pass.
        d=deepcopy(base)
        d["rows"][1]["graph_guard_digest_sha256"]="0"*64
        for arm in (BASELINE,CANDIDATE):
            d["rows"][1]["delay_diagnostic"][arm]["graph_guard_digest_sha256"]="0"*64
        with self.assertRaises(ValueError): validate_receipt(_wire(d),"screen",SYNTHETIC_HASHES)
        # Missing required keys and mismatched independent expected hashes.
        d=deepcopy(base);del d["rows"][0]["parity"]["split_checkpoint_exact"]
        with self.assertRaises(ValueError): validate_receipt(_wire(d),"screen",SYNTHETIC_HASHES)
        bad=dict(SYNTHETIC_HASHES);bad[MEASUREMENT_FILES[0]]="0"*64
        with self.assertRaises(ValueError): validate_receipt(_wire(base),"screen",bad)

    def test_budget_type_and_smoke_wheel_metadata_reject_contradictions(self):
        base=fabricated("smoke")
        self.assertEqual(base["rows"][0]["parity"]["measured_activity"]["configured_budget_nS"],4.75)
        # Actual smoke budget must be exactly the predeclared float.
        for value in (4,99,99.0,1e100,5.5,True):
            d=deepcopy(base);d["rows"][0]["parity"]["measured_activity"]["configured_budget_nS"]=value
            with self.subTest(wrong_budget=value),self.assertRaises(ValueError):
                validate_receipt(_wire(d),"smoke",SYNTHETIC_HASHES)
        inconsistent=(
            ("Linux","2.16.0+cpu","13.2",None),
            ("Linux","2.16.0+cpu",None,"6.0"),
            ("Linux","2.16.0+cu132",None,None),
            ("Linux","2.16.0+cu132","12.8",None),
            ("Linux","2.16.0+cu132","13.2","6.0"),
            ("Linux","2.16.0",None,None),
            ("Windows","2.16.0+cu132","13.2",None),
            ("Windows","2.16.0",None,None),
            ("Darwin","2.16.0+cpu",None,None),
            ("Darwin","2.16.0","13.2",None),
        )
        for system,torch,cuda,hip in inconsistent:
            d=deepcopy(base);d["runtime"].update(system=system,torch=torch,cuda_build=cuda,hip_build=hip)
            with self.subTest(system=system,torch=torch,cuda=cuda,hip=hip),self.assertRaises(ValueError):
                validate_receipt(_wire(d),"smoke",SYNTHETIC_HASHES)

    def test_bounded_strict_json_receipt_parser(self):
        raw=_wire(fabricated("smoke"))
        invalid=(b"",b"x"*(MAX_RAW_BYTES+1),b"\xff",b"[]",
                 b"["+b"["*2000+b"0"+b"]"*2000+b"]",
                 raw.replace(b'"schema":',b'"schema":"duplicate","schema":',1),
                 raw.replace(b'"dt_ms":0.2',b'"dt_ms":NaN',1),
                 raw.replace(b'"dt_ms":0.2',b'"dt_ms":1e9999',1))
        for i,data in enumerate(invalid):
            with self.subTest(index=i),self.assertRaises(ValueError):
                validate_receipt(data,"smoke",SYNTHETIC_HASHES)


if __name__=="__main__":
    unittest.main()
