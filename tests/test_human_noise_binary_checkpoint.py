import copy,json,unittest
import numpy as np
from scripts import human_noise_binary_checkpoint as bc

def meta(n=50,owner="synthetic-dev-run"):
    pins={p:bc.sha(("fresh-synth-"+p).encode()) for p in bc.PINS}
    pins["initial_state"]=bc.initial_state_pin(arr(n=n))
    return {"origin":"synthetic","owner":owner,"generation":0,"previous_head":None,
      "pins":pins,
      "native_bins":n,"stage":"candidate","next_bin":0,
      "budget":{"rhs_cap":10000,"rhs_used":0,"wall_cap_ns":10**9,"wall_used_ns":0,
                "cpu_used_ns":0,"wall_start_ns":100,"wall_deadline_ns":100+10**9,
                "last_wall_ns":100},
      "pending":None,"candidate_receipt_sha256":None,"candidate_budget":None,
      "terminal_reason":None,"lost_lease":None}

def arr(k=0,n=50,events=(),vw=(-65.,-0.0)):
    q=min(n//5,1+k//5)
    return {"live_vw":np.array(vw,dtype="<f8"),
            "live_events":np.array(events,dtype="<f8"),
            "live_common":np.linspace(-65.,-65.1,q,dtype="<f8")}

def publish(w,m,a,head=None,receipt=None,part_bytes=16):
    snap=bc.pack(m,a,part_bytes=part_bytes,receipt=receipt)
    r=bc.publish_synthetic(w,head,snap)
    return r["head"],snap

def advance(m,head,**updates):
    x=copy.deepcopy(m);x["generation"]+=1;x["previous_head"]=head;x.update(updates);return x

def reserve(m,head,stop,rhs=100,wall=10000):
    return advance(m,head,pending={"status":"reserved","start":m["next_bin"],
                                 "stop":stop,"rhs":rhs,"wall_ns":wall,
                                 "started_wall_ns":m["budget"]["last_wall_ns"]})


def setup_candidate_complete():
    m=meta();a=arr();w=bc.InMemoryWitness();h,_=publish(w,m,a)
    m=reserve(m,h,50);h,_=publish(w,m,a,h)
    m=advance(m,h,pending={**m["pending"],"status":"running"})
    h,_=publish(w,m,a,h)
    b=arr(50,events=(.1,.5),vw=(-70.,.25));b["live_common"][0]=a["live_common"][0]
    m=advance(m,h,stage="candidate_complete",next_bin=50,pending=None)
    m["budget"].update(rhs_used=90,wall_used_ns=9000,cpu_used_ns=8500,last_wall_ns=9100)
    m["candidate_budget"]=copy.deepcopy(m["budget"])
    r=bc.make_candidate_receipt(m,b);m["candidate_receipt_sha256"]=bc.sha(r)
    h,_=publish(w,m,b,h,r)
    q=arr();q.update({"candidate_"+name:b["live_"+name].copy()
                      for name in ("vw","events","common")})
    return w,m,b,h,r,q

def substitute_candidate_receipt(m,arrays):
    # Adversary recomputes a valid aggregate receipt with altered candidate
    # budget but same candidate binary arrays and otherwise correct pins.
    bad=copy.deepcopy(m);bad["candidate_budget"]["rhs_used"]-=1
    sections={k:{"sha256":bc.sha(v.tobytes()),"shape":[len(v)]} for k,v in arrays.items()}
    receipt=bc.candidate_receipt(bad,sections)
    bad["candidate_receipt_sha256"]=bc.sha(receipt)
    return bad,receipt


class BinaryCheckpointTests(unittest.TestCase):
    def test_bitwise_little_endian_roundtrip_bounded_parts(self):
        m=meta();a=arr();a["live_vw"]=np.array([-0.0,np.nextafter(1.,2.)],dtype="<f8")
        m["pins"]["initial_state"]=bc.initial_state_pin(a)
        w=bc.InMemoryWitness();head,snap=publish(w,m,a,part_bytes=8)
        mm,aa,rr=bc.resume_committed_synthetic(w,m["owner"],head)
        self.assertEqual(mm,m);self.assertIsNone(rr)
        self.assertEqual(a["live_vw"].tobytes(),aa["live_vw"].tobytes())
        self.assertTrue(np.signbit(aa["live_vw"][0]))
        self.assertEqual(a["live_common"].tobytes(),aa["live_common"].tobytes())
        self.assertTrue(all(len(x)<=8 for x in snap.parts.values()))
        self.assertFalse(w.production_durable)
        with self.assertRaisesRegex(ValueError,"no_independent_authorized_durable_backend"):
            bc.production_continuation(w,head)
    def test_full_candidate_receipt_witness_before_finer_and_budget_no_reset(self):
        m=meta();a=arr();w=bc.InMemoryWitness();h,_=publish(w,m,a)
        m=reserve(m,h,50)
        h,_=publish(w,m,a,h)
        m=advance(m,h,pending={**m["pending"],"status":"running"})
        h,_=publish(w,m,a,h)
        b=arr(50,events=(.1,.5),vw=(-70.,.25))
        b["live_common"][0]=a["live_common"][0]
        m=advance(m,h,stage="candidate_complete",next_bin=50,pending=None)
        m["budget"].update(rhs_used=90,wall_used_ns=9000,cpu_used_ns=8500,last_wall_ns=9100)
        m["candidate_budget"]=copy.deepcopy(m["budget"])
        r=bc.make_candidate_receipt(m,b);m["candidate_receipt_sha256"]=bc.sha(r)
        h,_=publish(w,m,b,h,r)
        saved=w.parts[bc.sha(r)];del w.parts[bc.sha(r)]
        with self.assertRaisesRegex(ValueError,"candidate_receipt_readback_mismatch"):
            bc.resume_committed_synthetic(w,m["owner"],h)
        w.parts[bc.sha(r)]=saved
        q=arr();q.update({"candidate_"+name:b["live_"+name].copy() for name in ("vw","events","common")})
        f=advance(m,h,stage="finer",next_bin=0)
        bad=copy.deepcopy(f);bad["budget"]["rhs_used"]=0
        with self.assertRaises(ValueError):publish(w,bad,q,h,r)
        h,_=publish(w,f,q,h,r)
        self.assertEqual(bc.resume_committed_synthetic(w,f["owner"],h)[0]["budget"]["rhs_used"],90)
        f=reserve(f,h,50,90,10000);h,_=publish(w,f,q,h,r)
        f=advance(f,h,pending={**f["pending"],"status":"running"});h,_=publish(w,f,q,h,r)
        final=arr(50,events=(.1,.5),vw=(-69.,.2))
        final.update({x:y.copy() for x,y in q.items() if x.startswith("candidate_")})
        final["live_common"][0]=q["live_common"][0]
        f=advance(f,h,stage="complete",next_bin=50,pending=None)
        f["budget"].update(rhs_used=175,wall_used_ns=18000,cpu_used_ns=17000,last_wall_ns=18100)
        h,_=publish(w,f,final,h,r)
        mm,aa,rr=bc.read_expected(w,f["owner"],h)
        self.assertEqual(mm["budget"]["rhs_used"],175)
        self.assertEqual(rr,r)
        self.assertEqual(aa["candidate_common"].tobytes(),b["live_common"].tobytes())
        with self.assertRaisesRegex(ValueError,"unresolved_lease_or_terminal_snapshot"):
            bc.resume_committed_synthetic(w,f["owner"],h)
    def test_missing_stale_head_and_wrong_owner_generation_pins(self):
        m=meta();w=bc.InMemoryWitness();a=arr()
        with self.assertRaisesRegex(ValueError,"missing_or_stale_expected_durable_head"):
            bc.read_expected(w,m["owner"],"a"*64)
        h,_=publish(w,m,a)
        with self.assertRaisesRegex(ValueError,"duplicate_initial_witness"):
            publish(w,m,a)
        r=reserve(m,h,5);h2,_=publish(w,r,a,h)
        with self.assertRaisesRegex(ValueError,"missing_or_stale_expected_durable_head"):
            publish(w,r,a,h)
        bad=advance(r,h2,pending={**r["pending"],"status":"running"})
        bad["generation"]+=1
        with self.assertRaisesRegex(ValueError,"wrong_owner_generation_or_frozen_pin"):
            publish(w,bad,a,h2)
        bad=advance(r,h2,pending={**r["pending"],"status":"running"})
        bad["pins"]["fixture"]="f"*64
        with self.assertRaisesRegex(ValueError,"wrong_owner_generation_or_frozen_pin"):
            publish(w,bad,a,h2)
    def test_tampered_part_lengths_hashes_manifest_and_extra_part_refuse(self):
        m=meta();a=arr();snap=bc.pack(m,a,part_bytes=8)
        key=next(iter(snap.parts));badparts=dict(snap.parts)
        badparts[key]=badparts[key]+b"x"
        w=bc.InMemoryWitness()
        with self.assertRaisesRegex(ValueError,"binary_part_length_or_digest_mismatch"):
            bc.publish_synthetic(w,None,bc.Snapshot(snap.manifest,badparts))
        badparts=dict(snap.parts);badparts[key]=bytes([badparts[key][0]^1])+badparts[key][1:]
        with self.assertRaisesRegex(ValueError,"binary_part_length_or_digest_mismatch"):
            bc.publish_synthetic(w,None,bc.Snapshot(snap.manifest,badparts))
        badparts=dict(snap.parts);badparts[bc.sha(b"unexpected")]=b"unexpected"
        with self.assertRaisesRegex(ValueError,"unreferenced_or_noncanonical_binary_part"):
            bc.publish_synthetic(w,None,bc.Snapshot(snap.manifest,badparts))
        self.assertFalse(w.parts or w.heads)
        h,_=publish(w,m,a,part_bytes=8)
        w.parts[key]=b"x"
        with self.assertRaisesRegex(ValueError,"binary_part_length_or_digest_mismatch"):
            bc.read_expected(w,m["owner"],h)
    def test_unknown_pending_lease_terminal_charged_no_duplicate(self):
        m=meta();a=arr();w=bc.InMemoryWitness();h,_=publish(w,m,a)
        r=reserve(m,h,5,rhs=123,wall=456)
        h,_=publish(w,r,a,h)
        c=advance(r,h,pending={**r["pending"],"status":"running"})
        h,_=publish(w,c,a,h)
        with self.assertRaisesRegex(ValueError,"unresolved_lease_or_terminal_snapshot"):
            bc.resume_committed_synthetic(w,m["owner"],h)
        out=bc.terminalize_unknown_lease(w,m["owner"],h,now_ns=200)
        mm,aa,_=bc.read_expected(w,m["owner"],out["head"])
        self.assertEqual(mm["stage"],"abstained")
        self.assertEqual(mm["budget"]["rhs_used"],123)
        self.assertEqual(mm["budget"]["wall_used_ns"],456)
        self.assertEqual(mm["budget"]["cpu_used_ns"],0)
        self.assertEqual(mm["terminal_reason"],"lost_pending_lease")
        self.assertEqual(mm["lost_lease"],c["pending"])
        self.assertEqual(mm["next_bin"],0)
        self.assertEqual(aa["live_vw"].tobytes(),a["live_vw"].tobytes())
        with self.assertRaisesRegex(ValueError,"unresolved_lease_or_terminal_snapshot"):
            bc.resume_committed_synthetic(w,m["owner"],out["head"])
    def test_partition_bounds_and_real_origin_refusal(self):
        m=meta();a=arr()
        for p in (7,9,bc.MAX_PART_BYTES+8):
            with self.assertRaisesRegex(ValueError,"invalid_element_aligned_part_bound"):
                bc.pack(m,a,part_bytes=p)
        large=meta(n=1500);large["next_bin"]=1495
        with self.assertRaisesRegex(ValueError,"binary_partition_budget"):
            bc.pack(large,arr(1495,n=1500),part_bytes=8)
        m["origin"]="actual"
        with self.assertRaisesRegex(ValueError,"unqualified_origin_or_metadata"):
            bc.pack(m,a)
    def test_modified_completed_prefix_and_changed_partition_reject(self):
        m=meta();a=arr();w=bc.InMemoryWitness();h,_=publish(w,m,a)
        r=reserve(m,h,5)
        with self.assertRaisesRegex(ValueError,"partition_geometry_changed"):
            publish(w,r,a,h,part_bytes=8)
        h,_=publish(w,r,a,h)
        c=advance(r,h,pending={**r["pending"],"status":"running"})
        h,_=publish(w,c,a,h)
        later=advance(c,h,next_bin=5,pending=None)
        later["budget"].update(rhs_used=50,wall_used_ns=100,last_wall_ns=200)
        changed=arr(5);changed["live_common"][0]=-70.
        with self.assertRaisesRegex(ValueError,"modified_completed_prefix"):
            publish(w,later,changed,h)

    def test_finer_initial_state_and_recomputed_candidate_metadata_all_transitions(self):
        w,m,b,h,r,q=setup_candidate_complete()
        f=advance(m,h,stage="finer",next_bin=0)
        changed={k:v.copy() for k,v in q.items()}
        changed["live_vw"][0]-=1.
        with self.assertRaisesRegex(ValueError,"initial_live_state_pin_mismatch"):
            publish(w,f,changed,h,r)
        changed={k:v.copy() for k,v in q.items()}
        changed["live_common"][0]-=1.
        with self.assertRaisesRegex(ValueError,"initial_live_state_pin_mismatch"):
            publish(w,f,changed,h,r)
        h,_=publish(w,f,q,h,r)
        g=reserve(f,h,50,90,10000)
        bad,rr=substitute_candidate_receipt(g,q)
        with self.assertRaisesRegex(ValueError,"candidate_checkpoint_changed"):
            publish(w,bad,q,h,rr)
        h,_=publish(w,g,q,h,r)
        j=advance(g,h,pending={**g["pending"],"status":"running"})
        bad,rr=substitute_candidate_receipt(j,q)
        with self.assertRaisesRegex(ValueError,"candidate_checkpoint_changed"):
            publish(w,bad,q,h,rr)
        h,_=publish(w,j,q,h,r)
        final=arr(50,events=(.1,.5),vw=(-69.,.2))
        final.update({x:y.copy() for x,y in q.items() if x.startswith("candidate_")})
        final["live_common"][0]=q["live_common"][0]
        f=advance(j,h,stage="complete",next_bin=50,pending=None)
        f["budget"].update(rhs_used=175,wall_used_ns=18000,cpu_used_ns=17000,last_wall_ns=18100)
        bad,rr=substitute_candidate_receipt(f,final)
        with self.assertRaisesRegex(ValueError,"candidate_checkpoint_changed"):
            publish(w,bad,final,h,rr)
        # Substitution also cannot escape via a terminal lost-lease snapshot.
        lost=advance(j,h,stage="abstained",pending=None,
                     terminal_reason="lost_pending_lease",lost_lease=j["pending"])
        lost["budget"]["rhs_used"]+=j["pending"]["rhs"]
        lost["budget"]["wall_used_ns"]+=j["pending"]["wall_ns"]
        bad,rr=substitute_candidate_receipt(lost,q)
        with self.assertRaisesRegex(ValueError,"candidate_checkpoint_changed"):
            publish(w,bad,q,h,rr)
        h,_=publish(w,f,final,h,r)
        self.assertEqual(bc.read_expected(w,f["owner"],h)[0]["stage"],"complete")

    def test_wall_consistency_immutable_reservation_and_reset_refused(self):
        m=meta();a=arr();w=bc.InMemoryWitness();h,_=publish(w,m,a)
        g=reserve(m,h,5,rhs=100,wall=200)
        # Reservation starts after a legitimate pause, not a reset.
        g["budget"]["last_wall_ns"]=5000;g["pending"]["started_wall_ns"]=5000
        h,_=publish(w,g,a,h)
        j=advance(g,h,pending={**g["pending"],"status":"running"})
        bad=copy.deepcopy(j);bad["pending"]["started_wall_ns"]=4999
        with self.assertRaisesRegex(ValueError,"invalid_lease_claim"):
            publish(w,bad,a,h)
        bad=copy.deepcopy(j);bad["budget"]["last_wall_ns"]=5201
        with self.assertRaisesRegex(ValueError,"invalid_pending_lease_or_budget"):
            publish(w,bad,a,h)
        h,_=publish(w,j,a,h)
        final=arr(5)
        k=advance(j,h,next_bin=5,pending=None)
        k["budget"].update(rhs_used=50,wall_used_ns=100,cpu_used_ns=70,last_wall_ns=5010)
        with self.assertRaisesRegex(ValueError,"invalid_native_commit_or_cap"):
            publish(w,k,final,h)
        k["budget"]["last_wall_ns"]=5100
        bad=copy.deepcopy(k);bad["budget"]["wall_start_ns"]+=1
        bad["budget"]["wall_deadline_ns"]+=1
        with self.assertRaisesRegex(ValueError,"global_budget_reset_or_clock_rollback"):
            publish(w,bad,final,h)
        h,_=publish(w,k,final,h)
        self.assertEqual(bc.read_expected(w,k["owner"],h)[0]["budget"]["wall_used_ns"],100)

    def test_reserved_and_running_unknown_lease_terminal_exact_semantics(self):
        for claim in (False,True):
            m=meta();a=arr();w=bc.InMemoryWitness();h,_=publish(w,m,a)
            g=reserve(m,h,5,rhs=123,wall=456);h,_=publish(w,g,a,h)
            if claim:
                g=advance(g,h,pending={**g["pending"],"status":"running"});h,_=publish(w,g,a,h)
            bad=advance(g,h,stage="abstained",pending=None,
                        terminal_reason="lost_pending_lease",lost_lease={**g["pending"],
                        "status":"reserved" if claim else "running"})
            bad["budget"].update(rhs_used=123,wall_used_ns=456)
            with self.assertRaisesRegex(ValueError,"unknown_lease_must_be_terminal_charged"):
                publish(w,bad,a,h)
            bad["lost_lease"]=g["pending"];bad["budget"]["cpu_used_ns"]=1
            with self.assertRaisesRegex(ValueError,"unknown_lease_must_be_terminal_charged"):
                publish(w,bad,a,h)
            with self.assertRaisesRegex(ValueError,"clock_rollback_on_terminalization"):
                bc.terminalize_unknown_lease(w,m["owner"],h,now_ns=99)
            out=bc.terminalize_unknown_lease(w,m["owner"],h,now_ns=200)
            mm,_,_=bc.read_expected(w,m["owner"],out["head"])
            self.assertEqual(mm["lost_lease"]["status"],"running" if claim else "reserved")
            self.assertEqual(mm["budget"]["cpu_used_ns"],0)
            self.assertEqual(mm["budget"]["wall_used_ns"],456)
            self.assertEqual(mm["terminal_reason"],"lost_pending_lease")

    def test_initial_pin_generation_zero_and_nonelapsed_wall_charge_reject(self):
        m=meta();a=arr();a["live_common"][0]=-70.
        with self.assertRaisesRegex(ValueError,"initial_live_state_pin_mismatch"):
            bc.pack(m,a)
        m=meta();a=arr();m["budget"]["wall_used_ns"]=1
        with self.assertRaisesRegex(ValueError,"wall_charge_exceeds_elapsed_clock"):
            bc.pack(m,a)

if __name__=="__main__":
    unittest.main()
