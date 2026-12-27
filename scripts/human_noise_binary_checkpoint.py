"""Synthetic-only scalable binary checkpoint and witness protocol.

No filesystem/backend upload or real input adapter. InMemoryWitness is a
test double, NOT independent durable storage or permission to continue.
"""
from dataclasses import dataclass,field
import hashlib,json,re
import numpy as np

MAX_NATIVE=950_000
MAX_PART_BYTES=256*1024
MAX_TOTAL_BYTES=40*1024*1024
MAX_MANIFEST_BYTES=128*1024
MAX_PARTS=256
DT_MS=.02
HEX64=re.compile(r"^[0-9a-f]{64}$")
OWNER=re.compile(r"^synthetic-[a-z0-9-]{1,48}$")
PINS=("source","fixture","command","profiles","parameters","initial_state")
LIVE=("live_vw","live_events","live_common")
CAND=("candidate_vw","candidate_events","candidate_common")
STAGES={"candidate","candidate_complete","finer","complete","abstained"}

def req(ok,why):
    if not ok:raise ValueError(why)
def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def valid_sha(x):return isinstance(x,str) and HEX64.fullmatch(x) is not None
def uint(x):return type(x) is int and x>=0

@dataclass(frozen=True)
class Snapshot:
    manifest:bytes
    parts:dict=field(repr=False)
    @property
    def head(self):return sha(self.manifest)

def load_manifest(b):
    req(type(b) is bytes and 0<len(b)<=MAX_MANIFEST_BYTES,"manifest_size")
    m=json.loads(b)
    req(canonical(m)==b and m.get("schema")=="adelie-synthetic-binary-checkpoint-v2",
        "noncanonical_or_wrong_manifest")
    return m

def validate_meta(meta):
    fields={"origin","owner","generation","previous_head","pins","native_bins","stage",
            "next_bin","budget","pending","candidate_receipt_sha256","candidate_budget","terminal_reason","lost_lease"}
    req(type(meta) is dict and set(meta)==fields and meta["origin"]=="synthetic",
        "unqualified_origin_or_metadata")
    req(type(meta["owner"]) is str and OWNER.fullmatch(meta["owner"]) is not None,
        "invalid_synthetic_owner")
    req(uint(meta["generation"]) and
        ((meta["generation"]==0 and meta["previous_head"] is None) or
         (meta["generation"]>0 and valid_sha(meta["previous_head"]))),
        "bad_generation_or_previous_head")
    req(type(meta["pins"]) is dict and set(meta["pins"])==set(PINS) and
        all(valid_sha(x) for x in meta["pins"].values()),"invalid_frozen_pins")
    n=meta["native_bins"];k=meta["next_bin"];stage=meta["stage"]
    req(uint(n) and 5<=n<=MAX_NATIVE and n%5==0 and uint(k) and 0<=k<=n
        and stage in STAGES,"invalid_native_boundary_or_stage")
    req((stage not in ("candidate_complete","complete") or k==n),"incomplete_phase_boundary")
    b=meta["budget"]
    required={"rhs_cap","rhs_used","wall_cap_ns","wall_used_ns","cpu_used_ns",
              "wall_start_ns","wall_deadline_ns","last_wall_ns"}
    req(type(b) is dict and set(b)==required and all(uint(x) for x in b.values()),
        "invalid_budget_fields")
    req(0<b["rhs_cap"]<=150_000_000 and b["rhs_used"]<=b["rhs_cap"] and
        0<b["wall_cap_ns"]<=1800*10**9 and b["wall_used_ns"]<=b["wall_cap_ns"] and
        b["wall_deadline_ns"]==b["wall_start_ns"]+b["wall_cap_ns"] and
        b["wall_start_ns"]<=b["last_wall_ns"],"invalid_global_budget")
    p=meta["pending"]
    lost=meta["lost_lease"];why=meta["terminal_reason"]
    def lease_shape(x):
        return (type(x) is dict and set(x)=={"status","start","stop","rhs","wall_ns","started_wall_ns"}
                and x["status"] in ("reserved","running") and
                all(uint(x[q]) for q in ("start","stop","rhs","wall_ns","started_wall_ns"))
                and x["start"]==k<x["stop"]<=n and x["rhs"]>0 and x["wall_ns"]>0
                and b["wall_start_ns"]<=x["started_wall_ns"]<=b["last_wall_ns"]
                and x["started_wall_ns"]+x["wall_ns"]<=b["wall_deadline_ns"])
    if p is not None:
        req(lease_shape(p) and stage in ("candidate","finer") and
            b["rhs_used"]+p["rhs"]<=b["rhs_cap"] and
            b["wall_used_ns"]+p["wall_ns"]<=b["wall_cap_ns"] and
            b["last_wall_ns"]<=p["started_wall_ns"]+p["wall_ns"] and
            (p["status"]!="reserved" or p["started_wall_ns"]==b["last_wall_ns"]),
            "invalid_pending_lease_or_budget")
    if stage=="abstained":
        req(p is None and why=="lost_pending_lease" and lease_shape(lost) and
            b["rhs_used"]>=lost["rhs"] and b["wall_used_ns"]>=lost["wall_ns"],
            "invalid_terminal_lost_lease")
    else:
        req(why is None and lost is None,"unexpected_terminal_lease_metadata")
        req(b["wall_used_ns"]<=b["last_wall_ns"]-b["wall_start_ns"],
            "wall_charge_exceeds_elapsed_clock")
    rr=meta["candidate_receipt_sha256"]
    req(rr is None or valid_sha(rr),"invalid_candidate_receipt_pin")
    req((stage=="candidate" and rr is None) or
        (stage in ("candidate_complete","finer","complete") and valid_sha(rr)) or
        stage=="abstained","missing_or_unexpected_candidate_receipt")
    cb=meta["candidate_budget"]
    req((rr is None and cb is None) or
        (valid_sha(rr) and type(cb) is dict and set(cb)==required and all(uint(x) for x in cb.values())
         and all(cb[x]==b[x] for x in ("rhs_cap","wall_cap_ns","wall_start_ns","wall_deadline_ns"))
         and all(cb[x]<=b[x] for x in ("rhs_used","wall_used_ns","cpu_used_ns","last_wall_ns"))
         and cb["wall_start_ns"]<=cb["last_wall_ns"]<=cb["wall_deadline_ns"]
         and cb["wall_used_ns"]<=cb["last_wall_ns"]-cb["wall_start_ns"]),
         "missing_or_invalid_candidate_budget")
    if stage=="candidate_complete":req(cb==b,"candidate_budget_not_frozen_at_completion")
    if stage!="abstained":req(b["last_wall_ns"]<=b["wall_deadline_ns"],"global_deadline_expired")

def initial_state_pin(arrays):
    """Synthetic state pin, NOT verification against external fixture bytes."""
    req(all(x in arrays for x in LIVE),"missing_initial_sections")
    return sha(canonical({name:{"bytes":arrays[name].nbytes,
                               "sha256":sha(arrays[name].tobytes())}
                          for name in LIVE}))

def validate_arrays(meta,arrays):
    names=set(arrays);stage=meta["stage"];n=meta["native_bins"];k=meta["next_bin"]
    expected=set(LIVE)|set(CAND) if stage in ("finer","complete") else set(LIVE)
    if stage=="abstained":req(names in (set(LIVE),set(LIVE)|set(CAND)),"unexpected_abstained_sections")
    else:req(names==expected,"unexpected_snapshot_sections")
    for prefix,stop in (("live",k),("candidate",n)):
        if prefix+"_vw" not in arrays:continue
        vw,e,v=(arrays[prefix+"_"+q] for q in ("vw","events","common"))
        for a in (vw,e,v):
            req(type(a) is np.ndarray and a.ndim==1 and a.dtype==np.dtype("<f8")
                and np.isfinite(a).all(),"nonfinite_or_wrong_binary_array")
        req(vw.shape==(2,) and len(e)<=2*stop and
            len(v)==min(n//5,1+stop//5),"invalid_native_prefix_shape")
        req(np.all(e>0.) and np.all(e< n*DT_MS) and
            np.all(e<=stop*DT_MS+1e-9) and np.all(np.diff(e)>0.),"invalid_event_prefix")
    if k==0:
        req(initial_state_pin(arrays)==meta["pins"]["initial_state"],
            "initial_live_state_pin_mismatch")

def parts_for(raw,part_bytes,parts):
    out=[]
    for off in range(0,len(raw),part_bytes):
        b=raw[off:off+part_bytes];digest=sha(b)
        req(digest not in parts or parts[digest]==b,"immutable_part_conflict")
        parts[digest]=b
        out.append({"offset":off,"bytes":len(b),"sha256":digest})
    return out

def section_descriptor(array,part_bytes,parts):
    raw=array.tobytes(order="C")
    return {"dtype":"<f8","shape":[len(array)],"bytes":len(raw),
            "sha256":sha(raw),"parts":parts_for(raw,part_bytes,parts)}

def candidate_receipt(meta,sections):
    prefix="candidate" if "candidate_events" in sections else "live"
    return canonical({"synthetic_only":True,"owner":meta["owner"],"pins":meta["pins"],
                      "candidate_events":sections[prefix+"_events"]["shape"][0],
                      "candidate_sections":{q:sections[prefix+"_"+q]["sha256"]
                                            for q in ("vw","events","common")},
                      "candidate_budget":meta["candidate_budget"],"candidate_complete":True})

def make_candidate_receipt(meta,arrays):
    """Derive aggregate bytes at completed candidate boundary before pack."""
    req(meta["stage"]=="candidate_complete" and meta["candidate_budget"]==meta["budget"],
        "candidate_not_complete")
    validate_arrays(meta,arrays)
    sections={name:{"sha256":sha(a.tobytes()),"shape":[len(a)]} for name,a in arrays.items()}
    return candidate_receipt(meta,sections)

def pack(meta,arrays,*,part_bytes=MAX_PART_BYTES,receipt=None):
    validate_meta(meta);validate_arrays(meta,arrays)
    req(type(part_bytes) is int and 8<=part_bytes<=MAX_PART_BYTES and part_bytes%8==0,
        "invalid_element_aligned_part_bound")
    # Bounded total and part counts before constructing bytes.
    total=sum(a.nbytes for a in arrays.values())
    count=sum((a.nbytes+part_bytes-1)//part_bytes for a in arrays.values())
    req(total<=MAX_TOTAL_BYTES and count<=MAX_PARTS,"binary_partition_budget")
    parts={};sections={name:section_descriptor(a,part_bytes,parts)
                       for name,a in sorted(arrays.items())}
    rsha=meta["candidate_receipt_sha256"]
    if rsha is not None:
        req(type(receipt) is bytes and len(receipt)<=MAX_PART_BYTES and
            sha(receipt)==rsha and receipt==candidate_receipt(meta,sections),
            "missing_or_wrong_candidate_receipt")
        parts[rsha]=receipt
    else:req(receipt is None,"unexpected_candidate_receipt")
    m={"schema":"adelie-synthetic-binary-checkpoint-v2","meta":meta,
       "part_bytes":part_bytes,"total_array_bytes":total,"sections":sections,
       "receipt_bytes":0 if receipt is None else len(receipt)}
    blob=canonical(m);req(len(blob)<=MAX_MANIFEST_BYTES,"manifest_size")
    return Snapshot(blob,parts)

def read_arrays(manifest,get_part):
    m=load_manifest(manifest)
    req(set(m)=={"schema","meta","part_bytes","total_array_bytes","sections","receipt_bytes"},
        "unexpected_manifest_fields")
    meta=m["meta"];validate_meta(meta)
    p=m["part_bytes"];sections=m["sections"]
    req(type(p) is int and 8<=p<=MAX_PART_BYTES and p%8==0 and
        type(sections) is dict and 3<=len(sections)<=6 and
        uint(m["total_array_bytes"]) and m["total_array_bytes"]<=MAX_TOTAL_BYTES,
        "invalid_binary_partition")
    counts=0;total=0;arrays={}
    for name,d in sections.items():
        req(name in LIVE+CAND and type(d) is dict and
            set(d)=={"dtype","shape","bytes","sha256","parts"} and d["dtype"]=="<f8"
            and type(d["shape"]) is list and len(d["shape"])==1 and uint(d["shape"][0])
            and uint(d["bytes"]) and d["bytes"]==8*d["shape"][0] and
            d["bytes"]<=MAX_TOTAL_BYTES and valid_sha(d["sha256"]) and type(d["parts"]) is list,
            "invalid_section_shape_length")
        req(len(d["parts"])==(d["bytes"]+p-1)//p,"invalid_part_count")
        counts+=len(d["parts"]);total+=d["bytes"]
        req(counts<=MAX_PARTS and total<=MAX_TOTAL_BYTES,"binary_partition_budget")
        out=bytearray()
        for item in d["parts"]:
            req(type(item) is dict and set(item)=={"offset","bytes","sha256"} and
                item["offset"]==len(out) and uint(item["bytes"]) and
                item["bytes"]==min(p,d["bytes"]-len(out)) and item["bytes"]%8==0
                and valid_sha(item["sha256"]),"invalid_part_descriptor")
            b=get_part(item["sha256"])
            req(type(b) is bytes and len(b)==item["bytes"] and sha(b)==item["sha256"],
                "binary_part_length_or_digest_mismatch")
            out.extend(b)
        req(len(out)==d["bytes"] and sha(out)==d["sha256"],"binary_section_digest_mismatch")
        arrays[name]=np.frombuffer(bytes(out),dtype="<f8").copy()
    req(total==m["total_array_bytes"],"binary_total_size_mismatch")
    validate_arrays(meta,arrays)
    rsha=meta["candidate_receipt_sha256"];rb=m["receipt_bytes"]
    req(uint(rb) and rb<=MAX_PART_BYTES,"invalid_receipt_size")
    receipt=None
    if rsha is not None:
        receipt=get_part(rsha)
        req(type(receipt) is bytes and len(receipt)==rb and sha(receipt)==rsha and
            receipt==candidate_receipt(meta,sections),"candidate_receipt_readback_mismatch")
    else:req(rb==0,"unexpected_receipt_size")
    # Repack canonical state to reject forged descriptors/unlisted trailing bytes.
    check=pack(meta,arrays,part_bytes=p,receipt=receipt)
    req(check.manifest==manifest,"noncanonical_binary_sections")
    return meta,arrays,receipt

def same_sections(a,b,names):
    return all(x in a and x in b and a[x].tobytes()==b[x].tobytes() for x in names)

def validate_transition(old,new,oa,na,old_head):
    if old is None:
        req(new["generation"]==0 and new["previous_head"] is None and
            new["stage"]=="candidate" and new["next_bin"]==0 and new["pending"] is None and
            all(new["budget"][x]==0 for x in ("rhs_used","wall_used_ns","cpu_used_ns")),
            "bad_initial_witness_state")
        return
    req(new["owner"]==old["owner"] and new["pins"]==old["pins"] and
        new["native_bins"]==old["native_bins"] and new["generation"]==old["generation"]+1
        and new["previous_head"]==old_head,"wrong_owner_generation_or_frozen_pin")
    ob,nb=old["budget"],new["budget"]
    req(all(ob[x]==nb[x] for x in ("rhs_cap","wall_cap_ns","wall_start_ns","wall_deadline_ns"))
        and all(nb[x]>=ob[x] for x in ("rhs_used","wall_used_ns","cpu_used_ns","last_wall_ns")),
        "global_budget_reset_or_clock_rollback")
    op,npending=old["pending"],new["pending"]
    os,ns=old["stage"],new["stage"];k=old["next_bin"];nk=new["next_bin"]
    # All finer transitions freeze the completed candidate data AND its
    # aggregate immutable receipt/budget, including reserve and claim.
    if os=="finer":
        req(same_sections(oa,na,CAND) and
            old["candidate_receipt_sha256"]==new["candidate_receipt_sha256"] and
            old["candidate_budget"]==new["candidate_budget"],"candidate_checkpoint_changed")
    if op is not None and ns=="abstained":
        req(npending is None and new["terminal_reason"]=="lost_pending_lease" and new["lost_lease"]==op and
            nk==k and set(oa)==set(na) and same_sections(oa,na,oa) and
            old["candidate_receipt_sha256"]==new["candidate_receipt_sha256"] and
            old["candidate_budget"]==new["candidate_budget"] and
            nb["rhs_used"]==ob["rhs_used"]+op["rhs"] and
            nb["wall_used_ns"]==ob["wall_used_ns"]+op["wall_ns"] and
            nb["cpu_used_ns"]==ob["cpu_used_ns"],
            "unknown_lease_must_be_terminal_charged")
        return
    req(os not in ("complete","abstained"),"terminal_witness_state")
    if os=="candidate_complete":
        req(ns=="finer" and nk==0 and npending is None and
            old["candidate_receipt_sha256"]==new["candidate_receipt_sha256"] and
            old["candidate_budget"]==new["candidate_budget"] and
            initial_state_pin(na)==old["pins"]["initial_state"] and
            all(oa["live_"+q].tobytes()==na["candidate_"+q].tobytes()
                for q in ("vw","events","common")) and
            all(nb[x]==ob[x] for x in ("rhs_used","wall_used_ns","cpu_used_ns")),
            "candidate_witness_missing_or_finer_budget_reset")
        return
    req(os in ("candidate","finer"),"invalid_previous_active_phase")
    if op is None:
        req(ns==os and nk==k and npending is not None and npending["status"]=="reserved"
            and same_sections(oa,na,oa) and all(nb[x]==ob[x] for x in
            ("rhs_used","wall_used_ns","cpu_used_ns")),"duplicate_or_unreserved_work")
    elif op["status"]=="reserved":
        req(ns==os and nk==k and npending=={**op,"status":"running"} and
            same_sections(oa,na,oa) and all(nb[x]==ob[x] for x in
            ("rhs_used","wall_used_ns","cpu_used_ns")),"invalid_lease_claim")
    else:
        req(npending is None and nk==op["stop"] and
            ns==( ("candidate_complete" if os=="candidate" else "complete") if nk==new["native_bins"] else os )
            and 0<nb["rhs_used"]-ob["rhs_used"]<=op["rhs"] and
            0<nb["wall_used_ns"]-ob["wall_used_ns"]<=op["wall_ns"] and
            nb["last_wall_ns"]<=op["started_wall_ns"]+op["wall_ns"] and
            nb["wall_used_ns"]-ob["wall_used_ns"]<=nb["last_wall_ns"]-op["started_wall_ns"],
            "invalid_native_commit_or_cap")
        for name in ("live_events","live_common"):
            req(na[name][:len(oa[name])].tobytes()==oa[name].tobytes(),"modified_completed_prefix")


class InMemoryWitness:
    """Test-only independent-store protocol model, no actual durability."""
    production_durable=False
    def __init__(self):self.heads={};self.parts={}
    def get_head(self,owner):return self.heads.get(owner)
    def get_part(self,digest):return self.parts.get(digest)
    def put_part(self,digest,raw):
        req(type(raw) is bytes and len(raw)<=MAX_PART_BYTES and sha(raw)==digest,
            "invalid_immutable_part")
        req(digest not in self.parts or self.parts[digest]==raw,"immutable_witness_conflict")
        self.parts[digest]=raw
    def cas_head(self,owner,expected,new):
        old=self.get_head(owner)
        req((old is None and expected is None) or
            (old is not None and expected==sha(old)),"witness_head_compare_and_swap_conflict")
        nm=load_manifest(new)["meta"]
        req(nm["owner"]==owner and nm["previous_head"]==expected and
            nm["generation"]==(0 if old is None else load_manifest(old)["meta"]["generation"]+1),
            "witness_owner_or_generation_conflict")
        self.heads[owner]=new

def read_expected(witness,owner,expected):
    blob=witness.get_head(owner)
    req(blob is not None and valid_sha(expected) and sha(blob)==expected,
        "missing_or_stale_expected_durable_head")
    m,a,r=read_arrays(blob,witness.get_part)
    req(m["owner"]==owner,"wrong_witness_owner")
    return m,a,r

def publish_synthetic(witness,expected,snapshot):
    req(type(witness) is InMemoryWitness,"no_actual_backend_allowed")
    m,a,r=read_arrays(snapshot.manifest,snapshot.parts.get)
    canonical_parts=pack(m,a,part_bytes=load_manifest(snapshot.manifest)["part_bytes"],receipt=r).parts
    req(snapshot.parts==canonical_parts,"unreferenced_or_noncanonical_binary_part")
    owner=m["owner"];prev=witness.get_head(owner)
    if expected is None:
        req(prev is None,"duplicate_initial_witness")
        om=oa=None
    else:
        om,oa,_=read_expected(witness,owner,expected)
        req(load_manifest(prev)["part_bytes"]==load_manifest(snapshot.manifest)["part_bytes"],
            "partition_geometry_changed")
    validate_transition(om,m,oa,a,expected)
    # Immutable binary parts and candidate receipt readback BEFORE trusted
    # manifest head CAS, then exact manifest and all part readback after CAS.
    for digest,raw in snapshot.parts.items():
        witness.put_part(digest,raw)
        req(witness.get_part(digest)==raw,"witness_part_readback_mismatch")
    witness.cas_head(owner,expected,snapshot.manifest)
    req(witness.get_head(owner)==snapshot.manifest,"witness_manifest_readback_mismatch")
    rm,ra,rr=read_expected(witness,owner,snapshot.head)
    req(rm==m and same_sections(ra,a,a) and rr==r,"witness_snapshot_readback_mismatch")
    return {"head":snapshot.head,"exact_readback":True,"synthetic_only":True,
            "production_durability_verified":False}

def resume_committed_synthetic(witness,owner,expected):
    req(type(witness) is InMemoryWitness,"no_actual_backend_allowed")
    m,a,r=read_expected(witness,owner,expected)
    req(m["stage"] in ("candidate","candidate_complete","finer") and m["pending"] is None,
        "unresolved_lease_or_terminal_snapshot")
    return m,a,r

def terminalize_unknown_lease(witness,owner,expected,*,now_ns):
    req(type(witness) is InMemoryWitness,"no_actual_backend_allowed")
    old_part_bytes=load_manifest(witness.get_head(owner))["part_bytes"]
    m,a,r=read_expected(witness,owner,expected);p=m["pending"]
    req(p is not None,"no_unknown_lease_to_charge")
    b=m["budget"]
    req(uint(now_ns) and now_ns>=b["last_wall_ns"],"clock_rollback_on_terminalization")
    m["generation"]+=1;m["previous_head"]=expected;m["stage"]="abstained";m["pending"]=None
    m["terminal_reason"]="lost_pending_lease";m["lost_lease"]=p
    b["rhs_used"]+=p["rhs"];b["wall_used_ns"]+=p["wall_ns"]
    b["last_wall_ns"]=max(now_ns,b["last_wall_ns"])
    # The fixture stays at the exact latest committed boundary. CPU in
    # the unknown lease is NOT fabricated; reserved work is charged.
    return publish_synthetic(witness,expected,pack(m,a,part_bytes=old_part_bytes,receipt=r))

def production_continuation(*args,**kwargs):
    raise ValueError("no_independent_authorized_durable_backend_implemented")
