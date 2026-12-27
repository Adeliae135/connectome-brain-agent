"""Bounded analytical/CPU-only procedural graph byte and page reference model.

This deliberately synthetic, fixed-degree circulant graph is not a biological
connectome and does not implement the project's neuron or learning dynamics.
All byte counts are packed logical layout sizes, not Python allocator, SSD,
MPS or CUDA measurements.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from itertools import chain
import json
import math
from pathlib import Path
import random
import struct

U32_MAX=(1<<32)-1
MASK64=(1<<64)-1
HEADER=struct.Struct("<8sIIQIIIIQQQ") # 64 B
TEMPLATE=struct.Struct("<QfBBH")    # 16 B, zero padding field explicit
CHECKPOINT_HEADER_BYTES=128         # envelope includes 32-B graph digest
FP32=4
LAST_STEP=8


def width(max_value):
    if type(max_value) is not int or not 0<=max_value<=MASK64:
        raise ValueError("unsigned index outside u64")
    return 4 if max_value<=U32_MAX else 8


def splitmix(value):
    z=(value+0x9E3779B97F4A7C15)&MASK64
    z=((z^(z>>30))*0xBF58476D1CE4E5B9)&MASK64
    z=((z^(z>>27))*0x94D049BB133111EB)&MASK64
    return z^(z>>31)


@dataclass(frozen=True)
class Spec:
    n:int
    fanout:int
    delay:int=4
    page:int=4096
    seed:int=0xAD311E
    def __post_init__(self):
        if (any(type(x) is not int for x in (self.n,self.fanout,self.delay,self.page,self.seed))
                or not 2<=self.n<=100_000_000 or not 1<=self.fanout<=min(self.n-1,64)
                or not 1<=self.delay<=255 or not 1<=self.page<=65536 or not 0<=self.seed<=MASK64):
            raise ValueError("outside bounded analytical/synthetic specification")
    @property
    def e(self):return self.n*self.fanout
    @property
    def neuron_id_bytes(self):return width(self.n-1)
    @property
    def edge_id_bytes(self):return width(self.e-1)
    @property
    def csr_offset_bytes(self):return width(self.e)
    @property
    def pages(self):return (self.n+self.page-1)//self.page
    @property
    def state_per_neuron(self):
        # v,w,ge,gi,post FP32; 2 delayed receptor rings FP32; D spike-history
        # bytes; u64 lazy-update timestamp reserved even for dense mode.
        return 5*FP32+2*self.delay*FP32+self.delay+LAST_STEP


def template_table(s):
    """Fixed, reversible synthetic shifts; exactly one slot record per degree."""
    used=set()
    result=[]
    state=s.seed
    for slot in range(s.fanout):
        # Rejection sampling among N-1 nonzero shifts. Small-N worst case
        # bounded by fallback to the first unused shift, not a hidden scan at scale.
        for _ in range(128):
            state=splitmix(state)
            shift=1+state%(s.n-1)
            if shift not in used:break
        else:
            shift=next(i for i in range(1,s.n) if i not in used)
        used.add(shift)
        # Exact binary FP32 fixture weights, discrete delay and polarity.
        result.append((shift,(slot+1)*0.125,1+slot%s.delay,int(slot%5==0),0))
    return tuple(result)


def count_from_ratio(total,value):
    v=Fraction(str(value))
    if not 0<=v<=1:raise ValueError("density outside [0,1]")
    return (total*v.numerator)//v.denominator


def layouts(s,active,changed,plastic,capacity=None):
    """Packed persistent/step/checkpoint layout accounting, no hidden arrays."""
    n,e=s.n,s.e
    if capacity is None:capacity=n
    if (any(type(x) is not int for x in (active,changed,plastic,capacity))
            or not 0<=active<=capacity<=n or not 0<=changed<=e or not 0<=plastic<=e):
        raise ValueError("frontier or overlay counts out of bounds")
    nid,eid,off=s.neuron_id_bytes,s.edge_id_bytes,s.csr_offset_bytes
    neuron=n*s.state_per_neuron
    frontier=2*capacity*nid  # current/next IDs; no silent overflow
    edge_payload=nid+FP32+1+1
    csr=HEADER.size+(n+1)*off+e*edge_payload
    procedural=HEADER.size+s.fanout*TEMPLATE.size
    mrec=changed*(eid+FP32)
    prec=plastic*(eid+2*FP32+LAST_STEP)
    mdir=(s.pages+1)*width(changed)
    pdir=(s.pages+1)*width(plastic)
    dense=e*(FP32+2*FP32) # mutable weights plus arrival/eligibility
    sparse=mrec+prec+mdir+pdir

    def record(graph,learning):
        referenced=CHECKPOINT_HEADER_BYTES+neuron+active*nid+learning
        return dict(static_graph_bytes=graph,learning_bytes=learning,neuron_state_bytes=neuron,
                    frontier_capacity_bytes=frontier,resident_total_bytes=graph+learning+neuron+frontier,
                    checkpoint_reference_graph_bytes=referenced,
                    checkpoint_self_contained_bytes=referenced+graph,
                    checkpoint_read_or_write_seconds_at_hypothetical_1_GiB_s=referenced/2**30,
                    checkpoint_average_GiB_per_second_if_every_60s=referenced/(2**30*60))

    # Current-style dense edge learning still requires dynamic per-edge
    # state even if a procedural generator removes topology storage.
    reps={
        "csr_fixed":record(csr,0),
        "procedural_fixed":record(procedural,0),
        "csr_dense_learning":record(csr,dense),
        "procedural_dense_learning":record(procedural,dense),
        "procedural_sparse_learning_proposed":record(procedural,sparse),
    }
    events=active*s.fanout
    event_payload=nid+eid+FP32+1+1
    return dict(
        neurons=n,edges=e,fanout=s.fanout,delay=s.delay,active_sources=active,
        frontier_capacity=capacity,changed_edge_records=changed,plastic_state_records=plastic,
        widths=dict(neuron_id=nid,stable_edge_id=eid,csr_offset=off,
                    changed_directory_offset=width(changed),plastic_directory_offset=width(plastic)),
        fixed_fields=dict(graph_header=HEADER.size,template_record=TEMPLATE.size,
                          explicit_edge_static=edge_payload,neuron_dynamic=s.state_per_neuron,
                          changed_record=eid+FP32,plastic_record=eid+2*FP32+LAST_STEP,
                          checkpoint_header=CHECKPOINT_HEADER_BYTES,event_record=event_payload),
        procedural_graph_breakdown=dict(seed_and_header=HEADER.size,templates=s.fanout*TEMPLATE.size),
        explicit_graph_breakdown=dict(seed_and_header=HEADER.size,offsets=(n+1)*off,
                                      targets=e*nid,initial_weights=e*FP32,delays=e,types=e),
        overlay_breakdown=dict(changed_records=mrec,plastic_records=prec,
                               changed_page_directory=mdir,plastic_page_directory=pdir),
        dense_learning_breakdown=dict(mutable_weights=e*FP32,arrival_eligibility=e*2*FP32),
        optional_csr_reverse_index_bytes=(n+1)*off+e*eid,
        optional_packed_event_sort_ping_pong_bytes=2*events*event_payload,
        representations=reps,
    )


def circular_union_length(n,length,shifts):
    """Length of union of translated circular intervals; no neuron array."""
    if not 1<=length<=n:raise ValueError("invalid page length")
    intervals=[]
    for shift in shifts:
        start=(-shift)%n
        end=start+length
        intervals.append((start,min(n,end)))
        if end>n:intervals.append((0,end-n))
    intervals.sort()
    total=0;lo=hi=0
    for a,b in intervals:
        if a>hi:
            total+=hi-lo;lo,hi=a,b
        else:
            hi=max(hi,b)
    return total+hi-lo


def hit_probability(n,a,m):
    """Exactly the without-replacement hit probability, evaluated stably."""
    if any(type(x) is not int for x in (n,a,m)) or not 1<=n or not 0<=a<=n or not 0<=m<=n:
        raise ValueError("invalid occupancy domain")
    if not a or not m:return 0.0
    if a>n-m:return 1.0
    # P(miss)=C(n-m,a)/C(n,a); swap a,m to minimize the sum.
    count,other=sorted((a,m))
    return -math.expm1(math.fsum(math.log1p(-other/(n-i)) for i in range(count)))


def page_expectation(s,a,shifts):
    """Exact marginal probabilities for uniform distinct active neuron IDs."""
    full,tail=divmod(s.n,s.page)
    def prob(length):
        if not length:return 0.0
        return hit_probability(s.n,a,circular_union_length(s.n,length,shifts))
    p=prob(s.page) if full else 0.0
    q=prob(tail)
    return dict(full_pages=full,tail_neurons=tail,full_hit_probability=p,tail_hit_probability=q,
                expected_pages=full*p+(1 if tail else 0)*q)


def page_report(s,active,changed,plastic,*,warm_hit=0.90,steps_s=5000):
    if not 0<=warm_hit<=1 or not math.isfinite(steps_s) or steps_s<=0:
        raise ValueError("invalid scenario")
    l=layouts(s,active,changed,plastic)
    shifts=[r[0] for r in template_table(s)]
    source=page_expectation(s,active,[0])
    target=page_expectation(s,active,shifts)
    dynamics=page_expectation(s,active,[0]+shifts)
    edge_source=page_expectation(s,active,[0]+[-k for k in shifts])
    full,tail=divmod(s.n,s.page)
    def bytes_rows(info,bpr,extra_page=0):
        fbytes=s.page*bpr+extra_page
        tbytes=tail*bpr+extra_page
        return full*info["full_hit_probability"]*fbytes + (info["tail_hit_probability"]*tbytes if tail else 0.0)
    def record_bytes(info,count,size):
        # Balanced deterministic page occupancy (scenario, not learned
        # workload prediction): cumulative records floor(count*source/N).
        tail_count=count-count*(s.n-tail)//s.n if tail else 0
        return ((count-tail_count)*info["full_hit_probability"]+
                tail_count*info["tail_hit_probability"])*size

    csr_page_bytes=bytes_rows(source,s.fanout*l["fixed_fields"]["explicit_edge_static"]+s.csr_offset_bytes,
                            s.csr_offset_bytes)
    neuron_bytes=bytes_rows(dynamics,s.state_per_neuron)
    overlay_weight=record_bytes(edge_source,changed,l["fixed_fields"]["changed_record"])
    overlay_plastic=record_bytes(edge_source,plastic,l["fixed_fields"]["plastic_record"])
    overlay=overlay_weight+overlay_plastic
    # Graph header/template and sparse directory payload are cache-resident
    # at startup. Page payloads are packed whole-page logical transfer
    # quantities for this paging policy (not all accesses in resident memory);
    # CSR row-boundary pointer counted once per page request.
    cold=dict(csr_fixed_graph=csr_page_bytes,
              procedural_fixed_graph=0.0,
              neuron_state_if_lazy=neuron_bytes,
              neuron_state_if_dense=float(s.n*s.state_per_neuron),
              sparse_changed_pages=overlay_weight,sparse_plastic_pages=overlay_plastic)
    totals=dict(csr_fixed_lazy_state=csr_page_bytes+neuron_bytes,
                procedural_fixed_lazy_state=neuron_bytes,
                procedural_sparse_learning_lazy_state=neuron_bytes+overlay)
    warm={k:v*(1-warm_hit) for k,v in totals.items()}
    outgoing=active*s.fanout
    joint_probability=active*(active-1)/(s.n*(s.n-1))
    joint=s.e*joint_probability
    incident_probability=2*active/s.n-joint_probability
    # Balanced occupancy assumption for page-index lookup bound; a skewed
    # runtime page may hold as many as page_rows*fanout records.
    max_m_page=min(changed,(changed*min(s.n,s.page)+s.n-1)//s.n)
    max_p_page=min(plastic,(plastic*min(s.n,s.page)+s.n-1)//s.n)
    cmax=max_m_page.bit_length();pmax=max_p_page.bit_length()
    # No self edges. Uniform active IDs => exact expected outgoing/incoming
    # duplicate edge count; reverse generator does not need extra index.
    return dict(
        source_pages=source,target_pages=target,dynamic_union_pages=dynamics,
        source_or_reverse_event_pages=edge_source,logical_cold_read_bytes=cold,
        logical_cold_read_total_scenario_bytes=totals,
        warm_hit_fraction_assumption=warm_hit,logical_warm_read_total_scenario_bytes=warm,
        steps_per_second_scenario=steps_s,
        ideal_cold_read_GiB_per_second={k:v*steps_s/2**30 for k,v in totals.items()},
        ideal_warm_read_GiB_per_second={k:v*steps_s/2**30 for k,v in warm.items()},
        conservative_writeback_if_every_touched_page_dirty_bytes=neuron_bytes+overlay,
        conservative_writeback_GiB_per_second=(neuron_bytes+overlay)*steps_s/2**30,
        # Read-only prefetch bandwidth excludes dirty writeback, transport
        # block rounding, latency and extra backend scratch. Assumed rates.
        cold_prefetch_deadline_ms_at_hypothetical_25_GiB_s={k:1000*v/(25*2**30) for k,v in totals.items()},
        csr_static_header_startup_bytes=HEADER.size,
        procedural_static_header_template_startup_bytes=l["representations"]["procedural_fixed"]["static_graph_bytes"],
        sparse_index_startup_bytes=l["overlay_breakdown"]["changed_page_directory"]+l["overlay_breakdown"]["plastic_page_directory"],
        edge_work=dict(outgoing_event_deliveries=outgoing,incoming_event_learning_candidates=outgoing,
                       expected_distinct_incident_edges=2*outgoing-joint,
                       expected_duplicate_incident_edges=joint,dense_learning_edges_each_step=s.e,
                       dense_neuron_integrations_each_step=s.n,
                       expected_changed_records_on_outgoing_rows=active*changed/s.n,
                       expected_plastic_records_on_outgoing_rows=active*plastic/s.n,
                       expected_changed_records_on_distinct_incident_edges=changed*incident_probability,
                       expected_plastic_records_on_distinct_incident_edges=plastic*incident_probability,
                       balanced_overlay_max_changed_binary_search_comparisons_per_lookup=cmax,
                       balanced_overlay_max_plastic_binary_search_comparisons_per_lookup=pmax,
                       dense_trace_read_write_bytes_if_all_two_fp32_traces_updated=4*FP32*s.e,
                       logical_ring_read_modify_write_bytes=outgoing*2*FP32),
    )


def edge_id(s,source,slot):
    if not 0<=source<s.n or not 0<=slot<s.fanout:
        raise ValueError("invalid stable edge coordinate")
    return source*s.fanout+slot


def procedural_row(s,templates,source,overrides=None):
    if not 0<=source<s.n:raise ValueError("source out of range")
    for slot,(shift,w,delay,inh,_) in enumerate(templates):
        eid=edge_id(s,source,slot)
        if overrides is not None:w=overrides.get(eid,w)
        yield eid,(source+shift)%s.n,w,delay,inh


def reverse_row(s,templates,target):
    if not 0<=target<s.n:raise ValueError("target out of range")
    for slot,(shift,w,delay,inh,_) in enumerate(templates):
        src=(target-shift)%s.n
        yield edge_id(s,src,slot),src,w,delay,inh


def f32(x):return struct.unpack("<f",struct.pack("<f",x))[0]


def pack_int(value,size):
    return int(value).to_bytes(size,"little",signed=False)


def make_header(s,procedural):
    flags=int(procedural)
    # All widths derived from n/fanout; template table has fanout records.
    return HEADER.pack(b"ADLCIRC1",1,flags,s.n,s.fanout,s.delay,s.fanout if procedural else 0,
                       s.neuron_id_bytes,s.seed,1,0)


def pack_static_graph(s,templates,csr=None):
    if csr is None:
        return make_header(s,True)+b"".join(TEMPLATE.pack(*x) for x in templates)
    offsets,rows=csr
    nid,off=s.neuron_id_bytes,s.csr_offset_bytes
    return (make_header(s,False)+b"".join(pack_int(i,off) for i in offsets)+
            b"".join(pack_int(x[1],nid) for x in rows)+
            b"".join(struct.pack("<f",x[2]) for x in rows)+
            bytes(x[3] for x in rows)+bytes(x[4] for x in rows))


def pack_overlay(s,records,plastic=False):
    # A sorted sparse record vector and its page directory. Unique stable
    # IDs; values are weights or (arrival, eligibility, last_step).
    ids=[x[0] for x in records]
    if ids!=sorted(set(ids)) or any(type(x) is not int or not 0<=x<s.e for x in ids):
        raise ValueError("invalid sorted overlay stable IDs")
    dirvals=[bisect_left(ids,min(i*s.page,s.n)*s.fanout) for i in range(s.pages+1)]
    if dirvals[-1]!=len(records):raise AssertionError("page directory endpoint")
    size=width(len(records))
    directory=b"".join(pack_int(x,size) for x in dirvals)
    packed=[]
    for i,val in records:
        suffix=struct.pack("<ffQ",*val) if plastic else struct.pack("<f",val)
        packed.append(pack_int(i,s.edge_id_bytes)+suffix)
    return directory,b"".join(packed),dirvals


def csr_row(csr,source,overrides=None):
    offsets,rows=csr
    for eid,target,w,delay,inh in rows[offsets[source]:offsets[source+1]]:
        if overrides is not None:w=overrides.get(eid,w)
        yield eid,target,w,delay,inh


class OverlayLookup:
    """Page-indexed sorted record lookup; no dense E-sized mask."""
    def __init__(self,s,records):
        self.s=s;self.records=records
        _,_,self.directory=pack_overlay(s,records)
        self.ids=[x[0] for x in records]
        self.comparisons=0;self.matched=0
    def row(self,source):
        s=self.s;i=source//s.page
        lo,hi=self.directory[i:i+2]
        bound=hi
        start,end=source*s.fanout,(source+1)*s.fanout
        # Account actual binary-search comparisons rather than claim a
        # constant lookup. Upper-bound is ceil(log2(page_count+1)).
        while lo<hi:
            mid=(lo+hi)//2;self.comparisons+=1
            if self.ids[mid]<start:lo=mid+1
            else:hi=mid
        out={}
        while lo<bound and self.ids[lo]<end:
            out[self.ids[lo]]=self.records[lo][1];lo+=1;self.matched+=1
        return out


def event_stream(s,active,templates,csr=None,lookup=None,overrides=None):
    out=[]
    for source in sorted(active):
        ov=lookup.row(source) if lookup is not None else overrides
        out.extend(csr_row(csr,source,ov) if csr is not None else procedural_row(s,templates,source,ov))
    return out


def apply_events(s,events):
    # Sequential canonical order only. A backend with atomics/reordered
    # FP32 additions must independently prove parity.
    ring=[0.0]*(2*s.delay*s.n)
    for _,dst,w,delay,inh in events:
        at=((delay-1)*2+inh)*s.n+dst
        ring[at]=f32(ring[at]+w)
    return b"".join(struct.pack("<f",w) for w in ring)


class LRU:
    """Exact toy logical page-request simulator, no hardware I/O."""
    def __init__(self,capacity):
        if type(capacity) is not int or capacity<0:raise ValueError("bad page cache")
        self.capacity=capacity;self.cache=OrderedDict()
    def access(self,pages,payload):
        hits=misses=transferred=0
        for p in sorted(set(pages)):
            if p in self.cache:
                self.cache.move_to_end(p);hits+=1
            else:
                misses+=1;transferred+=payload(p)
                if self.capacity:
                    self.cache[p]=None
                    if len(self.cache)>self.capacity:self.cache.popitem(last=False)
        return dict(hits=hits,misses=misses,logical_bytes=transferred)


def tiny_fixture(n=257,fanout=16,seed=91817):
    if not 2<=n<=4096:raise ValueError("CPU fixture bounded to 4096 neurons")
    s=Spec(n,fanout,page=min(32,n),seed=seed)
    templates=template_table(s)
    rows=list(chain.from_iterable(procedural_row(s,templates,i) for i in range(n)))
    csr=([i*fanout for i in range(n+1)],rows)
    for i in range(n):
        assert list(csr_row(csr,i))==list(procedural_row(s,templates,i))
        assert len({r[1] for r in csr_row(csr,i)})==fanout
        assert all(r[1]!=i for r in csr_row(csr,i))
        for eid,src,w,d,inh in reverse_row(s,templates,i):
            assert rows[eid]==(eid,i,w,d,inh) and eid//fanout==src
    gen=random.Random(seed)
    changed=max(1,s.e//100)
    plastic=max(1,s.e//40)
    rec=[(eid,f32(rows[eid][2]+0.25)) for eid in sorted(gen.sample(range(s.e),changed))]
    prec=[(eid,(0.125,0.25,123)) for eid in sorted(gen.sample(range(s.e),plastic))]
    mdir,mbytes,_=pack_overlay(s,rec)
    pdir,pbytes,_=pack_overlay(s,prec,plastic=True)
    count=min(8,n)
    a=set(gen.sample(range(n),count))
    layout=layouts(s,count,changed,plastic)
    assert len(pack_static_graph(s,templates,csr))==layout["representations"]["csr_fixed"]["static_graph_bytes"]
    assert len(pack_static_graph(s,templates))==layout["representations"]["procedural_fixed"]["static_graph_bytes"]
    assert len(mdir)==layout["overlay_breakdown"]["changed_page_directory"]
    assert len(mbytes)==layout["overlay_breakdown"]["changed_records"]
    assert len(pdir)==layout["overlay_breakdown"]["plastic_page_directory"]
    assert len(pbytes)==layout["overlay_breakdown"]["plastic_records"]
    state=b"\0"*(n*s.state_per_neuron)
    frontier=b"".join(pack_int(i,s.neuron_id_bytes) for i in sorted(a))
    reference_cp=b"\0"*CHECKPOINT_HEADER_BYTES+state+frontier+mdir+mbytes+pdir+pbytes
    assert len(reference_cp)==layout["representations"]["procedural_sparse_learning_proposed"]["checkpoint_reference_graph_bytes"]
    assert len(reference_cp+pack_static_graph(s,templates))==layout["representations"]["procedural_sparse_learning_proposed"]["checkpoint_self_contained_bytes"]

    # Cold/warm exact requests for the toy source graph, neuron-state pages
    # and both overlay indexes. Third/fourth use an independent frontier.
    b=set(gen.sample(range(n),count))
    cache={k:LRU(s.pages) for k in ("csr","state","overlay")}
    limited={k:LRU(min(3,s.pages)) for k in cache}
    def rows_in_page(p):return min(s.page,n-p*s.page)
    def csr_payload(p):return rows_in_page(p)*(fanout*layout["fixed_fields"]["explicit_edge_static"]+s.csr_offset_bytes)+s.csr_offset_bytes
    def state_payload(p):return rows_in_page(p)*s.state_per_neuron
    changed_by_page=[0]*s.pages;plastic_by_page=[0]*s.pages
    for i,_ in rec:changed_by_page[(i//fanout)//s.page]+=1
    for i,_ in prec:plastic_by_page[(i//fanout)//s.page]+=1
    def overlay_payload(p):return changed_by_page[p]*layout["fixed_fields"]["changed_record"]+plastic_by_page[p]*layout["fixed_fields"]["plastic_record"]
    payload={"csr":csr_payload,"state":state_payload,"overlay":overlay_payload}
    traces=[];before_hash=None
    for step,active in enumerate((a,a,b,b,a)):
        lookup=OverlayLookup(s,rec)
        raw=event_stream(s,active,templates,csr=csr)
        procedural=event_stream(s,active,templates)
        learned=event_stream(s,active,templates,lookup=lookup)
        csr_learned=event_stream(s,active,templates,csr=csr,overrides=dict(rec))
        assert raw==procedural and learned==csr_learned
        actual=apply_events(s,learned)
        assert actual==apply_events(s,csr_learned)
        assert apply_events(s,raw)==apply_events(s,procedural)
        h=hashlib.sha256(actual).hexdigest()
        if step==1:assert h==before_hash
        before_hash=h
        source_pages={i//s.page for i in active}
        target_pages={x[1]//s.page for x in raw}
        reverse_edges={x[0] for t in active for x in reverse_row(s,templates,t)}
        reverse_pages={(eid//fanout)//s.page for eid in reverse_edges}
        pages={"csr":source_pages,"state":source_pages|target_pages,"overlay":source_pages|reverse_pages}
        traces.append(dict(step=step,events=len(raw),incoming_candidates=len(reverse_edges),
                           distinct_incident_edges=len(reverse_edges|{x[0] for x in raw}),
                           override_matches=lookup.matched,binary_search_comparisons=lookup.comparisons,
                           touched_pages={k:len(p) for k,p in pages.items()},
                           full_cache={k:cache[k].access(p,payload[k]) for k,p in pages.items()},
                           limited_cache={k:limited[k].access(p,payload[k]) for k,p in pages.items()},
                           pending_ring_sha256=h))
    return dict(neurons=n,edges=s.e,template_count=len(templates),changed_records=changed,plastic_records=plastic,
                csr_static_bytes=layout["representations"]["csr_fixed"]["static_graph_bytes"],
                procedural_static_bytes=layout["representations"]["procedural_fixed"]["static_graph_bytes"],
                sparse_checkpoint_derived_bytes=len(reference_cp),
                exact_immutable_layout_and_event_parity=True,exact_pending_ring_fp32_parity=True,
                traces=traces)


def analytical_cases():
    for n in (1_000_000,10_000_000,100_000_000):
        for k in (16,64):
            s=Spec(n,k)
            for activity in ("0.001","0.01"):
                a=count_from_ratio(n,activity)
                for density,trace_density in (("0","0"),("0.01","0.01"),("0.01","0.10"),("0.10","0.10")):
                    m=count_from_ratio(s.e,density);p=count_from_ratio(s.e,trace_density)
                    yield dict(n=n,fanout=k,activity=activity,weight_override_density=density,plastic_state_density=trace_density,
                              layout=layouts(s,a,m,p),paging=page_report(s,a,m,p))


def page_sensitivity():
    # Extreme sparsity/page-size experiment, still entirely analytical.
    # Directory bytes grow as page granularity shrinks, and activity
    # locality can matter much more than the immutable graph size.
    for page in (32,128,512,4096):
        s=Spec(100_000_000,16,page=page)
        m=p=count_from_ratio(s.e,"0.01")
        for ratio in ("0.00001","0.0001","0.001"):
            a=count_from_ratio(s.n,ratio)
            l=layouts(s,a,m,p);r=page_report(s,a,m,p)
            yield dict(n=s.n,fanout=s.fanout,page_neurons=page,activity=ratio,
                       active_sources=a,changed_records=m,plastic_records=p,
                       sparse_directory_bytes=l["overlay_breakdown"]["changed_page_directory"]+
                                              l["overlay_breakdown"]["plastic_page_directory"],
                       expected_source_pages=r["source_pages"]["expected_pages"],
                       expected_dynamic_pages=r["dynamic_union_pages"]["expected_pages"],
                       total_pages=s.pages,
                       logical_cold_read_bytes=r["logical_cold_read_total_scenario_bytes"]["procedural_sparse_learning_lazy_state"],
                       ideal_cold_read_GiB_per_second_at_5000_steps=r["ideal_cold_read_GiB_per_second"]["procedural_sparse_learning_lazy_state"],
                       ideal_warm_read_GiB_per_second_at_5000_steps_and_90pct_hit=r["ideal_warm_read_GiB_per_second"]["procedural_sparse_learning_lazy_state"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    ns=parser.parse_args()
    if ns.output.exists():raise FileExistsError("refuse to overwrite evidence")
    ns.output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(kind="procedural_memory_scale_analytic_cpu_v1",analytic_not_hardware=True,
                biological_equivalence=False,actual_mps=False,actual_cuda=False,actual_ssd_io=False,
                assumptions=["fixed-degree seeded synthetic circulant topology; stable edge coordinates",
                             "uniform distinct active frontier; balanced sparse record page occupancy for analytic transfer",
                             "packed logical lengths; backend allocation alignment, cache lines, SSD/VRAM transfer unknown",
                             "sparse learner state is proposed, not equivalent to current dense trace learning"],
                cases=list(analytical_cases()),page_sensitivity=list(page_sensitivity()),cpu_fixture=tiny_fixture())
    ns.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("analytic scenarios",len(report["cases"]),"page scenarios",len(report["page_sensitivity"]),"CPU fixture",report["cpu_fixture"]["neurons"],
          "actual GPU/SSD tests 0")


if __name__=="__main__":main()
