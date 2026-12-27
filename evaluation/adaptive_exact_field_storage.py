"""Exact packed adaptive field codec and analytical crossovers (CPU fixture only).

This is independent of any engine, GPU backend, plasticity update rule or
checkpoint format in the repository. No large allocation or actual hardware
benchmark. Float32 values are absolute uint32 IEEE words, not numeric deltas.
"""
from __future__ import annotations

from dataclasses import dataclass
import argparse
import hashlib
import json
from pathlib import Path
import struct

U32=(1<<32)-1
U64=(1<<64)-1
MAX_CODEC_SLOTS=65536
WEIGHT=struct.Struct("<I")
TRACE=struct.Struct("<IIQ")
HEADER=struct.Struct("<8sHBBQIIIIQQQIIQ32s32s20x")
MAGIC=b"ADAPT001"
DIGEST_BYTES=32
ENVELOPE_BYTES=HEADER.size+DIGEST_BYTES
SPARSE=0
DENSE=1


def width(maxvalue):
    if type(maxvalue) is not int or not 0<=maxvalue<=U64:
        raise ValueError("unsigned index outside u64")
    return 4 if maxvalue<=U32 else 8


def uint(x,limit,name):
    if type(x) is not int or not 0<=x<=limit:raise ValueError("invalid "+name)
    return x


@dataclass(frozen=True)
class Layout:
    neurons:int
    fanout:int
    batches:int=1
    page_neurons:int=4096
    def __post_init__(self):
        if (any(type(x) is not int for x in (self.neurons,self.fanout,self.batches,self.page_neurons))
                or not 1<=self.neurons<=100_000_000 or not 1<=self.fanout<=64
                or not 1<=self.batches<=1024 or not 1<=self.page_neurons<=65536):
            raise ValueError("unsupported analytical layout bounds")
        if self.slots>U64:raise ValueError("stable ID overflow")
    @property
    def edges(self):return self.neurons*self.fanout
    @property
    def slots(self):return self.edges*self.batches
    @property
    def pages_per_batch(self):return (self.neurons+self.page_neurons-1)//self.page_neurons
    @property
    def pages(self):return self.pages_per_batch*self.batches
    @property
    def id_bytes(self):return width(self.slots-1)
    def slot(self,batch,source,slot):
        if (any(type(x) is not int for x in (batch,source,slot)) or not 0<=batch<self.batches
                or not 0<=source<self.neurons or not 0<=slot<self.fanout):
            raise ValueError("invalid stable slot coordinate")
        return batch*self.edges+source*self.fanout+slot
    def page_of(self,i):
        if type(i) is not int or not 0<=i<self.slots:raise ValueError("slot outside topology")
        batch,e=divmod(i,self.edges)
        return batch*self.pages_per_batch+(e//self.fanout)//self.page_neurons


def sparse_cost(layout,m,record_bytes):
    uint(m,layout.slots,"occupancy")
    if type(record_bytes) is not int or record_bytes not in (4,16):raise ValueError("unsupported field payload width")
    return m*(layout.id_bytes+record_bytes)+(layout.pages+1)*width(m)


def dense_cost(layout,record_bytes):
    if type(record_bytes) is not int or record_bytes not in (4,8,16):raise ValueError("unsupported dense payload width")
    return layout.slots*record_bytes


def threshold(layout,record_bytes,dense_record_bytes=None,margin_percent=5):
    """Exact integer crossover and optional bidirectional hysteresis bounds.

    Sparse is strictly smaller only through max_sparse; ties preserve
    current mode. Demotion is offered when sparse saves margin_percent
    relative to dense, and promotion when dense saves margin_percent
    relative to sparse. Directory-width jumps are included.
    """
    if type(margin_percent) is not int or not 0<=margin_percent<100:
        raise ValueError("invalid hysteresis percentage")
    d=dense_cost(layout,record_bytes if dense_record_bytes is None else dense_record_bytes)
    def largest(predicate):
        lo=-1;hi=layout.slots+1
        while lo+1<hi:
            mid=(lo+hi)//2
            if predicate(sparse_cost(layout,mid,record_bytes)):lo=mid
            else:hi=mid
        return lo
    smax=largest(lambda cost:cost<d)
    demote=largest(lambda cost:100*cost<=(100-margin_percent)*d and cost<d)
    # Lowest occupancy where dense strictly wins by margin.
    below_promote=largest(lambda cost:not(100*d<=(100-margin_percent)*cost and d<cost))
    promote=below_promote+1
    return dict(dense_bytes=d,max_strictly_smaller_sparse_count=smax,
                max_strictly_smaller_sparse_fraction=(smax/layout.slots if smax>=0 else None),
                max_demote_count=(demote if demote>=0 else None),
                min_promote_count=(promote if promote<=layout.slots else None),
                margin_percent=margin_percent)


def choose_mode(layout,occupancy,record_bytes,current=None,margin_percent=5):
    if current is not None and (type(current) is not int or current not in (SPARSE,DENSE)):raise ValueError("invalid field mode")
    if type(margin_percent) is not int or not 0<=margin_percent<100:
        raise ValueError("invalid hysteresis percentage")
    s=sparse_cost(layout,occupancy,record_bytes);d=dense_cost(layout,record_bytes)
    if current is None:return SPARSE if s<d else DENSE
    old=s if current==SPARSE else d
    other=d if current==SPARSE else s
    return 1-current if other<old and 100*other<=(100-margin_percent)*old else current


def _integer_bytes(i,size):return int(i).to_bytes(size,"little")


class PackedField:
    """Tiny reference implementation: packed byte payload, no persistent dict."""
    def __init__(self,layout,record_bytes,default,mode,occupancy,payload):
        if layout.slots>MAX_CODEC_SLOTS:raise ValueError("CPU codec fixture allocation bound")
        if (type(record_bytes) is not int or record_bytes not in (4,16) or type(mode) is not int
                or mode not in (SPARSE,DENSE)):raise ValueError("bad field layout")
        uint(occupancy,layout.slots,"occupancy")
        self.layout=layout;self.size=record_bytes;self.default=default
        self.mode=mode;self.count=occupancy;self.payload=bytes(payload)
        expected=sparse_cost(layout,occupancy,record_bytes) if mode==SPARSE else dense_cost(layout,record_bytes)
        if len(self.payload)!=expected:raise ValueError("invalid packed payload length")
        if mode==DENSE:
            if sum(self.get(i)!=default(i) for i in range(layout.slots))!=occupancy:
                raise ValueError("dense occupancy count mismatch")
        else:
            last=-1;page_counts=[0]*layout.pages
            for i,value in self.sparse_records():
                if not last<i<layout.slots or value==default(i):
                    raise ValueError("invalid sparse IDs or redundant default record")
                last=i;page_counts[layout.page_of(i)]+=1
            cumulative=[0]
            for n in page_counts:cumulative.append(cumulative[-1]+n)
            if [self.directory_at(i) for i in range(layout.pages+1)]!=cumulative:
                raise ValueError("invalid sparse directory")

    @property
    def directory_width(self):return width(self.count)
    @property
    def directory_bytes(self):return (self.layout.pages+1)*self.directory_width
    @property
    def sparse_record_bytes(self):return self.layout.id_bytes+self.size

    def directory_at(self,i):
        begin=i*self.directory_width
        return int.from_bytes(self.payload[begin:begin+self.directory_width],"little")

    def sparse_at(self,row):
        if not 0<=row<self.count:raise IndexError(row)
        k=self.directory_bytes+row*self.sparse_record_bytes
        ident=int.from_bytes(self.payload[k:k+self.layout.id_bytes],"little")
        return ident,self.payload[k+self.layout.id_bytes:k+self.sparse_record_bytes]

    def sparse_records(self):
        if self.mode!=SPARSE:raise ValueError("not sparse")
        for j in range(self.count):yield self.sparse_at(j)

    def get(self,i):
        uint(i,self.layout.slots-1,"stable slot")
        if self.mode==DENSE:
            k=i*self.size
            return self.payload[k:k+self.size]
        p=self.layout.page_of(i)
        lo,hi=self.directory_at(p),self.directory_at(p+1)
        bound=hi
        while lo<hi:
            mid=(lo+hi)//2
            if self.sparse_at(mid)[0]<i:lo=mid+1
            else:hi=mid
        if lo<bound:
            ident,v=self.sparse_at(lo)
            if ident==i:return v
        return self.default(i)

    @classmethod
    def from_values(cls,layout,size,default,values,mode):
        if layout.slots>MAX_CODEC_SLOTS:raise ValueError("CPU codec fixture allocation bound")
        if type(mode) is not int or mode not in (SPARSE,DENSE):raise ValueError("bad field mode")
        vals=list(values)
        if len(vals)!=layout.slots or any(not isinstance(v,bytes) or len(v)!=size for v in vals):
            raise ValueError("wrong values or field size")
        changed=[(i,v) for i,v in enumerate(vals) if v!=default(i)]
        if mode==DENSE:
            packed=b"".join(vals)
        else:
            cumulative=[0]*(layout.pages+1)
            for i,_ in changed:cumulative[layout.page_of(i)+1]+=1
            for i in range(1,len(cumulative)):cumulative[i]+=cumulative[i-1]
            w=width(len(changed))
            packed=(b"".join(_integer_bytes(x,w) for x in cumulative)+
                    b"".join(_integer_bytes(i,layout.id_bytes)+v for i,v in changed))
        return cls(layout,size,default,mode,len(changed),packed)

    def values(self):
        for i in range(self.layout.slots):yield self.get(i)

    def changed(self,i,value):
        uint(i,self.layout.slots-1,"stable slot")
        if not isinstance(value,bytes) or len(value)!=self.size:raise ValueError("invalid raw field value")
        # Deliberately simple tiny reference: reconstruct the packed field.
        # Temporary Python objects are NOT included in packed-byte estimates.
        return self.from_values(self.layout,self.size,self.default,
            (value if j==i else self.get(j) for j in range(self.layout.slots)),self.mode)

    def converted(self,mode):
        if mode==self.mode:return self
        after=self.from_values(self.layout,self.size,self.default,self.values(),mode)
        if after.count!=self.count or any(a!=b for a,b in zip(self.values(),after.values(),strict=True)):
            raise AssertionError("storage conversion changed exact logical field")
        return after


class AdaptiveState:
    """Two independently selected packed fields with one logical checkpoint epoch.

    base_weight_bits is immutable external canonical FP32 bytes (in this tiny
    fixture explicitly passed; a real procedural base must reproduce the exact
    bytes). Trace default triple is immutable for this codec generation.
    No decay or learning rule is executed by this representation.
    """
    def __init__(self,layout,namespace,base_weight_bits,*,epoch=0,default_trace=(0,0,0),
                 weight_mode=SPARSE,trace_mode=SPARSE):
        if layout.slots>MAX_CODEC_SLOTS:raise ValueError("CPU codec fixture allocation bound")
        if not isinstance(namespace,bytes) or len(namespace)!=32:raise ValueError("invalid topology namespace")
        if not isinstance(base_weight_bits,bytes) or len(base_weight_bits)!=layout.slots*WEIGHT.size:
            raise ValueError("wrong immutable weight base")
        self.layout=layout;self.namespace=namespace;self.base=base_weight_bits
        self.base_digest=hashlib.sha256(self.base).digest();self.epoch=uint(epoch,U64,"state epoch")
        self.trace_default=TRACE.pack(uint(default_trace[0],U32,"arrival bits"),
            uint(default_trace[1],U32,"eligibility bits"),uint(default_trace[2],self.epoch,"default trace epoch"))
        self.weights=PackedField.from_values(layout,WEIGHT.size,self._weight_default,
            (self._weight_default(i) for i in range(layout.slots)),weight_mode)
        self.traces=PackedField.from_values(layout,TRACE.size,self._trace_default,
            (self.trace_default for _ in range(layout.slots)),trace_mode)

    def _weight_default(self,i):
        return self.base[i*WEIGHT.size:(i+1)*WEIGHT.size]
    def _trace_default(self,i):return self.trace_default
    def advance_epoch(self,epoch):
        uint(epoch,U64,"state epoch")
        if epoch<self.epoch:raise ValueError("state epoch regression")
        self.epoch=epoch
        # Advancing envelope time is not a trace update. In particular,
        # omitted records retain the explicitly stored default trace epoch.
    def get_weight(self,i):return WEIGHT.unpack(self.weights.get(i))[0]
    def get_trace(self,i):return TRACE.unpack(self.traces.get(i))
    def set_weight(self,i,bits):
        self.weights=self.weights.changed(i,WEIGHT.pack(uint(bits,U32,"weight bits")))
    def set_trace(self,i,arrival,eligibility,epoch):
        raw=TRACE.pack(uint(arrival,U32,"arrival bits"),uint(eligibility,U32,"eligibility bits"),
                       uint(epoch,self.epoch,"trace epoch"))
        self.traces=self.traces.changed(i,raw)
    def logical_digest(self):
        # Not an authentication mechanism: a deterministic representation-
        # independent checksum over exact bits and epoch for test/audit.
        h=hashlib.sha256(self.namespace+self.base_digest+struct.pack("<Q",self.epoch)+self.trace_default)
        for field in (self.weights,self.traces):
            for v in field.values():h.update(v)
        return h.hexdigest()

    def rebalance(self,*,margin_percent=5,packed_peak_limit=None):
        """Choose each field separately; deny a transition exceeding packed lower-bound peak.

        Peak here is old field + target field + unaffected field, not process
        RSS. No capacity promise for Python scratch or a backend allocator.
        """
        if packed_peak_limit is not None:uint(packed_peak_limit,U64,"packed migration peak")
        before=self.logical_digest()
        events=[]
        for name,othername in (("weights","traces"),("traces","weights")):
            old=getattr(self,name);other=getattr(self,othername)
            selected=choose_mode(self.layout,old.count,old.size,old.mode,margin_percent)
            if selected==old.mode:continue
            target=sparse_cost(self.layout,old.count,old.size) if selected==SPARSE else dense_cost(self.layout,old.size)
            peak=len(old.payload)+target+len(other.payload)
            entry=dict(field=name,previous=old.mode,target=selected,count=old.count,
                       packed_previous_bytes=len(old.payload),packed_target_bytes=target,
                       packed_coexistence_lower_bound_bytes=peak)
            if packed_peak_limit is not None and peak>packed_peak_limit:
                entry["status"]="blocked_packed_peak";events.append(entry);continue
            new=old.converted(selected)
            setattr(self,name,new) # publish only after exhaustive exact value check
            entry["status"]="converted";events.append(entry)
        if self.logical_digest()!=before:raise AssertionError("migration changed exact state or epoch")
        return events

    def checkpoint(self):
        n=self.layout
        da,de,dt=TRACE.unpack(self.trace_default)
        header=HEADER.pack(MAGIC,1,self.weights.mode,self.traces.mode,n.neurons,n.fanout,n.batches,
            n.page_neurons,0,self.epoch,self.weights.count,self.traces.count,da,de,dt,self.namespace,self.base_digest)
        body=header+self.weights.payload+self.traces.payload
        return body+hashlib.sha256(body).digest()

    @classmethod
    def restore(cls,raw,layout,namespace,base_weight_bits):
        if not isinstance(raw,bytes) or len(raw)<ENVELOPE_BYTES:
            raise ValueError("short checkpoint")
        body,sha=raw[:-DIGEST_BYTES],raw[-DIGEST_BYTES:]
        if hashlib.sha256(body).digest()!=sha:raise ValueError("corrupt checkpoint digest")
        fields=HEADER.unpack(body[:HEADER.size])
        (magic,version,wm,tm,n,k,b,page,reserved,epoch,wcount,tcount,da,de,dt,ns,base_sha)=fields
        if magic!=MAGIC or version!=1 or reserved!=0 or body[HEADER.size-20:HEADER.size]!=b"\0"*20:
            raise ValueError("unsupported checkpoint header")
        if (n,k,b,page)!=(layout.neurons,layout.fanout,layout.batches,layout.page_neurons) or ns!=namespace:
            raise ValueError("topology namespace/layout mismatch")
        if not isinstance(base_weight_bits,bytes) or hashlib.sha256(base_weight_bits).digest()!=base_sha:
            raise ValueError("immutable weight base digest mismatch")
        if dt>epoch or wm not in (SPARSE,DENSE) or tm not in (SPARSE,DENSE):
            raise ValueError("invalid checkpoint mode/default epoch")
        if layout.slots>MAX_CODEC_SLOTS:raise ValueError("CPU codec fixture allocation bound")
        wbytes=sparse_cost(layout,wcount,WEIGHT.size) if wm==SPARSE else dense_cost(layout,WEIGHT.size)
        tbytes=sparse_cost(layout,tcount,TRACE.size) if tm==SPARSE else dense_cost(layout,TRACE.size)
        if len(body)!=HEADER.size+wbytes+tbytes:
            raise ValueError("checkpoint packed lengths mismatch")
        obj=cls(layout,namespace,base_weight_bits,epoch=epoch,default_trace=(da,de,dt))
        obj.weights=PackedField(layout,WEIGHT.size,obj._weight_default,wm,wcount,body[HEADER.size:HEADER.size+wbytes])
        obj.traces=PackedField(layout,TRACE.size,obj._trace_default,tm,tcount,body[HEADER.size+wbytes:])
        if any(TRACE.unpack(v)[2]>epoch for v in obj.traces.values()):
            raise ValueError("future trace epoch in checkpoint")
        return obj


OBSERVED={"metal_535":{"source_commit":"6f96ca1975fe8e1f3d1843ccd814188adf7c200e",
           "report_path":"evaluation/results/native_metal_contiguous_budget_65k_qc.json",
           "report_git_blob":"a8882d0d2220ac92d0876b9a0430c58a99fb913d",
           "tiled_validation_blob":"34b855a3cda504252643ceadee7c22c3d02e4b2a",
           "neurons":65536,"edges":1048576,"batch":1,"changed_numeric_weights":839325,
           "scope":"synthetic competitive FP32 MPS 512-step end-state count, numeric not bitwise occupancy; trace occupancy unknown"},
          "synthetic_proof":{"source_commit":"9cfd7c5af2e7eda41d424d12e47d912c0fbbb5d8",
           "report_path":"benchmarks/results/procedural_connectivity_proof.json",
           "report_git_blob":"9d29688622b5196a9eecac9167512fa3e401fae9","neurons":31,"edges":217,
           "max_delta_edges":153,"max_trace_edges":154,
           "scope":"integer-conductance synthetic peaks across proof; not necessarily same timestep, not biological"}}


def cases():
    def row(l,m,t):
        def costs(record,count):
            return None if count is None else dict(occupancy=count,ratio=count/l.slots,
                sparse_bytes=sparse_cost(l,count,record),dense_bytes=dense_cost(l,record),
                choose="sparse" if choose_mode(l,count,record)==SPARSE else "dense")
        return dict(neurons=l.neurons,fanout=l.fanout,batches=l.batches,slots=l.slots,stable_id_bytes=l.id_bytes,
            pages=l.pages,weight=costs(4,m),trace=costs(16,t),
            weight_threshold=threshold(l,4),epoch_trace_threshold=threshold(l,16),
            normalized_dense_trace_comparator_only=threshold(l,16,dense_record_bytes=8),
            field_checkpoint_envelope_bytes=ENVELOPE_BYTES)
    return {"metal_535":row(Layout(65536,16),839325,None),
            "synthetic_proof":row(Layout(31,7),153,154),
            "scale_100M_K16":row(Layout(100_000_000,16),None,None),
            "scale_100M_K64":row(Layout(100_000_000,64),None,None),
            "batched_65K_32":row(Layout(65536,16,32),None,None)}


def make_fixture():
    l=Layout(31,7,page_neurons=4096)
    namespace=hashlib.sha256(b"adaptive fixture, immutable topology generation 1").digest()
    # Canonical raw base: include +/- zero and one finite repeated word.
    base=b"".join(WEIGHT.pack((0,0x80000000,0x3f800000)[i%3]) for i in range(l.slots))
    x=AdaptiveState(l,namespace,base,epoch=4)
    history=[];before=x.logical_digest()
    # Exercise >50% changed weight and <80% trace occupancy, including
    # a state epoch that differs despite zero trace values.
    for i in range(153):
        base_i=WEIGHT.unpack(base[i*4:i*4+4])[0]
        x.set_weight(i,0x80000000 if base_i==0 else 0)
    for i in range(154):
        x.set_trace(i,0 if i%2 else 0x80000000,0,3)
    digest=x.logical_digest()
    blocked=x.rebalance(packed_peak_limit=1)
    assert any(e["status"]=="blocked_packed_peak" for e in blocked)
    assert x.logical_digest()==digest
    history.extend(x.rebalance())
    assert x.weights.mode==DENSE and x.traces.mode==SPARSE
    cp=x.checkpoint()
    restored=AdaptiveState.restore(cp,l,namespace,base)
    assert restored.logical_digest()==digest and cp==restored.checkpoint()
    mixed_cp=len(cp)
    # Revert through exact original raw bits and epoch triple; do not
    # clear a trace merely because its numerical FP32 values are zero.
    for i in range(145):
        restored.set_weight(i,WEIGHT.unpack(base[i*4:i*4+4])[0])
    for i in range(140):
        restored.set_trace(i,0,0,0)
    digest=restored.logical_digest();history.extend(restored.rebalance())
    assert restored.weights.mode==SPARSE and restored.traces.mode==SPARSE
    assert restored.logical_digest()==digest
    old_epoch=restored.epoch;old=restored.get_trace(0)
    restored.advance_epoch(5)
    assert restored.get_trace(0)==old and old_epoch==4 and restored.epoch==5
    # Force trace promotion and subsequent demotion with exact unusual
    # values. This is a storage test, not admissible learning dynamics.
    for i in range(l.slots):
        restored.set_trace(i,0x7fc01234,0x80000000,5)
    digest=restored.logical_digest();history.extend(restored.rebalance())
    assert restored.traces.mode==DENSE and restored.logical_digest()==digest
    for i in range(200):restored.set_trace(i,0,0,0)
    digest=restored.logical_digest();history.extend(restored.rebalance())
    assert restored.traces.mode==SPARSE and restored.logical_digest()==digest
    assert AdaptiveState.restore(restored.checkpoint(),l,namespace,base).logical_digest()==digest
    return dict(slots=l.slots,mixed_checkpoint_bytes=mixed_cp,
                stored_epoch=restored.epoch,migration_events=history,blocked_migrations=blocked,
                exact_raw_bits_state_epoch_and_checkpoint=True,final_checkpoint_bytes=len(restored.checkpoint()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise FileExistsError("refuse evidence overwrite")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    out=dict(kind="adaptive_exact_field_storage_cpu_v1",observed_counts=OBSERVED,cases=cases(),fixture=make_fixture(),
             actual_gpu=False,actual_ssd=False,biological_equivalence=False,default_change=False)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("exact CPU adaptive storage fixture, hardware runs 0")


if __name__=="__main__":main()
