"""Bounded, caller-owned sparse context sequence memory.

An engineering HTM-inspired sequence predictor, NOT a dendritic biophysical
model. Exact sparse patterns and context-specific local transition counts.
No gradient, implicit update, eviction, cross-stream state, or future sample.
"""
from __future__ import annotations
from dataclasses import asdict,dataclass
import hashlib,json,math
from typing import Mapping,Any

Pattern=tuple[int,...]
Context=tuple[Pattern,...]
Row=tuple[Context,Pattern,int]

@dataclass(frozen=True)
class ContextSequenceConfig:
    features:int
    context_length:int=2
    max_active:int=32
    max_transitions:int=4096
    min_support:int=2
    min_confidence:float=0.6

    def __post_init__(self):
        for k,lo,hi in (("features",1,1_000_000),("context_length",1,8),("max_active",1,4096),("max_transitions",1,65536),("min_support",1,1_000_000)):
            x=getattr(self,k)
            if type(x) is not int or not lo<=x<=hi:raise ValueError(f"invalid {k}")
        if self.max_transitions*(self.context_length+1)*self.max_active>8_000_000:raise ValueError("configured transition storage bound exceeded")
        if self.max_active>self.features:raise ValueError("active limit exceeds feature count")
        if type(self.min_confidence) not in (float,int) or not math.isfinite(self.min_confidence) or not 0<self.min_confidence<=1:raise ValueError("invalid confidence")

@dataclass(frozen=True)
class ContextSequenceState:
    config_fingerprint:str
    step:int
    history:Context
    rows:tuple[Row,...]

@dataclass(frozen=True)
class ContextPrediction:
    outcomes:tuple[tuple[Pattern,float],...]
    confidence:float
    support:int
    accepted:bool

@dataclass(frozen=True)
class ContextObservation:
    prediction:ContextPrediction
    # positive means missed active bit; negative means predicted but absent.
    residual:tuple[tuple[int,float],...]|None

class ContextSequenceMemory:
    def __init__(self,config:ContextSequenceConfig):
        if not isinstance(config,ContextSequenceConfig):raise TypeError("config")
        self.config=config
        self.fingerprint=hashlib.sha256(json.dumps({"version":1,"config":asdict(config)},sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

    def _pattern(self,p:Pattern)->Pattern:
        if type(p) is not tuple or not 1<=len(p)<=self.config.max_active or any(type(x) is not int or not 0<=x<self.config.features for x in p):
            raise ValueError("invalid sparse pattern")
        if tuple(sorted(set(p)))!=p:raise ValueError("pattern must be sorted and unique")
        return p

    def _context(self,c:Context,*,full=False)->Context:
        if type(c) is not tuple or len(c)>self.config.context_length or (full and len(c)!=self.config.context_length):
            raise ValueError("invalid context extent")
        for p in c:self._pattern(p)
        return c

    def _validate(self,s):
        if not isinstance(s,ContextSequenceState) or s.config_fingerprint!=self.fingerprint:raise ValueError("state/config mismatch")
        if type(s.step) is not int or not -1<=s.step<2**53:raise ValueError("invalid logical step")
        self._context(s.history)
        if len(s.history)>s.step+1:raise ValueError("invalid history timeline")
        if type(s.rows) is not tuple or len(s.rows)>self.config.max_transitions:raise ValueError("transition capacity")
        last=None;total=0
        for row in s.rows:
            if type(row) is not tuple or len(row)!=3:raise ValueError("malformed row")
            c,p,n=row;self._context(c,full=True);self._pattern(p)
            if type(n) is not int or not 1<=n<2**53:raise ValueError("invalid count")
            key=(c,p)
            if last is not None and key<=last:raise ValueError("noncanonical/duplicate transition")
            last=key;total+=n
        if total>s.step+1:raise ValueError("transition counts exceed observed steps")

    def initial_state(self):
        return ContextSequenceState(self.fingerprint,-1,(),())

    def begin_episode(self,state):
        self._validate(state)
        # Clear only transient context; retain every learned transition.
        return ContextSequenceState(self.fingerprint,state.step,(),state.rows)

    def predict(self,state)->ContextPrediction:
        self._validate(state)
        if len(state.history)!=self.config.context_length:return ContextPrediction((),0.,0,False)
        candidates=[(p,n) for c,p,n in state.rows if c==state.history]
        support=sum(n for _,n in candidates)
        if not support:return ContextPrediction((),0.,0,False)
        outcomes=tuple((p,n/support) for p,n in sorted(candidates,key=lambda x:(-x[1],x[0])))
        confidence=outcomes[0][1]
        return ContextPrediction(outcomes,confidence,support,support>=self.config.min_support and confidence>=self.config.min_confidence)

    def observe(self,actual:Pattern,state:ContextSequenceState,*,step_index:int,learn:bool=True):
        self._validate(state);self._pattern(actual)
        if type(step_index) is not int or step_index!=state.step+1 or step_index>=2**53:raise ValueError("nonconsecutive step")
        if type(learn) is not bool:raise ValueError("learn flag must be bool")
        predicted=self.predict(state) # before seeing actual
        residual=None
        if predicted.accepted:
            marginals={}
            for pattern,prob in predicted.outcomes:
                for i in pattern:marginals[i]=marginals.get(i,0.)+prob
            actual_bits=set(actual)
            residual=tuple((i,float(i in actual_bits)-marginals.get(i,0.)) for i in sorted(actual_bits|marginals.keys()) if float(i in actual_bits)!=marginals.get(i,0.))
        rows=state.rows
        if learn and len(state.history)==self.config.context_length:
            table={(c,p):n for c,p,n in rows};key=(state.history,actual)
            if key not in table and len(table)>=self.config.max_transitions:
                raise ValueError("transition capacity; no automatic eviction")
            table[key]=table.get(key,0)+1
            rows=tuple((c,p,n) for (c,p),n in sorted(table.items()))
        result=ContextSequenceState(self.fingerprint,step_index,(state.history+(actual,))[-self.config.context_length:],rows)
        self._validate(result)
        return result,ContextObservation(predicted,residual)

    def to_sections(self,state):
        self._validate(state)
        # JSON-native, explicit version, no pickle or learned-state mutation.
        return {"context_sequence_memory":{"version":1,"fingerprint":self.fingerprint,"step":state.step,
            "history":[list(p) for p in state.history],
            "rows":[[[list(p) for p in c],list(p),n] for c,p,n in state.rows]}}

    def from_sections(self,sections:Mapping[str,Any]):
        try:
            if set(sections)!={"context_sequence_memory"}:raise ValueError("unexpected section")
            d=sections["context_sequence_memory"]
            if set(d)!={"version","fingerprint","step","history","rows"} or type(d["version"]) is not int or d["version"]!=1:raise ValueError("unsupported state schema")
            if type(d["history"]) is not list or len(d["history"])>self.config.context_length or type(d["rows"]) is not list or len(d["rows"])>self.config.max_transitions:raise ValueError("state extent")
            def pattern(p):
                if type(p) is not list or len(p)>self.config.max_active:raise ValueError("invalid serialized pattern")
                return self._pattern(tuple(p))
            def context(c):
                if type(c) is not list or len(c)>self.config.context_length:raise ValueError("invalid serialized context")
                return tuple(pattern(p) for p in c)
            rows=[]
            for row in d["rows"]:
                if type(row) is not list or len(row)!=3:raise ValueError("invalid serialized row")
                rows.append((context(row[0]),pattern(row[1]),row[2]))
            s=ContextSequenceState(d["fingerprint"],d["step"],context(d["history"]),tuple(rows));self._validate(s);return s
        except (KeyError,TypeError,AttributeError) as exc:raise ValueError("malformed checkpoint") from exc
