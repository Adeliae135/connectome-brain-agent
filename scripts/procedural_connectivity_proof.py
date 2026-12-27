"""Synthetic versioned procedural connectivity and sparse weight-delta proof.

This is standalone integer arithmetic, not Adelie's STDP or biological model.
No external modules or actual brain data.
"""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
from collections import Counter

VERSION = "synthetic-fixed-degree-sha256-v1"
MAX_WEIGHT = 64
MAX_ELIGIBILITY = 16
MAX_DELAY = 4

def _integer(x, lo, hi):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError("integer outside bounds")
    return x

def _canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)

@dataclass(frozen=True)
class Spec:
    n: int
    n_exc: int
    fanout: int
    seed: int
    def __post_init__(self):
        _integer(self.n, 2, 4096)
        _integer(self.n_exc, 1, self.n - 1)
        _integer(self.fanout, 1, self.n - 1)
        _integer(self.seed, 0, (1 << 64)-1)
    @property
    def fingerprint(self):
        return sha256(_canonical({"version":VERSION, "spec":asdict(self)}).encode()).hexdigest()

@dataclass(frozen=True)
class Edge:
    pre: int
    slot: int
    post: int
    inhibitory: bool
    delay: int
    base_weight: int
    @property
    def key(self):
        # This pair is meaningful only within the immutable Spec fingerprint.
        return self.pre, self.slot

def _draw(fingerprint, domain, pre, slot, bound):
    # Rejection removes modulo bias. Domain separation keeps delay and
    # conductance draws independent from the row sampling implementation.
    universe = 1 << 256
    limit = universe - universe % bound
    for counter in range(64):
        msg = _canonical([fingerprint, domain, pre, slot, counter]).encode()
        x = int.from_bytes(sha256(msg).digest(), "big")
        if x < limit:
            return x % bound
    raise RuntimeError("counter exhausted")

def neighborhood(spec, pre):
    _integer(pre, 0, spec.n-1)
    fingerprint = spec.fingerprint
    # Partial Fisher-Yates: each draw is uniform over remaining candidates;
    # skip autapse by mapping compact candidate index around pre.
    n = spec.n - 1
    swaps = {}
    for slot in range(spec.fanout):
        j = slot + _draw(fingerprint, "target", pre, slot, n-slot)
        target = swaps.get(j, j)
        swaps[j] = swaps.get(slot, slot)
        swaps.pop(slot, None)
        yield Edge(pre, slot, target + (target >= pre), pre >= spec.n_exc,
                   1 + _draw(fingerprint, "delay", pre, slot, MAX_DELAY),
                   4 + _draw(fingerprint, "base", pre, slot, 9))

def materialize_reference(spec):
    # Independent full-list Fisher-Yates representation for the same
    # prescribed random stream. The reference keeps all E edges.
    rows = []
    fingerprint = spec.fingerprint
    for pre in range(spec.n):
        options = [j for j in range(spec.n) if j != pre]
        row = []
        for slot in range(spec.fanout):
            j = slot + _draw(fingerprint, "target", pre, slot, len(options)-slot)
            options[slot], options[j] = options[j], options[slot]
            row.append(Edge(pre, slot, options[slot], pre >= spec.n_exc,
                            1 + _draw(fingerprint, "delay", pre, slot, MAX_DELAY),
                            4 + _draw(fingerprint, "base", pre, slot, 9)))
        rows.append(tuple(row))
    return tuple(rows)

def _edge_at(spec, key):
    if type(key) is not tuple or len(key) != 2:
        raise ValueError("invalid edge identity")
    pre = _integer(key[0], 0, spec.n-1)
    slot = _integer(key[1], 0, spec.fanout-1)
    return next(e for e in neighborhood(spec, pre) if e.slot == slot)

def _validate_inputs(spec, spikes, reward):
    _integer(reward, -1, 1)
    spikes = tuple(spikes)
    for pre in spikes:
        _integer(pre, 0, spec.n-1)
    if len(set(spikes)) != len(spikes):
        raise ValueError("duplicate source spike")
    return tuple(sorted(spikes))

class Procedural:
    def __init__(self, spec):
        self.spec = spec
        self.step = 0
        self.deltas = {}
        self.eligibility = {}
        self.pending = []
    def advance(self, spikes, reward):
        spikes = _validate_inputs(self.spec, spikes, reward)
        # Trace state is separate from learned deltas; reward-zero cannot
        # discard it. Decay exactly by one in this synthetic integer rule.
        self.eligibility = {k:v-1 for k,v in self.eligibility.items() if v>1}
        exc, inh = [0]*self.spec.n, [0]*self.spec.n
        next_pending = []
        for due, pre, slot, value in self.pending:
            if due != self.step:
                next_pending.append((due, pre, slot, value))
                continue
            key = (pre, slot)
            edge = _edge_at(self.spec, key)
            (inh if edge.inhibitory else exc)[edge.post] += value
            if not edge.inhibitory:
                self.eligibility[key] = min(MAX_ELIGIBILITY, self.eligibility.get(key, 0) + 3)
        # Projection precedes this step's learning, like the audited engine.
        for pre in spikes:
            for edge in neighborhood(self.spec, pre):
                value = edge.base_weight + self.deltas.get(edge.key,0)
                next_pending.append((self.step+edge.delay, edge.pre,edge.slot,value))
        if reward:
            for key, eligibility in self.eligibility.items():
                edge = _edge_at(self.spec, key)
                assert not edge.inhibitory
                weight = min(MAX_WEIGHT, max(0, edge.base_weight + self.deltas.get(key,0) + reward*eligibility))
                delta = weight - edge.base_weight
                if delta:
                    self.deltas[key] = delta
                else:
                    self.deltas.pop(key, None)
        self.pending = sorted(next_pending)
        self.step += 1
        return tuple(exc), tuple(inh)
    def checkpoint(self):
        payload = {"version":VERSION, "spec":asdict(self.spec),
                           "fingerprint":self.spec.fingerprint, "step":self.step,
                           "deltas":[[p,s,v] for (p,s),v in sorted(self.deltas.items())],
                           "eligibility":[[p,s,v] for (p,s),v in sorted(self.eligibility.items())],
                           "pending":self.pending}
        return _canonical({"payload":payload,"sha256":sha256(_canonical(payload).encode()).hexdigest()})
    @classmethod
    def restore(cls, serialized, expected):
        def unique_object(pairs):
            out = {}
            for key,value in pairs:
                if key in out: raise ValueError("duplicate JSON key")
                out[key] = value
            return out
        envelope = json.loads(serialized, object_pairs_hook=unique_object)
        if (type(envelope) is not dict or set(envelope)!={"payload","sha256"}
                or envelope["sha256"]!=sha256(_canonical(envelope["payload"]).encode()).hexdigest()):
            raise ValueError("checkpoint checksum mismatch")
        obj = envelope["payload"]
        if (type(obj) is not dict or set(obj) != {"version","spec","fingerprint","step","deltas","eligibility","pending"}
                or obj["version"] != VERSION or obj["fingerprint"] != expected.fingerprint
                or _canonical(obj["spec"]) != _canonical(asdict(expected))):
            raise ValueError("topology mismatch")
        state = cls(expected)
        state.step = _integer(obj["step"],0,(1<<63)-1)
        for section in ("deltas","eligibility","pending"):
            if type(obj[section]) is not list:
                raise ValueError("section not a list")
        for section in ("deltas","eligibility"):
            mapping = getattr(state, section)
            for row in obj[section]:
                if type(row) is not list or len(row)!=3:
                    raise ValueError("invalid sparse row")
                pre, slot, v = row
                edge = _edge_at(expected,(pre,slot))
                if edge.inhibitory or edge.key in mapping:
                    raise ValueError("invalid or duplicate learned edge")
                if section == "deltas":
                    _integer(v,-edge.base_weight,MAX_WEIGHT-edge.base_weight)
                    if v == 0: raise ValueError("zero delta")
                else:
                    _integer(v,1,MAX_ELIGIBILITY)
                mapping[edge.key] = v
        seen = set()
        for row in obj["pending"]:
            if type(row) is not list or len(row)!=4:
                raise ValueError("invalid pending row")
            due, pre, slot, value = row
            edge = _edge_at(expected,(pre,slot))
            _integer(due,state.step,state.step+edge.delay-1)
            _integer(value,0,MAX_WEIGHT)
            if state.step == 0 or due-edge.delay<0:
                raise ValueError("event predates simulation")
            identity = (due,pre,slot)
            if identity in seen or (edge.inhibitory and value!=edge.base_weight):
                raise ValueError("invalid or duplicate pending event")
            seen.add(identity)
            state.pending.append(tuple(row))
        if state.step==0 and (state.deltas or state.eligibility or state.pending):
            raise ValueError("nonempty initial checkpoint")
        # State encoding is canonical: reject reordering, extraneous whitespace,
        # implicit duplicates and alternate numeric encodings.
        if state.checkpoint() != serialized or state.pending != sorted(state.pending):
            raise ValueError("noncanonical checkpoint")
        return state

class Materialized:
    def __init__(self, spec):
        self.spec = spec
        self.rows = materialize_reference(spec)
        self.edge = {e.key:e for row in self.rows for e in row}
        self.weight = {k:e.base_weight for k,e in self.edge.items()}
        self.trace = dict.fromkeys(self.edge,0)
        self.pending = []
        self.step = 0
    def advance(self, spikes, reward):
        spikes = _validate_inputs(self.spec, spikes, reward)
        exc, inh = [0]*self.spec.n,[0]*self.spec.n
        arrived = Counter()
        still = []
        for due,p,s,v in self.pending:
            if due == self.step:
                e=self.edge[p,s]
                if e.inhibitory:
                    inh[e.post]+=v
                else:
                    exc[e.post]+=v
                    arrived[p,s]+=1
            else:
                still.append((due,p,s,v))
        for p in spikes:
            for e in self.rows[p]:
                still.append((self.step+e.delay,p,e.slot,self.weight[e.key]))
        for k,e in self.edge.items():
            if not e.inhibitory:
                trace = min(MAX_ELIGIBILITY,max(0,self.trace[k]-1)+3*arrived[k])
                self.trace[k]=trace
                self.weight[k]=max(0,min(MAX_WEIGHT,self.weight[k]+trace*reward))
        self.pending=sorted(still)
        self.step+=1
        return tuple(exc),tuple(inh)

def assert_equivalent(p,m):
    assert p.step==m.step and p.pending==m.pending
    assert p.deltas=={k:m.weight[k]-e.base_weight for k,e in m.edge.items() if m.weight[k]!=e.base_weight}
    assert p.eligibility=={k:v for k,v in m.trace.items() if v}
    assert all(not m.edge[k].inhibitory for k in p.deltas)

import random
import unittest

class Proof(unittest.TestCase):
    def test_topology(self):
        total=0
        for n in (2,7,19,47):
            for fanout in sorted({1,min(5,n-1),n-1}):
                for seed in (0,1,2,2**64-1):
                    spec=Spec(n,n//2,fanout,seed)
                    rows=materialize_reference(spec)
                    order=list(range(n)); random.Random(seed).shuffle(order)
                    seen=set()
                    for pre in order:
                        row=tuple(neighborhood(spec,pre))
                        self.assertEqual(row,rows[pre])
                        self.assertEqual(len({e.post for e in row}),fanout)
                        self.assertTrue(all(e.post!=pre and e.inhibitory==(pre>=spec.n_exc)
                                            and 1<=e.delay<=MAX_DELAY and 4<=e.base_weight<=12 for e in row))
                        self.assertEqual(len({e.key for e in row}),fanout)
                        for e in row:
                            self.assertEqual(_edge_at(spec,e.key),e)
                            self.assertNotIn(e.key,seen)
                            seen.add(e.key)
                    self.assertEqual(len(seen),n*fanout)
                    total+=len(seen)
        print("topology_edges_checked",total)
    def test_versioned_golden_vector(self):
        s=Spec(7,5,3,1)
        self.assertEqual(s.fingerprint,"95c7bd1aba48a95c7facf218ced49b7137b1228f61b2290065b49a05edc273a4")
        self.assertEqual(tuple(neighborhood(s,0)),(Edge(0,0,6,False,2,12),Edge(0,1,2,False,1,6),Edge(0,2,4,False,3,9)))
        self.assertEqual(tuple(neighborhood(s,6)),(Edge(6,0,2,True,1,10),Edge(6,1,3,True,4,9),Edge(6,2,1,True,3,12)))
    def test_seed_domain(self):
        a,b=Spec(17,9,4,0),Spec(17,9,4,1)
        self.assertNotEqual(a.fingerprint,b.fingerprint)
        self.assertNotEqual(materialize_reference(a),materialize_reference(b))
    def test_trajectories(self):
        steps=0
        seen_exc=seen_inh=seen_delta=seen_eligibility=0
        max_delta=max_trace=0
        weights_reverted=0
        for seed in (0,1,2,1234,2**64-1):
            spec=Spec(31,22,7,seed)
            p,m=Procedural(spec),Materialized(spec)
            rng=random.Random(seed)
            self.assertEqual(p.deltas,{})
            assert_equivalent(p,m)
            for t in range(140):
                active=[i for i in range(spec.n) if rng.random()<(.1 if t%13<8 else .6)]
                reward=(-1,0,0,1,0,0,0)[t%7]
                before=set(p.deltas)
                a=p.advance(active,reward)
                b=m.advance(active,reward)
                self.assertEqual(a,b)
                assert_equivalent(p,m);steps+=1
                seen_exc+=bool(sum(a[0]));seen_inh+=bool(sum(a[1]))
                seen_delta+=bool(p.deltas);seen_eligibility+=bool(p.eligibility)
                max_delta=max(max_delta,len(p.deltas));max_trace=max(max_trace,len(p.eligibility))
                weights_reverted+=len(before-set(p.deltas))
                if t in (0,6,37,71,139):
                    encoded=p.checkpoint()
                    restored=Procedural.restore(encoded,spec)
                    self.assertEqual(restored.checkpoint(),encoded)
                    assert_equivalent(restored,m)
                    p=restored
            self.assertGreater(len(p.deltas),0)
        self.assertGreater(min(seen_exc,seen_inh,seen_delta,seen_eligibility,weights_reverted),0)
        print("exact_steps",steps,"nonzero_E_output_steps",seen_exc,"nonzero_I_output_steps",seen_inh,
              "nonempty_delta_steps",seen_delta,"nonempty_eligibility_steps",seen_eligibility,
              "max_delta_edges_out_of_217",max_delta,"max_trace_edges_out_of_217",max_trace,
              "base_reversions",weights_reverted,"midtrajectory_restores",25)
    def test_trace_before_reward(self):
        s=Spec(2,1,1,7);edge=next(neighborhood(s,0));p=Procedural(s);m=Materialized(s)
        self.assertEqual(p.advance([0],0),m.advance([0],0))
        for t in range(1,edge.delay+1):
            self.assertEqual(p.advance([],0),m.advance([],0));assert_equivalent(p,m)
        self.assertEqual(p.deltas,{})
        self.assertEqual(p.eligibility,{(0,0):3})
        p=Procedural.restore(p.checkpoint(),s)
        self.assertEqual(p.advance([],1),m.advance([],1));assert_equivalent(p,m)
        self.assertEqual(p.deltas,{(0,0):2})
    def test_revert_to_base(self):
        s=Spec(2,1,1,7);edge=next(neighborhood(s,0));p=Procedural(s);m=Materialized(s)
        p.advance([0],0);m.advance([0],0)
        for t in range(1,edge.delay):
            p.advance([],0);m.advance([],0)
        p.advance([],1);m.advance([],1)
        self.assertEqual(p.deltas,{(0,0):3})
        p.advance([],-1);m.advance([],-1)
        self.assertEqual(p.deltas,{(0,0):1})
        p.advance([],-1);m.advance([],-1)
        self.assertEqual(p.deltas,{})
        assert_equivalent(p,m)
    def test_reject_incompatible_spec(self):
        s=Spec(7,5,3,1);p=Procedural(s)
        for other in (Spec(7,5,3,2),Spec(7,4,3,1),Spec(7,5,2,1),Spec(8,5,3,1)):
            with self.assertRaises(ValueError): Procedural.restore(p.checkpoint(),other)
    def test_reject_checksum_corruption(self):
        s=Spec(7,5,3,1);p=Procedural(s);env=json.loads(p.checkpoint())
        env["payload"]["step"]=1
        with self.assertRaises(ValueError): Procedural.restore(_canonical(env),s)
    def test_reject_semantically_invalid_rehashed_payloads(self):
        s=Spec(7,5,3,1);p=Procedural(s);p.advance([0,6],0)
        base=json.loads(p.checkpoint())["payload"]
        def wrap(obj):
            return _canonical({"payload":obj,"sha256":sha256(_canonical(obj).encode()).hexdigest()})
        mutations=[
            ("deltas",[[s.n,0,1]]),("deltas",[[0,s.fanout,1]]),("deltas",[[s.n_exc,0,1]]),
            ("deltas",[[0,0,0]]),("deltas",[[0,0,100]]),("deltas",[[False,0,1]]),
            ("deltas",[[0,0,1],[0,0,2]]),("eligibility",[[0,0,0]]),
            ("eligibility",[[0,0,MAX_ELIGIBILITY+1]]),("eligibility",[[s.n_exc,0,1]]),
            ("eligibility",[[0,0,1],[0,0,2]]),("pending",[base["pending"][0]]*2),
            ("pending",[[0,0,0,1]]),("pending",[[99,0,0,1]]),("pending",[[1,s.n,0,1]]),
            ("pending",[[1,6,0,-1]]),("pending",[[1,6,0,100]]),("step",False),
            ("version","unknown"),("spec",{"n":s.n}),("fingerprint","none"),("pending",{})
        ]
        for field,value in mutations:
            bad=dict(base);bad[field]=value
            with self.subTest(field=field,value=value):
                with self.assertRaises(ValueError): Procedural.restore(wrap(bad),s)
    def test_reject_noncanonical_or_duplicate_json(self):
        s=Spec(7,5,3,1);p=Procedural(s)
        for text in (" "+p.checkpoint(), p.checkpoint().replace('"step":0','"step":0,"step":0')):
            with self.assertRaises(ValueError): Procedural.restore(text,s)
    def test_reject_invalid_input(self):
        s=Spec(7,5,3,1);p=Procedural(s)
        for spikes,reward in (([0,0],0),([True],0),([7],0),([0],True),([0],2)):
            with self.assertRaises(ValueError):p.advance(spikes,reward)
        self.assertEqual(p.step,0)
    def test_pending_snapshot_not_recomputed_from_live_weight(self):
        # Source E emits each step. When reward later changes its effective
        # weight, older queued conductance value remains the emission snapshot.
        spec=Spec(2,1,1,7);p=Procedural(spec);m=Materialized(spec);e=next(neighborhood(spec,0))
        for i in range(e.delay):
            p.advance([0],0);m.advance([0],0)
        p.advance([0],1);m.advance([0],1)
        assert_equivalent(p,m)
        self.assertEqual(p.deltas,{(0,0):3})
        self.assertEqual(e.delay,3)
        # The emission of the current learning step uses the old weight.
        self.assertIn((p.step-1+e.delay,0,0,e.base_weight),p.pending)
        self.assertIn((p.step-2+e.delay,0,0,e.base_weight),p.pending)
        self.assertEqual(p.advance([0],0),m.advance([0],0));assert_equivalent(p,m)
        self.assertIn((p.step-1+e.delay,0,0,e.base_weight+3),p.pending)
        self.assertIn((p.step-2+e.delay,0,0,e.base_weight),p.pending)
        p=Procedural.restore(p.checkpoint(),spec)
        for _ in range(MAX_DELAY+1):
            self.assertEqual(p.advance([],0),m.advance([],0));assert_equivalent(p,m)

if __name__=="__main__":
    unittest.main(verbosity=2)
