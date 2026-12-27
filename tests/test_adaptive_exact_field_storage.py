import hashlib
import random
import struct
import unittest

from evaluation.adaptive_exact_field_storage import (
    Layout,width,sparse_cost,dense_cost,threshold,choose_mode,SPARSE,DENSE,
    AdaptiveState,WEIGHT,TRACE,HEADER,ENVELOPE_BYTES,make_fixture,cases,
)


class CrossoverMath(unittest.TestCase):
    def test_observed_counts_and_exact_boundaries(self):
        r=cases()
        m=r["metal_535"]
        self.assertEqual(m["slots"],1048576)
        self.assertEqual(m["weight"]["occupancy"],839325)
        self.assertEqual(m["weight"]["dense_bytes"],4194304)
        self.assertEqual(m["weight"]["sparse_bytes"],6714668)
        self.assertEqual(m["weight"]["choose"],"dense")
        self.assertEqual(m["weight_threshold"]["max_strictly_smaller_sparse_count"],524279)
        self.assertIsNone(m["trace"])
        self.assertEqual(m["epoch_trace_threshold"]["max_strictly_smaller_sparse_count"],838857)
        self.assertEqual(m["normalized_dense_trace_comparator_only"]["max_strictly_smaller_sparse_count"],419426)
        a=r["synthetic_proof"]
        self.assertEqual(a["weight"]["choose"],"dense")
        self.assertEqual(a["trace"]["choose"],"sparse")
        self.assertEqual(a["weight"]["sparse_bytes"],1232)
        self.assertEqual(a["weight"]["dense_bytes"],868)
        self.assertEqual(a["trace"]["sparse_bytes"],3088)
        self.assertEqual(a["trace"]["dense_bytes"],3472)

    def test_integer_thresholds_match_exhaustive_hysteresis(self):
        for layout in (Layout(3,2,page_neurons=1),Layout(31,7,page_neurons=4),
                       Layout(9,4,3,page_neurons=5)):
            for size in (4,16):
                d=dense_cost(layout,size)
                for margin in (0,5,10):
                    a=threshold(layout,size,margin_percent=margin)
                    sparse=[i for i in range(layout.slots+1) if sparse_cost(layout,i,size)<d]
                    de=[i for i in range(layout.slots+1) if choose_mode(layout,i,size,DENSE,margin)==SPARSE]
                    pro=[i for i in range(layout.slots+1) if choose_mode(layout,i,size,SPARSE,margin)==DENSE]
                    self.assertEqual(a["max_strictly_smaller_sparse_count"],max(sparse,default=-1))
                    self.assertEqual(a["max_demote_count"],max(de,default=None))
                    self.assertEqual(a["min_promote_count"],min(pro,default=None))

    def test_stable_batched_id_and_directory_width_boundaries(self):
        l=Layout(67_108_864,64)
        self.assertEqual(l.slots,2**32)
        self.assertEqual(l.id_bytes,4)
        self.assertEqual(width(l.slots),8) # directory terminal count, unlike maximum ID
        w=Layout(67_108_864,64,2)
        self.assertEqual(w.id_bytes,8)
        self.assertEqual(w.slot(1,0,0),l.slots)
        self.assertEqual(w.page_of(w.slot(1,0,0)),w.pages_per_batch)
        self.assertEqual(sparse_cost(l,l.slots,4),8*l.slots+8*(l.pages+1))
        for bad in (-1,w.slots):
            with self.assertRaises(ValueError):w.page_of(bad)
        with self.assertRaises(ValueError):choose_mode(l,0,4,current=True)
        with self.assertRaises(ValueError):sparse_cost(l,1,4.0)

    def test_large_layout_analytical_only(self):
        l=Layout(100_000_000,64)
        t=threshold(l,4)
        self.assertEqual(l.id_bytes,8)
        self.assertLess(t["max_strictly_smaller_sparse_fraction"],1/3)
        with self.assertRaises(ValueError):AdaptiveState(l,b"\0"*32,b"")


class ExactFields(unittest.TestCase):
    def fixture(self,l,**kw):
        ns=hashlib.sha256(b"tiny topology").digest()
        base=b"".join(WEIGHT.pack([0,0x80000000,0x3f800000,0x7fc00022][i%4])
                      for i in range(l.slots))
        return AdaptiveState(l,ns,base,**kw),ns,base

    def test_signed_zero_nan_payload_epoch_only_occupancy(self):
        l=Layout(7,4,2,page_neurons=3)
        x,ns,base=self.fixture(l,epoch=20,default_trace=(0,0x80000000,7))
        x.set_weight(0,0x80000000) # +0 -> -0
        self.assertEqual(x.weights.count,1)
        x.set_weight(3,0x7fc00023) # distinct NaN payload bit pattern
        self.assertEqual(x.weights.count,2)
        x.set_trace(1,0,0x80000000,8) # epoch-only difference
        x.set_trace(2,0x80000000,0x80000000,7) # zero sign only
        self.assertEqual(x.traces.count,2)
        before=x.logical_digest();epoch=x.epoch
        x.weights=x.weights.converted(DENSE)
        x.traces=x.traces.converted(DENSE)
        self.assertEqual(x.get_weight(0),0x80000000)
        self.assertEqual(x.get_weight(3),0x7fc00023)
        self.assertEqual(x.get_trace(1),(0,0x80000000,8))
        self.assertEqual(x.get_trace(2),(0x80000000,0x80000000,7))
        y=AdaptiveState.restore(x.checkpoint(),l,ns,base)
        self.assertEqual(y.logical_digest(),before)
        self.assertEqual(y.epoch,epoch)
        y.weights=y.weights.converted(SPARSE)
        y.traces=y.traces.converted(SPARSE)
        self.assertEqual(y.logical_digest(),before)
        y.set_weight(0,0);y.set_weight(3,0x7fc00022)
        y.set_trace(1,0,0x80000000,7);y.set_trace(2,0,0x80000000,7)
        self.assertEqual((y.weights.count,y.traces.count),(0,0))
        y.advance_epoch(21)
        self.assertEqual(y.get_trace(1),(0,0x80000000,7))
        with self.assertRaises(ValueError):y.advance_epoch(20)
        with self.assertRaises(ValueError):y.set_trace(0,0,0,22)

    def test_checkpoint_lengths_and_tamper(self):
        l=Layout(9,3,2,page_neurons=4);x,ns,base=self.fixture(l,epoch=9)
        x.set_weight(10,7);x.set_trace(45,0x80000000,2,8)
        raw=x.checkpoint()
        self.assertEqual(HEADER.size,160)
        self.assertEqual(ENVELOPE_BYTES,192)
        self.assertEqual(len(raw),ENVELOPE_BYTES+len(x.weights.payload)+len(x.traces.payload))
        y=AdaptiveState.restore(raw,l,ns,base)
        self.assertEqual(raw,y.checkpoint())
        with self.assertRaises(ValueError):AdaptiveState.restore(raw,l,b"z"*32,base)
        with self.assertRaises(ValueError):AdaptiveState.restore(raw,l,ns,base[:-1]+b"\xFF")
        for i in (0,4,39,len(raw)-1):
            bad=bytearray(raw);bad[i]^=1
            with self.assertRaisesRegex(ValueError,"digest"):AdaptiveState.restore(bytes(bad),l,ns,base)
        # Invalid directory despite a recomputed digest: shape/record
        # validation, not just checksum, must reject.
        body=bytearray(raw[:-32]);body[HEADER.size]^=1
        corrupt=bytes(body)+hashlib.sha256(body).digest()
        with self.assertRaisesRegex(ValueError,"directory"):AdaptiveState.restore(corrupt,l,ns,base)
        z,ns,base=self.fixture(l,epoch=9,trace_mode=DENSE)
        raw=z.checkpoint();body=bytearray(raw[:-32])
        begin=HEADER.size+len(z.weights.payload)
        body[begin+8:begin+16]=struct.pack("<Q",10)
        # Header trace occupancy must reflect the tampered nondefault value
        # to exercise the explicit future-epoch guard.
        fields=list(HEADER.unpack(body[:HEADER.size]));fields[11]=1
        body[:HEADER.size]=HEADER.pack(*fields)
        corrupt=bytes(body)+hashlib.sha256(body).digest()
        with self.assertRaisesRegex(ValueError,"future trace"):AdaptiveState.restore(corrupt,l,ns,base)

    def test_independent_promotion_demotion_and_peak_refusal(self):
        r=make_fixture()
        self.assertTrue(r["exact_raw_bits_state_epoch_and_checkpoint"])
        self.assertTrue(any(x["status"]=="blocked_packed_peak" for x in r["blocked_migrations"]))
        pairs=[(m["field"],m["previous"],m["target"]) for m in r["migration_events"]]
        self.assertIn(("weights",SPARSE,DENSE),pairs)
        self.assertIn(("weights",DENSE,SPARSE),pairs)
        self.assertIn(("traces",SPARSE,DENSE),pairs)
        self.assertIn(("traces",DENSE,SPARSE),pairs)

    def test_randomized_batched_transactions_and_restore(self):
        l=Layout(13,5,2,page_neurons=4)
        x,ns,base=self.fixture(l,epoch=0)
        weights=[x.get_weight(i) for i in range(l.slots)]
        traces=[x.get_trace(i) for i in range(l.slots)]
        rng=random.Random(0xADE1)
        patterns=(0,0x80000000,0x7fc0abcd,0xffc0cdef,0x3f800000,0x00000001,0x7f800000)
        for step in range(280):
            if step%9==0:x.advance_epoch(x.epoch+1)
            i=rng.randrange(l.slots)
            if step%2==0:
                w=rng.choice(patterns);weights[i]=w;x.set_weight(i,w)
            else:
                state=(rng.choice(patterns),rng.choice(patterns),rng.randrange(x.epoch+1))
                traces[i]=state;x.set_trace(i,*state)
            if step%7==0:
                before=x.logical_digest()
                x.rebalance(margin_percent=5)
                self.assertEqual(before,x.logical_digest())
            if step%11==0:
                epoch=x.epoch;digest=x.logical_digest()
                x=AdaptiveState.restore(x.checkpoint(),l,ns,base)
                self.assertEqual(x.epoch,epoch);self.assertEqual(digest,x.logical_digest())
                self.assertEqual(weights,[x.get_weight(j) for j in range(l.slots)])
                self.assertEqual(traces,[x.get_trace(j) for j in range(l.slots)])
        self.assertEqual(weights,[x.get_weight(j) for j in range(l.slots)])
        self.assertEqual(traces,[x.get_trace(j) for j in range(l.slots)])


if __name__=="__main__":unittest.main()
