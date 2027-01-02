import hashlib
import struct
import unittest
from dataclasses import replace
import torch

from evaluation.stochastic_thalamic_witness import _fixture, _SOURCE, _WINDOW_STEPS, _OFFSET_PA, _GAIN_PA
from evaluation.thalamic_replay_shadow import FixedReplaySpec, Observation, ReplaySnapshot, compare_thalamic_shadow
from evaluation.thalamic_sealed_left_replay import (
    LeftLane, LeftBank, seal_fixture_bank, compare_sealed_left_arms,
)


def raw(t):
    return bytes(t.contiguous().reshape(-1).view(torch.uint8).tolist())


def digest(t):
    return hashlib.sha256(raw(t)).hexdigest()


class SealedLeftTests(unittest.TestCase):
    def setUp(self):
        cfg, self.ann, inputs, _ = _fixture()
        self.spec = FixedReplaySpec(cfg, _SOURCE, _WINDOW_STEPS, _OFFSET_PA, _GAIN_PA)
        self.meta = (Observation("screen", 1, 100, "screen-enc", "1"),
                     Observation("camera", 1, 100, "camera-enc", "1"), None)
        self.snap = ReplaySnapshot((inputs[0], inputs[1], None), self.meta, "a"*64)
        self.tapes = tuple(torch.arange(64, dtype=cfg.connectivity.dtype).reshape(32,1,2)
                           * (i+1) - 20.0 for i in range(3))
        for t in self.tapes:
            t[0,0,0] = -0.0
        lanes = tuple(LeftLane(name, seed, chr(98+i)*64, raw(t))
                      for i,(name,seed,t) in enumerate(zip(("screen","camera","audio"), (17,29,41), self.tapes)))
        bank = LeftBank(_SOURCE, "eta_left_pA", "pA", str(cfg.connectivity.dtype), 1.0, 0,
                        (32,1,2), lanes, "")
        self.bank = replace(bank, seal_sha256=seal_fixture_bank(bank))

    def run_arms(self, snapshot=None, prior=None, bank=None, sid="shadow:sealed"):
        return compare_sealed_left_arms(snapshot or self.snap, self.ann, self.spec,
            bank or self.bank, expected_bank_sha256=self.bank.seal_sha256,
            shadow_session_id=sid, prior=prior)

    def test_fixed_zero_and_exact_applied_lane_mapping(self):
        rng = torch.random.get_rng_state().clone()
        parameters = {k:v.clone() for k,v in self.ann.state_dict().items()}
        receipts, prior = self.run_arms()
        self.assertEqual(prior.states[0].native_sha256, prior.states[1].native_sha256)
        self.assertEqual(receipts[0].applied_sha256, receipts[1].applied_sha256)
        for key in ("rates_hz","ann_weights","fixed_internal_ann_weights","snn_weights","fused_l2"):
            def ieee(value):
                if value is None:
                    return None
                return b"".join(struct.pack("<d", x) for x in (value if isinstance(value,tuple) else (value,)))
            self.assertEqual(ieee(getattr(receipts[0].replay,key)),ieee(getattr(receipts[1].replay,key)))
        self.assertEqual(receipts[0].replay.status,receipts[1].replay.status)
        fixed, _ = compare_thalamic_shadow(self.snap, self.ann, self.spec, shadow_session_id="shadow:sealed")
        self.assertEqual(fixed.snn_weights, receipts[0].replay.snn_weights)
        self.assertEqual(fixed.rates_hz, receipts[0].replay.rates_hz)
        for arm, mapping in ((receipts[2],(0,1,2)),(receipts[3],(1,2,0))):
            self.assertEqual(arm.source_lanes, tuple(("screen","camera","audio")[i] for i in mapping[:2])+(None,))
            self.assertEqual(arm.source_seeds, tuple((17,29,41)[i] for i in mapping[:2])+(None,))
            for i in range(2):
                eta = self.tapes[mapping[i]][:16]
                base = torch.full_like(eta, _OFFSET_PA + _GAIN_PA * arm.replay.fixed_internal_ann_weights[i])
                expected = torch.where(eta == 0, base, base + eta)
                self.assertEqual(arm.tape_sha256[i], digest(eta))
                self.assertEqual(arm.applied_sha256[i], digest(expected))
            self.assertIsNone(arm.applied_sha256[2])
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        for k,v in self.ann.state_dict().items():
            self.assertTrue(torch.equal(parameters[k],v))

    def test_pause_resume_and_whole_lane_permutation(self):
        _, first = self.run_arms()
        empty = ReplaySnapshot((None,None,None),(None,None,None),"a"*64)
        r, paused = self.run_arms(empty, first)
        self.assertTrue(all(x.replay.status=="NO_VALID_MODALITY" and x.applied_sha256==(None,)*3 for x in r))
        self.assertEqual(tuple(s.native_sha256 for s in first.states), tuple(s.native_sha256 for s in paused.states))
        later = ReplaySnapshot((self.snap.embeddings[0],None,self.snap.embeddings[0]),
            (replace(self.meta[0],sequence=2,timestamp_ns=200),None,Observation("audio",1,200,"audio-enc","1")), "a"*64)
        r, continued = self.run_arms(later, paused)
        self.assertTrue(all(x.replay.start_steps==(16,16,0) and x.replay.end_steps==(32,16,16) for x in r))
        self.assertEqual(r[3].tape_sha256,(digest(self.tapes[1][16:32]),None,digest(self.tapes[0][:16])))
        self.assertEqual(first.states[0].native.logical_steps,(16,16,0))
        self.assertIsNot(first.states[0].latest[0], paused.states[0].latest[0])
        self.assertEqual(len({id(s.native) for s in continued.states}),4)
        with self.assertRaises(ValueError):
            self.run_arms(later, continued)

    def test_signed_zero_and_abstention(self):
        self.spec = replace(self.spec,current_offset_pA=-0.0,current_gain_pA=-0.0)
        r,_ = self.run_arms()
        expected = torch.full((16,1,2),-0.0,dtype=self.spec.configuration.connectivity.dtype)
        self.assertEqual(r[0].applied_sha256[:2],(digest(expected),)*2)
        self.assertEqual(r[0].applied_sha256,r[1].applied_sha256)
        self.assertEqual(r[0].replay.status,"NO_SPIKE_RATE")
        self.assertIsNone(r[0].replay.snn_weights)

    def test_extreme_ann_tie_remains_visible(self):
        with torch.no_grad():
            self.ann.spotlight_gate.weight.zero_()
            self.ann.spotlight_gate.bias.fill_(torch.finfo(self.ann.spotlight_gate.bias.dtype).min)
        r,_ = self.run_arms()
        for a in r:
            self.assertAlmostEqual(a.replay.ann_weights[2],1/3)
            self.assertEqual(a.replay.fixed_internal_ann_weights,(0.5,0.5,0.0))

    def test_invalid_bank_and_lineage_rejected(self):
        for bad in (replace(self.bank,unit="nA"),replace(self.bank,semantic="applied_drive_pA"),
                    replace(self.bank,semantic="epsilon"),replace(self.bank,dtype="torch.float32"),
                    replace(self.bank,first_tick=1),replace(self.bank,dt_ms=0.5),
                    replace(self.bank,lanes=(self.bank.lanes[1],self.bank.lanes[0],self.bank.lanes[2])),
                    replace(self.bank,lanes=(replace(self.bank.lanes[0],left_pA_le=b"\0"*512),*self.bank.lanes[1:]))):
            with self.assertRaises(ValueError):
                self.run_arms(bank=bad)
        _, prior = self.run_arms()
        later = replace(self.snap,observations=(replace(self.meta[0],sequence=2,timestamp_ns=200),
                        replace(self.meta[1],sequence=2,timestamp_ns=200),None))
        for wrong in (replace(prior,records=(prior.records[1],prior.records[0],*prior.records[2:])),
                      replace(prior,bank_sha256="f"*64)):
            with self.assertRaises(ValueError):
                self.run_arms(later,wrong)
        with self.assertRaises(ValueError):
            self.run_arms(later,prior,sid="shadow:other")
        self.assertEqual(prior.states[0].native.logical_steps,(16,16,0))

    def test_resealed_nonfinite_bank_rejected_before_any_arm(self):
        eta = self.tapes[0].clone()
        eta[0,0,0] = float("nan")
        bad = replace(self.bank,lanes=(replace(self.bank.lanes[0],left_pA_le=raw(eta)),*self.bank.lanes[1:]))
        bad = replace(bad,seal_sha256=seal_fixture_bank(bad))
        with self.assertRaisesRegex(ValueError,"nonfinite sealed left"):
            compare_sealed_left_arms(self.snap,self.ann,self.spec,bad,
                expected_bank_sha256=bad.seal_sha256,shadow_session_id="shadow:sealed")

    def test_joint_history_splice_same_latest_and_clock_rejected(self):
        from unittest.mock import patch
        _, first = self.run_arms()
        changed = replace(self.snap,embeddings=(self.snap.embeddings[0]*2,self.snap.embeddings[1],None))
        _, other = self.run_arms(changed)
        later = replace(self.snap,observations=(replace(self.meta[0],sequence=2,timestamp_ns=200),
                        replace(self.meta[1],sequence=2,timestamp_ns=200),None))
        _, a = self.run_arms(later,first)
        _, b = self.run_arms(later,other)
        self.assertEqual(a.states[0].latest,b.states[0].latest)
        self.assertEqual(a.states[0].native.logical_steps,b.states[0].native.logical_steps)
        self.assertNotEqual(a.history_sha256,b.history_sha256)
        empty = ReplaySnapshot((None,None,None),(None,None,None),"a"*64)
        splice = replace(a,records=(a.records[0],b.records[1],*a.records[2:]))
        with patch("evaluation.thalamic_sealed_left_replay._compare_thalamic_shadow") as compare:
            with self.assertRaisesRegex(ValueError,"joint arm history"):
                self.run_arms(empty,splice)
            compare.assert_not_called()

    def test_resealed_wrong_bank_binding_and_cursor_rejected(self):
        def reseal(bank):
            return replace(bank,seal_sha256=seal_fixture_bank(bank))
        def invoke(bank,spec=None,prior=None,snap=None):
            return compare_sealed_left_arms(snap or self.snap,self.ann,spec or self.spec,bank,
                expected_bank_sha256=bank.seal_sha256,shadow_session_id="shadow:sealed",prior=prior)
        f32 = tuple(replace(l,left_pA_le=raw(t.float())) for l,t in zip(self.bank.lanes,self.tapes))
        for bad in (reseal(replace(self.bank,fixture_source_sha256="e"*64)),
                    reseal(replace(self.bank,dt_ms=0.5)),
                    reseal(replace(self.bank,dtype="torch.float32",lanes=f32))):
            with self.assertRaisesRegex(ValueError,"bank binding/dtype/clock mismatch"):
                invoke(bad)
        with self.assertRaisesRegex(ValueError,"identity"):
            reseal(replace(self.bank,first_tick=1))
        with self.assertRaisesRegex(ValueError,"bank binding/dtype/clock mismatch"):
            invoke(self.bank,replace(self.spec,window_steps=3))
        short = reseal(replace(self.bank,shape=(16,1,2),lanes=tuple(
            replace(l,left_pA_le=raw(t[:16])) for l,t in zip(self.bank.lanes,self.tapes))))
        _, first = invoke(short)
        later = replace(self.snap,observations=(replace(self.meta[0],sequence=2,timestamp_ns=200),
                        replace(self.meta[1],sequence=2,timestamp_ns=200),None))
        with self.assertRaisesRegex(ValueError,"cursor outside horizon"):
            invoke(short,prior=first,snap=later)

    def test_exact_fixture_receipt_flag_and_shadow_id(self):
        from perception.spiking_thalamic_gate import FixedSpikingThalamicGate
        g=FixedSpikingThalamicGate(self.spec.configuration,synthetic_source_sha256=_SOURCE,
            window_steps=_WINDOW_STEPS,current_offset_pA=_OFFSET_PA,current_gain_pA=_GAIN_PA)
        for bad in (1,None,"true"):
            with self.assertRaisesRegex(ValueError,"fixture receipt flag"):
                g._advance(self.ann,self.snap.embeddings,torch.tensor([[True,True,False]]),
                    session_id="shadow:fixture",fixture_receipt=bad)
        for bad in (1,"shadow:","live:test"):
            with self.assertRaisesRegex(ValueError,"shadow session"):
                self.run_arms(sid=bad)

    def test_no_live_authority(self):
        r,_ = self.run_arms()
        for name in ("action","executor","publish","fused","tool","prediction"):
            self.assertFalse(hasattr(r[0],name))
