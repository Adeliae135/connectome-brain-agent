"""Synthetic exhaustive parity and fail-closed controls. No scientific data."""
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import unittest
from unittest.mock import patch

from scripts import procedural_block_overlay as local
from scripts import procedural_bridge_manifest as b
from scripts.packed_bridge_reader import PackedBridgeReader


def fixture():
    layout = local.BlockLayout(9, 7, 2, 2, 91, 2)
    return b.BridgeManifest(layout, (b.BridgeRule(0, 1, False, 2, 3),
                                     b.BridgeRule(0, 1, True, 2, 4)))


class ReaderTests(unittest.TestCase):
    def test_exhaustive_both_partitions_hits_misses_and_nonmonotonic_order(self):
        m = fixture()
        a = b.BridgedWeightState.initial(m)
        keys = tuple(range(m.stop_id - 1, -1, -1))
        for s in [a, a.apply(1, ((0, 0), (8, 0x80000000), (6, 1),
                                  (m.pack(0, 0, 0, 1), 0x80000000),
                                  (m.pack(1, 0, 6, 1), 1),
                                  (m.pack(1, 0, 4, 0), 0)))]:
            raw = s.checkpoint()
            ref = b.BridgedWeightState.restore(raw, m, s.step)
            reader = PackedBridgeReader(raw, m, s.step)
            self.assertIs(raw, reader.raw)
            self.assertFalse(hasattr(reader, '__dict__'))
            self.assertFalse(hasattr(reader, 'apply'))
            with self.assertRaises(FrozenInstanceError):
                reader.step = 9
            self.assertEqual(reader.gather_bits(keys), ref.gather_bits(keys))
            for group in [(), (0, m.stop_id - 1, 0, m.first_id, 1),
                          (m.first_id, m.first_id - 1, m.first_id, m.first_id + 1),
                          (keys[-1],) * b.MAX_REQUEST]:
                self.assertEqual(reader.gather_bits(group), ref.gather_bits(group))

    def test_exact_mixed_known_words_and_reversion(self):
        m = fixture()
        x, y, z = 0, m.pack(0, 0, 0, 0), m.pack(1, 0, 4, 1)
        base = b.BridgedWeightState.initial(m)
        first = base.apply(1, ((x, 0), (y, 0x80000000), (z, 1)))
        reader = PackedBridgeReader(first.checkpoint(), m, 1)
        self.assertEqual(reader.gather_bits((y,x,z,y)), (0x80000000,0,1,0x80000000))
        words = base.gather_bits((x,y,z))
        later = first.apply(2, tuple(zip((x,y,z),words)))
        reader2 = PackedBridgeReader(later.checkpoint(), m, 2)
        self.assertEqual(reader2.gather_bits((x,y,z)), words)
        self.assertEqual(reader.gather_bits((x,y,z)), (0,0x80000000,1))

    def test_high_ids_keep_unsigned_domain_and_batch_separation(self):
        layout = local.BlockLayout(4, 3, 2, 1_200_000_000, 91, 2)
        m = b.BridgeManifest(layout, (b.BridgeRule(0, layout.blocks-1, False, 2, 2),))
        lo = layout.pack(1, layout.blocks-1, 2, 1)
        br = m.pack(1, 0, 2, 1)
        keys = (br,lo,lo-1,m.first_id-1,m.first_id,m.stop_id-1)
        self.assertGreater(min(keys), 2**32)
        state = b.BridgedWeightState.initial(m).apply(1, ((lo,0x80000000),(br,1)))
        got = PackedBridgeReader(state.checkpoint(),m,1).gather_bits(keys)
        self.assertEqual(got, state.gather_bits(keys))
        self.assertEqual(got[:2], (1,0x80000000))

    def test_refuses_invalid_requests_and_retains_prefix_checks_for_hits(self):
        m = fixture()
        lk, bk = m.layout.pack(0,0,0,1), m.pack(0,0,0,1)
        ref = b.BridgedWeightState.initial(m).apply(1, ((lk,1),(bk,1)))
        reader = PackedBridgeReader(ref.checkpoint(),m,1)
        for bad in [[], (-1,), (True,), (1.0,), (m.stop_id,), (0,)*257]:
            with self.subTest(bad=str(bad)[:25]), self.assertRaises(ValueError):
                reader.gather_bits(bad)
        for f, cap, ks in [(local,'MAX_GENERATED_SLOTS',(lk,)),(b,'MAX_PREFIX_SLOTS',(bk,))]:
            with patch.object(f, cap, 1), self.assertRaisesRegex(ValueError,"prefix"):
                reader.gather_bits(ks)

    def test_admission_rejects_rehashed_semantic_error_and_wrong_binding(self):
        m = fixture()
        key = m.pack(0,0,0,1)
        state = b.BridgedWeightState.initial(m).apply(1, ((key,1),))
        raw = state.checkpoint()
        wrong = b.BridgeManifest(m.layout,(replace(m.rules[0], delay=1),m.rules[1]))
        altered = bytearray(raw[:-b.DIGEST_BYTES])
        b.RECORD.pack_into(altered,len(altered)-b.RECORD.size,key,0x7f800000)
        bad = bytes(altered) + sha256(altered).digest()
        for image, manifest, step in [(raw,wrong,1),(raw,m,2),(raw[:-1],m,1),
                                      (raw,m,True),(bytearray(raw),m,1),(bad,m,1)]:
            with self.assertRaises(ValueError):
                PackedBridgeReader(image,manifest,step)

    def test_post_admission_external_manifest_drift_and_frame_rebinding_refuse(self):
        m = fixture()
        state = b.BridgedWeightState.initial(m).apply(1, ((0,1),))
        raw = state.checkpoint()
        reader = PackedBridgeReader(raw,m,1)
        object.__setattr__(m.rules[0],'delay',1)
        with self.assertRaisesRegex(ValueError,"manifest or step"):
            reader.gather_bits(())
        other = fixture()
        reader = PackedBridgeReader(raw,other,1)
        changed = b.BridgedWeightState.initial(other).apply(1, ((0,0),)).checkpoint()
        object.__setattr__(reader,'raw',changed)
        with self.assertRaisesRegex(ValueError,"admission"):
            reader.gather_bits(())

    def test_all_writable_slots_at_small_dense_limit_and_input_snapshot(self):
        m = fixture()
        original = b.BridgedWeightState.initial(m)
        all_ids = tuple(range(m.stop_id))
        local_ids = all_ids[:m.first_id]
        bridge_ids = all_ids[m.first_id:]
        edges = (local.gather_edges(m.layout,local_ids)
                 + b.gather_bridge_edges(m,bridge_ids))
        ordinary_bases = original.gather_bits(all_ids)
        updates = tuple((edge.key, (0x80000000,0,1)[edge.key % 3])
                        for edge in edges if not edge.inhibitory)
        self.assertTrue(0 < len(updates) < b.MAX_REQUEST)
        state = original.apply(1,updates)
        raw = state.checkpoint()
        snapshot = bytes(bytearray(raw))  # independent copy before reader construction
        self.assertIsNot(raw,snapshot)
        reader = PackedBridgeReader(raw,m,1)
        expected = dict(updates)
        self.assertEqual(reader.gather_bits(all_ids),
                         tuple(expected.get(k,v) for k,v in zip(all_ids,ordinary_bases)))
        for bad in [(m.stop_id,),(-1,)]:
            with self.assertRaises(ValueError):
                reader.gather_bits(bad)
        self.assertEqual(reader.raw, snapshot)
        self.assertEqual(raw, snapshot)
        self.assertEqual(state.checkpoint(), snapshot)
        self.assertEqual(original.gather_bits(all_ids), ordinary_bases)

    def test_checksum_only_flip_and_rehashed_wrong_inner_binding_both_rejected(self):
        m = fixture()
        original = b.BridgedWeightState.initial(m)
        raw = original.checkpoint()
        broken = raw[:-1] + bytes([raw[-1] ^ 1])
        with self.assertRaisesRegex(ValueError,"checksum"):
            PackedBridgeReader(broken,m,0)
        inner = original.local.checkpoint()
        wrong = local.BlockWeightOverlay(replace(m.layout,root_seed=12)).checkpoint()
        self.assertEqual(len(inner),len(wrong))
        body = raw[:b.HEADER.size] + wrong + raw[b.HEADER.size+len(inner):-b.DIGEST_BYTES]
        with self.assertRaises(ValueError):
            PackedBridgeReader(body + sha256(body).digest(),m,0)


if __name__ == '__main__':
    unittest.main()
