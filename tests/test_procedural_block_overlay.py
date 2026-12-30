"""Tiny synthetic controls; virtual ten-billion address space is metadata only."""
from hashlib import sha256
from dataclasses import replace
from unittest.mock import patch
import unittest

from scripts import procedural_block_overlay as p
from scripts import procedural_connectivity_proof as original


class Addresses(unittest.TestCase):
    def test_exhaustive_small_bijection_and_independent_oracle(self):
        layout = p.BlockLayout(7, 5, 3, 2, 29, 2)
        keys = tuple(layout.pack(b, block, pre, slot)
                     for b in range(layout.batch) for block in range(layout.blocks)
                     for pre in range(layout.n) for slot in range(layout.fanout))
        self.assertEqual(keys, tuple(range(layout.packed_slots)))
        self.assertEqual(len(set(keys)), layout.packed_slots)
        self.assertEqual(len({layout.unpack(k) for k in keys}), layout.packed_slots)
        self.assertEqual(layout.pack(*layout.unpack(keys[-1])), keys[-1])
        self.assertNotEqual(layout.block_seed(0), layout.block_seed(1))
        oracle = [original.materialize_reference(original.Spec(
            layout.n, layout.n_exc, layout.fanout, layout.block_seed(i))) for i in range(layout.blocks)]
        gathered = p.gather_edges(layout, tuple(reversed(keys)))
        for k, e in zip(reversed(keys), gathered, strict=True):
            batch, block, pre, slot = layout.unpack(k)
            ref = oracle[block][pre][slot]
            self.assertEqual((e.key, e.batch, e.block, e.pre, e.post, e.inhibitory, e.delay, e.base_bits),
                             (k, batch, block, block*layout.n+ref.pre, block*layout.n+ref.post,
                              ref.inhibitory, ref.delay, p._base_bits(ref.base_weight)))
        self.assertEqual(p.gather_edges(layout, (keys[-1], keys[0], keys[-1]))[0],
                         p.gather_edges(layout, (keys[-1],))[0])

    def test_virtual_ten_billion_u64_boundary_and_wrap(self):
        layout = p.BlockLayout(4000, 3200, 250, 10_000, p.UINT64_MASK, 4)
        self.assertEqual(layout.logical_edges, 10_000_000_000)
        self.assertEqual(layout.packed_slots, 40_000_000_000)
        max_id = layout.pack(3, 9999, 3999, 249)
        self.assertEqual(max_id, 39_999_999_999)
        self.assertEqual(layout.unpack(max_id), (3, 9999, 3999, 249))
        self.assertEqual(layout.pack(*layout.unpack(max_id)), max_id)
        self.assertEqual(layout.block_seed(0), p.UINT64_MASK)
        self.assertEqual(layout.block_seed(1), p.SEED_STRIDE - 1)
        sample = (0, 1, 2, 4096, 4295, 9999)
        self.assertEqual(len({layout.block_seed(i) for i in sample}), len(sample))
        for value in (-1, True, layout.packed_slots, p.UINT64_MASK, p.UINT64_MASK + 1):
            with self.assertRaises(ValueError):
                layout.unpack(value)
        for args in ((4, 0, 0, 0), (0, 10000, 0, 0), (0, 0, 4000, 0),
                     (0, 0, 0, 250), (False, 0, 0, 0)):
            with self.assertRaises(ValueError):
                layout.pack(*args)
        with self.assertRaises(ValueError):
            replace(layout, blocks=10001)
        with self.assertRaises(ValueError):
            replace(layout, n=4096, fanout=4095)
        # Only three selected row-prefix edges, not generation of the logical graph.
        keys = (layout.pack(0, 4295, 0, 0), layout.pack(1, 4295, 0, 0),
                layout.pack(3, 9999, 1, 0))
        self.assertTrue(all(key > 2**32 for key in keys))
        state = p.BlockWeightOverlay(layout)
        updated = state.apply(1, tuple(zip(keys, (0x80000000, 0x00000001, 0x3F800000))))
        self.assertEqual(updated.gather_bits(keys), (0x80000000, 1, 0x3F800000))
        raw = updated.checkpoint()
        self.assertEqual(len(raw), p.HEADER.size + 3*p.RECORD.size + p.DIGEST_BYTES)
        restored = p.BlockWeightOverlay.restore(raw, layout, 1)
        self.assertEqual(restored.checkpoint(), raw)
        self.assertEqual(restored.gather_bits(keys), updated.gather_bits(keys))

    def test_reject_excess_work_before_source_generation(self):
        layout = p.BlockLayout(1024, 800, 1023, 1, 9)
        keys = tuple(layout.pack(0, 0, pre, 1022) for pre in range(65))
        with patch.object(p, "_source", side_effect=AssertionError("must not generate")) as loader:
            with self.assertRaisesRegex(ValueError, "work exceeds"):
                p.gather_edges(layout, keys)
            loader.assert_not_called()

    def test_source_pin_refuses_wrong_blob(self):
        with patch.object(p, "PROOF_BLOB", "0" * 40):
            with self.assertRaisesRegex(ValueError, "source mismatch"):
                p.BlockWeightOverlay(p.BlockLayout(5, 3, 2, 2, 1))


class Overlay(unittest.TestCase):
    def setUp(self):
        self.layout = p.BlockLayout(7, 5, 3, 3, 51, 2)
        self.a = self.layout.pack(0, 0, 0, 0)
        self.b = self.layout.pack(1, 0, 0, 0)
        self.c = self.layout.pack(0, 2, 1, 2)
        self.inh = self.layout.pack(0, 1, 6, 0)
        self.initial = p.BlockWeightOverlay(self.layout)

    def test_exact_bits_batch_block_isolation_and_reversion(self):
        old = self.initial.checkpoint()
        first = self.initial.apply(1, ((self.c, 0x00000001), (self.b, 0x80000000), (self.a, 0x00000000)))
        self.assertEqual(first.gather_bits((self.a, self.b, self.c, self.a)),
                         (0, 0x80000000, 1, 0))
        self.assertEqual(self.initial.checkpoint(), old)
        self.assertEqual(tuple(k for k, _ in first.overrides), tuple(sorted((self.a, self.b, self.c))))
        frame = first.checkpoint()
        self.assertEqual(p.BlockWeightOverlay.restore(frame, self.layout, 1).checkpoint(), frame)
        self.assertEqual(first.checkpoint(), self.initial.apply(1, ((self.a, 0), (self.c, 1), (self.b, 0x80000000))).checkpoint())
        second = first.apply(2, ((self.b, self.initial.gather_bits((self.b,))[0]),))
        self.assertEqual(second.gather_bits((self.b,)), self.initial.gather_bits((self.b,)))
        self.assertEqual(len(second.overrides), 2)
        self.assertEqual(first.gather_bits((self.b,)), (0x80000000,))

    def test_all_or_nothing_and_step_exact(self):
        old = self.initial.checkpoint()
        for updates in (((self.a, 0), (self.inh, 0)), ((self.a, 0), (self.a, 1)),
                        ((self.a, 0), (self.layout.packed_slots, 1)),
                        ((self.a, 0), (self.b, 0x7FC00000)),
                        ((self.a, 0), (self.b, 0x80000001)),
                        ((self.a, 0), (self.b, 0x40000001)), ((self.a, True),)):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                self.initial.apply(1, updates)
            self.assertEqual(self.initial.checkpoint(), old)
        for step in (0, 2, True, p.MAX_STEP + 1):
            with self.assertRaises(ValueError):
                self.initial.apply(step, ())
        same = self.initial.gather_bits((self.inh,))[0]
        advanced = self.initial.apply(1, ((self.inh, same),))
        self.assertEqual(advanced.overrides, ())
        self.assertEqual(advanced.step, 1)

    def test_sparse_capacity_refuses_without_mutation(self):
        before = self.initial.checkpoint()
        with patch.object(p, "MAX_OVERRIDES", 1):
            with self.assertRaisesRegex(ValueError, "override bound exceeded"):
                self.initial.apply(1, ((self.a, 0), (self.b, 1)))
        self.assertEqual(self.initial.checkpoint(), before)

    @staticmethod
    def frame(layout, step, items):
        body = p.HEADER.pack(p.MAGIC, 1, layout.namespace, step, len(items))
        body += b"".join(p.RECORD.pack(key, bits) for key, bits in items)
        return body + sha256(body).digest()

    def test_invalid_checkpoint_namespace_and_canonical_domains(self):
        state = self.initial.apply(1, ((self.a, 0), (self.b, 1)))
        raw = state.checkpoint()
        for wrong in (replace(self.layout, root_seed=52), replace(self.layout, blocks=4),
                      replace(self.layout, batch=1), replace(self.layout, n_exc=4)):
            with self.assertRaises(ValueError):
                p.BlockWeightOverlay.restore(raw, wrong, 1)
        for value in (raw[:-1], raw+b"0", raw[:-1]+bytes([raw[-1] ^ 1]), bytearray(raw)):
            with self.assertRaises(ValueError):
                p.BlockWeightOverlay.restore(value, self.layout, 1)
        with self.assertRaises(ValueError):
            p.BlockWeightOverlay.restore(raw, self.layout, 2)
        base = self.initial.gather_bits((self.a,))[0]
        for items in (((self.a, 0), (self.a, 1)), ((self.b, 1), (self.a, 0)),
                      ((self.layout.packed_slots, 1),), ((self.inh, 0),),
                      ((self.a, base),), ((self.a, 0x7F800000),)):
            forged = self.frame(self.layout, 1, items)
            with self.subTest(items=items), self.assertRaises(ValueError):
                p.BlockWeightOverlay.restore(forged, self.layout, 1)
        with self.assertRaises(ValueError):
            p.BlockWeightOverlay.restore(self.frame(self.layout, 0, ((self.a, 0),)), self.layout, 0)

    def test_frozen_layout_binding_rejects_private_change(self):
        state = self.initial.apply(1, ((self.a, 0),))
        object.__setattr__(self.layout, "root_seed", 99)
        with self.assertRaisesRegex(ValueError, "namespace changed"):
            state.checkpoint()


if __name__ == "__main__":
    unittest.main()
