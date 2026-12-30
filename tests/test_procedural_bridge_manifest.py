"""New fabricated cross-block controls; no actual large graph or learning run."""
from dataclasses import replace
from hashlib import sha256
from unittest.mock import patch
import unittest

from scripts import procedural_block_overlay as local
from scripts import procedural_connectivity_proof as original
from scripts import procedural_bridge_manifest as bridge


def tiny():
    layout = local.BlockLayout(7, 5, 2, 3, 57, 2)
    rules = (bridge.BridgeRule(0, 1, False, 2, 1),
             bridge.BridgeRule(0, 1, True, 1, 2),
             bridge.BridgeRule(0, 2, False, 1, 3),
             bridge.BridgeRule(2, 0, False, 2, 4))
    return bridge.BridgeManifest(layout, rules)


class ManifestTests(unittest.TestCase):
    def test_exhaustive_disjoint_bijection_and_independent_full_list_oracle(self):
        m = tiny()
        old_ids = tuple(range(m.layout.packed_slots))
        old_edges = local.gather_edges(m.layout, old_ids)
        keys = tuple(m.pack(b, i, pre, slot)
                     for b in range(m.layout.batch)
                     for i, rule in enumerate(m.rules)
                     for pre in range(*m._source_range(rule))
                     for slot in range(rule.fanout))
        self.assertEqual(m.edges, 27)
        self.assertEqual(keys, tuple(range(m.first_id, m.stop_id)))
        self.assertFalse(set(keys) & set(old_ids))
        self.assertEqual(len(set(m.unpack(k) for k in keys)), len(keys))
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(m.pack(*m.unpack(keys[-1])), keys[-1])
        edges = bridge.gather_bridge_edges(m, tuple(reversed(keys)))
        self.assertEqual(len({(e.batch, e.pre, e.post) for e in edges}), len(edges))
        self.assertFalse({(e.batch, e.pre, e.post) for e in edges} &
                         {(e.batch, e.pre, e.post) for e in old_edges})
        for key, e in zip(reversed(keys), edges, strict=True):
            batch, i, pre, slot = m.unpack(key)
            r = m.rules[i]
            f = bridge._rule_fingerprint(m, i)
            # Full list independent row representation; same pinned unbiased draw.
            candidates = list(range(m.layout.n))
            for s in range(slot+1):
                j = s + original._draw(f, "bridge-target", pre, s, len(candidates)-s)
                candidates[s], candidates[j] = candidates[j], candidates[s]
            weight = 4 + original._draw(f, "bridge-base", pre, slot, 9)
            self.assertEqual((e.key, e.batch, e.rule, e.source_block, e.destination_block,
                              e.pre, e.post, e.inhibitory, e.delay, e.base_bits),
                             (key, batch, i, r.source_block, r.destination_block,
                              r.source_block*m.layout.n+pre,
                              r.destination_block*m.layout.n+candidates[slot],
                              pre >= m.layout.n_exc, r.delay, local._base_bits(weight)))
        self.assertEqual(local.gather_edges(m.layout, old_ids), old_edges)
        repeated = bridge.gather_bridge_edges(m, (keys[-1], keys[0], keys[-1]))
        self.assertEqual(repeated[0], repeated[2])
        for key in (False, -1, m.first_id-1, m.stop_id, bridge.MAX_U64+1):
            with self.assertRaises(ValueError):
                m.unpack(key)

    def test_reject_local_overlap_duplicate_order_polarity_and_domains(self):
        m = tiny()
        bad = (
            (bridge.BridgeRule(0, 0, False, 2, 1),),
            (bridge.BridgeRule(0, 1, False, 2, 1), bridge.BridgeRule(0, 1, False, 1, 2)),
            tuple(reversed(m.rules)),
            (bridge.BridgeRule(0, 1, 0, 2, 1),),
            (bridge.BridgeRule(0, 1, False, 8, 1),),
            (bridge.BridgeRule(0, 1, False, 2, 0),),
            (bridge.BridgeRule(0, 3, False, 2, 1),),
            (),
        )
        for rules in bad:
            with self.subTest(rules=rules), self.assertRaises(ValueError):
                bridge.BridgeManifest(m.layout, rules)
        for args in ((0, 0, 6, 0), (0, 1, 0, 0), (2, 0, 0, 0),
                     (0, 0, 0, 2), (0, 4, 0, 0), (False, 0, 0, 0)):
            with self.assertRaises(ValueError):
                m.pack(*args)

    def test_degree_bounds_and_generation_precheck(self):
        layout = local.BlockLayout(65, 50, 1, 3, 1)
        with self.assertRaisesRegex(ValueError, "outdegree"):
            bridge.BridgeManifest(layout, (bridge.BridgeRule(0, 1, False, 40, 1),
                                           bridge.BridgeRule(0, 2, False, 40, 1)))
        layout = local.BlockLayout(4096, 3500, 128, 3, 1)
        with self.assertRaisesRegex(ValueError, "in-degree"):
            bridge.BridgeManifest(layout, (bridge.BridgeRule(0, 2, False, 1, 1),
                                           bridge.BridgeRule(1, 2, False, 1, 1)))
        with patch.object(bridge, "MAX_BRIDGE_EDGES", 1):
            with self.assertRaisesRegex(ValueError, "edge/outdegree"):
                tiny()
        m = tiny()
        with patch.object(bridge, "MAX_PREFIX_SLOTS", 1), patch.object(
                local, "_source", side_effect=AssertionError("must not sample")) as loader:
            with self.assertRaisesRegex(ValueError, "prefix work"):
                bridge.gather_bridge_edges(m, (m.pack(0, 0, 0, 1),))
            loader.assert_not_called()

    def test_high_virtual_ids_metadata_and_one_prefix_only(self):
        layout = local.BlockLayout(4000, 3200, 250, 10000, 319, 4)
        m = bridge.BridgeManifest(layout, (bridge.BridgeRule(9999, 0, False, 1, 4),))
        self.assertEqual(m.first_id, 40_000_000_000)
        last = m.pack(3, 0, 3199, 0)
        self.assertEqual(last, m.stop_id-1)
        self.assertEqual(m.unpack(last), (3, 0, 3199, 0))
        self.assertEqual(m.pack(*m.unpack(last)), last)
        self.assertGreater(last, 2**32)
        state = bridge.BridgedWeightState.initial(m)
        # One bridge row prefix; no local 10B generation or simulation.
        after = state.apply(1, ((last, 0x80000000),))
        self.assertEqual(after.gather_bits((last,)), (0x80000000,))
        self.assertEqual(bridge.BridgedWeightState.restore(after.checkpoint(), m, 1).checkpoint(),
                         after.checkpoint())

    def test_prior_source_pin_mismatch_refuses(self):
        with patch.object(bridge, "LOCAL_BLOB", "0" * 40):
            with self.assertRaisesRegex(ValueError, "prior local block source mismatch"):
                tiny()


class JointStateTests(unittest.TestCase):
    def setUp(self):
        self.m = tiny()
        self.initial = bridge.BridgedWeightState.initial(self.m)
        self.a = self.m.layout.pack(0, 0, 0, 0)
        self.local_inh = self.m.layout.pack(0, 1, 6, 0)
        self.b = self.m.pack(0, 0, 0, 0)
        self.c = self.m.pack(1, 0, 0, 0)
        self.bridge_inh = self.m.pack(0, 1, 6, 0)

    def test_exact_inner_local_frame_signed_bits_and_joint_round_trip(self):
        old = self.initial.checkpoint()
        first = self.initial.apply(1, ((self.c, 0x80000000), (self.a, 0), (self.b, 1)))
        independent = self.initial.local.apply(1, ((self.a, 0),))
        self.assertEqual(first.local.checkpoint(), independent.checkpoint())
        self.assertEqual(first.gather_bits((self.b, self.a, self.c, self.b)), (1, 0, 0x80000000, 1))
        raw = first.checkpoint()
        _, _, _, step, local_len, count = bridge.HEADER.unpack_from(raw)
        self.assertEqual((step, count), (1, 2))
        self.assertEqual(raw[bridge.HEADER.size:bridge.HEADER.size+local_len], independent.checkpoint())
        restored = bridge.BridgedWeightState.restore(raw, self.m, 1)
        self.assertEqual(restored.checkpoint(), raw)
        self.assertEqual(restored.local.checkpoint(), independent.checkpoint())
        self.assertEqual(restored.gather_bits((self.b, self.a, self.c)), (1, 0, 0x80000000))
        base = self.initial.gather_bits((self.b,))[0]
        second = restored.apply(2, ((self.b, base),))
        self.assertEqual(second.gather_bits((self.b,)), (base,))
        self.assertEqual(len(second.bridge_overrides), 1)
        self.assertEqual(second.local.checkpoint(), independent.apply(2, ()).checkpoint())
        self.assertEqual(first.checkpoint(), raw)
        self.assertEqual(self.initial.checkpoint(), old)

    def test_all_or_nothing_mixed_updates_and_capacity(self):
        old = self.initial.checkpoint()
        for updates in (
            ((self.a, 0), (self.bridge_inh, 0)), ((self.b, 0), (self.local_inh, 0)),
            ((self.a, 0), (self.b, 0x7FC00000)), ((self.a, 0), (self.b, 0x80000001)),
            ((self.a, 0), (self.b, 0x40000001)), ((self.b, 0), (self.b, 1)),
            ((self.a, 0), (self.m.stop_id, 0)),
        ):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                self.initial.apply(1, updates)
            self.assertEqual(self.initial.checkpoint(), old)
        for step in (0, True, 2, bridge.MAX_STEP+1):
            with self.assertRaises(ValueError):
                self.initial.apply(step, ())
        with patch.object(bridge, "MAX_BRIDGE_OVERRIDES", 1):
            with self.assertRaisesRegex(ValueError, "capacity"):
                self.initial.apply(1, ((self.a, 0), (self.b, 1), (self.c, 0)))
        self.assertEqual(self.initial.checkpoint(), old)
        inh_base = self.initial.gather_bits((self.bridge_inh,))[0]
        self.assertEqual(self.initial.apply(1, ((self.bridge_inh, inh_base),)).bridge_overrides, ())

    @staticmethod
    def frame(m, step, local_bytes, records):
        body = bridge.HEADER.pack(bridge.MAGIC, 1, m.namespace, step, len(local_bytes), len(records))
        body += local_bytes + b"".join(bridge.RECORD.pack(k, v) for k, v in records)
        return body + sha256(body).digest()

    def test_reject_wrong_namespace_and_rehashed_inner_outer_domains(self):
        state = self.initial.apply(1, ((self.a, 0), (self.b, 1), (self.c, 0)))
        raw = state.checkpoint()
        changed = bridge.BridgeManifest(self.m.layout, (replace(self.m.rules[0], delay=2), *self.m.rules[1:]))
        self.assertNotEqual(changed.namespace, self.m.namespace)
        with self.assertRaises(ValueError):
            bridge.BridgedWeightState.restore(raw, changed, 1)
        with self.assertRaises(ValueError):
            bridge.BridgedWeightState.restore(raw, self.m, 2)
        for malformed in (raw[:-1], raw+b"x", raw[:-1]+bytes([raw[-1]^1]), bytearray(raw)):
            with self.assertRaises(ValueError):
                bridge.BridgedWeightState.restore(malformed, self.m, 1)
        inner = state.local.checkpoint()
        bad_inner = inner[:-1] + bytes([inner[-1]^1])
        with self.assertRaises(ValueError):
            bridge.BridgedWeightState.restore(self.frame(self.m, 1, bad_inner, ((self.b, 1),)), self.m, 1)
        wrong_local = local.BlockWeightOverlay(replace(self.m.layout, root_seed=99)).apply(1, ()).checkpoint()
        with self.assertRaises(ValueError):
            bridge.BridgedWeightState.restore(self.frame(self.m, 1, wrong_local, ((self.b, 1),)), self.m, 1)
        base = self.initial.gather_bits((self.b,))[0]
        for records in (((self.a, 0),), ((self.b, 0), (self.b, 1)), ((self.c, 1), (self.b, 0)),
                        ((self.bridge_inh, 0),), ((self.m.stop_id, 0),), ((self.b, base),),
                        ((self.b, 0x7F800000),)):
            with self.subTest(records=records), self.assertRaises(ValueError):
                bridge.BridgedWeightState.restore(self.frame(self.m, 1, inner, records), self.m, 1)
        with self.assertRaises(ValueError):
            bridge.BridgedWeightState.restore(
                self.frame(self.m, 0, self.initial.local.checkpoint(), ((self.b, 0),)), self.m, 0)

    def test_direct_api_rejects_unreachable_cumulative_counts(self):
        # Preserve the original independent one-step histories and their
        # previously accepted joint frame. Construct the hostile frame from
        # the raw format, not from the now-rejecting public constructor.
        layout = local.BlockLayout(130, 129, 1, 2, 7)
        m = bridge.BridgeManifest(layout, (bridge.BridgeRule(0, 1, False, 1, 1),))
        initial = bridge.BridgedWeightState.initial(m)
        a = tuple((layout.pack(0, 0, i, 0), 0) for i in range(129))
        b = tuple((m.pack(0, 0, i, 0), 0x80000000) for i in range(128))
        left, right = initial.apply(1, a), initial.apply(1, b)
        bad = self.frame(m, 1, left.local.checkpoint(), right.bridge_overrides)
        self.assertEqual(len(bad), 3258)
        self.assertEqual(sha256(bad).hexdigest(),
                         "2c74f6a41b8a2e25539123b80a8aa9acd198bb8fd1db2b087323c1052a80615e")
        with self.assertRaisesRegex(ValueError, "combined override count exceeds cumulative write budget"):
            bridge.BridgedWeightState(m, left.local, right.bridge_overrides)
        with self.assertRaisesRegex(ValueError, "combined override count exceeds cumulative write budget"):
            bridge.BridgedWeightState.restore(bad, m, 1)
        # Same raw words are feasible at step two. The exact step-one
        # boundary is legal; both original valid frame hashes stay fixed.
        good = (
            (initial.apply(1, a + b[:-1]), 256, 3246,
             "23b17633e7ae1a28287c1061fcc4c8853ea7b1a8d4ce77cd9631d062be4385c4"),
            (left.apply(2, b), 257, 3258,
             "735143b960eec843f296248ba6b972006527b2e458f414b3569dd90f94f98d88"),
        )
        for state, count, size, digest in good:
            with self.subTest(step=state.step):
                self.assertEqual(len(state.local.overrides) + len(state.bridge_overrides), count)
                raw = state.checkpoint()
                self.assertEqual((len(raw), sha256(raw).hexdigest()), (size, digest))
                self.assertEqual(bridge.BridgedWeightState(m, state.local, state.bridge_overrides)
                                 .checkpoint(), raw)
                self.assertEqual(bridge.BridgedWeightState.restore(raw, m, state.step)
                                 .checkpoint(), raw)
        # An admitted bridge state cannot import an unreachable inner local
        # overlay either, even though the pinned local codec is structural.
        more_local = tuple((layout.pack(0, 1, i, 0), 0) for i in range(128))
        local_words = tuple(sorted(a + more_local))
        forged_local = local.BlockWeightOverlay(layout, 1, local_words)
        self.assertEqual(len(forged_local.overrides), 257)
        with self.assertRaisesRegex(ValueError, "local override count exceeds cumulative write budget"):
            bridge.BridgedWeightState(m, forged_local)
        with self.assertRaisesRegex(ValueError, "local override count exceeds cumulative write budget"):
            bridge.BridgedWeightState.restore(self.frame(m, 1, forged_local.checkpoint(), ()), m, 1)
        # All failed admissions leave the old frozen controls untouched.
        self.assertEqual(len(initial.local.overrides) + len(initial.bridge_overrides), 0)
        self.assertEqual(len(left.local.overrides), 129)
        self.assertEqual(len(right.bridge_overrides), 128)

    def test_private_valid_manifest_change_refuses_bound_state(self):
        state = self.initial.apply(1, ((self.b, 1),))
        object.__setattr__(self.m.rules[0], "delay", 2)
        with self.assertRaisesRegex(ValueError, "namespace changed"):
            state.checkpoint()


if __name__ == "__main__":
    unittest.main()
