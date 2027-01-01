"""Prospective synthetic parity for a standalone packed admission validator.

No actual model, no source writes, no previous measured fixture.
"""
from dataclasses import asdict, replace
from hashlib import sha1, sha256
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

from scripts import packed_bridge_reader as reader
from scripts import procedural_block_overlay as lo
from scripts import procedural_bridge_manifest as br
from scripts.packed_bridge_admission import validate_bridge_frame_packed as admit

PINS = {
    "scripts/packed_bridge_reader.py": "cfd47ecf9d17822cbc722aae2eb027d589bd1ef2",
    "scripts/procedural_bridge_manifest.py": "c8493128028e90937aef43b8c50523de794c48f1",
    "scripts/procedural_block_overlay.py": "bc0890257b11e850b98bf967b93b142c2da27436",
    "scripts/procedural_connectivity_proof.py": "4ed87c7163a0d342b087e2f433b02b7ce8269646",
}


def fixture():
    layout = lo.BlockLayout(7, 5, 3, 2, 23, 2)
    return br.BridgeManifest(layout, (br.BridgeRule(0, 1, False, 3, 1),
                                      br.BridgeRule(1, 0, True, 2, 4)))


def seal(body):
    return body + sha256(body).digest()


def local_frame(m, step, pairs=(), **fields):
    # Independent fixture constructor, deliberately allowing malformed fields.
    head = dict(magic=lo.MAGIC, version=1, namespace=m.layout.namespace,
                step=step, count=len(pairs))
    head.update(fields)
    prefix = lo.HEADER.pack(*(head[k] for k in
                             ("magic", "version", "namespace", "step", "count")))
    return seal(prefix + b"".join(lo.RECORD.pack(k, bits) for k, bits in pairs))


def outer_frame(m, step, local=(), bridge=(), *, inner=None, **fields):
    if inner is None:
        inner = local_frame(m, step, local)
    head = dict(magic=br.MAGIC, version=1, namespace=m.namespace,
                step=step, local_len=len(inner), count=len(bridge))
    head.update(fields)
    prefix = br.HEADER.pack(*(head[k] for k in
                             ("magic", "version", "namespace", "step", "local_len", "count")))
    return seal(prefix + inner + b"".join(br.RECORD.pack(k, bits) for k, bits in bridge))


def call(fn):
    try:
        return True, fn(), None
    except Exception as exc:
        return False, None, type(exc)


class PackedAdmissionTests(TestCase):
    def parity(self, image, m, step, valid):
        # Preserve copy, type and manifest object/contents across both calls.
        frozen_copy = bytes(bytearray(image))
        image_type = type(image)
        before = asdict(m)
        namespace = m.namespace
        layout_ns = m.layout.namespace
        rules = m.rules
        layout = m.layout
        expected = call(lambda: br.BridgedWeightState.restore(image, m, step))
        self.assertEqual(expected[0], valid)
        if valid:
            state = expected[1]
            self.assertIs(state.manifest, m)
            self.assertEqual(state.step, step)
            old_local = state.local
            old_local_pairs = state.local.overrides
            old_bridge_pairs = state.bridge_overrides
            self.assertEqual(state.checkpoint(), frozen_copy)
        else:
            self.assertIs(expected[2], ValueError)
        actual = call(lambda: admit(image, m, step))
        self.assertEqual((actual[0], actual[2]), (expected[0], expected[2]))
        if valid:
            self.assertIsNone(actual[1])  # no state or reader produced
            self.assertIs(state.local, old_local)
            self.assertIs(state.local.overrides, old_local_pairs)
            self.assertIs(state.bridge_overrides, old_bridge_pairs)
            self.assertEqual(state.checkpoint(), frozen_copy)
        self.assertIs(type(image), image_type)
        self.assertEqual(bytes(image), frozen_copy)
        self.assertIs(m.rules, rules)
        self.assertIs(m.layout, layout)
        self.assertEqual(asdict(m), before)
        self.assertEqual(m.namespace, namespace)
        self.assertEqual(layout.namespace, layout_ns)

    def test_original_git_blob_pins(self):
        root = Path(__file__).resolve().parents[1]
        for name, pin in PINS.items():
            with self.subTest(name=name):
                raw = (root / name).read_bytes()
                # The unmarked packed reader may receive the exact CRLF checkout
                # of its pinned LF blob on Windows. Other dependencies are -text.
                digest = sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()
                allowed = (pin,)
                if name == "scripts/packed_bridge_reader.py":
                    allowed += ("8a7da968586e15c68a0b0f4c21b1d8b57450aa33",)
                self.assertIn(digest, allowed)

    def test_valid_empty_reversion_and_exact_fp32_words(self):
        m = fixture()
        init = br.BridgedWeightState.initial(m)
        self.parity(init.checkpoint(), m, 0, True)
        a, b, c = (m.layout.pack(0, 0, 1, i) for i in range(3))
        d, e, f = (m.pack(1, 0, 3, i) for i in range(3))
        first = init.apply(1, ((a, 0), (b, 0x80000000), (c, 1),
                              (d, 0x40000000), (e, 1), (f, 0x80000000)))
        self.parity(first.checkpoint(), m, 1, True)
        keys = (f, a, b, c, d, e)
        self.assertEqual(first.gather_bits(keys), (0x80000000, 0, 0x80000000, 1, 0x40000000, 1))
        second = first.apply(2, tuple(zip(keys, init.gather_bits(keys))))
        self.assertEqual(len(second.local.overrides), 0)
        self.assertEqual(len(second.bridge_overrides), 0)
        self.parity(second.checkpoint(), m, 2, True)
        self.parity(outer_frame(m, br.MAX_STEP), m, br.MAX_STEP, True)

    def test_outer_malformed_type_header_length_binding_and_seal(self):
        m = fixture()
        good = outer_frame(m, 1)
        wrong_manifest = br.BridgeManifest(replace(m.layout, root_seed=24), m.rules)
        variants = (
            ("mutable", bytearray(good), m, 1),
            ("view", memoryview(good), m, 1),
            ("truncated", good[:-1], m, 1),
            ("extra", good + b"x", m, 1),
            ("checksum", good[:-1] + bytes((good[-1] ^ 1,)), m, 1),
            ("magic", outer_frame(m, 1, magic=b"BADMAGIC"), m, 1),
            ("version", outer_frame(m, 1, version=2), m, 1),
            ("namespace", outer_frame(m, 1, namespace=b"z" * 32), m, 1),
            ("manifest", good, wrong_manifest, 1),
            ("step mismatch", good, m, 2),
            ("negative step", good, m, -1),
            ("bool step", good, m, True),
            ("float step", good, m, 1.0),
            ("step overflow", good, m, br.MAX_STEP + 1),
            ("count mismatch", outer_frame(m, 1, count=1), m, 1),
            ("too small local length", outer_frame(m, 1, local_len=0), m, 1),
            ("too big local length", outer_frame(m, 1, local_len=lo.MAX_FRAME_BYTES + 1), m, 1),
            ("oversized unsigned count", outer_frame(m, 1, count=0xFFFFFFFF), m, 1),
        )
        for name, image, manifest, step in variants:
            with self.subTest(name=name):
                self.parity(image, manifest, step, False)

    def test_rehashed_outer_preserves_inner_check_and_rehashed_inner_fields(self):
        m = fixture()
        inner = local_frame(m, 1)
        variants = (
            ("inner checksum", inner[:-1] + bytes((inner[-1] ^ 1,))),
            ("inner truncation", inner[:-1]),
            ("inner extension", inner + b"q"),
            ("inner magic", local_frame(m, 1, magic=b"BADMAGIC")),
            ("inner version", local_frame(m, 1, version=0)),
            ("inner namespace", local_frame(m, 1, namespace=b"B" * 32)),
            ("inner step", local_frame(m, 2)),
            ("inner count stale", local_frame(m, 1, count=1)),
            ("inner huge count", local_frame(m, 1, count=0xFFFFFFFF)),
        )
        for name, malformed in variants:
            with self.subTest(name=name):
                self.parity(outer_frame(m, 1, inner=malformed), m, 1, False)

    def test_order_domains_and_bits_with_both_seals_recomputed(self):
        m = fixture()
        lk0 = m.layout.pack(0, 0, 0, 0)
        lk1 = m.layout.pack(0, 0, 0, 1)
        bk0 = m.pack(0, 0, 0, 0)
        bk1 = m.pack(0, 0, 0, 1)
        badbits = (0x40000001, 0x80000001, 0x7F800000, 0x7FC00001, 0xFF800000)
        for is_local, left, right in ((True, lk0, lk1), (False, bk0, bk1)):
            def make(pairs):
                return outer_frame(m, 1, **{"local" if is_local else "bridge": pairs})
            variants = [
                ("duplicate", ((left, 0), (left, 1))),
                ("descending", ((right, 0), (left, 1))),
                ("other namespace", (((bk0 if is_local else lk0), 0),)),
                ("above combined domain", ((m.stop_id, 0),)),
                ("above signed 63 bit", (((1 << 63) + 9, 0),)),
            ]
            variants.extend(("invalid bits %08X" % bits, ((left, bits),)) for bits in badbits)
            for name, pairs in variants:
                with self.subTest(local=is_local, name=name):
                    self.parity(make(pairs), m, 1, False)

    def test_redundancy_and_inhibitory_refusal(self):
        m = fixture()
        exc_l = m.layout.pack(0, 1, 0, 2)
        inh_l = m.layout.pack(1, 1, m.layout.n_exc, 2)
        exc_b = m.pack(0, 0, 0, 2)
        inh_b = m.pack(1, 1, m.layout.n_exc, 1)
        init = br.BridgedWeightState.initial(m)
        bits_l, bits_b = init.gather_bits((exc_l, exc_b))
        for name, image in (
            ("redundant local", outer_frame(m, 1, local=((exc_l, bits_l),))),
            ("redundant bridge", outer_frame(m, 1, bridge=((exc_b, bits_b),))),
            ("inhibitory local +0", outer_frame(m, 1, local=((inh_l, 0),))),
            ("inhibitory bridge -0", outer_frame(m, 1, bridge=((inh_b, 0x80000000),))),
            ("initial local", outer_frame(m, 0, local=((exc_l, 0),))),
            ("initial bridge", outer_frame(m, 0, bridge=((exc_b, 1),))),
        ):
            with self.subTest(name=name):
                self.parity(image, m, 0 if name.startswith("initial") else 1, False)

    def test_partition_cap_lengths_no_large_graph(self):
        m = fixture()
        lk, bk = m.layout.pack(0, 0, 0, 0), m.pack(0, 0, 0, 0)
        # Tiny patched cardinality caps isolate semantic count before decoding.
        # Actual exact headers/records and seals still apply.
        with patch.object(lo, "MAX_OVERRIDES", 1):
            self.parity(outer_frame(m, 1, local=((lk, 0),)), m, 1, True)
            self.parity(outer_frame(m, 1, local=((lk, 0), (lk+1, 1))), m, 1, False)
        with patch.object(br, "MAX_BRIDGE_OVERRIDES", 1):
            self.parity(outer_frame(m, 1, bridge=((bk, 0),)), m, 1, True)
            self.parity(outer_frame(m, 1, bridge=((bk, 0), (bk+1, 1))), m, 1, False)
        self.parity(outer_frame(m, 1, local=((lk, 0),) * (lo.MAX_OVERRIDES+1)), m, 1, False)
        self.parity(outer_frame(m, 1, bridge=((bk, 0),) * (br.MAX_BRIDGE_OVERRIDES+1)), m, 1, False)

    def test_cumulative_local_and_combined_write_budget(self):
        layout = lo.BlockLayout(16, 12, 4, 4, 31, 2)
        m = br.BridgeManifest(layout, (br.BridgeRule(0, 1, False, 4, 2),))
        local = tuple((layout.pack(ba, bl, pre, s), 0)
                      for ba in range(2) for bl in range(4)
                      for pre in range(12) for s in range(4))
        bridge = tuple((m.pack(ba, 0, pre, s), 1)
                       for ba in range(2) for pre in range(12) for s in range(4))
        self.assertEqual((len(local), len(bridge)), (384, 96))
        for lp, bp, step, valid in (
            (local[:256], (), 1, True),
            (local[:257], (), 1, False),
            (local[:200], bridge[:56], 1, True),
            (local[:200], bridge[:57], 1, False),
            (local[:200], bridge[:57], 2, True),
        ):
            with self.subTest(counts=(len(lp),len(bp)), step=step):
                self.parity(outer_frame(m, step, lp, bp), m, step, valid)
        # Cumulative refusal follows valid local admission but precedes *any*
        # bridge record generation, even when offending bridge words are valid.
        for lp, bp in ((local[:257], ()), (local[:200], bridge[:57])):
            with patch.object(br, "_bridge_records", side_effect=AssertionError("premature bridge generation")) as bcall:
                self.parity(outer_frame(m, 1, lp, bp), m, 1, False)
                bcall.assert_not_called()

    def test_prefix_union_across_alias_batches_not_partitioned(self):
        m = fixture()
        for module, field, pack, is_local in (
            (lo, "MAX_GENERATED_SLOTS", lambda batch, pre: m.layout.pack(batch,0,pre,2), True),
            (br, "MAX_PREFIX_SLOTS", lambda batch, pre: m.pack(batch,0,pre,2), False),
        ):
            # Alias keys across batches request the same three-slot row prefix;
            # two distinct rows require six slots even though each fits alone.
            alias = ((pack(0, 0), 1), (pack(1, 0), 0x80000000))
            distinct = ((pack(0, 0), 1), (pack(1, 1), 0x80000000))
            for name, pairs, valid in (("alias",alias,True), ("distinct",distinct,False)):
                with self.subTest(local=is_local, name=name), patch.object(module,field,3):
                    self.parity(outer_frame(m, 1, **{"local" if is_local else "bridge": pairs}), m, 1, valid)

    def test_sparse_large_unsigned_namespace_and_above_cap_rejection(self):
        # Pure procedural address arithmetic: no full graph is allocated.
        layout = lo.BlockLayout(4, 3, 2, 1_200_000_000, 42, 2)
        m = br.BridgeManifest(layout, (br.BridgeRule(0, layout.blocks-1, False, 2, 2),))
        lk = layout.pack(1, layout.blocks-1, 2, 1)
        bk = m.pack(1, 0, 2, 1)
        self.assertGreater(lk, 1 << 32)
        self.assertGreater(bk, 1 << 32)
        self.assertLess(m.stop_id, 1 << 63)
        self.parity(outer_frame(m, 1, ((lk, 0x80000000),), ((bk, 1),)), m, 1, True)
        for field in ("local", "bridge"):
            with self.subTest(field=field):
                self.parity(outer_frame(m, 1, **{field: (((1 << 63) + 9, 0),)}), m, 1, False)

    def test_one_whole_partition_generator_call_and_order(self):
        m = fixture()
        lp = ((m.layout.pack(0,0,1,2), 0), (m.layout.pack(1,1,2,1), 1))
        bp = ((m.pack(0,0,1,2), 1), (m.pack(1,0,1,2), 0x80000000))
        image = outer_frame(m, 1, lp, bp)
        self.parity(image, m, 1, True)
        with patch.object(lo, "_base_records", wraps=lo._base_records) as lcall, \
             patch.object(br, "_bridge_records", wraps=br._bridge_records) as bcall:
            self.assertIsNone(admit(image, m, 1))
            lcall.assert_called_once_with(m.layout, tuple(k for k,_ in lp), lo.MAX_OVERRIDES)
            bcall.assert_called_once_with(m, tuple(k for k,_ in bp), br.MAX_BRIDGE_OVERRIDES)

    def test_invalid_outer_or_inner_seal_refused_before_record_generation(self):
        m = fixture()
        good = outer_frame(m, 1)
        inner = local_frame(m, 1)
        for image in (good[:-1] + bytes((good[-1] ^ 1,)),
                      outer_frame(m, 1, inner=inner[:-1] + bytes((inner[-1] ^ 1,)))):
            with patch.object(lo, "_base_records", side_effect=AssertionError("premature local generation")) as lcall, \
                 patch.object(br, "_bridge_records", side_effect=AssertionError("premature bridge generation")) as bcall:
                self.parity(image, m, 1, False)
                lcall.assert_not_called()
                bcall.assert_not_called()
        # Bridge generation follows complete valid local semantic admission.
        inh = m.layout.pack(0,0,m.layout.n_exc,0)
        with patch.object(br, "_bridge_records", side_effect=AssertionError("premature bridge generation")) as bcall:
            self.parity(outer_frame(m, 1, local=((inh,0),)), m, 1, False)
            bcall.assert_not_called()

    def test_exact_expected_manifest_class_required(self):
        m = fixture()
        image = outer_frame(m, 1)
        class SubManifest(br.BridgeManifest):
            pass
        for invalid in (None, object(), SubManifest(m.layout, m.rules)):
            ref = call(lambda: br.BridgedWeightState.restore(image, invalid, 1))
            out = call(lambda: admit(image, invalid, 1))
            self.assertEqual((ref[0], ref[2]), (False, ValueError))
            self.assertEqual((out[0], out[2]), (False, ValueError))

    def test_source_identity_refusals(self):
        m = fixture()
        image = outer_frame(m, 1)
        # Shared lower dependency pin failure: both paths must refuse. The
        # proof pin participates in the layout namespace, so construct a freshly
        # bound frame under the patched pin to reach the actual source check.
        with patch.object(lo, "PROOF_BLOB", "0"*40):
            altered_namespace_frame = outer_frame(m, 1)
            self.parity(altered_namespace_frame, m, 1, False)
        with patch.object(br, "LOCAL_BLOB", "0"*40):
            altered_namespace_frame = outer_frame(m, 1)
            self.parity(altered_namespace_frame, m, 1, False)
        # Existing #651 self-bridge pin is an additional candidate entrypoint
        # requirement, not part of direct #642 restore. This intended difference
        # is not claimed as original exception parity.
        self.assertIsNotNone(br.BridgedWeightState.restore(image,m,1))
        snapshot = bytes(bytearray(image))
        with patch.object(reader, "_BRIDGE_BLOB", "0"*40):
            with self.assertRaisesRegex(ValueError, "source mismatch"):
                admit(image,m,1)
        self.assertEqual(image, snapshot)


if __name__ == "__main__":
    main()
