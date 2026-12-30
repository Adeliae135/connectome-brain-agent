"""CPU fixtures for prospective target-major mapping and adapter.

No cloud/GPU allocation or candidate benchmark. Exact bit comparisons.
"""
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from evaluation.native_cuda_target_major_learning_layout import (
        Canonical, CheckedTargetMajorLayout, NativeTargetMajorCall, Private,
        additional_admission, extra_reserve_bytes, exact, worst_extra_reserve_bytes,
    )


def fixture(n, endpoints, delays, polarity, device="cpu", depth=4):
    """Independent scalar fixture, not the candidate's tensor layout logic."""
    e = len(endpoints)
    targets = [pair[1] for pair in endpoints]
    sources = [pair[0] for pair in endpoints]
    by_target = [[j for j in range(e) if targets[j] == i] for i in range(n)]
    degrees = [len(r) for r in by_target]
    bptr = [0]
    for degree in degrees:
        bptr.append(bptr[-1]+degree)
    brows = [j for ids in by_target for j in ids]
    ptr = [0]
    for begin in range(0, n, 32):
        ptr.append(ptr[-1]+32*max(degrees[begin:begin+32]))
    key = [0]*max(1, ptr[-1])
    rows = [-1]*len(key)
    present = [False]*(2*depth)
    for i, target_rows in enumerate(by_target):
        # Python sort is stable. Preserve original order within each group.
        ids = sorted(target_rows, key=lambda j: 2*(delays[j]-1)+int(polarity[j]))
        for rank, j in enumerate(ids):
            group = 2*(delays[j]-1)+int(polarity[j])
            slot = ptr[i//32]+rank*32+i%32
            key[slot] = (group << 20) | sources[j]
            rows[slot] = j
            present[group] = True
    weights = [(-0.0 if j % 3 == 0 else (j+1)/32) for j in range(e)]
    def tensor(values, dtype):
        return torch.tensor(values, device=device, dtype=dtype).contiguous()
    return Canonical(tensor(sources, torch.int64), tensor(targets, torch.int64),
                     tensor(delays, torch.int64), tensor(polarity, torch.bool),
                     tensor(weights, torch.float32), tensor(ptr, torch.int32),
                     tensor(degrees, torch.int32), tensor(key, torch.int32),
                     tensor(rows, torch.int32), tensor(present, torch.bool),
                     tensor(bptr, torch.int32), tensor(brows, torch.int32))


def ragged_fixture(device="cpu"):
    return fixture(35, [(34, 0), (1, 33), (34, 0), (1, 33), (2, 1),
                        (33, 0), (3, 0), (3, 0), (0, 34), (2, 32)],
                   [1, 4, 1, 2, 4, 3, 1, 2, 4, 1],
                   [True, False, True, False, False, True, False, False, False, False],
                   device=device)


@unittest.skipIf(torch is None, "optional torch unavailable")
class LayoutTests(unittest.TestCase):
    def test_reference_traversal_and_parallel_edges(self):
        c = ragged_fixture()
        layout = CheckedTargetMajorLayout.build(c, 35, 4)
        p = layout.private
        self.assertEqual(p.order.tolist(), [0, 2, 5, 6, 7, 4, 9, 1, 3, 8])
        self.assertTrue(exact(p.order.index_select(0, p.inverse), torch.arange(10)))
        self.assertTrue(exact(p.original.index_select(0, p.inverse), c.original))
        live = c.rows >= 0
        self.assertTrue(exact(p.order.index_select(0, p.rows[live].long()), c.rows[live].long()))
        self.assertTrue(exact(p.brows, torch.arange(10, dtype=torch.int32)))
        self.assertEqual(layout.adjacent_target_counts()["private_equal"], 5)
        self.assertEqual(layout.verify_before_gather(c), 10)

    def test_empty_identity_and_nonpower_delay_layouts(self):
        for n, pairs, delay in [(1, [], []), (33, [], []),
                                (3, [(1, 0), (2, 1), (0, 2)], [1, 3, 2])]:
            c = fixture(n, pairs, delay, [False]*len(pairs), depth=3)
            p = CheckedTargetMajorLayout.build(c, n, 3)
            self.assertEqual(p.private.order.tolist(), list(range(len(pairs))))
            self.assertTrue(exact(c.rows, p.private.rows))
            self.assertTrue(exact(c.original, p.private.original))

    def test_canonical_corrupted_before_gather(self):
        changes = [
            ("source", 0, 35), ("target", 0, -1), ("delay", 0, 5),
            ("original", 1, float("nan")), ("row", 0, -2),
            ("row", 1, -2), ("key", 0, -1), ("degree", 0, 999),
            ("ptr", 1, 1), ("bptr", 1, -1), ("brows", 0, 9),
            ("present", 0, False),
        ]
        for field, idx, value in changes:
            with self.subTest(field=field, idx=idx):
                c = ragged_fixture()
                field = "rows" if field == "row" else field
                getattr(c, field)[idx] = value
                with self.assertRaises(ValueError):
                    CheckedTargetMajorLayout.build(c, 35, 4)

    def test_private_guard_and_explicit_map_checks(self):
        for field in Private._fields:
            with self.subTest(field=field):
                c = ragged_fixture()
                layout = CheckedTargetMajorLayout.build(c, 35, 4)
                v = getattr(layout.private, field)
                if v.dtype == torch.bool:
                    v[0] = not bool(v[0])
                elif v.dtype == torch.float32:
                    v[0] = 0.0  # signed-zero corruption of canonical edge zero
                else:
                    v[0] = -2
                with self.assertRaises(ValueError):
                    layout.verify_before_gather(c)
        # Even if both copies of a map are corrupted, ranges/bijection
        # are refused before dynamic gather.
        c = ragged_fixture()
        layout = CheckedTargetMajorLayout.build(c, 35, 4)
        for private in (layout.private, layout.private_guard):
            private.order[0] = 999
        with self.assertRaises(ValueError):
            layout.verify_before_gather(c)
        layout = CheckedTargetMajorLayout.build(c, 35, 4)
        for private in (layout.private, layout.private_guard):
            private.order[0] = private.order[1]
        with self.assertRaises(ValueError):
            layout.verify_before_gather(c)

    def test_changed_canonical_and_shape_before_dynamic_gather(self):
        c = ragged_fixture()
        layout = CheckedTargetMajorLayout.build(c, 35, 4)
        c.original[0] = 0.0  # sign bit differs only
        with self.assertRaises(ValueError):
            layout.verify_before_gather(c)
        c = ragged_fixture()
        layout = CheckedTargetMajorLayout.build(c, 35, 4)
        with self.assertRaises(ValueError):
            layout.verify_before_gather(c._replace(source=c.source.to(torch.int32)))

    def test_conservative_memory_reservation(self):
        self.assertEqual(extra_reserve_bytes(35, 10, 100), 512*1024**2)
        n, e = 65536, 1048576
        worst = worst_extra_reserve_bytes(n, e)
        self.assertGreater(worst, 512*1024**2)
        self.assertEqual(worst, max(512*1024**2,
                                    24*32*e+384*e+192*n+128*1024**2))
        p = dict(allowed=True, host_available_bytes=1000+worst,
                 cuda_free_bytes=2000+worst, host_required_bytes=1000,
                 cuda_required_bytes=2000)
        self.assertTrue(additional_admission(p, n, e, 32*e)["allowed"])
        p["cuda_free_bytes"] -= 1
        self.assertFalse(additional_admission(p, n, e, 32*e)["allowed"])
        with self.assertRaises(ValueError):
            extra_reserve_bytes(n, e, 32*e+1)


class NativeStub:
    # Only for deterministic CPU adapter tests; no CUDA claim.
    __name__ = "connectome_native_cuda_learning_chunk_v1_active"
    calls = 0
    fail = False

    def native_learning_chunk(self, *a):
        self.calls += 1
        ar, w, el, ve = a[7], a[9], a[11], a[26]
        # Use a private field mapped by canonical ID (unique original arrival
        # values) to emit distinct bitwise results, including signed zero.
        ar.copy_(ar.neg())
        w.copy_(w.neg())
        if el.numel():
            el.copy_(el.neg())
        ve.copy_(ve.logical_not())
        if self.fail:
            raise RuntimeError("injected native failure")


@unittest.skipIf(torch is None, "optional torch unavailable")
class AdapterTests(unittest.TestCase):
    def invoke(self, c, adapter, arrival, weights, eligibility, flags, modes):
        z = torch.empty(0)
        adapter.native_learning_chunk(z, z, z, z, z, z, z,
                 arrival, z, weights, z, eligibility, c.original, c.source, c.target,
                 c.delay, c.inhibitory, c.ptr, c.degree, c.key, c.rows, c.present,
                 c.bptr, c.brows, z, z, flags, modes, 0, 1, False, [])

    def test_roundtrip_all_modes_including_signed_zero_and_flags(self):
        for mode in (0, 1, 2):
            c = ragged_fixture()
            layout = CheckedTargetMajorLayout.build(c, 35, 4)
            stub = NativeStub()
            adapter = NativeTargetMajorCall(stub, layout)
            ar = torch.arange(10, dtype=torch.float32).reshape(1, 10)
            w = -torch.arange(10, dtype=torch.float32).reshape(1, 10)
            el = ar.clone() if mode else torch.empty(0, dtype=torch.float32)
            ve = torch.arange(10).remainder(2).bool().contiguous()
            expected = (-ar, -w, -el if mode else el.clone(), ~ve)
            self.invoke(c, adapter, ar, w, el, ve, [mode])
            self.assertEqual(stub.calls, 1)
            for x, y in zip((ar,w,el,ve), expected):
                self.assertTrue(exact(x, y))

    def test_pre_gather_guard_and_native_failure_no_edge_copyback(self):
        c = ragged_fixture()
        layout = CheckedTargetMajorLayout.build(c, 35, 4)
        stub = NativeStub()
        adapter = NativeTargetMajorCall(stub, layout)
        ar = torch.arange(10, dtype=torch.float32).reshape(1, 10)
        w = ar.clone()
        el = ar.clone()
        ve = torch.ones(10, dtype=torch.bool)
        frozen = tuple(x.clone() for x in (ar,w,el,ve))
        stub.fail = True
        with self.assertRaises(RuntimeError):
            self.invoke(c, adapter, ar, w, el, ve, [2])
        self.assertEqual(stub.calls, 1)
        for x,y in zip((ar,w,el,ve), frozen):
            self.assertTrue(exact(x,y))
        layout.private.inverse[0] = -1
        with self.assertRaises(ValueError):
            self.invoke(c, adapter, ar, w, el, ve, [2])
        self.assertEqual(stub.calls, 1)

    def test_overlapping_mutable_storage_and_mode_refused(self):
        c = ragged_fixture()
        layout = CheckedTargetMajorLayout.build(c, 35, 4)
        stub = NativeStub()
        adapter = NativeTargetMajorCall(stub, layout)
        storage = torch.arange(11, dtype=torch.float32)
        ar, w = storage[:10].reshape(1,10), storage[1:].reshape(1,10)
        el = ar.clone()
        ve = torch.ones(10, dtype=torch.bool)
        with self.assertRaises(ValueError):
            self.invoke(c, adapter, ar, w, el, ve, [2])
        with self.assertRaises(ValueError):
            self.invoke(c, adapter, ar.clone(), w.clone(), el, ve, [0,2])
        self.assertEqual(stub.calls, 0)


if __name__ == "__main__":
    unittest.main()
