"""Fabricated domain and explicit allocation-request arithmetic only."""
import unittest
from evaluation.compact_graph_guard_scratch_plan import plan_reused_widen_requests


class CompactGraphGuardScratchPlan(unittest.TestCase):
    def test_zero_and_small_keep_exact_original_counts(self):
        for e,tile,expected in ((0,1,0),(1,1,1),(5,2,3),(4095,4096,1),(4096,2,2048)):
            with self.subTest(edges=e,tile=tile):
                p=plan_reused_widen_requests(e,tile)
                self.assertEqual(p["old_explicit_widen_requests"],expected)
                self.assertEqual(p["prospective_explicit_scratch_requests"],expected)
                self.assertEqual(p["retained_extra_backing_bytes"],0)

    def test_multi_tile_counts_not_traffic_or_measurement(self):
        for e,tile,old in ((4097,4096,2),(16384,4096,4),(4097,1,4097),(4097,2,2049),(65536,4096,16)):
            with self.subTest(edges=e,tile=tile):
                p=plan_reused_widen_requests(e,tile)
                self.assertEqual(p["old_explicit_widen_requests"],old)
                self.assertEqual(p["prospective_explicit_scratch_requests"],1)
                self.assertEqual(p["logical_widen_payload_bytes"],8*e)
                self.assertEqual(p["max_explicit_local_widen_bytes"],8*min(e,tile))
                self.assertEqual(p["retained_extra_backing_bytes"],0)
        p=plan_reused_widen_requests(16384,4096)
        # Two endpoints per guard, two guard calls/chunk, two chunks:
        # 32 -> 8 explicitly requested backing temporaries. Logical writes
        # stay 1,048,576 bytes; not physical traffic or allocator behavior.
        self.assertEqual((8*p["old_explicit_widen_requests"],8*p["prospective_explicit_scratch_requests"],
                          8*p["logical_widen_payload_bytes"]),(32,8,1048576))

    def test_original_caps_cannot_expand(self):
        for args in ((-1,1),(65537,4096),(1,0),(1,4097),(True,1),(1,False)):
            with self.subTest(args=args),self.assertRaises(ValueError):
                plan_reused_widen_requests(*args)


if __name__=="__main__":
    unittest.main()
