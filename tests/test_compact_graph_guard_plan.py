"""Small stdlib logical buffers and range/cap arithmetic only."""
import array
import unittest

from evaluation.compact_graph_guard_plan import (
    INT32_MAX,MAX_NEURONS,MAX_EDGES,MAX_TILE,
    endpoint_population_fits_i32,plan_guard_storage,
)


class CompactGraphGuardPlan(unittest.TestCase):
    def test_exact_measured_fabricated_buffers(self):
        pre=array.array("q",[0,0,0,1,0])
        post=array.array("q",[2,2,2,2,1])
        weight=array.array("f",[.25,.25,.5,2.,-0.])
        polarity=array.array("B",[0,0,0,1,0])
        sign=array.array("B",[0,0,0,0,1])
        self.assertEqual((pre.itemsize,weight.itemsize,sign.itemsize),(8,4,1))
        compact_pre=array.array("i",pre)
        compact_post=array.array("i",post)
        self.assertEqual(compact_pre.itemsize,4)
        self.assertEqual(array.array("q",compact_pre).tobytes(),pre.tobytes())
        self.assertEqual(array.array("q",compact_post).tobytes(),post.tobytes())
        old=sum(len(x.tobytes()) for x in (pre,post,weight,polarity,sign))
        new=sum(len(x.tobytes()) for x in (compact_pre,compact_post,weight,polarity,sign))
        canonical=sum(len(x.tobytes()) for x in (pre,post,weight,polarity))
        p=plan_guard_storage(3,3,5,2)
        self.assertEqual((old,new,canonical),(110,70,105))
        self.assertEqual((p["old_guard_bytes"],p["new_guard_bytes"],
                          p["canonical_graph_bytes"]), (old,new,canonical))
        self.assertEqual(p["removed_guard_bytes"],40)
        self.assertEqual(p["max_single_int64_widen_tile_logical_bytes"],16)

    def test_exact_signed_int32_population_bound(self):
        self.assertTrue(endpoint_population_fits_i32(INT32_MAX+1))
        self.assertFalse(endpoint_population_fits_i32(INT32_MAX+2))
        for x in (0,-1,True,1.0):
            self.assertFalse(endpoint_population_fits_i32(x))
        values=array.array("q",[0,INT32_MAX])
        self.assertEqual(array.array("q",array.array("i",values)).tobytes(),values.tobytes())
        # An out-of-range value would not be safely representable.
        with self.assertRaises(OverflowError):
            array.array("i",[INT32_MAX+1])

    def test_small_independent_caps_and_empty(self):
        d=plan_guard_storage(3,3,0,2)
        self.assertEqual(d["old_guard_bytes"],0)
        self.assertEqual(d["new_guard_bytes"],0)
        self.assertEqual(d["max_single_int64_widen_tile_logical_bytes"],0)
        for args in ((0,1,0,1),(MAX_NEURONS+1,1,1,1),(1,1,MAX_EDGES+1,1),
                     (3,3,1,MAX_TILE+1),(3,3,-1,1),(3,3,1,True)):
            with self.subTest(args=args),self.assertRaises(ValueError):
                plan_guard_storage(*args)


if __name__=="__main__":
    unittest.main()
