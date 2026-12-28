import array
import unittest

from evaluation.compact_active_learning_group_plan import (
    plan_group_storage, MAX_NEURONS, MAX_EDGES, MAX_GROUP_LAYOUT_BYTES,
)


class CompactActiveLearningGroupPlan(unittest.TestCase):
    def test_fixture_logical_bytes_measured_independent_stdlib_buffers(self):
        # Fabricated logical fields only; not Torch storage or allocator proof.
        group_rows=[2,1,1,1]
        n=3
        old=[]; new=[]
        for m in group_rows:
            row=array.array("q",[0]*m); pre=array.array("q",[0]*m)
            post=array.array("q",[0]*m); weight=array.array("f",[0.]*m)
            order=array.array("q",[0]*m); ptr=array.array("q",[0]*(n+1))
            self.assertEqual(row.itemsize,8)
            self.assertEqual(weight.itemsize,4)
            old.extend((row,pre,post,weight,order,ptr))
            new.extend((row,post,order,ptr))
        before=sum(len(t.tobytes()) for t in old)
        after=sum(len(t.tobytes()) for t in new)
        p=plan_group_storage(n,sum(group_rows),len(group_rows))
        self.assertEqual((before,after,before-after),(308,248,60))
        self.assertEqual((p["old_group_storage_bytes"],p["new_group_storage_bytes"],
                          p["removed_group_storage_bytes"]),(before,after,before-after))

    def test_empty_exact_and_strict_probe_bounds(self):
        p=plan_group_storage(3,0,0)
        self.assertEqual(p["old_group_storage_bytes"],0)
        self.assertEqual(p["new_group_storage_bytes"],0)
        for v in ((0,0,0),(True,1,1),(3,1,0),(3,0,1),(3,1,2),
                  (MAX_NEURONS+1,1,1),(3,MAX_EDGES+1,1),(MAX_NEURONS,MAX_EDGES,MAX_EDGES)):
            with self.subTest(args=v),self.assertRaises(ValueError):
                plan_group_storage(*v)

    def test_field_formula_and_reservation(self):
        p=plan_group_storage(32,512,8)
        self.assertEqual(p["pre_copy_bytes"],4096)
        self.assertEqual(p["fixed_weight_copy_bytes"],2048)
        self.assertEqual(p["removed_group_storage_bytes"],6144)
        self.assertLess(p["old_group_storage_bytes"],MAX_GROUP_LAYOUT_BYTES)
        # Same row/post/order/pointer bytes; no other imagined reduction.
        self.assertEqual(p["new_group_storage_bytes"],sum(p[k] for k in (
            "row_ids_bytes","post_copy_bytes","outgoing_order_bytes","outgoing_ptr_bytes")))


if __name__=="__main__":
    unittest.main()
