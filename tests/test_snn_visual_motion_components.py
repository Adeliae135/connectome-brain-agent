"""One independent, small LIF/STDP/readout API fixture, never a benchmark run."""

import importlib.util
import unittest

from evaluation import snn_visual_motion_transfer as ev


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "Torch not installed")
class NeuralComponentFixtures(unittest.TestCase):
    def test_local_weight_and_checkpoint_contract(self):
        import torch
        # Three-pixel motif (not one of the registered five-pixel families).
        x = ev.render(((0,0),(1,0),(1,1)), (2,2), 0)
        with torch.no_grad():
            a = ev.SparseSNN(torch, 411)
            b = ev.SparseSNN(torch, 411)
            self.assertEqual(ev.tensor_digest(a.w),ev.tensor_digest(b.w))
            initial = b.w.clone()
            s, d, post, n, k = a.forward(x)
            self.assertEqual(tuple(s.shape),(24,))
            self.assertEqual(tuple(d.shape),(24,))
            self.assertEqual(tuple(post.shape),(12,24))
            self.assertLessEqual(k,6)
            self.assertTrue(bool((s<=d).all()))
            self.assertGreaterEqual(n,int(post.sum()))
            bs, bd, bp, bn, bk = b.forward(x)
            self.assertTrue(torch.equal(s,bs) and torch.equal(d,bd) and torch.equal(post,bp))
            self.assertEqual((n,k),(bn,bk))
            self.assertTrue(bool(post.any()), "fixture should produce a genuine selected spike")
            self.assertEqual(a.presentation(x, True),b.presentation(x, False))
            self.assertEqual(ev.tensor_digest(initial),ev.tensor_digest(b.w))
            self.assertTrue(bool(torch.isfinite(a.w).all()))
            self.assertTrue(bool(((a.w >= 0) & (a.w <= 1)).all()))
            torch.testing.assert_close(a.w.sum(dim=1), torch.full((24,),6.0,dtype=torch.float64),
                                       rtol=0,atol=1e-12)
            self.assertNotEqual(ev.tensor_digest(initial),ev.tensor_digest(a.w))
            read = ev.Readout(torch,24)
            read.observe(s,0)
            read.solve()
            seal = read.fingerprint()
            read.predict(s)
            self.assertEqual(seal,read.fingerprint())
            self.assertIsNone(read.predict(torch.zeros_like(s)))


if __name__ == "__main__":
    unittest.main()
