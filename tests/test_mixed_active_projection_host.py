"""Host-only input, branch cardinality and canonical-order proof, not timings."""
import unittest
from pathlib import Path
import numpy as np
from scripts import mixed_active_projection_workloads as w
from scripts import mixed_active_projection_prereg as p


def select_proxy(pre,active):
    # NumPy host equivalent arithmetic (not actual Torch execution).
    order=np.argsort(pre,kind="stable")
    counts=np.bincount(pre,minlength=len(active))
    ptr=np.concatenate(([0],np.cumsum(counts)))
    ids=np.flatnonzero(active)
    starts=ptr[ids]
    lengths=ptr[ids+1]-starts
    total=int(lengths.sum())
    route=w.logical_route(len(ids),total,len(pre))
    if route=="none":return order[:0],route,total
    if route=="mask":return np.flatnonzero(active[pre]),route,total
    owners=np.repeat(np.arange(len(ids)),lengths)
    offsets=np.arange(total)-(lengths.cumsum()-lengths)[owners]
    return np.sort(order[starts[owners]+offsets]),route,total


class MixedActiveHost(unittest.TestCase):
    def test_frozen_inputs_and_development_receipts(self):
        r=p.load(verify_runtime=False)
        self.assertEqual(len(r["development_receipts"]),9)
        for profile in r["workloads"]:
            self.assertEqual(profile["degree_histogram"],{"9":768,"10":128,"64":128})
            self.assertEqual(profile["intra_cluster_edge_count"],12288)
        for rule,regime,want in (("fixed","sparse",0),("competitive","sparse",0),
                ("fixed","stress",8),("competitive","stress",7)):
            self.assertEqual(sum(y["qualified"] for x in r["development_receipts"] for y in x["rows"]
                        if (y["rule"],y["regime"])==(rule,regime)),want)

    def test_equal_source_count_and_boundaries(self):
        # 16*total == edge count uses mask, one fewer edge uses CSR.
        pre=np.array([0]*7+[1]*8+[2]*113,dtype=np.int64)
        rng=np.random.default_rng(7841);pre=pre[rng.permutation(len(pre))]
        for source,want in ((0,"csr"),(1,"mask"),(2,"mask"),(3,"none")):
            active=np.arange(4)==source
            rows,route,count=select_proxy(pre,active)
            self.assertEqual(route,want)
            self.assertEqual(count,len(rows))
            np.testing.assert_array_equal(rows,np.flatnonzero(active[pre]))

    def test_canonical_selection_random_and_frozen(self):
        rng=np.random.Generator(np.random.PCG64(530918))
        visited=set();checks=0
        for _ in range(160):
            n=int(rng.integers(4,65));e=int(rng.integers(0,385))
            pre=rng.integers(0,n,e,dtype=np.int64)
            for density in (0.,.025,.125,.5,1.):
                active=rng.random(n)<density
                rows,route,count=select_proxy(pre,active)
                np.testing.assert_array_equal(rows,np.flatnonzero(active[pre]))
                self.assertEqual(len(rows),count)
                visited.add(route);checks+=1
        for name in w.PROFILES:
            x=w.inputs(name)
            for row in (x["drive"][:,0,:]>50.):
                rows,route,count=select_proxy(x["pre"],row)
                self.assertEqual(len(rows),count)
                np.testing.assert_array_equal(rows,np.flatnonzero(row[x["pre"]]))
                visited.add(route);checks+=1
        self.assertEqual(visited,{"none","csr","mask"})
        self.assertEqual(checks,864)

    def test_frozen_gate_arithmetic_and_incomplete(self):
        # Artificial numbers check only exact gate arithmetic. They are not
        # timing outcomes and must never appear in a speed receipt.
        def sample(a,b,c):
            return {"csr_ms":a,"mask_ms":b,"mixed_ms":c,"actual_bitwise_parity":True}
        self.assertFalse(p.timing_gate("mixed_hub_cold",[sample(2.,2.,1.)]*4)["qualified"])
        self.assertTrue(p.timing_gate("mixed_hub_cold",[sample(1.05,1.05,1.)]*5)["qualified"])
        self.assertFalse(p.timing_gate("mixed_hub_cold",[sample(1.10,1.049,1.)]*5)["qualified"])
        self.assertFalse(p.timing_gate("mixed_burst_quiet",[sample(1.1,1.1,1.)]*3+[sample(.9,1.1,1.)]*2)["qualified"])
        self.assertTrue(p.timing_gate("sparse_control",[sample(.95,.4,1.)]*5)["qualified"])
        self.assertTrue(p.timing_gate("stress_control",[sample(.4,.95,1.)]*5)["qualified"])
        self.assertFalse(p.timing_gate("stress_control",[sample(1.1,.949,1.)]*5)["qualified"])
        with self.assertRaisesRegex(ValueError,"invalid triplet"):
            p.timing_gate("sparse_control",[sample(1.,float("nan"),1.)]*5)

    def test_raw_ordered_float32_and_signed_zero_host(self):
        rng=np.random.Generator(np.random.PCG64(79322));checks=0
        for _ in range(60):
            n=12;e=96
            pre=rng.integers(0,n,e,dtype=np.int64);post=rng.integers(0,n,e,dtype=np.int64)
            groups=rng.choice(np.array([0,2,3]),e) # globally absent group 1
            weights=rng.choice(np.array([0.,-0.,1.,2.**-24,.125,.75],dtype=np.float32),e)
            for density in (0.,.02,.125,.5,1.):
                active=rng.random(n)<density
                selected,_,_=select_proxy(pre,active)
                a=np.full((4,n),-0.,dtype=np.float32);b=a.copy()
                flat1=np.zeros_like(a);flat2=np.zeros_like(b)
                for i in range(e):
                    if active[pre[i]]:flat1[groups[i],post[i]]+=weights[i]
                for i in selected:flat2[groups[i],post[i]]+=weights[i]
                for g in (0,2,3):
                    a[g]+=flat1[g];b[g]+=flat2[g]
                np.testing.assert_array_equal(a.view(np.uint32),b.view(np.uint32))
                self.assertTrue(np.signbit(b[1]).all())
                checks+=1
        self.assertEqual(checks,300)
