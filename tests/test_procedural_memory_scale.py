import itertools
import math
import unittest

from evaluation.procedural_memory_scale import (
    HEADER,TEMPLATE,CHECKPOINT_HEADER_BYTES,Spec,width,template_table,layouts,
    hit_probability,page_expectation,page_report,procedural_row,reverse_row,
    pack_overlay,tiny_fixture,count_from_ratio,LRU,circular_union_length,page_sensitivity,
)


class ExactMemory(unittest.TestCase):
    def test_field_width_breakpoints_and_checkpoint_bytes(self):
        self.assertEqual((HEADER.size,TEMPLATE.size,CHECKPOINT_HEADER_BYTES),(64,16,128))
        self.assertEqual(width(2**32-1),4)
        self.assertEqual(width(2**32),8)
        s=Spec(100_000_000,16)
        a=100_000;m=p=16_000_000
        r=layouts(s,a,m,p)
        self.assertEqual(r["widths"]["stable_edge_id"],4)
        self.assertEqual(r["widths"]["csr_offset"],4)
        self.assertEqual(r["fixed_fields"]["neuron_dynamic"],64)
        self.assertEqual(r["representations"]["csr_fixed"]["static_graph_bytes"],16_400_000_068)
        self.assertEqual(r["representations"]["procedural_fixed"]["static_graph_bytes"],320)
        self.assertEqual(r["representations"]["procedural_fixed"]["resident_total_bytes"],7_200_000_320)
        dirs=2*(s.pages+1)*4
        self.assertEqual(r["overlay_breakdown"]["changed_records"],128_000_000)
        self.assertEqual(r["overlay_breakdown"]["plastic_records"],320_000_000)
        self.assertEqual(r["representations"]["procedural_sparse_learning_proposed"]["learning_bytes"],448_000_000+dirs)
        self.assertEqual(r["representations"]["procedural_dense_learning"]["learning_bytes"],12*s.e)
        cp=r["representations"]["procedural_sparse_learning_proposed"]
        self.assertEqual(cp["checkpoint_reference_graph_bytes"],128+s.n*64+a*4+448_000_000+dirs)
        self.assertEqual(cp["checkpoint_self_contained_bytes"],cp["checkpoint_reference_graph_bytes"]+320)
        wide=layouts(Spec(100_000_000,64),a,0,0)
        self.assertEqual(wide["widths"]["neuron_id"],4)
        self.assertEqual(wide["widths"]["stable_edge_id"],8)
        self.assertEqual(wide["widths"]["csr_offset"],8)
        self.assertEqual(wide["fixed_fields"]["plastic_record"],24)
        edge_boundary=layouts(Spec(67_108_864,64),0,0,0)
        self.assertEqual(edge_boundary["edges"],2**32)
        self.assertEqual(edge_boundary["widths"]["stable_edge_id"],4)
        self.assertEqual(edge_boundary["widths"]["csr_offset"],8)

    def test_changed_weight_and_trace_occupancies_independent(self):
        s=Spec(10_000_000,16)
        a=layouts(s,10000,1000,0)
        b=layouts(s,10000,1000,5000)
        self.assertEqual(a["overlay_breakdown"]["changed_records"],b["overlay_breakdown"]["changed_records"])
        self.assertEqual(b["overlay_breakdown"]["plastic_records"]-a["overlay_breakdown"]["plastic_records"],5000*20)
        self.assertEqual(a["representations"]["csr_dense_learning"]["learning_bytes"],b["representations"]["csr_dense_learning"]["learning_bytes"])
        self.assertEqual(count_from_ratio(1001,"0.01"),10)
        with self.assertRaises(ValueError):
            layouts(s,100,1,1,capacity=99)
        with self.assertRaises(ValueError): Spec(100_000_001,16)
        with self.assertRaises(ValueError): tiny_fixture(4097,16)

    def test_overlay_unique_sorted_ids_and_directory_width(self):
        s=Spec(37,4,page=8)
        valid=[(0,0.25),(31,0.5),(32,0.75),(147,1.0)]
        d,p,idx=pack_overlay(s,valid)
        self.assertEqual(idx,[0,2,3,3,3,4])
        self.assertEqual(len(d),(s.pages+1)*4)
        self.assertEqual(len(p),len(valid)*8)
        for bad in ([(0,0.0),(0,1.0)],[(2,1.0),(1,1.0)],[(148,1.0)],[(-1,1.0)]):
            with self.assertRaises(ValueError):pack_overlay(s,bad)


class Occupancy(unittest.TestCase):
    def test_hit_probability_exhaustive_small(self):
        for n in range(2,10):
            for a in range(n+1):
                combinations=list(itertools.combinations(range(n),a))
                for m in range(n+1):
                    actual=sum(any(x<m for x in c) for c in combinations)/len(combinations)
                    self.assertAlmostEqual(actual,hit_probability(n,a,m),places=13)

    def test_circular_union_and_expected_page_bytes_against_bruteforce(self):
        s=Spec(11,3,page=4,seed=123)
        templates=template_table(s)
        shifts=[t[0] for t in templates]
        a=3;m=6;p=9
        report=page_report(s,a,m,p,warm_hit=0.5)
        shiftset=[0]+shifts
        for length in range(1,s.n+1):
            actual={((x-shift)%s.n) for x in range(length) for shift in shiftset}
            self.assertEqual(circular_union_length(s.n,length,shiftset),len(actual))
        A=list(itertools.combinations(range(s.n),a))
        totals=dict(source=0,target=0,dynamic=0,edge=0,csr=0,neurons=0,weight=0,plastic=0,distinct=0)
        for active in A:
            source={src//s.page for src in active}
            outgoing=[r for src in active for r in procedural_row(s,templates,src)]
            incoming={x[0] for dst in active for x in reverse_row(s,templates,dst)}
            target={r[1]//s.page for r in outgoing}
            dyn=source|target
            edge=source|{(eid//s.fanout)//s.page for eid in incoming}
            totals["source"]+=len(source);totals["target"]+=len(target);totals["dynamic"]+=len(dyn);totals["edge"]+=len(edge)
            totals["distinct"]+=len(incoming|{r[0] for r in outgoing})
            for page in source:
                rows=min(s.page,s.n-page*s.page)
                totals["csr"]+=rows*(s.fanout*10+4)+4
            for page in dyn:totals["neurons"]+=min(s.page,s.n-page*s.page)*s.state_per_neuron
            for page in edge:
                start=page*s.page;end=min(s.n,start+s.page)
                totals["weight"]+=(m*end//s.n-m*start//s.n)*8
                totals["plastic"]+=(p*end//s.n-p*start//s.n)*20
        for k,observed in (("source","source_pages"),("target","target_pages"),("dynamic","dynamic_union_pages"),("edge","source_or_reverse_event_pages")):
            self.assertAlmostEqual(totals[k]/len(A),report[observed]["expected_pages"],places=12)
        for k,observed in (("csr","csr_fixed_graph"),("neurons","neuron_state_if_lazy"),("weight","sparse_changed_pages"),("plastic","sparse_plastic_pages")):
            self.assertAlmostEqual(totals[k]/len(A),report["logical_cold_read_bytes"][observed],places=11)
        self.assertAlmostEqual(totals["distinct"]/len(A),report["edge_work"]["expected_distinct_incident_edges"],places=12)

    def test_page_sensitivity_tiny_tiles_reduce_overfetch_but_increase_index(self):
        rows={ (r["page_neurons"],r["activity"]):r for r in page_sensitivity()}
        self.assertEqual(len(rows),12)
        fine=rows[32,"0.0001"];coarse=rows[4096,"0.0001"]
        self.assertGreater(fine["sparse_directory_bytes"],coarse["sparse_directory_bytes"])
        self.assertLess(fine["logical_cold_read_bytes"],coarse["logical_cold_read_bytes"])
        self.assertGreater(coarse["ideal_cold_read_GiB_per_second_at_5000_steps"],
                           coarse["ideal_warm_read_GiB_per_second_at_5000_steps_and_90pct_hit"])

    def test_zero_full_activity_and_tail_pages(self):
        s=Spec(257,16,page=32)
        p=page_report(s,0,100,100)
        self.assertEqual(p["source_pages"]["expected_pages"],0)
        p=page_report(s,s.n,100,100)
        self.assertEqual(p["source_pages"]["expected_pages"],s.pages)
        self.assertEqual(p["dynamic_union_pages"]["expected_pages"],s.pages)
        self.assertEqual(p["logical_cold_read_bytes"]["neuron_state_if_lazy"],s.n*s.state_per_neuron)
        self.assertEqual(p["edge_work"]["expected_distinct_incident_edges"],s.e)


class SyntheticExecution(unittest.TestCase):
    def test_tiny_fixture_exact_events_pending_ring_and_checkpoint(self):
        for n,k in ((257,16),(71,8),(129,32)):
            r=tiny_fixture(n,k)
            self.assertTrue(r["exact_immutable_layout_and_event_parity"])
            self.assertTrue(r["exact_pending_ring_fp32_parity"])
            self.assertEqual(r["edges"],n*k)
            self.assertEqual(len(r["traces"]),5)
            self.assertEqual(r["traces"][0]["events"],8*k)
            self.assertEqual(r["traces"][0]["pending_ring_sha256"],r["traces"][1]["pending_ring_sha256"])
            for mode in ("csr","state","overlay"):
                self.assertEqual(r["traces"][1]["full_cache"][mode]["misses"],0)
                self.assertEqual(r["traces"][1]["full_cache"][mode]["logical_bytes"],0)

    def test_template_repeatability_nonself_unique_and_inverse(self):
        for n,k in ((9,8),(33,16),(101,64)):
            s=Spec(n,k)
            t=template_table(s)
            self.assertEqual(t,template_table(s))
            for src in range(n):
                row=list(procedural_row(s,t,src))
                self.assertEqual(len(row),k)
                self.assertEqual(len({x[1] for x in row}),k)
                self.assertNotIn(src,{x[1] for x in row})
                for eid,dst,w,d,inh in row:
                    self.assertIn((eid,src,w,d,inh),list(reverse_row(s,t,dst)))

    def test_cache_transfer_counts_not_just_hit_rates(self):
        q=LRU(2)
        pay=lambda p:p+10
        self.assertEqual(q.access([0,1],pay),dict(hits=0,misses=2,logical_bytes=21))
        self.assertEqual(q.access([1,2,2],pay),dict(hits=1,misses=1,logical_bytes=12))
        self.assertEqual(q.access([0,2],pay),dict(hits=1,misses=1,logical_bytes=10))


if __name__=="__main__":unittest.main()
