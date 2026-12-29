"""Fabricated receipt only; no circuit execution."""
import copy
import hashlib
import json
import unittest
from pathlib import Path
from evaluation import prepared_delay_max_cache_chunk_plan as p
from evaluation import prepared_delay_max_cache_chunk_receipt as r

def h(x): return hashlib.sha256(str(x).encode()).hexdigest()
def fixture():
    rows=[]
    for i,(reg,c) in enumerate(p.ROWS):
        boundary={str(k):h((reg,k)) for k in p.boundaries(c)}
        pins={k:h(k) for k in ("configuration_fingerprint","full_reward_sha256","timed_reward_sha256")}
        pins.update({k:h((reg,k)) for k in ("start_checkpoint_sha256","full_stimulus_sha256","timed_stimulus_sha256")})
        act={"emitted_spikes":100 if reg=="stress" else 20,"changed_edges":11,"arrival_nonzero":12,
             "post_nonzero":13,"eligibility_nonzero":14,"incoming_max":12,"budget_nS":3.0,
             "reward_indices":p.REWARD_POS,"reward_values":p.REWARD_VAL}
        diag={a:{"scans":[6 if j==0 else 0]*(p.H//c),"hits":[0 if j==0 else 6]*(p.H//c),
                 "maxima":[4]*(6*p.H//c),"entries":6*p.H//c*p.E if j==0 else 0,
                 "boundary_hashes":boundary,"graph_unchanged":True} for j,a in enumerate(p.ARMS)}
        timing={}
        for phase in p.PHASES:
            t={"warmup_order":p.order(i,phase,p.W),"retained_order":p.order(i,phase,p.R)}
            for block,n in (("warmups",p.W),("retained",p.R)):
                t[block]={}
                for j,a in enumerate(p.ARMS):
                    if phase=="warmed":t[block][a]=[{"stream_ns":1000-j,"total_ns":1000-j} for _ in range(n)]
                    else:t[block][a]=[{"prep_ns":100,"restore_ns":200,"stream_ns":1000-j,"total_ns":1300-j} for _ in range(n)]
            t["distribution"]=p.distribution(*[[x["total_ns"] for x in t["retained"][a]] for a in p.ARMS])
            timing[phase]=t
        rows.append({"regime":reg,"chunk":c,"steps":p.row_steps(),"input_pins":pins,"graph_digest":h("graph"),
                     "storage":{a:dict(p.STORAGE) for a in p.ARMS},"parity":{"full_exact":True,
                     "reference_tolerances":True,"cross_restore":True,"inhibitory_unchanged":True,
                     "every_sample_final_and_start_checkpoint_exact":True,"boundary_hashes":boundary,"activity":act,
                     "spikes_compared":p.N*p.H,"analogs_compared":4*p.N*p.H},
                     "diagnostics":diag,"phase_order":p.phase_order(i),"timing":timing})
    return {"schema":p.SCHEMA,"status":"completed","source_main":p.MAIN,"source_pins":p.PINS,
            "new_hashes":{name:h(name) for name in p.NEW_FILES},"environment_lock_sha256":p.ENV_LOCK,
            "runtime":{"python":"3.12.16","torch":"2.16.0+cpu","numpy":"2.6.0","system":"Linux",
                       "release":"synthetic","machine":"x86_64","processor":"synthetic","cpu_threads":1,
                       "torch_interop_threads":4,"device":"cpu","dtype":"float32","cuda_build":None,"hip_build":None},
            "configuration":r.configuration(),"elapsed_ns":10**8,"peak_rss_bytes":32*1024**2,"rows":rows}

class ReceiptTest(unittest.TestCase):
    def setUp(self):
        self.d=copy.deepcopy(fixture());self.expected=copy.deepcopy(self.d["new_hashes"])
    def validate(self,d=None):
        return r.validate(json.dumps(self.d if d is None else d,allow_nan=False).encode(),self.expected)
    def fail(self,fn):
        fn(self.d)
        with self.assertRaises((AssertionError,ValueError,TypeError)):self.validate()
    def test_valid(self):
        self.assertEqual(self.validate()["status"],"completed")
    def test_scope(self):
        self.assertEqual(p.row_steps()*4,p.TOTAL)
        self.assertEqual(p.boundaries(8),[16,24,32,40,48,56,64,72])
        self.assertEqual(p.boundaries(32),[40,72])
        self.assertEqual(p.STORAGE["four_category_subtotal"],1679364)
        for c in (True,0,4,16,64,"8",None):
            with self.assertRaises(ValueError):p.boundaries(c)
    def test_missing_row(self):self.fail(lambda d:d["rows"].pop())
    def test_duplicate_row(self):self.fail(lambda d:d["rows"].__setitem__(2,d["rows"][0]))
    def test_bool_integer(self):self.fail(lambda d:d["runtime"].__setitem__("cpu_threads",True))
    def test_phase_sum(self):self.fail(lambda d:d["rows"][0]["timing"]["fresh"]["retained"][p.ARMS[0]][0].__setitem__("total_ns",999))
    def test_warmup_dist(self):self.fail(lambda d:d["rows"][0]["timing"]["warmed"]["distribution"].__setitem__("candidate_wins",0))
    def test_boundary(self):
        def change(d):
            row=d["rows"][2];row["parity"]["boundary_hashes"]["40"]=h("bad")
            for a in p.ARMS:row["diagnostics"][a]["boundary_hashes"]["40"]=h("bad")
        self.fail(change)
    def test_diag(self):self.fail(lambda d:d["rows"][0]["diagnostics"][p.ARMS[0]]["scans"].__setitem__(0,5))
    def test_storage(self):self.fail(lambda d:d["rows"][0]["storage"][p.ARMS[0]].__setitem__("canonical_graph",0))
    def test_resource(self):self.fail(lambda d:d.__setitem__("peak_rss_bytes",p.MAX_RSS+1))
    def test_reward(self):self.fail(lambda d:d["rows"][0]["parity"]["activity"]["reward_values"].__setitem__(0,1))
    def test_source(self):self.fail(lambda d:d["source_pins"].pop(next(iter(d["source_pins"]))))
    def test_order(self):self.fail(lambda d:d["rows"][0]["phase_order"].reverse())
    def test_duplicate_json(self):
        raw=json.dumps(self.d).encode()
        with self.assertRaises((AssertionError,ValueError)):r.validate(b'{"schema":"x",'+raw[1:],self.expected)
    def test_zero_timing(self):self.fail(lambda d:d["rows"][0]["timing"]["warmed"]["warmups"][p.ARMS[0]][0].__setitem__("stream_ns",0))
    def test_regime_contrast(self):
        def update(d):
            for i in (1,3):d["rows"][i]["parity"]["activity"]["emitted_spikes"]=100
        self.fail(update)
    def test_wrong_steps(self):self.fail(lambda d:d["configuration"].__setitem__("horizon",16))

if __name__=="__main__":unittest.main()
