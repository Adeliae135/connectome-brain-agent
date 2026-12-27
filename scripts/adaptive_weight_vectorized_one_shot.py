"""Bounded one-shot control for the frozen vectorized weight experiment."""
import argparse
from hashlib import sha1
import json
from pathlib import Path
import platform
import numpy as np

from scripts import adaptive_weight_materialize_vectorized as v
from scripts import adaptive_checkpoint_boundary_probe as boundary
from evaluation import adaptive_exact_field_storage as adaptive

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    ns=p.parse_args()
    v.verify_source_blobs()
    raw=(v.ROOT/"scripts/adaptive_weight_materialize_vectorized.py").read_bytes()
    if sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!="c9883f52c7a265ad39274f614abc4504ea0485a3":
        raise RuntimeError("candidate source drift")
    if ns.output.exists():raise FileExistsError("refuse evidence overwrite")
    ns.output.parent.mkdir(parents=True,exist_ok=True)
    cases=[]
    for n,k in ((1024,4),(2048,8)):
        for ratio in (.01,.8):
            slots=n*k;count=int(slots*ratio)
            mode=adaptive.SPARSE if ratio<.5 else adaptive.DENSE
            weight,binding,_,_,_=v._fixture(n,k,count,mode)
            # Identical already-canonical input and exact graph binding.
            # Each timed call now creates its own resident field; candidate
            # must also freeze and prove its canonical-origin snapshot.
            def base():
                context,_=boundary.fixture_field(weight,binding,7,mode,page_neurons=256)
                return boundary.materialize_canonical(context,binding,7)[0]
            def candidate():
                _,frame,_=v.prepare_from_canonical(weight,binding,7,mode,page_neurons=256)
                return v.fast_materialize_canonical(frame,binding,7)[0]
            result=v.paired_measure(base,candidate,weight.tobytes())
            cases.append(dict(neurons=n,fanout=k,slots=slots,changed_count=count,
                              changed_ratio=count/slots,resident_mode="sparse" if mode==adaptive.SPARSE else "dense",
                              one_shot_prepare_and_materialize=result))
            print(slots,ratio,result["median_time_ratio"],result["faster_pairs"],flush=True)
    report=dict(kind="adaptive_vectorized_one_shot_control_cpu_v1",
                candidate_blob="c9883f52c7a265ad39274f614abc4504ea0485a3",
                environment=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform()),
                scope="one-shot canonical-origin field creation plus materialization, full original validations; not engine checkpoint or hardware speed",
                actual_engine=False,actual_gpu=False,default_change=False,cases=cases)
    ns.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main()
