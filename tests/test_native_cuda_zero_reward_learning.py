"""Host-equivalent exact CUDA zero-reward proof and optional real-CUDA regression."""
import ast
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from evaluation.native_cuda_zero_reward_learning_builder import (
    assert_candidate_sources, build_kwargs, BASE_NAME, CANDIDATE_NAME,
)
from evaluation.native_cuda_zero_reward_edge import zero_reward_edge_source


def assembled_baseline():
    root=Path(__file__).resolve().parents[1]/"evaluation"
    assert_candidate_sources(root)
    ns={"os":os}
    def constants(file,names):
        for node in ast.parse(file.read_text()).body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in node.targets):
                exec(compile(ast.Module(body=[node],type_ignores=[]),"source-audit","exec"),ns)
    constants(root/"native_incoming_circuit.py",{"COMMON"})
    constants(root/"native_cuda_dynamic_projection.py",{"CUDA_SOURCE","SIGNATURE"})
    ns["PROJECTION_SOURCE"]=ns["CUDA_SOURCE"]
    for node in ast.parse((root/"native_cuda_learning_chunk.py").read_text()).body:
        if isinstance(node,ast.FunctionDef) and node.name in {"projection_kernel","native_neural_math","inactive_projection_source","build_chunk"}:
            node.decorator_list=[]
            if node.name=="build_chunk":
                node.body=[i for i in node.body if not (isinstance(i,ast.ImportFrom) and i.module=="torch.utils.cpp_extension")]
            exec(compile(ast.Module(body=[node],type_ignores=[]),"builder-audit","exec"),ns)
    constants(root/"native_cuda_learning_chunk.py",{"CUDA_SOURCE","SIGNATURE"})
    received={}
    def load_inline(**kwargs):received.update(kwargs)
    ns["load_inline"]=load_inline
    ns["build_chunk"](skip_inactive_projection=True)
    return received,build_kwargs(SimpleNamespace(**ns))


def edge_kernel(source,name,specialized=False):
    kernel="update_edge_zero_reward" if specialized else "update_edge"
    i=source.index("__global__ void "+kernel+"(")
    j=source.index("\n}",i)+2
    return source[i:j].replace("__global__ ","").replace(kernel+"(",name+"(")


def extract(source,anchor,end):
    i=source.index(anchor);j=source.index(end,i)+len(end)
    return source[i:j]


PRE=r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <vector>
#include <limits>
using std::isfinite;
struct Dim { unsigned x; };
Dim blockIdx,blockDim,threadIdx;
"""

MAIN=r"""
int main(){
    std::mt19937 rng(9217);
    long long edge_cases=0,bits=0,rejected=0;
    const int depths[]={1,2,3,4,7,16,33,97,1024};
    const float rewards[]={-1.f, -0.f, 0.f, .5f, 1.f};
    blockDim.x=128;
    for(int trial=0;trial<1200;++trial){
        int64_t n=1+rng()%31,e=1+rng()%96,d=depths[trial%9],t=rng()%12,start=rng()%d;
        int mode=1;
        NeuralShape shape={n,d,t+1,1,start,e};
        LearningConstants c={.98f,.92f,.77f,.03125f,.025f,.015625f,0.f,4.f,7.f,1e-4f};
        std::unique_ptr<bool[]> sp(new bool[(t+1)*n]),hist(new bool[n*d]),inh(new bool[e]),va(new bool[e]),vb(new bool[e]);
        for(int64_t j=0;j<(t+1)*n;++j)sp[j]=rng()%2;
        for(int64_t j=0;j<n*d;++j)hist[j]=rng()%2;
        std::vector<int64_t> src(e),dst(e),delay(e);
        std::vector<float> arr(e),post(n),w(e),elig(e),original(e),reward(t+1);
        for(int64_t i=0;i<n;++i)post[i]=rng()%7==0?-0.f:float(rng()%8192)/512.f;
        for(auto& v:reward)v=rewards[rng()%5];
        for(int64_t j=0;j<e;++j){
            src[j]=rng()%n;dst[j]=rng()%n;delay[j]=1+rng()%d;
            inh[j]=rng()%5==0;va[j]=vb[j]=rng()%13!=0;
            arr[j]=rng()%7==0?-0.f:float(rng()%8192)/1024.f;
            w[j]=rng()%7==0?-0.f:float(rng()%4096)/1024.f;
            original[j]=w[j];
            elig[j]=rng()%7==0?-0.f:float(int(rng()%16384)-8192)/1024.f;
        }
        // Deliberately nonfinite trace/eligibility fixtures exercise rejection
        // with the same FP32 operations and prior flag propagation.
        if(trial%23==0)post[0]=std::numeric_limits<float>::infinity();
        if(trial%29==0)arr[0]=std::numeric_limits<float>::quiet_NaN();
        if(trial%31==0)elig[0]=-std::numeric_limits<float>::infinity();
        auto barr=arr,bw=w,bel=elig;
        reward[t]=(trial%2)?-0.f:0.f;
        for(int64_t j=0;j<128;++j){
            threadIdx.x=j;blockIdx.x=0;
            original_edge(sp.get(),hist.get(),arr.data(),post.data(),w.data(),mode?elig.data():nullptr,
                          original.data(),src.data(),dst.data(),delay.data(),inh.get(),reward.data(),va.get(),shape,c,t,mode);
            specialized_edge(sp.get(),hist.get(),barr.data(),post.data(),bel.data(),
                         src.data(),dst.data(),delay.data(),inh.get(),vb.get(),shape,c,t);
        }
        if(std::memcmp(arr.data(),barr.data(),e*sizeof(float))||std::memcmp(w.data(),bw.data(),e*sizeof(float))||
           std::memcmp(elig.data(),bel.data(),e*sizeof(float)))return 3;
        for(int64_t j=0;j<e;++j)if(va[j]!=vb[j])return 4;
        edge_cases+=e;bits+=3*e;
        // Corrupt all three checked endpoint/delay domains. Invalid edge
        // marks false before mutating any arrival, weight or eligibility.
        for(int fault=0;fault<4;++fault){
            int64_t src0=src[0],dst0=dst[0],dl0=delay[0];
            if(fault==0)src[0]=-1;
            if(fault==1)dst[0]=n;
            if(fault==2)delay[0]=0;
            if(fault==3)delay[0]=d+1;
            auto prior_arr=arr,prior_w=w,prior_el=elig;
            va[0]=vb[0]=true;threadIdx.x=blockIdx.x=0;
            original_edge(sp.get(),hist.get(),arr.data(),post.data(),w.data(),mode?elig.data():nullptr,
                          original.data(),src.data(),dst.data(),delay.data(),inh.get(),reward.data(),va.get(),shape,c,t,mode);
            specialized_edge(sp.get(),hist.get(),barr.data(),post.data(),bel.data(),
                         src.data(),dst.data(),delay.data(),inh.get(),vb.get(),shape,c,t);
            if(va[0]||vb[0])return 5;
            for(auto pair:{std::pair<const float*,const float*>(prior_arr.data(),arr.data()),
                           {prior_w.data(),w.data()},{prior_el.data(),elig.data()},
                           {prior_arr.data(),barr.data()},{prior_w.data(),bw.data()},{prior_el.data(),bel.data()}})
                if(std::memcmp(pair.first,pair.second,e*sizeof(float)))return 6;
            src[0]=src0;dst[0]=dst0;delay[0]=dl0;++rejected;
        }
    }
    std::cout<<edge_cases
             <<" kernel edge cases; "<<bits<<" bitwise FP32 state positions; "
             <<rejected<<" malformed endpoint/delay cases rejected before mutation\n";
}
"""


class TestCudaZeroRewardEdge(unittest.TestCase):
    def test_only_specialized_kernel_and_host_dispatch_added(self):
        base,cand=assembled_baseline()
        self.assertEqual(base["name"],BASE_NAME)
        self.assertEqual(cand["name"],CANDIDATE_NAME)
        self.assertEqual({k:v for k,v in base.items() if k not in {"name","cuda_sources"}},
                         {k:v for k,v in cand.items() if k not in {"name","cuda_sources"}})
        original,new=base["cuda_sources"],cand["cuda_sources"]
        self.assertEqual(edge_kernel(original,"generic"),edge_kernel(new,"generic"))
        self.assertEqual(new.count("__global__ void update_edge_zero_reward("),1)
        self.assertEqual(new.count("update_edge_zero_reward<<<"),1)
        self.assertEqual(new.count("update_edge<<<"),1)
        self.assertIn("if(mode==1){",new)
        self.assertIn("valid_edge.data_ptr<bool>(),s,lc,step);",new)
        self.assertEqual(new.count("C10_CUDA_KERNEL_LAUNCH_CHECK();"),original.count("C10_CUDA_KERNEL_LAUNCH_CHECK();"))
        for bad in (original.replace("if(mode==2){","if(mode>2){",1),
                    original.replace("s,lc,step,mode);","s,lc,step,0);",1)):
            with self.assertRaises(RuntimeError):zero_reward_edge_source(bad)

    def test_mode1_exact_arithmetic_and_checks_retained(self):
        base,cand=assembled_baseline()
        a=edge_kernel(base["cuda_sources"],"generic")
        b=edge_kernel(cand["cuda_sources"],"specialized",True)
        # Checked edge bounds, history addressing, all FP32 arithmetic,
        # writes and cumulative validity of mode 1 remain literal.
        for fragment in ("if(i<0||i>=s.n||k<0||k>=s.n||d<1||d>s.d){valid[j]=false;return;}",
                         "int64_t slot=(s.start+t+s.d-d)%s.d;",
                         "float event=float(history[slot*s.n+i]);",
                         "float a=arrival[j]*c.da,p=post[k]*c.dp;",
                         "float delta=((c.ap*a)*float(sp[t*s.n+k]))-((c.am*p)*event);",
                         "float ar=a+event;","arrival[j]=ar;",
                         "bool ok=isfinite(delta)&&isfinite(ar)&&ar>=0;",
                         "bool inh=inhibitory[j];",
                         "float el=inh?0.0f:(eligibility[j]*c.de)+delta;",
                         "eligibility[j]=el;",
                         "ok=ok&&isfinite(el)&&(!inh||el==0.0f);",
                         "valid[j]=valid[j]&&ok;"):
            self.assertIn(fragment,a);self.assertIn(fragment,b)
        for excluded in ("weights[","original[","reward[","if(mode"):
            self.assertNotIn(excluded,b)

    def test_isolated_circuit_refuses_other_variants(self):
        root=Path(__file__).resolve().parents[1]/"evaluation"
        tree=ast.parse((root/"native_cuda_zero_reward_learning_circuit.py").read_text())
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef))
        ctor=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="__init__")
        self.assertEqual([x.arg for x in ctor.args.args],["self","config"])
        self.assertIsNone(ctor.args.kwarg);self.assertEqual(ctor.args.kwonlyargs,[])
        class Parent:
            def __init__(self,config,**kwargs):
                self.opts=kwargs;self._native_budget=True
                self._native_chunk=SimpleNamespace(__name__=BASE_NAME)
        ns={"native":SimpleNamespace(NativeCudaChunkLearningCircuit=Parent,__file__=root/"native_cuda_learning_chunk.py"),
            "Path":Path,"BASE_NAME":BASE_NAME,"CANDIDATE_NAME":CANDIDATE_NAME,
            "assert_candidate_sources":Mock(),"build_candidate":Mock(return_value=SimpleNamespace(__name__=CANDIDATE_NAME))}
        exec(compile(ast.Module(body=[cls],type_ignores=[]),"isolation-check","exec"),ns)
        candidate=ns[cls.name];cfg=SimpleNamespace(max_delay=4)
        for flag in ("edge_phase","single_pass","compact_indices","four_delay_projection","budget_identity","budget_identity_profile","skip_zero_reward"):
            with self.assertRaises(TypeError):candidate(cfg,**{flag:True})
        ns["build_candidate"].assert_not_called()
        with self.assertRaises(ValueError):candidate(SimpleNamespace(max_delay=3))
        obj=candidate(cfg)
        self.assertEqual(obj.opts,dict(skip_zero_reward=True,skip_inactive_projection=True,compact_indices=False,
                                      four_delay_projection=False,budget_identity=False,budget_identity_profile=False))
        self.assertEqual(obj._native_chunk.__name__,CANDIDATE_NAME)

    @unittest.skipUnless(shutil.which("c++") and os.name!="nt","optional host C++ compiler")
    def test_actual_generated_zero_reward_kernel_exact_fp32(self):
        old,new=assembled_baseline();old=old["cuda_sources"];new=new["cuda_sources"]
        h=PRE+extract(old,"struct NeuralShape","};")+"\n"+extract(old,"struct LearningConstants","};")+"\n"
        h+=extract(old,"__device__ float clip_local","\n}").replace("__device__ ","")+"\n"
        h+=edge_kernel(old,"original_edge")+"\n"+edge_kernel(new,"specialized_edge",True)+"\n"+MAIN
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"proof.cc";exe=Path(tmp)/"proof";p.write_text(h)
            compile_result=subprocess.run(["c++","-std=c++17","-O2","-ffp-contract=off","-fno-fast-math",str(p),"-o",str(exe)],
                                          capture_output=True,text=True,timeout=60)
            self.assertEqual(compile_result.returncode,0,compile_result.stderr)
            run=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            self.assertIn("4800 malformed endpoint/delay cases rejected before mutation",run.stdout)
            print(run.stdout.strip())

    def test_optional_actual_cuda_full_learning(self):
        try:import torch
        except ImportError:self.skipTest("optional PyTorch dependency unavailable")
        if not torch.cuda.is_available() or torch.version.cuda is None:self.skipTest("requires actual NVIDIA CUDA")
        from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
        from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
        from evaluation.native_cuda_learning_chunk import NativeCudaChunkLearningCircuit
        from evaluation.native_cuda_zero_reward_learning_circuit import NativeCudaZeroRewardEdgeLearningCircuit
        from evaluation.heterogeneous_learning_benchmark import learning_workload,condition,_check_prepared
        from evaluation.native_metal_tiled_validation import assert_exact_sections,cpu_sections
        cfg,drive,signal,limit=learning_workload(4096,16,torch.device("cuda"))
        cfg,signal=condition(cfg,signal,limit,"competitive")
        base=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,four_delay_projection=False,budget_identity=False)
        cand=NativeCudaZeroRewardEdgeLearningCircuit(cfg)
        a=base.simulate(drive,modulator=signal);b=cand.simulate(drive,modulator=signal)
        ref=PreparedLearningCircuit(cfg).simulate(drive,modulator=signal);_check_prepared(ref,b,cfg)
        first=cand.simulate(drive[:8],modulator=signal[:8])
        restored=HeterogeneousCircuitState.from_sections(first.final_state.to_sections(cfg),cfg,expected_logical_step=8)
        last=cand.simulate(drive[8:],initial_state=restored,modulator=signal[8:])
        sections=lambda x:cpu_sections(x.final_state.to_sections(cfg))
        assert_exact_sections(sections(a),sections(b));assert_exact_sections(sections(b),sections(last))
        for field in ("spikes","voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            assert_exact_sections(getattr(a,field),getattr(b,field))
            assert_exact_sections(getattr(b,field),torch.cat([getattr(first,field),getattr(last,field)]))


if __name__=="__main__":unittest.main()
