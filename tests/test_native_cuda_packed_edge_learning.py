"""Host-equivalent exact CUDA packed-edge proof and optional real-CUDA regression."""
import ast
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from evaluation.native_cuda_packed_edge_learning_builder import (
    assert_candidate_sources, build_kwargs, BASE_NAME, CANDIDATE_NAME,
)
from evaluation.native_cuda_packed_edge import packed_update_edge_source, pack_edge_word, unpack_edge_word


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


def edge_kernel(source,name):
    i=source.index("__global__ void update_edge(")
    j=source.index("\n}",i)+2
    return source[i:j].replace("__global__ ","").replace("update_edge(",name+"(")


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
    long long edge_cases=0,bits=0,rejected=0,reserved=0;
    const int depths[]={1,2,3,4,7,16,33,97,1024};
    const float rewards[]={-1.f, -0.f, 0.f, .5f, 1.f};
    blockDim.x=128;
    for(int trial=0;trial<1200;++trial){
        int64_t n=1+rng()%31,e=1+rng()%96,d=depths[trial%9],t=rng()%12,start=rng()%d;
        int mode=trial%3;
        NeuralShape shape={n,d,t+1,1,start,e};
        LearningConstants c={.98f,.92f,.77f,.03125f,.025f,.015625f,0.f,4.f,7.f,1e-4f};
        std::unique_ptr<bool[]> sp(new bool[(t+1)*n]),hist(new bool[n*d]),inh(new bool[e]),va(new bool[e]),vb(new bool[e]);
        for(int64_t j=0;j<(t+1)*n;++j)sp[j]=rng()%2;
        for(int64_t j=0;j<n*d;++j)hist[j]=rng()%2;
        std::vector<int64_t> src(e),dst(e),delay(e),packed(e);
        std::vector<float> arr(e),post(n),w(e),elig(e),original(e),reward(t+1);
        for(int64_t i=0;i<n;++i)post[i]=rng()%7==0?-0.f:float(rng()%8192)/512.f;
        for(auto& v:reward)v=rewards[rng()%5];
        for(int64_t j=0;j<e;++j){
            src[j]=rng()%n;dst[j]=rng()%n;delay[j]=1+rng()%d;
            inh[j]=rng()%5==0;va[j]=vb[j]=rng()%13!=0;
            arr[j]=rng()%7==0?-0.f:float(rng()%8192)/1024.f;
            w[j]=rng()%7==0?-0.f:float(rng()%4096)/1024.f;
            original[j]=w[j];
            packed[j]=src[j]|(dst[j]<<20)|((delay[j]-1)<<40)|(int64_t(inh[j])<<50);
            elig[j]=rng()%7==0?-0.f:float(int(rng()%16384)-8192)/1024.f;
        }
        // Deliberately nonfinite trace/eligibility fixtures exercise rejection
        // with the same FP32 operations and prior flag propagation.
        if(trial%23==0)post[0]=std::numeric_limits<float>::infinity();
        if(trial%29==0)arr[0]=std::numeric_limits<float>::quiet_NaN();
        if(trial%31==0)elig[0]=-std::numeric_limits<float>::infinity();
        auto barr=arr,bw=w,bel=elig;
        const float* ep=nullptr;
        for(int64_t j=0;j<128;++j){
            threadIdx.x=j;blockIdx.x=0;
            original_edge(sp.get(),hist.get(),arr.data(),post.data(),w.data(),mode?elig.data():nullptr,
                          original.data(),src.data(),dst.data(),delay.data(),inh.get(),reward.data(),va.get(),shape,c,t,mode);
            packed_edge(sp.get(),hist.get(),barr.data(),post.data(),bw.data(),mode?bel.data():nullptr,
                         original.data(),nullptr,nullptr,packed.data(),nullptr,reward.data(),vb.get(),shape,c,t,mode);
        }
        if(std::memcmp(arr.data(),barr.data(),e*sizeof(float))||std::memcmp(w.data(),bw.data(),e*sizeof(float))||
           std::memcmp(elig.data(),bel.data(),e*sizeof(float)))return 3;
        for(int64_t j=0;j<e;++j)if(va[j]!=vb[j])return 4;
        edge_cases+=e;bits+=3*e;
        // Corrupt all three checked endpoint/delay domains. Invalid edge
        // marks false before mutating any arrival, weight or eligibility.
        for(int fault=0;fault<4;++fault){
            int64_t src0=src[0],dst0=dst[0],dl0=delay[0],word0=packed[0];
            if(fault==0)src[0]=-1;
            if(fault==1)dst[0]=n;
            if(fault==2)delay[0]=0;
            if(fault==3)delay[0]=d+1;
            if(fault==0)packed[0]=-1;
            if(fault==1)packed[0]=src0|(n<<20)|((dl0-1)<<40)|(int64_t(inh[0])<<50);
            if(fault==2)packed[0]=word0|(int64_t(1)<<51);
            if(fault==3)packed[0]=d<1024?src0|(dst0<<20)|(d<<40)|(int64_t(inh[0])<<50):(word0|(int64_t(1)<<52));
            auto prior_arr=arr,prior_w=w,prior_el=elig;
            va[0]=vb[0]=true;threadIdx.x=blockIdx.x=0;
            original_edge(sp.get(),hist.get(),arr.data(),post.data(),w.data(),mode?elig.data():nullptr,
                          original.data(),src.data(),dst.data(),delay.data(),inh.get(),reward.data(),va.get(),shape,c,t,mode);
            packed_edge(sp.get(),hist.get(),barr.data(),post.data(),bw.data(),mode?bel.data():nullptr,
                         original.data(),nullptr,nullptr,packed.data(),nullptr,reward.data(),vb.get(),shape,c,t,mode);
            if(va[0]||vb[0])return 5;
            for(auto pair:{std::pair<const float*,const float*>(prior_arr.data(),arr.data()),
                           {prior_w.data(),w.data()},{prior_el.data(),elig.data()},
                           {prior_arr.data(),barr.data()},{prior_w.data(),bw.data()},{prior_el.data(),bel.data()}})
                if(std::memcmp(pair.first,pair.second,e*sizeof(float)))return 6;
            src[0]=src0;dst[0]=dst0;delay[0]=dl0;packed[0]=word0;++rejected;
        }
        for(int fault=0;fault<3;++fault){
            int64_t word=packed[0];
            if(fault==0)packed[0]=-1;
            if(fault==1)packed[0]=word|(int64_t(1)<<51);
            if(fault==2)packed[0]=(word&~int64_t(1048575))|n;
            auto prior_arr=barr,prior_w=bw,prior_el=bel;
            vb[0]=true;threadIdx.x=blockIdx.x=0;
            packed_edge(sp.get(),hist.get(),barr.data(),post.data(),bw.data(),mode?bel.data():nullptr,
                         original.data(),nullptr,nullptr,packed.data(),nullptr,reward.data(),vb.get(),shape,c,t,mode);
            if(vb[0]||std::memcmp(prior_arr.data(),barr.data(),e*sizeof(float))||
               std::memcmp(prior_w.data(),bw.data(),e*sizeof(float))||std::memcmp(prior_el.data(),bel.data(),e*sizeof(float)))return 8;
            packed[0]=word;++reserved;
        }
    }
    std::cout<<edge_cases
             <<" kernel edge cases; "<<bits<<" bitwise FP32 state positions; "
             <<rejected<<" malformed endpoint/delay cases rejected before mutation; "<<reserved<<" packed sign/reserved/decoded-source cases rejected\n";
}
"""


class TestCudaPackedEdge(unittest.TestCase):
    def test_only_proven_edge_metadata_load_and_decode_changed(self):
        base,candidate=assembled_baseline()
        self.assertEqual((base["name"],candidate["name"]),(BASE_NAME,CANDIDATE_NAME))
        self.assertEqual({k:v for k,v in base.items() if k not in {"name","cuda_sources"}},
                         {k:v for k,v in candidate.items() if k not in {"name","cuda_sources"}})
        src=base["cuda_sources"];new=candidate["cuda_sources"]
        restored=new.replace("    int64_t encoded=delay[j];\n    if(encoded<0||(encoded>>51)!=0){valid[j]=false;return;}\n    int64_t i=encoded&1048575,k=(encoded>>20)&1048575,d=((encoded>>40)&1023)+1;",
                             "    int64_t i=source[j],k=target[j],d=delay[j];").replace(
                             "    bool inh=((encoded>>50)&1)!=0;","    bool inh=inhibitory[j];")
        self.assertEqual(src,restored)
        self.assertNotEqual(src,new)
        old=edge_kernel(src,"original");cand=edge_kernel(new,"packed")
        self.assertNotIn("source[j]",cand);self.assertNotIn("target[j]",cand);self.assertNotIn("inhibitory[j]",cand)
        self.assertEqual(cand.count("delay[j]"),1)
        for frag in ("if(i<0||i>=s.n||k<0||k>=s.n||d<1||d>s.d){valid[j]=false;return;}",
                     "int64_t slot=(s.start+t+s.d-d)%s.d;",
                     "float delta=((c.ap*a)*float(sp[t*s.n+k]))-((c.am*p)*event);",
                     "valid[j]=valid[j]&&ok;"):
            self.assertIn(frag,old);self.assertIn(frag,cand)
        for invalid in (src.replace("d=delay[j]","d=1"),
                        src.replace("bool inh=inhibitory[j];","bool inh=false;"),
                        src.replace("delay.data_ptr<int64_t>()","delay.data_ptr<int32_t>()")):
            with self.assertRaises(RuntimeError):packed_update_edge_source(invalid)

    def test_checked_scalar_encoding_boundaries_and_random(self):
        import random
        rng=random.Random(1701)
        edges=[0,1,31,32,65535,65536,1048574,1048575]
        for i in edges:
            for k in edges:
                for d in (1,2,3,4,255,256,1023,1024):
                    for p in (False,True):
                        self.assertEqual(unpack_edge_word(pack_edge_word(i,k,d,p)),(i,k,d,p))
        for _ in range(100000):
            x=(rng.randrange(2**20),rng.randrange(2**20),rng.randrange(1,1025),bool(rng.getrandbits(1)))
            self.assertEqual(unpack_edge_word(pack_edge_word(*x)),x)
        for v in ((-1,0,1,False),(2**20,0,1,False),(0,2**20,1,False),(0,0,0,False),(0,0,1025,False),(True,0,1,False),(0,0,1,0)):
            with self.assertRaises(ValueError):pack_edge_word(*v)
        for word in (-1,2**51,2**63,True):
            with self.assertRaises(ValueError):unpack_edge_word(word)

    def test_only_verified_private_delay_slot_and_guard_replaced(self):
        root=Path(__file__).resolve().parents[1]/"evaluation"
        tree=ast.parse((root/"native_cuda_packed_edge_learning_circuit.py").read_text())
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef))
        ctor=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="__init__")
        self.assertEqual([x.arg for x in ctor.args.args],["self","config"])
        self.assertIsNone(ctor.args.kwarg);self.assertEqual(ctor.args.kwonlyargs,[])
        class Tensor:
            dtype="int64";device="cuda";shape=(6,)
            def __init__(self,s):self.s=s
            def clone(self):return Tensor(self.s)
        class Parent:
            def __init__(self,config,**kwargs):
                self.opts=kwargs;self._native_budget=True;self._native_chunk=SimpleNamespace(__name__=BASE_NAME)
                self._native_layout=(Tensor("projection"),)
                self._budget_layout=(Tensor("ptr"),Tensor("rows"))
                self._native_delay=Tensor("delay")
                self._native_layout_guard=tuple(t.clone() for t in (*self._native_layout,*self._budget_layout,self._native_delay))
                self._config=SimpleNamespace(connectivity="canonical",max_delay=4)
                self._check_static_graph=Mock()
        pack=Mock(return_value=Tensor("verified packed metadata"))
        ns={"native":SimpleNamespace(NativeCudaChunkLearningCircuit=Parent,__file__=root/"native_cuda_learning_chunk.py"),
            "Path":Path,"BASE_NAME":BASE_NAME,"CANDIDATE_NAME":CANDIDATE_NAME,
            "packed_edge_metadata":pack,"torch":SimpleNamespace(equal=lambda a,b:a.s==b.s),
            "assert_candidate_sources":Mock(),"build_candidate":Mock(return_value=SimpleNamespace(__name__=CANDIDATE_NAME))}
        exec(compile(ast.Module(body=[cls],type_ignores=[]),"isolation-check","exec"),ns)
        candidate=ns[cls.name];cfg=SimpleNamespace(max_delay=4)
        for flag in ("compact_indices","four_delay_projection","budget_identity","budget_identity_profile","skip_zero_reward","edge_phase","single_pass"):
            with self.assertRaises(TypeError):candidate(cfg,**{flag:True})
        pack.assert_not_called()
        obj=candidate(cfg);obj._check_static_graph.assert_called_once()
        self.assertEqual(obj._native_delay.s,"verified packed metadata")
        self.assertEqual(tuple(t.s for t in obj._native_layout_guard),("projection","ptr","rows","verified packed metadata"))
        self.assertIsNot(obj._native_layout_guard[-1],obj._native_delay)
        self.assertEqual(obj.opts,dict(skip_zero_reward=True,skip_inactive_projection=True,compact_indices=False,
                                      four_delay_projection=False,budget_identity=False,budget_identity_profile=False))

    @unittest.skipUnless(shutil.which("c++") and os.name!="nt","optional host C++ compiler")
    def test_actual_generated_packed_kernel_exact_fp32(self):
        old,new=assembled_baseline();old=old["cuda_sources"];new=new["cuda_sources"]
        h=PRE+extract(old,"struct NeuralShape","};")+"\n"+extract(old,"struct LearningConstants","};")+"\n"
        h+=extract(old,"__device__ float clip_local","\n}").replace("__device__ ","")+"\n"
        h+=edge_kernel(old,"original_edge")+"\n"+edge_kernel(new,"packed_edge")+"\n"+MAIN
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"proof.cc";exe=Path(tmp)/"proof";p.write_text(h)
            compile_result=subprocess.run(["c++","-std=c++17","-O2","-ffp-contract=off","-fno-fast-math",str(p),"-o",str(exe)],
                                          capture_output=True,text=True,timeout=60)
            self.assertEqual(compile_result.returncode,0,compile_result.stderr)
            run=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            self.assertIn("4800 malformed endpoint/delay cases rejected before mutation",run.stdout)
            self.assertIn("3600 packed sign/reserved/decoded-source cases rejected",run.stdout)
            print(run.stdout.strip())

    def test_optional_actual_cpu_tensor_encoding(self):
        try:import torch
        except ImportError:self.skipTest("optional PyTorch dependency unavailable")
        from evaluation.native_cuda_packed_edge_layout import packed_edge_metadata
        src=torch.tensor([0,1048575,1,32],dtype=torch.int64)
        dst=torch.tensor([1048575,0,2,33],dtype=torch.int64)
        inh=torch.tensor([True,False,True,False])
        d=torch.tensor([1,1024,7,4],dtype=torch.int64)
        graph=SimpleNamespace(n_pre=1048576,n_post=1048576,edge_count=4,pre_indices=src,post_indices=dst,is_inhibitory=inh,device=torch.device("cpu"))
        packed=packed_edge_metadata(graph,d,1024)
        self.assertEqual(packed.tolist(),[pack_edge_word(i,k,dl,p) for i,k,dl,p in zip(src.tolist(),dst.tolist(),d.tolist(),inh.tolist())])
        self.assertEqual(d.tolist(),[1,1024,7,4])
        for bad in (torch.tensor([0,1024,7,4]),torch.tensor([1,1025,7,4])):
            with self.assertRaises(ValueError):packed_edge_metadata(graph,bad,1024)

    def test_optional_actual_cuda_full_learning(self):
        try:import torch
        except ImportError:self.skipTest("optional PyTorch dependency unavailable")
        if not torch.cuda.is_available() or torch.version.cuda is None:self.skipTest("requires actual NVIDIA CUDA")
        from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
        from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
        from evaluation.native_cuda_learning_chunk import NativeCudaChunkLearningCircuit
        from evaluation.native_cuda_packed_edge_learning_circuit import NativeCudaPackedEdgeLearningCircuit
        from evaluation.heterogeneous_learning_benchmark import learning_workload,condition,_check_prepared
        from evaluation.native_metal_tiled_validation import assert_exact_sections,cpu_sections
        cfg,drive,signal,limit=learning_workload(4096,16,torch.device("cuda"))
        cfg,signal=condition(cfg,signal,limit,"competitive")
        base=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,four_delay_projection=False,budget_identity=False)
        cand=NativeCudaPackedEdgeLearningCircuit(cfg)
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
        # Alter an otherwise in-range packed source bit. The inherited private
        # clone guard must fail closed even if decoded metadata remains legal.
        original=cand._native_delay.clone()
        cand._native_delay[0]=cand._native_delay[0]^1
        try:
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                cand.simulate(drive,modulator=signal)
        finally:cand._native_delay.copy_(original)



if __name__=="__main__":unittest.main()
