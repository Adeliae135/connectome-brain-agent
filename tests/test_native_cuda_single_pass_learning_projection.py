"""Source-level and host-executed exact CUDA emission regression."""
import ast
import os
from types import SimpleNamespace
from unittest.mock import Mock
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from evaluation.native_cuda_single_pass_learning_builder import (assert_candidate_sources, build_kwargs, BASE_NAME, CANDIDATE_NAME)
from evaluation.native_cuda_single_pass_learning_projection import single_pass_active_projection_source,logical_key_reads

ANCHOR='    TORCH_CHECK(modes.size()==size_t(t)&&constants.size()==15,"native learning schedule/constants mismatch");'


def baseline_source():
    root=Path(__file__).resolve().parents[1]
    wrapper=root/"evaluation/native_cuda_learning_chunk.py"
    dynamic=wrapper.with_name("native_cuda_dynamic_projection.py")
    # In standalone isolated drafts, the unmodified parent source template
    # can be supplied as a read-only sibling during development.
    if not dynamic.exists():
        raise FileNotFoundError("matched native CUDA dynamic projection source")
    ns={}
    for node in ast.parse(dynamic.read_text()).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ("SIGNATURE","CUDA_SOURCE") for t in node.targets):
            exec(compile(ast.Module(body=[node],type_ignores=[]),"checked-projection-source","exec"),ns)
    ns["PROJECTION_SOURCE"]=ns["CUDA_SOURCE"]
    raw=wrapper.read_text()
    assert raw.count(ANCHOR)==1
    for node in ast.parse(raw).body:
        if isinstance(node,ast.FunctionDef) and node.name in ("projection_kernel","inactive_projection_source"):
            exec(compile(ast.Module(body=[node],type_ignores=[]),"checked-learning-source","exec"),ns)
    return ns["inactive_projection_source"](ns["projection_kernel"]())+"\n"+ANCHOR


def emit(source):
    i=source.index("__global__ void emit_project(");j=source.index("\n}",i)+2
    return source[i:j]


def as_host(source,name):
    return emit(source).replace("__global__ ","").replace("emit_project(",name+"(").replace("int packed=key[address],group=packed>>20;","++key_reads;int packed=key[address],group=packed>>20;")


HARNESS=r"""
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <vector>
using std::isfinite;
struct EmitShape { int64_t b,n,e,d,slots,step; };
struct Dim { unsigned x; };
Dim blockIdx,blockDim,threadIdx;
long long key_reads=0;
"""

MAIN=r"""
int main(){
    std::mt19937 rng(6062);
    const int sizes[]={1,7,31,32,33,64,65,97,128,129};
    long trials=0,targets=0,cells=0,invalid=0;
    long long nested_reads=0,single_reads=0;
    blockDim.x=128;
    for(int trial=0;trial<1000;++trial){
        const int delays[]={1,2,4,7};
        int n=sizes[trial%10],d=delays[trial%4],blocks=(n+31)/32,step=rng()%d;
        std::vector<int> degree(n),ptr(blocks+1);
        std::unique_ptr<bool[]> present(new bool[2*d]), sp(new bool[n]);
        bool any=false;
        for(int g=0;g<2*d;++g){present[g]=(trial%7!=0)&&rng()%2;any|=present[g];}
        int e=0,extra=0;
        for(int i=0;i<n;++i){degree[i]=any?int(rng()%25):0;e+=degree[i];sp[i]=rng()%2;}
        for(int b=0;b<blocks;++b)ptr[b+1]=ptr[b]+32*(*std::max_element(degree.begin()+b*32,degree.begin()+std::min(n,b*32+32)));
        int slots=std::max(1,ptr.back());
        std::vector<int> key(slots,0),rows(slots,-1),order(e);
        std::iota(order.begin(),order.end(),0);
        std::shuffle(order.begin(),order.end(),rng);
        std::vector<float> weights(std::max(1,e));
        int count=0;
        for(int i=0;i<n;++i){
            std::vector<int> groups;
            for(int r=0;r<degree[i];++r){int g=rng()%(2*d);while(!present[g])g=(g+1)%(2*d);groups.push_back(g);}
            std::sort(groups.begin(),groups.end());
            if(!groups.empty())extra+=groups.back();
            for(int r=0;r<degree[i];++r){
                int address=ptr[i/32]+r*32+i%32,group=groups[r],source=rng()%n,row=order[count++];
                key[address]=group*(1<<20)|source;rows[address]=row;
                int k=rng()%7;weights[row]=k==0?-0.f:k==1?0.f:k==2?16777216.f:k==3?1.f:float(rng()%65536)/65536.f;
            }
        }
        std::vector<float> ae(n*d),ai(n*d);
        for(auto* a:{&ae,&ai})for(auto& x:*a)x=rng()%3==0?-0.f:float(rng()%1024)*0.25f;
        auto be=ae,bi=ai;
        std::unique_ptr<bool[]> av(new bool[n]),bv(new bool[n]);
        for(int i=0;i<n;++i)av[i]=bv[i]=((rng()%17)!=0);
        EmitShape s={1,n,e,d,slots,step};
        long long old_reads=0,new_reads=0;
        for(int j=0;j<((n+127)/128)*128;++j){
            blockIdx.x=j/128;threadIdx.x=j%128;key_reads=0;
            original(sp.get(),weights.data(),ptr.data(),degree.data(),key.data(),rows.data(),present.get(),
                     ae.data(),ai.data(),av.get(),s);
            old_reads+=key_reads;key_reads=0;
            candidate(sp.get(),weights.data(),ptr.data(),degree.data(),key.data(),rows.data(),present.get(),
                     be.data(),bi.data(),bv.get(),s);
            new_reads+=key_reads;
        }
        if(old_reads!=e+extra||new_reads!=e)return 5;
        nested_reads+=old_reads;single_reads+=new_reads;
        for(int i=0;i<n;++i)if(av[i]!=bv[i])return 1;
        if(std::memcmp(ae.data(),be.data(),n*d*sizeof(float))||
           std::memcmp(ai.data(),bi.data(),n*d*sizeof(float)))return 2;
        ++trials;targets+=n;cells+=2*n*d;
        // Malformed degree can overflow a narrowed address expression if
        // the original wide end proof were accidentally removed.
        for(int i=0;i<n;++i){
            int old=degree[i];degree[i]=INT_MAX;av[i]=bv[i]=true;
            blockIdx.x=i/128;threadIdx.x=i%128;
            original(sp.get(),weights.data(),ptr.data(),degree.data(),key.data(),rows.data(),present.get(),ae.data(),ai.data(),av.get(),s);
            candidate(sp.get(),weights.data(),ptr.data(),degree.data(),key.data(),rows.data(),present.get(),be.data(),bi.data(),bv.get(),s);
            if(av[i]||bv[i])return 3;
            degree[i]=old;++invalid;
        }
        for(int i=0;i<n;++i)if(degree[i]){
            int address=ptr[i/32]+i%32,old=rows[address];rows[address]=INT_MAX;av[i]=bv[i]=true;
            blockIdx.x=i/128;threadIdx.x=i%128;
            original(sp.get(),weights.data(),ptr.data(),degree.data(),key.data(),rows.data(),present.get(),ae.data(),ai.data(),av.get(),s);
            candidate(sp.get(),weights.data(),ptr.data(),degree.data(),key.data(),rows.data(),present.get(),be.data(),bi.data(),bv.get(),s);
            if(av[i]||bv[i])return 4;
            rows[address]=old;break;
        }
    }
    // Fixed adversarial rows: ensure inactive sources never suppress the
    // metadata checks, active nonfinite weights reject, and all prior
    // invalid flags are preserved. Invalid state is never committed.
    int malformed_checked=0;
    for(int scenario=0;scenario<9;++scenario){
        int ptr[]={0,64},degree[]={2},key[64]={},rows[64]={};
        key[32]=3*(1<<20);rows[32]=1;
        bool present[]={true,true,true,true},sp[]={false},av[]={true},bv[]={true};
        float weights[]={-0.f,0.f},ae[]={-0.f,1.f},ai[]={0.f,-0.f};
        float be[2],bi[2];std::memcpy(be,ae,sizeof(ae));std::memcpy(bi,ai,sizeof(ai));
        bool expect_valid=false;
        if(scenario==0)key[32]=-1;
        if(scenario==1)key[32]=4*(1<<20);
        if(scenario==2){key[0]=3*(1<<20);key[32]=0;}
        if(scenario==3)key[32]|=1;
        if(scenario==4)rows[32]=99;
        if(scenario==5)present[3]=false;
        if(scenario==6){weights[1]=std::numeric_limits<float>::quiet_NaN();sp[0]=true;}
        if(scenario==7){weights[1]=std::numeric_limits<float>::quiet_NaN();expect_valid=true;}
        if(scenario==8)av[0]=bv[0]=false;
        blockIdx.x=threadIdx.x=0;
        EmitShape s={1,1,2,2,64,0};
        original(sp,weights,ptr,degree,key,rows,present,ae,ai,av,s);
        candidate(sp,weights,ptr,degree,key,rows,present,be,bi,bv,s);
        if(av[0]!=expect_valid||bv[0]!=expect_valid)return 6;
        if(expect_valid&&(std::memcmp(ae,be,sizeof(ae))||std::memcmp(ai,bi,sizeof(ai))))return 7;
        ++malformed_checked;
    }
    std::cout<<trials<<" exact trials, "<<targets<<" targets, "<<cells
             <<" bitwise ring positions, "<<invalid<<" overflowing degrees rejected\n"
             <<nested_reads<<" nested live-key reads; "<<single_reads<<" single-pass live-key reads\n"
             <<malformed_checked<<" adversarial inactive/malformed/group cases checked\n";
}
"""


class SinglePassCudaTests(unittest.TestCase):
    def test_exact_stage_only_and_logical_visit_count(self):
        base=baseline_source();new=single_pass_active_projection_source(base)
        old,k=emit(base),emit(new)
        self.assertEqual(base[:base.index(old)],new[:new.index(k)])
        self.assertEqual(base[base.index(old)+len(old):],new[new.index(k)+len(k):])
        self.assertNotIn("if(group>g)break;",k)
        self.assertIn("for(;rank<end;++rank)",k)
        self.assertIn("while(g<group)",k)
        self.assertEqual(k.count("int packed=key[address]"),1)
        self.assertEqual(k.count("if(sp[b*s.n+source])sum=sum+weights[b*s.e+row];"),1)
        self.assertEqual(k.count("float next=ring[pos]+sum;"),2)
        self.assertEqual(k.count("valid=valid&&isfinite(sum)&&sum>=0&&isfinite(next)&&next>=0;"),2)
        self.assertIn("ok[id]=ok[id]&&valid&&rank==end;",k)
        for a in ("packed<0","group<g","group>=2*s.d","!present[g]","source<0","row<0",
                  "base+(end-1)*32+lane>=bound"):
            self.assertIn(a,k)
        with self.assertRaises(RuntimeError):
            single_pass_active_projection_source(base.replace("if(group>g)break;","if(group>g)return;"))
        self.assertEqual(logical_key_reads([[],[0,0],[2],[0,2,7]],4),
                         {"targets":4,"live_edges":6,"nested_reads":15,"single_pass_reads":6,"logical_reads_avoided":9})
        for invalid in ([[2,1]],[[8]],[[True]]):
            with self.assertRaises(ValueError):logical_key_reads(invalid,4)

    def test_exact_source_pins_and_compiler_flags(self):
        # Read the pinned baseline without importing PyTorch or compiling CUDA.
        root=Path(__file__).resolve().parents[1]/"evaluation"
        assert_candidate_sources(root)
        ns={"os":os}
        def execute_constants(file, names):
            for node in ast.parse(file.read_text()).body:
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in node.targets):
                    exec(compile(ast.Module(body=[node],type_ignores=[]),"source-audit","exec"),ns)
        execute_constants(root/"native_incoming_circuit.py",{"COMMON"})
        execute_constants(root/"native_cuda_dynamic_projection.py",{"CUDA_SOURCE","SIGNATURE"})
        ns["PROJECTION_SOURCE"]=ns["CUDA_SOURCE"]
        tree=ast.parse((root/"native_cuda_learning_chunk.py").read_text())
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and node.name in {"projection_kernel","native_neural_math","inactive_projection_source","build_chunk"}:
                node.decorator_list=[]
                if node.name=="build_chunk":
                    node.body=[i for i in node.body if not (isinstance(i,ast.ImportFrom) and i.module=="torch.utils.cpp_extension")]
                exec(compile(ast.Module(body=[node],type_ignores=[]),"builder-audit","exec"),ns)
        execute_constants(root/"native_cuda_learning_chunk.py",{"CUDA_SOURCE","SIGNATURE"})
        received={}
        def load_inline(**kwargs):
            received.update(kwargs)
        ns["load_inline"]=load_inline
        ns["build_chunk"](skip_inactive_projection=True)
        cand=build_kwargs(SimpleNamespace(**ns))
        self.assertEqual(received["name"],BASE_NAME)
        self.assertEqual(cand["name"],CANDIDATE_NAME)
        self.assertEqual({k:v for k,v in received.items() if k not in {"cuda_sources","name"}},
                         {k:v for k,v in cand.items() if k not in {"cuda_sources","name"}})
        base,changed=map(lambda z:z["cuda_sources"],(received,cand))
        old,new=emit(base),emit(changed)
        self.assertEqual(base[:base.index(old)],changed[:changed.index(new)])
        self.assertEqual(base[base.index(old)+len(old):],changed[changed.index(new)+len(new):])
        self.assertNotEqual(old,new)

    def test_experimental_stacking_refused_before_compilation(self):
        path=Path(__file__).resolve().parents[1]/"evaluation/native_cuda_single_pass_learning_circuit.py"
        tree=ast.parse(path.read_text())
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef))
        ctor=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="__init__")
        self.assertEqual([x.arg for x in ctor.args.args],["self","config"])
        self.assertIsNone(ctor.args.kwarg)
        self.assertEqual(ctor.args.kwonlyargs,[])
        class FakeBase:
            def __init__(self,config,**opts):
                self.opts=opts;self._native_budget=True
                self._native_chunk=SimpleNamespace(__name__=BASE_NAME)
        ns={"native":SimpleNamespace(__file__=path,NativeCudaChunkLearningCircuit=FakeBase),
            "Path":Path,"BASE_NAME":BASE_NAME,"CANDIDATE_NAME":CANDIDATE_NAME,
            "assert_candidate_sources":Mock(),"build_candidate":Mock(return_value=SimpleNamespace(__name__=CANDIDATE_NAME))}
        exec(compile(ast.Module(body=[cls],type_ignores=[]),"isolated-constructor","exec"),ns)
        candidate=ns[cls.name]
        cfg=SimpleNamespace(max_delay=4)
        for flag in ("compact_indices","four_delay_projection","budget_identity","budget_identity_profile","skip_zero_reward"):
            with self.assertRaises(TypeError):
                candidate(cfg,**{flag:True})
        ns["build_candidate"].assert_not_called()
        with self.assertRaises(ValueError): candidate(SimpleNamespace(max_delay=2))
        got=candidate(cfg)
        self.assertEqual(got.opts,dict(skip_zero_reward=True,skip_inactive_projection=True,
                         compact_indices=False,four_delay_projection=False,
                         budget_identity=False,budget_identity_profile=False))
        self.assertEqual(got._native_chunk.__name__,CANDIDATE_NAME)

    @unittest.skipUnless(shutil.which("c++") and os.name!="nt","optional host C++ compiler")
    def test_actual_generated_stages_host_exact_and_counted_reads(self):
        base=baseline_source();new=single_pass_active_projection_source(base)
        src=HARNESS+as_host(base,"original")+as_host(new,"candidate")+MAIN
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"check.cc";exe=Path(tmp)/"check";p.write_text(src)
            try:
                subprocess.run(["c++","-std=c++17","-O2","-ffp-contract=off",str(p),"-o",str(exe)],
                               check=True,capture_output=True,text=True,timeout=30)
            except subprocess.CalledProcessError as exc:self.fail(exc.stderr)
            result=subprocess.run([str(exe)],check=True,capture_output=True,text=True,timeout=30)
            self.assertIn("1000 exact trials, 58700 targets",result.stdout)
            self.assertIn("58700 overflowing degrees rejected",result.stdout)
            self.assertIn("nested live-key reads",result.stdout)
            self.assertIn("9 adversarial inactive/malformed/group cases checked",result.stdout)
            print(result.stdout.strip())

    def test_optional_actual_cuda_full_learning(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch dependency unavailable")
        if not torch.cuda.is_available() or torch.version.cuda is None:
            self.skipTest("requires actual CUDA")
        from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
        from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
        from evaluation.native_cuda_learning_chunk import NativeCudaChunkLearningCircuit
        from evaluation.native_cuda_single_pass_learning_circuit import NativeCudaSinglePassLearningCircuit
        from evaluation.heterogeneous_learning_benchmark import learning_workload,condition,_check_prepared
        from evaluation.native_metal_tiled_validation import assert_exact_sections,cpu_sections
        cfg,drive,signal,limit=learning_workload(4096,16,torch.device("cuda"))
        cfg,signal=condition(cfg,signal,limit,"competitive")
        base=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,four_delay_projection=False,budget_identity=False)
        candidate=NativeCudaSinglePassLearningCircuit(cfg)
        a=base.simulate(drive,modulator=signal);b=candidate.simulate(drive,modulator=signal)
        ref=PreparedLearningCircuit(cfg).simulate(drive,modulator=signal)
        _check_prepared(ref,b,cfg)
        first=candidate.simulate(drive[:8],modulator=signal[:8])
        restored=HeterogeneousCircuitState.from_sections(first.final_state.to_sections(cfg),cfg,expected_logical_step=8)
        last=candidate.simulate(drive[8:],initial_state=restored,modulator=signal[8:])
        sections=lambda x:cpu_sections(x.final_state.to_sections(cfg))
        assert_exact_sections(sections(a),sections(b));assert_exact_sections(sections(b),sections(last))
        for f in ("spikes","voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            assert_exact_sections(getattr(a,f),getattr(b,f))
            assert_exact_sections(getattr(b,f),torch.cat([getattr(first,f),getattr(last,f)]))


if __name__=="__main__":
    unittest.main()
