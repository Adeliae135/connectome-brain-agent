"""Exact source, stable partition, host-C++ budget and optional CUDA proof."""
import ast
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from evaluation.native_cuda_budget_partition_learning_builder import (
    assert_candidate_sources, build_kwargs, BASE_NAME, CANDIDATE_NAME,
)
from evaluation.native_cuda_budget_partition import partitioned_budget_source, partition_reference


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


def budget_kernel(source,name,counts=False):
    i=source.index("__global__ void apply_budget(");j=source.index("\n}",i)+2
    s=source[i:j].replace("__global__ ","").replace("apply_budget(",name+"(")
    if not counts:return s
    first="for(int j=begin;j<end;++j){"
    assert first in s
    s=s.replace(first,first+"\n        ++first_reads;",1)
    other="for(int j=begin;j<exc_end;++j){" if "exc_end" in s else first
    i=s.rindex(other)
    return s[:i]+s[i:].replace(other,other+"\n        ++second_reads;",1)


def extract(s,anchor,end):
    i=s.index(anchor);j=s.index(end,i)+len(end)
    return s[i:j]


PRE=r"""
#include <algorithm>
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
struct Dim { unsigned x; };
Dim blockIdx,blockDim,threadIdx;
long long first_reads=0,second_reads=0;
"""

MAIN=r"""
int main(){
    std::mt19937 rng(2905);
    long long targets=0,positions=0,accepted=0,first=0,second0=0,second1=0,inh_total=0;
    long long nonidentity=0,identity=0,rejected=0,invalid_flags=0;
    blockDim.x=128;
    for(int trial=0;trial<1200;++trial){
        int n=1+rng()%79,e=trial%11==0?0:rng()%400;
        std::vector<int64_t> post(e);
        std::vector<int> ptr(n+1),base(e),part(e);
        std::vector<float> base_w(e),original(e);
        std::unique_ptr<bool[]> inh(new bool[std::max(1,e)]),va(new bool[n]),vb(new bool[n]);
        const float tiny=std::numeric_limits<float>::denorm_min();
        long local_inh=0;
        for(int r=0;r<e;++r){
            post[r]=rng()%n;++ptr[post[r]+1];
            inh[r]=trial%13==0?true:trial%13==1?false:rng()%5==0;
            local_inh+=inh[r];
            int k=rng()%13;
            base_w[r]=k==0?-0.f:k==1?0.f:k==2?tiny:k==3?2.f*tiny:float(rng()%8192)/4096.f;
            original[r]=base_w[r];
        }
        for(int i=1;i<=n;++i)ptr[i]+=ptr[i-1];
        std::iota(base.begin(),base.end(),0);part=base;
        std::stable_sort(base.begin(),base.end(),[&](int a,int b){return post[a]<post[b];});
        std::stable_sort(part.begin(),part.end(),[&](int a,int b){return post[a]<post[b]||(post[a]==post[b]&&inh[a]<inh[b]);});
        // The exact source order of every excitatory and inhibitory subsequence.
        for(int i=0;i<n;++i){
            for(int type=0;type<2;++type){
                std::vector<int> a,b;
                for(int j=ptr[i];j<ptr[i+1];++j){if(inh[base[j]]==bool(type))a.push_back(base[j]);if(inh[part[j]]==bool(type))b.push_back(part[j]);}
                if(a!=b)return 1;
            }
        }
        // Positive, negative and signed-zero rewards; include full-scale,
        // identity and underflow-safe small budgets. All valid weights
        // are nonnegative, including -0 and subnormals.
        float reward[]={trial%4==0?1.f:trial%4==1?-1.f:trial%4==2?0.f:-0.f};
        float budget=trial%7==0?tiny:trial%7==1?1000.f:trial%7==2?.0625f:float(1+rng()%64)/16.f;
        NeuralShape s={n,4,1,1,0,e};
        LearningConstants c={.98f,.92f,.77f,.03125f,.025f,.015625f,0.f,4.f,budget,budget*(16.f*std::numeric_limits<float>::epsilon())};
        for(int i=0;i<n;++i){
            va[i]=vb[i]=rng()%17!=0;
            float total=0.f;
            for(int j=ptr[i];j<ptr[i+1];++j)total=total+(inh[base[j]]?0.f:base_w[base[j]]);
            float f=(total>budget&&reward[0]!=0.f)?budget/(total>0?total:1.f):1.f;
            if(f==1.f)++identity;else ++nonidentity;
        }
        // Invalid nonfinite and original-weight mismatch fixtures; compare
        // rejection exactly and compare all accepted state bitwise.
        if(e && trial%23==0)base_w[0]=std::numeric_limits<float>::quiet_NaN();
        if(e && trial%29==0)base_w[e-1]=std::numeric_limits<float>::infinity();
        if(e && trial%31==0)original[0]=-42.f;
        if(e && trial%37==0)base_w[e/2]=-tiny;
        if(e && trial%41==0)base_w[e/2]=-1.f;
        auto part_w=base_w;
        first_reads=second_reads=0;
        for(int j=0;j<128;++j){blockIdx.x=0;threadIdx.x=j;
            original_budget(base_w.data(),original.data(),inh.get(),post.data(),ptr.data(),base.data(),reward,va.get(),s,c,0);}
        if(first_reads!=e||second_reads!=e)return 2;
        first+=first_reads;second0+=second_reads;
        first_reads=second_reads=0;
        for(int j=0;j<128;++j){blockIdx.x=0;threadIdx.x=j;
            partition_budget(part_w.data(),original.data(),inh.get(),post.data(),ptr.data(),part.data(),reward,vb.get(),s,c,0);}
        if(first_reads!=e||second_reads!=e-local_inh)return 3;
        second1+=second_reads;inh_total+=local_inh;
        for(int i=0;i<n;++i){
            if(va[i]!=vb[i])return 4;
            if(!va[i])++invalid_flags;
            for(int j=ptr[i];j<ptr[i+1];++j){
                int r=base[j];
                // Invalid rows never commit. On every accepted row compare
                // full weight bits including signed zeros.
                if(va[i]){if(std::memcmp(&base_w[r],&part_w[r],sizeof(float)))return 5;++accepted;}
                ++positions;
            }
        }
        // The second pass cannot mutate even rejected inhibitory weights.
        for(int r=0;r<e;++r)if(inh[r]&&std::memcmp(&base_w[r],&part_w[r],sizeof(float)))return 6;
        targets+=n;
        // Malformed row IDs and target ownership are still checked before
        // the second pass. Verify no mutation on affected target.
        for(int i=0;i<n;++i)if(ptr[i]<ptr[i+1]){
            int j=ptr[i],r0=part[j],old0=base[j];
            auto before0=base_w,before1=part_w;va[i]=vb[i]=true;
            base[j]=-1;part[j]=-1;threadIdx.x=i;blockIdx.x=0;
            original_budget(base_w.data(),original.data(),inh.get(),post.data(),ptr.data(),base.data(),reward,va.get(),s,c,0);
            partition_budget(part_w.data(),original.data(),inh.get(),post.data(),ptr.data(),part.data(),reward,vb.get(),s,c,0);
            if(va[i]||vb[i]||std::memcmp(before0.data(),base_w.data(),e*sizeof(float))||
               std::memcmp(before1.data(),part_w.data(),e*sizeof(float)))return 7;
            base[j]=old0;part[j]=r0;++rejected;break;
        }
    }
    // A corrupted inhibitory-before-excitatory candidate partition must
    // reject before scaling any edge, rather than silently dropping a row.
    {
        float w[]={.25f,.5f},orig[]={.25f,.5f},rw[]={1.f};
        bool inh[]={true,false},valid[]={true};
        int64_t post[]={0,0};int ptr[]={0,2},rows[]={0,1};
        NeuralShape s={1,4,1,1,0,2};LearningConstants c={1,1,1,1,1,1,0,4,.25f,1e-4f};
        blockIdx.x=threadIdx.x=0;
        partition_budget(w,orig,inh,post,ptr,rows,rw,valid,s,c,0);
        if(valid[0]||w[0]!=.25f||w[1]!=.5f)return 8;
    }
    // A row belonging to another target must be rejected before scaling
    // by both kernels, even if its index is otherwise in bounds.
    {
        float a[]={.25f,.5f},b[]={.25f,.5f},orig[]={.25f,.5f},rw[]={1.f};
        bool inh[]={false,false},va[]={true,true},vb[]={true,true};
        int64_t post[]={0,1};int ptr[]={0,1,2},rows[]={1,0};
        NeuralShape s={2,4,1,1,0,2};LearningConstants c={1,1,1,1,1,1,0,4,.125f,1e-4f};
        blockIdx.x=threadIdx.x=0;
        original_budget(a,orig,inh,post,ptr,rows,rw,va,s,c,0);
        partition_budget(b,orig,inh,post,ptr,rows,rw,vb,s,c,0);
        if(va[0]||vb[0]||a[0]!=.25f||a[1]!=.5f||b[0]!=.25f||b[1]!=.5f)return 10;
    }
    if(second0-second1!=inh_total)return 9;
    std::cout<<targets<<" target rows; "<<positions<<" visited edge-weight positions; "<<accepted<<" accepted bitwise FP32 weights; "
      <<identity<<" identity and "<<nonidentity<<" nonidentity factors; "
      <<invalid_flags<<" matched prior/rejected flags; "<<rejected<<" corrupt row cases rejected; "
      <<first<<" first-pass visits each, "<<second0<<" vs "<<second1<<" second-pass visits, "
      <<inh_total<<" inhibitory re-visits avoided\n";
}
"""


class TestCudaBudgetPartition(unittest.TestCase):
    def test_only_budget_kernel_and_matching_compiler_interface(self):
        a,b=assembled_baseline()
        self.assertEqual((a["name"],b["name"]),(BASE_NAME,CANDIDATE_NAME))
        self.assertEqual({k:v for k,v in a.items() if k not in {"name","cuda_sources"}},
                         {k:v for k,v in b.items() if k not in {"name","cuda_sources"}})
        old,new=a["cuda_sources"],b["cuda_sources"]
        i=old.index("__global__ void apply_budget(");j=old.index("\n}",i)+2
        m=new.index("__global__ void apply_budget(");n=new.index("\n}",m)+2
        self.assertEqual(old[:i],new[:m]);self.assertEqual(old[j:],new[n:])
        self.assertIn("inh_ok=inh_ok&&isfinite(w)&&w==original[row];",new[m:n])
        self.assertIn("if(seen_inh){valid[i]=false;return;}",new[m:n])
        self.assertIn("for(int j=begin;j<exc_end;++j)",new[m:n])
        self.assertNotEqual(old[i:j],new[m:n])
        with self.assertRaises(RuntimeError):partitioned_budget_source(old.replace("valid[i]=valid[i]&&ok&&isfinite(result)","valid[i]=ok&&isfinite(result)"))

    def test_independent_layout_reference(self):
        post=[1,0,1,0,0,1];inh=[True,False,False,True,False,True]
        ptr=[0,3,6];rows=[1,3,4,0,2,5]
        self.assertEqual(partition_reference(post,inh,ptr,rows),[1,4,3,2,0,5])
        self.assertEqual(partition_reference([],[],[0,0],[]),[])
        for defective in ([0,3,4],[1,3,6],[0,4,6]):
            with self.assertRaises(ValueError):partition_reference(post,inh,defective,rows)
        with self.assertRaises(ValueError):partition_reference(post,inh,ptr,[3,1,4,0,2,5])
        with self.assertRaises(ValueError):partition_reference(post,inh,ptr,[1,1,4,0,2,5])
        with self.assertRaises(ValueError):partition_reference(post,[1]*6,ptr,rows)

    def test_candidate_changes_only_independently_verified_budget_guard(self):
        root=Path(__file__).resolve().parents[1]/"evaluation"
        tree=ast.parse((root/"native_cuda_budget_partition_learning_circuit.py").read_text())
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef))
        ctor=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="__init__")
        self.assertEqual([x.arg for x in ctor.args.args],["self","config"])
        self.assertIsNone(ctor.args.kwarg);self.assertEqual(ctor.args.kwonlyargs,[])
        class Tensor:
            def __init__(self,x):self.x=x
            def clone(self):return Tensor(self.x)
        class Parent:
            def __init__(self,config,**kwargs):
                self.opts=kwargs;self._native_budget=True;self._native_chunk=SimpleNamespace(__name__=BASE_NAME)
                self._native_layout=(Tensor("projection"),)
                self._budget_layout=(Tensor("ptr"),Tensor("rows"))
                self._native_layout_guard=(Tensor("projection"),Tensor("ptr"),Tensor("rows"),Tensor("delay"))
                self._learner=SimpleNamespace(graph="canonical")
        partition=Mock(side_effect=lambda g,layout:(layout[0],Tensor("verified partition")))
        ns={"native":SimpleNamespace(NativeCudaChunkLearningCircuit=Parent,__file__=root/"native_cuda_learning_chunk.py"),
            "Path":Path,"BASE_NAME":BASE_NAME,"CANDIDATE_NAME":CANDIDATE_NAME,
            "torch":SimpleNamespace(equal=lambda a,b:a.x==b.x),"partitioned_budget_layout":partition,
            "assert_candidate_sources":Mock(),"build_candidate":Mock(return_value=SimpleNamespace(__name__=CANDIDATE_NAME))}
        exec(compile(ast.Module(body=[cls],type_ignores=[]),"guard-check","exec"),ns)
        candidate=ns[cls.name];cfg=SimpleNamespace(max_delay=4)
        for flag in ("budget_identity","zero_reward","edge_phase","single_pass","compact_indices","four_delay_projection"):
            with self.assertRaises(TypeError):candidate(cfg,**{flag:True})
        partition.assert_not_called()
        obj=candidate(cfg)
        self.assertEqual(tuple(t.x for t in obj._native_layout_guard),("projection","ptr","verified partition","delay"))
        self.assertIsNot(obj._native_layout_guard[2],obj._budget_layout[1])
        self.assertEqual(obj.opts,dict(skip_zero_reward=True,skip_inactive_projection=True,compact_indices=False,
                                      four_delay_projection=False,budget_identity=False,budget_identity_profile=False))
        self.assertEqual(obj._native_chunk.__name__,CANDIDATE_NAME)

    @unittest.skipUnless(shutil.which("c++") and os.name!="nt","optional host C++ compiler")
    def test_actual_generated_budget_arithmetic_exact_and_counts(self):
        a,b=assembled_baseline();old,new=a["cuda_sources"],b["cuda_sources"]
        src=PRE+extract(old,"struct NeuralShape","};")+"\n"+extract(old,"struct LearningConstants","};")+"\n"
        src+=budget_kernel(old,"original_budget",True)+"\n"+budget_kernel(new,"partition_budget",True)+"\n"+MAIN
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"proof.cc";exe=Path(tmp)/"proof";p.write_text(src)
            q=subprocess.run(["c++","-std=c++17","-O2","-ffp-contract=off","-fno-fast-math",str(p),"-o",str(exe)],capture_output=True,text=True,timeout=60)
            self.assertEqual(q.returncode,0,q.stderr)
            r=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            self.assertIn("inhibitory re-visits avoided",r.stdout)
            print(r.stdout.strip())

    def test_optional_cpu_tensor_layout_no_mutation(self):
        try:import torch
        except ImportError:self.skipTest("optional PyTorch dependency unavailable")
        from evaluation.native_cuda_budget_partition_layout import partitioned_budget_layout
        g=SimpleNamespace(n_post=2,edge_count=6,device=torch.device("cpu"),
                          post_indices=torch.tensor([1,0,1,0,0,1],dtype=torch.int64),
                          is_inhibitory=torch.tensor([True,False,False,True,False,True]))
        ptr=torch.tensor([0,3,6],dtype=torch.int32);rows=torch.tensor([1,3,4,0,2,5],dtype=torch.int32)
        newptr,newrows=partitioned_budget_layout(g,(ptr,rows))
        self.assertIs(newptr,ptr)
        self.assertEqual(newrows.tolist(),[1,4,3,2,0,5])
        self.assertEqual(rows.tolist(),[1,3,4,0,2,5])
        self.assertEqual(ptr.tolist(),[0,3,6])
        self.assertEqual(g.post_indices.tolist(),[1,0,1,0,0,1])
        for bad in ([1,1,4,0,2,5],[3,1,4,0,2,5],[0,3,4,1,2,5]):
            with self.assertRaises(ValueError):
                partitioned_budget_layout(g,(ptr,torch.tensor(bad,dtype=torch.int32)))

    def test_optional_actual_cuda_full_learning(self):
        try:import torch
        except ImportError:self.skipTest("optional PyTorch dependency unavailable")
        if not torch.cuda.is_available() or torch.version.cuda is None:self.skipTest("requires actual NVIDIA CUDA")
        from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
        from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
        from evaluation.native_cuda_learning_chunk import NativeCudaChunkLearningCircuit
        from evaluation.native_cuda_budget_partition_learning_circuit import NativeCudaBudgetPartitionLearningCircuit
        from evaluation.heterogeneous_learning_benchmark import learning_workload,condition,_check_prepared
        from evaluation.native_metal_tiled_validation import assert_exact_sections,cpu_sections
        cfg,drive,signal,limit=learning_workload(4096,16,torch.device("cuda"))
        cfg,signal=condition(cfg,signal,limit,"competitive")
        base=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,four_delay_projection=False,budget_identity=False)
        cand=NativeCudaBudgetPartitionLearningCircuit(cfg)
        g=cfg.connectivity;ptr,rows=base._budget_layout
        expected=partition_reference(g.post_indices.cpu().tolist(),g.is_inhibitory.cpu().tolist(),ptr.cpu().tolist(),rows.cpu().tolist())
        self.assertEqual(cand._budget_layout[1].cpu().tolist(),expected)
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
