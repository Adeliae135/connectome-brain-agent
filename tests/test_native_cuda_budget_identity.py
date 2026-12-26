"""Exact host-stage regression and optional actual CUDA learning diagnostic."""
import ast
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from evaluation.native_cuda_budget_identity import budget_identity_source,budget_profile_source,summarize_counts


def checked_source():
    path=Path(__file__).resolve().parents[1]/"evaluation/native_cuda_learning_chunk.py"
    ns={"projection_kernel":lambda:"PROJECTION_TEMPLATE","native_neural_math":lambda:"NEURAL_TEMPLATE"}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ("SIGNATURE","CUDA_SOURCE") for t in node.targets):
            exec(compile(ast.Module(body=[node],type_ignores=[]),"checked-native-budget-source","exec"),ns)
    return ns["CUDA_SOURCE"],ns["SIGNATURE"]


def extract(source):
    i=source.index("__global__ void apply_budget(");j=source.index("\n}",i)+2
    return source[i:j]


def as_host(source,name):
    return extract(source).replace("__global__ ","").replace("apply_budget(",name+"(")


HARNESS=r"""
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
struct NeuralShape {int64_t n,d,t,sub,start,e;};
struct LearningConstants {float da,dp,de,ap,am,lr,lo,hi,budget,tolerance;};
struct Dim{unsigned x;};
Dim blockIdx,blockDim,threadIdx;
"""

MAIN=r"""
int main(){
    constexpr int n=64,steps=32;
    std::mt19937 rng(6062);
    long identity=0,scaled=0,valid_rows=0,invalid_rows=0,signed_zeros=0;
    blockDim.x=128;blockIdx.x=0;
    for(int trial=0;trial<1000;++trial){
        std::vector<int> ptr(n+1),deg(n);
        for(int i=0;i<n;++i){deg[i]=rng()%21;ptr[i+1]=ptr[i]+deg[i];}
        int e=ptr[n];
        std::vector<int> rows(e);std::iota(rows.begin(),rows.end(),0);std::shuffle(rows.begin(),rows.end(),rng);
        std::vector<int64_t> target(e);
        std::vector<float> a(e),orig(e);
        std::unique_ptr<bool[]> inh(new bool[e]),va(new bool[n]),vb(new bool[n]),vc(new bool[n]);
        for(int i=0;i<n;++i)for(int j=ptr[i];j<ptr[i+1];++j){
            int k=rows[j];target[k]=i;inh[k]=(rng()%5==0);
            int kind=rng()%8;float w=kind==0?-0.f:kind==1?0.f:kind==2?std::numeric_limits<float>::denorm_min():float(rng()%1024)/1024.f;
            a[k]=orig[k]=w;
            if(trial%19==0&&j==ptr[i])a[k]=std::numeric_limits<float>::quiet_NaN();
            if(trial%23==0&&j==ptr[i])a[k]=std::numeric_limits<float>::infinity();
            if(trial%29==0&&j==ptr[i])a[k]=-1.f;
            if(trial%31==0&&j==ptr[i]){inh[k]=true;orig[k]=2.f;}
            if(trial%37==0&&j==ptr[i]){inh[k]=false;a[k]=2.f;}
        }
        float reward[steps]={};int t=rng()%steps;
        reward[t]=(trial%7==0?0.f:(trial%3==0?1.f:-1.f));
        float budget=(trial%4==0?24.f:float(1+rng()%8)*0.25f);
        LearningConstants c={0,0,0,0,0,0,0.f,1.f,budget,budget*16*std::numeric_limits<float>::epsilon()};
        NeuralShape s={n,4,steps,2,0,e};
        auto b=a,d=a;
        std::vector<uint8_t> flags(n*steps,0);
        for(int i=0;i<n;++i){
            va[i]=vb[i]=vc[i]=i%13!=0;
            threadIdx.x=i;
            // Compute the same ordered pre-budget total independently; verify
            // the actual diagnostic does not infer identity from zero reward.
            float total=0.f;
            for(int j=ptr[i];j<ptr[i+1];++j){int row=rows[j];total=total+(inh[row]?0.f:a[row]);}
            float factor=(total>budget&&reward[t]!=0.f)?budget/(total>0?total:1.f):1.f;
            original(a.data(),orig.data(),inh.get(),target.data(),ptr.data(),rows.data(),reward,va.get(),s,c,t);
            candidate(b.data(),orig.data(),inh.get(),target.data(),ptr.data(),rows.data(),reward,vb.get(),s,c,t);
            diagnostic(d.data(),orig.data(),inh.get(),target.data(),ptr.data(),rows.data(),reward,vc.get(),s,c,t,flags.data());
            if(va[i]!=vb[i]||va[i]!=vc[i])return 1;
            if(flags[t*n+i]!=(factor==1.f?1:2))return 2;
            if(flags[t*n+i]==1)++identity;else ++scaled;
            if(va[i]){
                ++valid_rows;
                for(int j=ptr[i];j<ptr[i+1];++j){
                    int k=rows[j];
                    if(std::memcmp(&a[k],&b[k],sizeof(float))||std::memcmp(&a[k],&d[k],sizeof(float)))return 3;
                    if(a[k]==0.f&&std::signbit(a[k]))++signed_zeros;
                }
            }else ++invalid_rows;
        }
        for(int x=0;x<steps;++x)if(x!=t)for(int i=0;i<n;++i)if(flags[x*n+i]!=0)return 4;
    }
    // Nonidentity scaling must not impose identity-only unscaled bounds.
    {
        float a[]={2.f},b[]={2.f},d[]={2.f},orig[]={2.f},reward[]={1.f};
        bool inh[]={false},va[]={true},vb[]={true},vc[]={true};
        int64_t target[]={0};int ptr[]={0,1},rows[]={0};uint8_t flags[]={0};
        NeuralShape s={1,4,1,2,0,1};LearningConstants c={0,0,0,0,0,0,0.f,1.f,1.f,0.f};
        threadIdx.x=0;
        original(a,orig,inh,target,ptr,rows,reward,va,s,c,0);
        candidate(b,orig,inh,target,ptr,rows,reward,vb,s,c,0);
        diagnostic(d,orig,inh,target,ptr,rows,reward,vc,s,c,0,flags);
        if(!va[0]||!vb[0]||!vc[0]||a[0]!=1.f||b[0]!=1.f||d[0]!=1.f||flags[0]!=2)return 5;
        // Bad row returns failure, with no diagnostic marker for that target.
        rows[0]=1;flags[0]=0;va[0]=vb[0]=vc[0]=true;
        original(a,orig,inh,target,ptr,rows,reward,va,s,c,0);
        candidate(b,orig,inh,target,ptr,rows,reward,vb,s,c,0);
        diagnostic(d,orig,inh,target,ptr,rows,reward,vc,s,c,0,flags);
        if(va[0]||vb[0]||vc[0]||flags[0]!=0)return 6;
    }
    if(identity==0||scaled==0||valid_rows==0||invalid_rows==0||signed_zeros==0)return 7;
    std::cout<<"1000 trials, "<<identity+scaled<<" target applications; "
             <<identity<<" identity, "<<scaled<<" scaled, "<<valid_rows<<" valid, "
             <<invalid_rows<<" rejected, "<<signed_zeros<<" signed-zero weights preserved\n";
}
"""


class CudaBudgetIdentityTests(unittest.TestCase):
    def test_projection_and_budget_variants_refuse_stack_without_cuda(self):
        path=Path(__file__).resolve().parents[1]/"evaluation/native_cuda_learning_chunk.py"
        tree=ast.parse(path.read_text())
        builder=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="build_chunk")
        clazz=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="NativeCudaChunkLearningCircuit")
        ctor=next(x for x in clazz.body if isinstance(x,ast.FunctionDef) and x.name=="__init__")
        builder.decorator_list=[]
        ns={}
        exec(compile(ast.Module(body=[builder,ctor],type_ignores=[]),"checked-unstacked-guard","exec"),ns)
        for profiler in (False,True):
            with self.assertRaisesRegex(ValueError,"must not be stacked"):
                ns["build_chunk"](True,False,True,True,profiler)
            with self.assertRaisesRegex(ValueError,"must not be stacked"):
                ns["__init__"](object(),object(),skip_inactive_projection=True,
                    four_delay_projection=True,budget_identity=True,budget_identity_profile=profiler)

    def test_transform_budget_only_and_scaled_path_unchanged(self):
        base,sig=checked_source();new=budget_identity_source(base)
        a,b=extract(base),extract(new)
        self.assertEqual(base[:base.index(a)],new[:new.index(b)])
        self.assertEqual(base[base.index(a)+len(a):],new[new.index(b)+len(b):])
        self.assertEqual(a[a.index("    float result=0.0f;"):],b[b.index("    float result=0.0f;"):])
        self.assertIn("valid[i]=valid[i]&&ok&&identity_ok&&(total-c.budget<=c.tolerance);",b)
        self.assertIn("return;",b[b.index("if(factor==1.0f)"):])
        prof,psig=budget_profile_source(new,sig)
        self.assertTrue(psig.endswith("constants,torch::Tensor budget_flags)"))
        self.assertIn("budget_flags[t*s.n+i]=factor==1.0f?1:2;",extract(prof))
        self.assertIn("budget_enabled&&t<=32",prof)
        self.assertIn("check_projection_tensor(budget_flags,{t,n},at::kByte,device)",prof)
        with self.assertRaises(RuntimeError):
            budget_identity_source(base.replace("    float result=0.0f;","    float result=1.0f;"))
        with self.assertRaises(RuntimeError):
            budget_profile_source(base,sig)

    def test_count_summary_refuses_missing_unknown_and_wrong_edges(self):
        rows=summarize_counts([0,2],[0,1],[0,3],[0,9],[0,1],[False,True],3,10)
        self.assertEqual(rows,[{"step":1,"identity_targets":2,"scaled_targets":1,
                               "identity_edges":9,"scaled_edges":1}])
        for args in (([0],[0],[1],[0],[0],[False],3,10),
                     ([2],[1],[3],[7],[1],[True],3,10),
                     ([2],[0],[3],[10],[0],[True],3,10),
                     ([0],[3],[3],[5],[5],[True],3,10),
                     ([True],[2],[3],[1],[9],[True],3,10),
                     ([3],[0],[3],[10],[0],[1],3,10)):
            with self.assertRaises(ValueError):summarize_counts(*args)

    @unittest.skipUnless(shutil.which("c++") and os.name!="nt","optional host C++ compiler")
    def test_host_source_exact_validity_signed_bits_and_diagnostic(self):
        base,sig=checked_source();new=budget_identity_source(base);prof,_=budget_profile_source(new,sig)
        src=HARNESS+as_host(base,"original")+as_host(new,"candidate")+as_host(prof,"diagnostic")+MAIN
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"check.cc";exe=Path(tmp)/"check";p.write_text(src)
            try:
                subprocess.run(["c++","-std=c++17","-O2","-ffp-contract=off",str(p),"-o",str(exe)],
                               check=True,capture_output=True,text=True,timeout=30)
            except subprocess.CalledProcessError as exc:
                self.fail(exc.stderr)
            result=subprocess.run([str(exe)],check=True,capture_output=True,text=True,timeout=30)
            self.assertIn("1000 trials, 64000 target applications;",result.stdout)
            print(result.stdout.strip())

    def test_optional_actual_cuda_profile_and_restore(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch dependency unavailable")
        if not torch.cuda.is_available() or torch.version.cuda is None:
            self.skipTest("requires actual CUDA")
        from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
        from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
        from evaluation.native_cuda_learning_chunk import NativeCudaChunkLearningCircuit
        from evaluation.heterogeneous_learning_benchmark import learning_workload,condition,_check_prepared
        from evaluation.native_metal_tiled_validation import assert_exact_sections,cpu_sections
        cfg,drive,signal,limit=learning_workload(4096,16,torch.device("cuda"))
        cfg,signal=condition(cfg,signal,limit,"competitive")
        old=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,four_delay_projection=False)
        new=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,four_delay_projection=False,budget_identity=True)
        prof=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,four_delay_projection=False,budget_identity=True,budget_identity_profile=True)
        a=old.simulate(drive,modulator=signal);b=new.simulate(drive,modulator=signal)
        c=prof.simulate(drive,modulator=signal)
        assert [x["step"] for x in prof.last_budget_identity_profile]==[5,13]
        for row in prof.last_budget_identity_profile:
            assert row["identity_targets"]+row["scaled_targets"]==4096
            assert row["identity_edges"]+row["scaled_edges"]==4096*16
        independent=PreparedLearningCircuit(cfg).simulate(drive,modulator=signal)
        _check_prepared(independent,b,cfg)
        first=prof.simulate(drive[:8],modulator=signal[:8])
        restored=HeterogeneousCircuitState.from_sections(first.final_state.to_sections(cfg),cfg,expected_logical_step=8)
        last=prof.simulate(drive[8:],initial_state=restored,modulator=signal[8:])
        sections=lambda x:cpu_sections(x.final_state.to_sections(cfg))
        for x in (b,c,last):assert_exact_sections(sections(a),sections(x))
        for field in ("spikes","voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            for x in (b,c):assert_exact_sections(getattr(a,field),getattr(x,field))
            assert_exact_sections(getattr(a,field),torch.cat([getattr(first,field),getattr(last,field)]))


if __name__=="__main__":
    unittest.main()
