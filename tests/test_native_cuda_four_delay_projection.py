"""Source-level and host-executed exact CUDA emission regression."""
import ast
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from evaluation.native_cuda_four_delay_projection import four_delay_active_projection_source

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
    return emit(source).replace("__global__ ","").replace("emit_project(",name+"(")


HARNESS=r"""
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <vector>
using std::isfinite;
struct EmitShape { int64_t b,n,e,d,slots,step; };
struct Dim { unsigned x; };
Dim blockIdx,blockDim,threadIdx;
"""

MAIN=r"""
int main(){
    std::mt19937 rng(6062);
    const int sizes[]={1,7,31,32,33,64,65,97,128,129};
    long trials=0,targets=0,cells=0,invalid=0;
    blockDim.x=128;
    for(int trial=0;trial<1000;++trial){
        int n=sizes[trial%10],d=4,blocks=(n+31)/32,step=rng()%4;
        std::vector<int> degree(n),ptr(blocks+1);
        std::unique_ptr<bool[]> present(new bool[8]), sp(new bool[n]);
        bool any=false;
        for(int g=0;g<8;++g){present[g]=(trial%7!=0)&&rng()%2;any|=present[g];}
        int e=0;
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
            for(int r=0;r<degree[i];++r){int g=rng()%8;while(!present[g])g=(g+1)%8;groups.push_back(g);}
            std::sort(groups.begin(),groups.end());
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
        for(int j=0;j<((n+127)/128)*128;++j){
            blockIdx.x=j/128;threadIdx.x=j%128;
            original(sp.get(),weights.data(),ptr.data(),degree.data(),key.data(),rows.data(),present.get(),
                     ae.data(),ai.data(),av.get(),s);
            candidate(sp.get(),weights.data(),ptr.data(),degree.data(),key.data(),rows.data(),present.get(),
                     be.data(),bi.data(),bv.get(),s);
        }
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
    std::cout<<trials<<" exact trials, "<<targets<<" targets, "<<cells
             <<" bitwise ring positions, "<<invalid<<" overflowing degrees rejected\n";
}
"""


class FourDelayCudaTests(unittest.TestCase):
    def test_source_only_addressing_and_domain(self):
        base=baseline_source();new=four_delay_active_projection_source(base)
        old,k=emit(base),emit(new)
        self.assertIn('TORCH_CHECK(d==4,',new)
        self.assertIn('int64_t(base)+(int64_t(end)-1)*32+lane>=bound',k)
        self.assertNotIn('id/s.n',k);self.assertNotIn('id%s.n',k);self.assertNotIn('%s.d',k)
        self.assertIn('slot=(int(s.step)+delay)&3',k)
        self.assertIn('if(sp[source])sum=sum+weights[row];',k)
        for token in ('source<0','row<0','group<g','packed<0','!present[g]',
                      'ok[id]=ok[id]&&valid&&rank==end','ring[pos]=next;'):
            self.assertIn(token,k)
        fp=r'float sum=0\.0f;|float next=ring\[pos\]\+sum;|valid=valid&&isfinite\(sum\).*?;'
        import re
        self.assertEqual(re.findall(fp,old),re.findall(fp,k))
        self.assertEqual(base[:base.index(old)],new[:new.index(k)])
        self.assertEqual(base[base.index(old)+len(old):],
                         new[new.index(k)+len(k):].replace('    TORCH_CHECK(d==4,"specialized native projection requires exactly four delays");\n',''))
        with self.assertRaises(RuntimeError):
            four_delay_active_projection_source(base.replace("int64_t id=", "int id="))
        with self.assertRaises(RuntimeError):
            four_delay_active_projection_source(base.replace("ok[id]=ok[id]&&valid", "ok[id]=valid"))

    @unittest.skipUnless(shutil.which("c++") and os.name!="nt","optional host C++ compiler")
    def test_host_generated_projection_exact(self):
        base=baseline_source();new=four_delay_active_projection_source(base)
        src=HARNESS+as_host(base,"original")+as_host(new,"candidate")+MAIN
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"check.cc";exe=Path(tmp)/"check";p.write_text(src)
            subprocess.run(["c++","-std=c++17","-O2","-ffp-contract=off",str(p),"-o",str(exe)],
                           check=True,capture_output=True,text=True,timeout=30)
            result=subprocess.run([str(exe)],check=True,capture_output=True,text=True,timeout=30)
            self.assertIn("1000 exact trials, 58700 targets, 469600 bitwise ring positions, 58700 overflowing degrees rejected",result.stdout)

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
        from evaluation.heterogeneous_learning_benchmark import learning_workload,condition,_check_prepared
        from evaluation.native_metal_tiled_validation import assert_exact_sections,cpu_sections
        cfg,drive,signal,limit=learning_workload(4096,16,torch.device("cuda"))
        cfg,signal=condition(cfg,signal,limit,"competitive")
        base=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True)
        candidate=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True,four_delay_projection=True)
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
