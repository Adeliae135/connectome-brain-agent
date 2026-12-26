"""Exact source-transform and host FP32 checks (not GPU timings)."""
import ast
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from evaluation.metal_register_bin_projection import register_bin_projection_source


def shader_inputs():
    """Read the checked source templates without importing PyTorch."""
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "evaluation/native_metal_learning_chunk.py").read_text())
    selected = [node for node in tree.body if
                (isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "METAL_SOURCE" for t in node.targets))
                or (isinstance(node, ast.FunctionDef) and node.name in
                    ("single_pass_projection_source", "projection_word_source"))]
    ns = {}
    exec(compile(ast.Module(body=selected, type_ignores=[]), "checked-source", "exec"), ns)
    return ns


def emission_source(source):
    return source[source.index("kernel void emit_project("):source.index("inline float clip_local")]


def host_function(source, name):
    x = re.sub(r"\[\[[^\]]+\]\]", "", emission_source(source))
    x = re.sub(r"\b(?:device|constant|kernel)\s+", "", x)
    return x.replace("emit_project(", name + "(")


HARNESS = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <random>
#include <vector>
#include <iostream>
using uchar=unsigned char;
using uint=unsigned int;
using std::isfinite;
"""

MAIN = r"""
int main(){
    constexpr int n=64,d=4,steps=4;
    std::mt19937 rng(6062);
    long cases=0,neuron_checks=0,cell_checks=0;
    for(int trial=0;trial<1000;++trial){
        int t=rng()%steps;
        int start=rng()%d;
        std::vector<int> degree(n),ptr(3),target_ptr(n+1);
        std::vector<uchar> present(8),sp(n*steps);
        std::vector<int> key;
        std::vector<float> weights;
        for(auto &p:present)p=trial%7==0?0:uchar(rng()%2);
        for(auto &p:sp)p=uchar(rng()%2);
        for(int i=0;i<n;++i){
            degree[i]=int(rng()%17);
            if(std::none_of(present.begin(),present.end(),[](int p){return p==1;}))degree[i]=0;
            target_ptr[i+1]=target_ptr[i]+degree[i];
        }
        int e=target_ptr[n];
        ptr[1]=32*(*std::max_element(degree.begin(),degree.begin()+32));
        ptr[2]=ptr[1]+32*(*std::max_element(degree.begin()+32,degree.end()));
        key.assign(std::max(1,ptr[2]),-1);
        for(int i=0;i<n;++i){
            std::vector<int> groups;
            for(int r=0;r<degree[i];++r){
                int g=rng()%8;
                while(!present[g])g=(g+1)%8;
                groups.push_back(g);
            }
            std::sort(groups.begin(),groups.end());
            for(int r=0;r<degree[i];++r){
                // Same-group additions deliberately include magnitude gaps,
                // duplicate sources, signed zero and rounding-sensitive terms.
                int source=rng()%n,g=groups[r];
                key[ptr[i/32]+r*32+i%32]=source | (g<<6) | (r<<9);
                unsigned k=rng()%7;
                float w= k==0?-0.f:k==1?0.f:k==2?16777216.f:k==3?1.f:
                         float(rng()%65536)/65536.f;
                weights.push_back(w);
            }
        }
        if(weights.empty())weights.push_back(0.f);
        std::vector<float> ae(n*d),ai(n*d);
        for(auto* a:{&ae,&ai})
            for(auto &x:*a)x=rng()%3==0?-0.f:float(rng()%1024)*0.25f;
        auto be=ae,bi=ai;
        std::vector<int> av(n,1),bv(n,1);
        // Preexisting failure flags must remain false.
        if(trial%11==0){av[17]=0;bv[17]=0;}
        int sh[]={n,d,start,steps,2,e,ptr[2]};
        for(int i=0;i<n;++i){
            original(sp.data(),weights.data(),ptr.data(),degree.data(),key.data(),target_ptr.data(),present.data(),
                     ae.data(),ai.data(),av.data(),sh,&t,i);
            transformed(sp.data(),weights.data(),ptr.data(),degree.data(),key.data(),target_ptr.data(),present.data(),
                     be.data(),bi.data(),bv.data(),sh,&t,i);
        }
        if(av!=bv||std::memcmp(ae.data(),be.data(),n*d*sizeof(float))||
          std::memcmp(ai.data(),bi.data(),n*d*sizeof(float)))return 1;
        ++cases;neuron_checks+=n;cell_checks+=2*n*d;
        // Invalid out-of-range packed row must mark the target invalid.
        for(int i=0;i<n;++i)if(degree[i]){
            key[ptr[i/32]+i%32]= (32<<9)|((key[ptr[i/32]+i%32]>>6&7)<<6);
            av[i]=bv[i]=1;
            original(sp.data(),weights.data(),ptr.data(),degree.data(),key.data(),target_ptr.data(),present.data(),
                     ae.data(),ai.data(),av.data(),sh,&t,i);
            transformed(sp.data(),weights.data(),ptr.data(),degree.data(),key.data(),target_ptr.data(),present.data(),
                     be.data(),bi.data(),bv.data(),sh,&t,i);
            if(av[i]!=0||bv[i]!=0)return 2;
            break;
        }
    }
    std::cout<<cases<<" exact random graph/step trials, "<<neuron_checks
             <<" target checks, "<<cell_checks<<" bitwise pending cells\n";
}
"""


class RegisterBinTests(unittest.TestCase):
    def build(self, bits):
        ns = shader_inputs()
        return ns["projection_word_source"](ns["single_pass_projection_source"](ns["METAL_SOURCE"]), bits)

    def test_target_stage_only_and_all_guards(self):
        for bits in ((6,3),(12,3),(18,3),(20,3)):
            with self.subTest(bits=bits):
                old=self.build(bits);new=register_bin_projection_source(old,bits)
                body=emission_source(new)
                self.assertEqual(old.split("kernel void emit_project(")[0],
                                 new.split("kernel void emit_project(")[0])
                self.assertEqual(old.split("inline float clip_local")[1],new.split("inline float clip_local")[1])
                self.assertNotIn("while(g<group)",body)
                self.assertIn("rank<end",body)
                self.assertIn("group<previous_group",body)
                for token in ("packed<0", "source>=n", "row>=e", "row_end-row_base!=end",
                              "offset>=row_end-row_base", "!present[group]", "valid&&rank==end"):
                    self.assertIn(token,body)
                for g in range(8):
                    self.assertIn(f"case {g}:s{g}=s{g}+weight;break;",body)
                    self.assertIn(f"if(present[{g}])",body)
                    self.assertIn(f"isfinite(s{g})",body)
                    self.assertIn(f"+s{g};",body)
                with self.assertRaises(RuntimeError):
                    register_bin_projection_source(old.replace("ring[pos]=next;","ring[pos]=0.0f;"),bits)

    def test_invalid_specialization(self):
        for bits in ((6,2),(18,4),(True,3),(21,3),(-2,3)):
            with self.assertRaises(ValueError):
                register_bin_projection_source(self.build((6,3)),bits)

    def test_optional_actual_mps_learning_restore(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch dependency unavailable")
        if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
            self.skipTest("requires actual Metal shader execution")
        from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
        from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
        from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
        from evaluation.native_metal_large_sparse import create_sparse_workload
        from evaluation.native_metal_streamed_drive import make_chunk
        from evaluation.native_metal_combined_scale import COMMON
        from evaluation.native_metal_vector_output import exact_signed
        from evaluation.native_metal_tiled_validation import cpu_sections, assert_exact_sections
        from evaluation.heterogeneous_learning_benchmark import _check_prepared

        device=torch.device("mps")
        cfg,base=create_sparse_workload(4096,device)
        drive,signal=make_chunk(base,0,16,device)
        args=dict(target_block=True,projection_word=True,compact_neuron_parameters=True,**COMMON)
        original=NativeMetalLearningCircuit(cfg,**args)
        bins=NativeMetalLearningCircuit(cfg,register_bin_projection=True,**args)
        a=original.simulate(drive,modulator=signal)
        b=bins.simulate(drive,modulator=signal)
        exact_signed(cfg,a,b)
        reference=PreparedLearningCircuit(cfg).simulate(drive,modulator=signal)
        _check_prepared(reference,b,cfg)
        first=bins.simulate(drive[:8],modulator=signal[:8])
        restored=HeterogeneousCircuitState.from_sections(first.final_state.to_sections(cfg),cfg,
                                                         expected_logical_step=8)
        second=bins.simulate(drive[8:],initial_state=restored,modulator=signal[8:])
        assert_exact_sections(cpu_sections(b.final_state.to_sections(cfg)),
                              cpu_sections(second.final_state.to_sections(cfg)))
        for field in ("spikes","voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            x=getattr(b,field)
            y=torch.cat([getattr(first,field),getattr(second,field)])
            torch.testing.assert_close(x,y,rtol=0,atol=0)
            if x.is_floating_point():
                assert torch.equal(torch.signbit(x),torch.signbit(y))

    @unittest.skipUnless(shutil.which("c++") and os.name!="nt", "optional host C++ compiler")
    def test_actual_transformed_stage_host_fp32(self):
        old=self.build((6,3))
        new=register_bin_projection_source(old,(6,3))
        src=HARNESS+host_function(old,"original")+host_function(new,"transformed")+MAIN
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"check.cc";bin=Path(tmp)/"check";p.write_text(src)
            subprocess.run(["c++","-std=c++17","-O2","-ffp-contract=off",str(p),"-o",str(bin)],
                           check=True,capture_output=True,text=True,timeout=30)
            result=subprocess.run([str(bin)],check=True,capture_output=True,text=True,timeout=30)
            self.assertIn("1000 exact random graph/step trials, 64000 target checks, 512000 bitwise pending cells", result.stdout)


if __name__=="__main__":
    unittest.main()
