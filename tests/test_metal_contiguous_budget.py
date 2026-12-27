"""Host-equivalent executable budget parity and fail-closed source/row gates."""
import ast
from functools import lru_cache
from types import SimpleNamespace
import hashlib
from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from evaluation.metal_contiguous_budget import (
    checked_contiguous_budget_rows, contiguous_budget_source, BUDGET_SHADER_SHA256,
    MAX_EDGES, dictionary_shader_source, verify_base_wrapper,
)

ROOT = Path(__file__).resolve().parents[1]


def shader_inputs():
    p = ROOT / "evaluation/native_metal_learning_chunk.py"
    tree = ast.parse(p.read_text())
    body = [
        a for a in tree.body
        if isinstance(a, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "METAL_SOURCE" for t in a.targets)
        or isinstance(a, ast.FunctionDef) and a.name == "budget_identity_source"
    ]
    ns = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(p), "exec"), ns)
    return ns["budget_identity_source"](ns["METAL_SOURCE"])


def host_budget(source, name):
    source = source[source.index("kernel void apply_budget("):]
    source = re.sub(r"\[\[[^\]]+\]\]", "", source)
    source = re.sub(r"\b(?:device|constant|kernel)\s+", "", source)
    return source.replace("apply_budget(", name + "(")


HARNESS = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include <iostream>
#include <numeric>
#include <limits>
using uchar=unsigned char;
using uint=unsigned int;
using std::isfinite;

@@BASE@@
@@CONTIGUOUS@@

int main() {
    std::mt19937 rng(0x8b341d5);
    int checks=0,weights=0, scaled_cases=0, nonzero_reward=0;
    for(int trial=0;trial<1800;++trial) {
        int n=1+rng()%85;
        std::vector<int> ptr(n+1);
        for(int i=0;i<n;i++) ptr[i+1]=ptr[i]+rng()%28;
        const int e=ptr.back(); if(!e)continue;
        std::vector<int> rows(e),target(e),v0(n),v1(n);
        std::iota(rows.begin(),rows.end(),0);
        std::vector<uchar> inh(e);
        std::vector<float> original(e),a(e),b(e);
        std::vector<float> budget_c(15,0.0f);
        for(int i=0;i<n;++i) {
            for(int j=ptr[i];j<ptr[i+1];j++)target[j]=i;
            v0[i]=v1[i]=(rng()%8!=0);
        }
        for(int j=0;j<e;j++){
            inh[j]=rng()%5==0;
            original[j]=a[j]=float(rng()%2001)/1000.0f;
            if(rng()%13==0) original[j]=a[j]=-0.0f;
            if(!inh[j] && rng()%15==0) a[j]=std::numeric_limits<float>::denorm_min();
            if(rng()%123==0) a[j]=std::numeric_limits<float>::infinity();
            if(rng()%127==0) a[j]=std::numeric_limits<float>::quiet_NaN();
            if(rng()%29==0) a[j]=-0.5f;
            if(inh[j] && rng()%39==0) a[j]+=0.125f;
        }
        b=a;
        budget_c[11]=0.0f;budget_c[12]=3.0f;
        const float cost=trial%2?1.125f:25.0f;
        budget_c[13]=cost;budget_c[14]=cost*16*std::numeric_limits<float>::epsilon();
        // Explicitly test malformed target and ptr: existing guards must
        // still reject these when an identity row map is used.
        if(trial%9==0) target[rng()%e]=n;
        if(trial%11==0) ptr[rng()%(n+1)]=e+1;
        if(trial%17==0) ptr[rng()%(n+1)]=-1;
        int shape[]={n,4,0,1,1,e,0};
        int t[]={0};
        float reward[]={trial%3==0?0.0f:trial%3==1?0.7f:-0.7f};
        if(reward[0]!=0.0f)nonzero_reward++;
        // Two successive calls with different rewards to test persistent state.
        for(int phase=0;phase<2;++phase){
            for(uint i=0;i<(uint)n;++i){
                if( ptr[i]>=0 && ptr[i+1]>=ptr[i] && ptr[i+1]<=e) {
                    float sum=0;
                    for(int j=ptr[i];j<ptr[i+1];j++)sum=sum+(inh[j]?0.0f:a[j]);
                    if(sum>cost&&reward[0]!=0.0f && isfinite(sum))scaled_cases++;
                }
                budget_before(a.data(),original.data(),inh.data(),target.data(),ptr.data(),rows.data(),
                              reward,v0.data(),shape,budget_c.data(),t,i);
                budget_after (b.data(),original.data(),inh.data(),target.data(),ptr.data(),rows.data(),
                              reward,v1.data(),shape,budget_c.data(),t,i);
                if(v0[i]!=v1[i]) {std::cerr<<"validity mismatch "<<trial<<" "<<i<<"\n";return 1;}
                checks++;
            }
            if(std::memcmp(a.data(),b.data(),e*sizeof(float))!=0){
                std::cerr<<"FP32 byte mismatch "<<trial<<"\n";return 2;
            }
            weights+=e;reward[0]=-0.35f;
        }
    }
    if(checks<100000 || weights<1000000 || scaled_cases<10000 || nonzero_reward<1100)return 3;
    std::cout<<"target_checks="<<checks<<", FP32_weight_positions="<<weights
             <<", scaling_opportunities="<<scaled_cases<<", nonzero_reward_fixtures="<<nonzero_reward<<"\n";
}
"""


class ContiguousBudgetTests(unittest.TestCase):
    def test_original_pinned_kernel_and_only_two_bindless_row_lookups_change(self):
        base = shader_inputs()
        s = base.index("kernel void apply_budget(")
        self.assertEqual(hashlib.sha256(base[s:].encode()).hexdigest(), BUDGET_SHADER_SHA256)
        cand = contiguous_budget_source(base)
        self.assertEqual(base[:s], cand[:s])
        self.assertEqual(base[s:].replace("int row=rows[j];", "int row=j;"), cand[s:])
        # Leave exact FP32 reduction, second pass, original validation and
        # original argument list unchanged.
        for tok in ("begin<0||end<begin||end>e", "row<0||row>=e||target[row]!=i",
                    "total=total+(inh?0.0f:w);", "result=result+(inh?0.0f:w);",
                    "w==original[row]", "factor==1.0f", "const device int* rows [[buffer(5)]]"):
            self.assertIn(tok, cand[s:])
        with self.assertRaises(RuntimeError):
            contiguous_budget_source(base.replace("factor==1.0f","factor>=1.0f"))
        with self.assertRaises(RuntimeError):
            contiguous_budget_source(base + "\n")

    def test_complete_generated_checked_profiles_and_default_unchanged(self):
        # Capture original builder's shader *text* only using a stand-in
        # for final compile callback; no simulated GPU activity is claimed.
        p=ROOT/"evaluation/native_metal_learning_chunk.py"
        verify_base_wrapper(p.read_bytes())
        tree=ast.parse(p.read_bytes())
        ns={"torch":SimpleNamespace(mps=SimpleNamespace(compile_shader=lambda text:text)),
            "re":re,"lru_cache":lru_cache}
        body=[x for x in tree.body if
              isinstance(x,ast.Assign) and any(isinstance(k,ast.Name) and k.id=="METAL_SOURCE" for k in x.targets)
              or isinstance(x,ast.FunctionDef) and (x.name.endswith("_source") or x.name=="build_metal_learning")]
        exec(compile(ast.Module(body=body,type_ignores=[]),str(p),"exec"),ns)
        compile_text=ns["build_metal_learning"]
        self.assertEqual(compile_text(),ns["METAL_SOURCE"])
        baseline_hashes={
            4096:"a8c704c61b8cdd4917bebd485b4450df33d01d6a6cb4f76f8b5e05b0bbf37050",
            65536:"cb666a848fcef6860c9bedc391fae711887fe79a00e3c67608c6162fa5a98ebd",
            131072:"29f42ce04e6ef9da7aeeb8458c215e07cba6b00acc8a149aaabd6da08c02501a",
        }
        for n in (1,33,4096,65536,131072):
            bits=max(1,(n-1).bit_length())
            for count in (1,5,4096):
                opts=dict(packed_edge_indices=True,single_pass_projection=True,shared_post_factor=True,
                          budget_identity=True,aggregate_edge_validity=True,target_block_bits=(bits,2),
                          projection_word_bits=(bits,3),compact_neuron_count=count)
                old=compile_text(**opts)
                same=dictionary_shader_source(SimpleNamespace(**ns),n,4,count)
                self.assertEqual(same,old)
                if count==5 and n in baseline_hashes:
                    self.assertEqual(hashlib.sha256(old.encode()).hexdigest(),baseline_hashes[n])
                new=contiguous_budget_source(same)
                self.assertEqual(new,old.replace("int row=rows[j];","int row=j;"))
        for args in ((0,4,5),(131073,4,5),(4096,5,5),(4096,4,0),(4096,4,4097),(True,4,5)):
            with self.assertRaises(ValueError):
                dictionary_shader_source(SimpleNamespace(**ns),*args)

    def test_original_wrapper_blob_is_exact_not_a_normalized_patch(self):
        raw=(ROOT/"evaluation/native_metal_learning_chunk.py").read_bytes()
        verify_base_wrapper(raw)
        self.assertEqual(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest(),
                         "13334e7425f590549846c9d47a72f3869233382d")
        with self.assertRaises(RuntimeError):
            verify_base_wrapper(raw+b"\n")

    def test_exact_constructor_has_no_alternate_profile_interface(self):
        # The only exposed switches are the original guard mode and
        # skip-zero-reward; no alternate kernel profile API exists.
        p=ROOT/"evaluation/native_metal_contiguous_budget.py"
        tree=ast.parse(p.read_text())
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef))
        self.assertEqual(cls.name,"NativeMetalContiguousBudgetCircuit")
        methods=[x for x in cls.body if isinstance(x,ast.FunctionDef)]
        self.assertEqual([x.name for x in methods],["__init__"])
        ctor=methods[0]
        self.assertEqual([x.arg for x in ctor.args.kwonlyargs],["native_guard","skip_zero_reward"])
        self.assertIsNone(ctor.args.kwarg)
        source=p.read_text()
        for k in ("packed_edge_indices","single_pass_projection","shared_post_factor","budget_identity",
                  "target_major","aggregate_edge_validity","target_block","projection_word","compact_neuron_parameters"):
            self.assertIn(k+"=True",source)
        self.assertIn("edge_group_size=256",source)
        self.assertIn("not 1<=g.n_pre==g.n_post<=131072",source)
        self.assertIn("not 1<=g.edge_count<=MAX_EDGES",source)
        self.assertIn("config.max_delay!=4",source)
        self.assertIn("if not self._native_budget:",source)
        try:
            import torch
        except ImportError:
            return
        from evaluation.native_metal_contiguous_budget import NativeMetalContiguousBudgetCircuit
        from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
        self.assertIs(NativeMetalContiguousBudgetCircuit._run_tensor_chunk,NativeMetalLearningCircuit._run_tensor_chunk)
        self.assertIs(NativeMetalContiguousBudgetCircuit.simulate,NativeMetalLearningCircuit.simulate)
        for option in ("direct_bool_spikes","conditional_projection_store","group_parallel_projection",
                       "vector_output","ring_mask","paired_trace","shared_arrival","target_major","edge_group_size"):
            with self.assertRaises(TypeError):
                NativeMetalContiguousBudgetCircuit(None,**{option:True})
        for g,d in ((SimpleNamespace(n_pre=4,n_post=5,edge_count=16),4),
                    (SimpleNamespace(n_pre=4,n_post=4,edge_count=0),4),
                    (SimpleNamespace(n_pre=131073,n_post=131073,edge_count=5),4),
                    (SimpleNamespace(n_pre=4,n_post=4,edge_count=2**21+1),4),
                    (SimpleNamespace(n_pre=4,n_post=4,edge_count=16),5)):
            with self.assertRaises(ValueError):
                NativeMetalContiguousBudgetCircuit(SimpleNamespace(connectivity=g,max_delay=d))

    def test_exact_stable_remap_theorem(self):
        rng = np.random.default_rng(62437)
        for _ in range(200):
            n = int(rng.integers(1, 200))
            count = int(rng.integers(1, 4096))
            targets = rng.integers(0, n, size=count)
            budget_rows = np.argsort(targets, kind="stable")
            # Independent identical stable target-major order; original
            # canonical row IDs get remapped through its inverse.
            order = np.argsort(targets, kind="stable")
            inverse = np.empty(count, dtype=np.int64)
            inverse[order] = np.arange(count, dtype=np.int64)
            candidate_rows = inverse[budget_rows].astype(np.int32)
            checked_contiguous_budget_rows(candidate_rows, count)
            idx = int(rng.integers(0, count))
            candidate_rows[idx] = -1
            with self.assertRaises(ValueError):
                checked_contiguous_budget_rows(candidate_rows, count)

    def test_large_exact_identity_and_negative_controls(self):
        for e in (65_536*16, 131_072*16):
            rows = np.arange(e, dtype=np.int32)
            checked_contiguous_budget_rows(rows, e)
            rows[e-2:e] = rows[e-2:e][::-1]
            with self.assertRaises(ValueError):
                checked_contiguous_budget_rows(rows, e)
        invalid = ((np.arange(4,dtype=np.int64),4),
                   (np.arange(8,dtype=np.int32)[::2],4),
                   (np.arange(4,dtype=np.int32).reshape(2,2),4),
                   (np.arange(4,dtype=np.int32),True),
                   (np.arange(4,dtype=np.int32),0),
                   (np.arange(4,dtype=np.int32),MAX_EDGES+1),
                   (np.arange(4,dtype=np.int32),3))
        for rows,e in invalid:
            with self.subTest(shape=rows.shape,e=e):
                with self.assertRaises(ValueError):
                    checked_contiguous_budget_rows(rows,e)

    def test_randomized_compiled_actual_budget_bodies(self):
        cxx = shutil.which("c++")
        if cxx is None:
            if os.environ.get("CONNECTOME_REQUIRE_CPU_TORCH")=="1" or os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")=="mps":
                self.fail("required host C++ compiler unavailable")
            self.skipTest("requires C++ compiler")
        a = shader_inputs()
        b = contiguous_budget_source(a)
        cpp = HARNESS.replace("@@BASE@@", host_budget(a, "budget_before")).replace(
                              "@@CONTIGUOUS@@", host_budget(b, "budget_after"))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "test.cpp"
            exe = Path(tmp) / "test"
            source.write_text(cpp)
            subprocess.run([cxx, "-std=c++17", "-O2", "-ffp-contract=off", "-fno-fast-math",
                            str(source), "-o", str(exe)], check=True)
            completed = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            print(completed.stdout.strip())

    def test_benchmark_memory_floor_and_profile(self):
        try:
            import torch
        except ImportError:
            if os.environ.get("CONNECTOME_REQUIRE_CPU_TORCH")=="1":
                self.fail("CPU Torch dependency missing")
            self.skipTest("optional local PyTorch dependency unavailable")
        from evaluation.native_metal_contiguous_budget_benchmark import (
            condition_report,planning_contiguous_budget,
        )
        from evaluation.native_metal_direct_bool_spikes import planning_bool_spikes
        for n in (4096,65536):
            with self.subTest(neurons=n):
                p=planning_contiguous_budget(n)
                prev=planning_bool_spikes(n)
                self.assertTrue(p["state_allowed"])
                self.assertEqual(p["required_bytes"],prev["required_bytes"])
                self.assertEqual(p["required_bytes"],3355443200)
                self.assertEqual(p["ledger"]["identity_row_cpu_proof_reserve"],n*16*4+65536*8)
                for k,v in prev["ledger"].items():
                    self.assertEqual(p["ledger"][k],v)
                self.assertEqual(condition_report(n)["edges"],16*n)
        for n in (0,131072,True):
            with self.assertRaises(ValueError):
                condition_report(n)

    def test_actual_mps_full_learning_restore_and_mutation_rejection(self):
        if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":
            self.skipTest("explicit actual Metal execution only")
        import torch
        self.assertTrue(torch.backends.mps.is_available(),"actual MPS unavailable")
        self.assertEqual(os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK","0"),"0")
        self.assertEqual(os.environ.get("PYTORCH_MPS_FAST_MATH","0"),"0")
        from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
        from evaluation.native_metal_contiguous_budget import NativeMetalContiguousBudgetCircuit
        from evaluation.native_metal_streamed_drive import create_streamed_workload,make_chunk
        from evaluation.native_metal_combined_scale import COMMON,expected_calls
        from evaluation.native_metal_vector_output import exact_signed
        from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections
        from evaluation.heterogeneous_learning_benchmark import condition,_check_prepared
        from core.learning_execution import prepare_learning_circuit
        from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
        dev=torch.device("mps")
        cfg,base,budget=create_streamed_workload(4096,dev)
        cfg,_=condition(cfg,None,budget,"competitive")
        self.assertEqual(cfg.connectivity.edge_count,4096*16)
        common=dict(target_block=True,projection_word=True,edge_group_size=256,
                    compact_neuron_parameters=True,**COMMON)
        x,r=make_chunk(base,0,128,dev)
        self.assertTrue(bool((r>0).any()) and bool((r<0).any()))
        old=NativeMetalLearningCircuit(cfg,**common)
        before=old.simulate(x,modulator=r)
        ref=prepare_learning_circuit(cfg)
        ref_trace=ref.simulate(x,modulator=r)
        for native_guard in (False,True):
            with self.subTest(native_guard=native_guard):
                candidate=NativeMetalContiguousBudgetCircuit(cfg,native_guard=native_guard)
                after=candidate.simulate(x,modulator=r)
                self.assertEqual(after.spikes.dtype,torch.bool)
                exact_signed(cfg,before,after)
                assert_exact_sections(cpu_sections(before.final_state.to_sections(cfg)),
                                      cpu_sections(after.final_state.to_sections(cfg)))
                _check_prepared(ref_trace,after,cfg)
                self.assertEqual(candidate.last_native_dispatches,expected_calls(128,128,1)["last_dispatches"])
                # Restore a common canonical checkpoint and compare continuation.
                start=old.simulate(x[:64],modulator=r[:64])
                sections=start.final_state.to_sections(cfg)
                restored=HeterogeneousCircuitState.from_sections(sections,cfg,expected_logical_step=64)
                a=old.simulate(x[64:],initial_state=restored,modulator=r[64:])
                b=candidate.simulate(x[64:],initial_state=restored,modulator=r[64:])
                exact_signed(cfg,a,b)
                assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),
                                      cpu_sections(b.final_state.to_sections(cfg)))
                # A corrupted private row table must still reject before any
                # gather or native learning dispatch, for both guard modes.
                rows=candidate._budget_layout[1]
                original=rows[0:1].clone()
                nprev=candidate.native_chunk_calls; sprev=candidate.native_steps
                rows[0]=rows[1]
                try:
                    with self.assertRaisesRegex(ValueError,"target-major layout corrupted"):
                        candidate.simulate(x[:16],modulator=r[:16])
                    self.assertEqual(candidate.native_chunk_calls,nprev)
                    self.assertEqual(candidate.native_steps,sprev)
                finally:
                    rows[0:1].copy_(original)
                recovered=candidate.simulate(x[:16],modulator=r[:16])
                expected=old.simulate(x[:16],modulator=r[:16])
                exact_signed(cfg,recovered,expected)
                assert_exact_sections(cpu_sections(recovered.final_state.to_sections(cfg)),
                                      cpu_sections(expected.final_state.to_sections(cfg)))

    def test_instance_local_compile_after_proof_and_retained_chunk_guard(self):
        original=(ROOT/"evaluation/native_metal_learning_chunk.py").read_text()
        candidate=(ROOT/"evaluation/native_metal_contiguous_budget.py").read_text()
        self.assertIn("verify_base_wrapper(Path(base.__file__).read_bytes())",candidate)
        pos=candidate.index("checked_contiguous_budget_rows(rows")
        self.assertLess(candidate.index("super().__init__("),pos)
        self.assertGreater(candidate.index("self._library=torch.mps.compile_shader(source)"),pos)
        self.assertIn("self._budget_layout,*self._native_endpoints",original)
        self.assertIn("if not bool(layout_ok):raise ValueError",original)
        self.assertIn("self._native_guard=tuple",original)
        tree=ast.parse(candidate)
        self.assertFalse(any(isinstance(x,(ast.Global,ast.Nonlocal)) for x in ast.walk(tree)))
        for node in ast.walk(tree):
            if isinstance(node,(ast.Assign,ast.AnnAssign,ast.AugAssign)):
                self.assertTrue(all(not isinstance(y,ast.Attribute) or
                    isinstance(y.value,ast.Name) and y.value.id=="self"
                    for y in (node.targets if isinstance(node,ast.Assign) else [node.target])))


if __name__ == "__main__":
    unittest.main()
