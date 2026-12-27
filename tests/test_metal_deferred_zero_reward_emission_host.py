"""Bounded exact CPU host-equivalent test; never imports Torch or runs Metal."""
from __future__ import annotations
import ast
from hashlib import sha256
import importlib.util
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import types
import unittest
from evaluation import metal_deferred_zero_reward_emission as c

ROOT=Path(__file__).resolve().parents[1]
BASE=Path(os.environ.get("ADE_DEFERRED_EMISSION_PINNED_ROOT",ROOT)).resolve()
FIXTURE=ROOT/"tests/metal_deferred_emission_host_fixture.cpp"


def original_source(n):
    """Extract only whitelisted source-builder AST from pinned original."""
    c.verify_pins(BASE)
    p=BASE/"evaluation/native_metal_learning_chunk.py"
    a=ast.parse(p.read_text(encoding="utf8"))
    names={"packed_edge_source","single_pass_projection_source","post_factor_source","budget_identity_source",
           "target_block_edge_source","projection_word_source","aggregate_edge_validity_source","compact_neuron_parameter_source"}
    nodes=[node for node in a.body if isinstance(node,ast.FunctionDef) and node.name in names
           or isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="METAL_SOURCE" for t in node.targets)]
    if len(nodes)!=9:raise RuntimeError("unexpected pinned shader source function layout")
    context={"re":re}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),"exec"),context)
    base=types.SimpleNamespace(**context)
    p=BASE/"evaluation/metal_contiguous_budget.py"
    spec=importlib.util.spec_from_file_location("pinned_contiguous_budget",p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.contiguous_budget_source(module.dictionary_shader_source(base,n,4,5))


CPP_HEADER=r"""
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
using uchar=unsigned char;
using uint=unsigned int;
using std::atomic_int;
using std::atomic_store_explicit;
using std::memory_order_relaxed;
using std::isfinite;
namespace precise { inline float exp(float x){return std::exp(x);} }
inline float clamp(float x,float lo,float hi){return std::min(std::max(x,lo),hi);}
"""


def cpp_translate(shader):
    shader=shader.replace("#include <metal_stdlib>","").replace("using namespace metal;","")
    shader=shader.replace("#pragma clang fp contract(off)","")
    shader=re.sub(r"\[\[(?:buffer\(\d+\)|thread_position_in_grid)\]\]","",shader)
    shader=re.sub(r"\b(?:device|kernel)\b","",shader)
    shader=re.sub(r"\bconstant\b","const",shader)
    if "[[" in shader:raise RuntimeError("unexpected Metal attribute")
    return CPP_HEADER+shader


def execute_cpp(n):
    src=original_source(n);h=sha256(src.encode()).hexdigest()
    derived=c.append_deferred_kernel(src,h)
    if not derived.startswith(src):raise AssertionError("original source was altered")
    compiler=shutil.which("g++")
    if not compiler:raise RuntimeError("C++ host compiler unavailable")
    with TemporaryDirectory(prefix="adelie-deferred-emit-host-") as d:
        d=Path(d);program=d/"proof.cpp";out=d/"proof"
        text=cpp_translate(derived)+"\n#define SOURCE_BITS "+str((n-1).bit_length())+"\n"+FIXTURE.read_text()
        program.write_text(text,encoding="utf8")
        cp=subprocess.run([compiler,"-std=c++17","-O2","-ffp-contract=off","-fno-fast-math",
                           str(program),"-o",str(out)],capture_output=True,text=True,timeout=40)
        if cp.returncode:raise RuntimeError("host shader compile failed\n"+cp.stderr)
        rp=subprocess.run([str(out)],capture_output=True,text=True,timeout=30)
        if rp.returncode:raise RuntimeError("host shader proof failed\n"+rp.stderr)
        result=json.loads(rp.stdout)
    result.update({"shader_declared_neurons":n,"host_neurons":64,"base_shader_sha256":h,
                   "derived_shader_sha256":sha256(derived.encode()).hexdigest(),
                   "compiler_flags":["-std=c++17","-O2","-ffp-contract=off","-fno-fast-math"]})
    return result


class DeferredEmissionHost(unittest.TestCase):
    def test_source_unchanged_prefix_and_drift_refusal(self):
        c.verify_pins(BASE)
        for n,h in c.APPROVED_BASE_SHADER_SHA256.items():
            src=original_source(n);self.assertEqual(sha256(src.encode()).hexdigest(),h)
            out=c.append_deferred_kernel(src,h)
            self.assertTrue(out.startswith(src))
            self.assertEqual(sha256(out.encode()).hexdigest(),c.APPROVED_DEFERRED_SHADER_SHA256[n])
            self.assertEqual(out.count("kernel void integrate_step_with_prior_emit("),1)
            self.assertEqual(out.count("inline void deferred_emit_project_at("),1)
            self.assertIn("if(t<=0||t>=steps||deferred_modes[t-1]!=1){ok[i]=0;return;}",out)
            for drift in (src+" ",src.replace("ring[pos]=next;","ring[pos]=sum;",1)):
                with self.assertRaisesRegex(RuntimeError,"unreviewed base shader"):
                    c.append_deferred_kernel(drift,sha256(drift.encode()).hexdigest())

    def test_exhaustive_small_schedule_and_existing_reward_pattern(self):
        count=0
        for L in range(1,9):
            for modes in itertools.product((0,1,2),repeat=L):
                p=c.plan_chunk(modes);count+=1
                self.assertFalse(p[0]["prior_fused"]);self.assertTrue(p[-1]["emit_immediate"])
                for t,row in enumerate(p):
                    self.assertEqual(row["prior_fused"],t>0 and modes[t-1]==1)
                    self.assertEqual(row["emit_immediate"],modes[t]!=1 or t==L-1)
                    self.assertTrue(row["update_edge"]);self.assertEqual(row["budget"],modes[t]==2)
        self.assertEqual(count,9840)
        modes=[2 if t%8==5 else 1 for t in range(512)]
        p=[x for j in (0,256) for x in c.plan_chunk(modes[j:j+256])]
        self.assertEqual(sum(not x["emit_immediate"] for x in p),446)
        self.assertEqual(512*3+64+2-446,1156)
        for invalid in ([],[3],[-1],[1.0],[True],"11",None):
            with self.assertRaises(ValueError):c.plan_chunk(invalid)

    def test_host_shader_exact_independent_dispatch_all_three_bit_domains(self):
        for n in c.APPROVED_BASE_SHADER_SHA256:
            with self.subTest(n=n):
                r=execute_cpp(n);print("DEFERRED_EMIT_HOST "+json.dumps(r,sort_keys=True),flush=True)
                self.assertEqual(r["graph_trials"],80)
                self.assertEqual(r["unsafe_refusals"],8)
                self.assertTrue(r["exact_all_chunk_outputs_and_restored_state"])


if __name__=="__main__":unittest.main()
