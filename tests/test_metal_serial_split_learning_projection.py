"""CPU host-equivalent test of the original and transformed pinned MSL functions.

Only the actual emit_project function bodies are mechanically adapted to
the C++ host address spaces and attributes; no reimplemented emission
arithmetic. Metal compilation and MPS performance remain untested.
"""
from __future__ import annotations

import ast
import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import types
import unittest

import numpy as np

from evaluation.metal_contiguous_budget import contiguous_budget_source, dictionary_shader_source
from evaluation.metal_serial_split_learning_projection import (
    serial_split_source, split_group_layout, verify_sources,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = 5352601
TRANSFORMS = {
    "packed_edge_source", "single_pass_projection_source", "post_factor_source",
    "budget_identity_source", "target_block_edge_source", "projection_word_source",
    "aggregate_edge_validity_source", "compact_neuron_parameter_source",
}


def original_source(n):
    verify_sources(ROOT)
    # Source-only extraction for the local test, not runtime import or
    # production source rewriting. All source bytes are pinned first.
    path = ROOT / "evaluation/native_metal_learning_chunk.py"
    tree = ast.parse(path.read_bytes())
    nodes = [node for node in tree.body if
             (isinstance(node, ast.FunctionDef) and node.name in TRANSFORMS)
             or (isinstance(node, ast.Assign) and any(
                 isinstance(t, ast.Name) and t.id == "METAL_SOURCE" for t in node.targets))]
    if len(nodes) != len(TRANSFORMS) + 1:
        raise RuntimeError("pinned transform definitions changed")
    namespace = {"re": re}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    module = types.SimpleNamespace(**{k: v for k, v in namespace.items() if k != "__builtins__"})
    return contiguous_budget_source(dictionary_shader_source(module, n, 4, 5))


def fragment(source):
    start = source.index("kernel void emit_project(")
    end = source.index("inline float clip_local", start)
    return source[start:end]


def release_windows_host_library(module):
    # Each call is synchronous and there are no callbacks or workers. A
    # partially initialized CDLL may have only one cached function. Drop
    # every cached export before releasing the exact loader reference.
    if os.name != "nt":
        return
    from _ctypes import FreeLibrary
    handle = module._handle
    if not handle:
        raise RuntimeError("host library handle already released")
    for name in ("original", "candidate"):
        if name in vars(module):
            delattr(module, name)
    FreeLibrary(handle)
    module._handle = 0


def compile_host(n, directory, register_cleanup):
    baseline = original_source(n)
    candidate = serial_split_source(baseline, n)
    a, b = fragment(baseline), fragment(candidate)
    if baseline.replace(a, "<emit>") != candidate.replace(b, "<emit>"):
        raise AssertionError("non-emission shader changed")
    def host(x, name):
        x = x.replace("kernel void emit_project(", 'extern "C" void ' + name + "(")
        x = re.sub(r"\[\[(?:buffer\(\d+\)|thread_position_in_grid)\]\]", "", x)
        x = re.sub(r"\b(device|constant)\b", "", x)
        return x
    header = r"""
#include <cstdint>
#include <cstring>
#include <cmath>
using uint=uint32_t;
using uchar=uint8_t;
using ushort=uint16_t;
using std::isfinite;
template<class T,class U> T as_type(U x){
    static_assert(sizeof(T)==sizeof(U));
    T y; std::memcpy(&y,&x,sizeof(y)); return y;
}
"""
    cpp = Path(directory) / f"emit_{n}.cc"
    lib = Path(directory) / f"emit_{n}.so"
    cpp.write_text(header + host(a, "original") + "\n" + host(b, "candidate"))
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("C++ host-equivalent compiler unavailable")
    subprocess.run([compiler, "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off",
                    "-shared", "-fPIC", str(cpp), "-o", str(lib)], check=True)
    module = ctypes.CDLL(str(lib))
    if os.name == "nt":
        # Register immediately, including partial export initialization
        # failures. Unittest executes class cleanups even if setup fails.
        register_cleanup(release_windows_host_library, module)
    module.original.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_uint]
    module.candidate.argtypes = [ctypes.c_void_p] * 14 + [ctypes.c_uint]
    module.original.restype = module.candidate.restype = None
    return module


def fixture(n, rng, degrees=None, present=None):
    if degrees is None:
        degrees = rng.integers(6, 25, size=n, dtype=np.int32)
        degrees[rng.choice(n, size=max(1, n//12), replace=False)] = 0
    deg = np.array(degrees, dtype=np.int32)
    present = np.array([1,1,0,1,1,0,1,1] if present is None else present, dtype=np.uint8)
    e = int(deg.sum())
    bptr = np.concatenate(([0], np.cumsum(deg))).astype(np.int32)
    ptr = [0]
    for i in range(0, n, 32):
        ptr.append(ptr[-1] + 32 * int(deg[i:i+32].max(initial=0)))
    ptr = np.asarray(ptr, dtype=np.int32)
    keys = np.zeros(int(ptr[-1]), dtype=np.int32)
    groups = np.flatnonzero(present)
    sb = max(1, (n-1).bit_length())
    # Canonical learned row identity is separate from delay/polarity sort.
    # Duplicate targets and repeated sources are deliberately permitted.
    for i, degree in enumerate(deg):
        src = rng.integers(0, n, size=degree, dtype=np.int32)
        grp = rng.choice(groups, size=degree)
        if degree > 1:
            src[1] = src[0]
        if degree > 2:
            src[2] = n-1
        order = np.argsort(grp, kind="stable")
        for rank,row in enumerate(order):
            addr = ptr[i//32] + 32*rank + i%32
            keys[addr] = src[row] | (int(grp[row]) << sb) | (int(row) << (sb+3))
    return ptr, deg, keys, bptr, present, n, e


def admitted_fixture(n, rng, trial):
    # Prospectively constrained degree-16 average, not rejection sampling.
    # Four fixed row multisets, per 32-target block. Every multiset sums
    # to 512 and caps each row at 32, hence P <= 2E by construction.
    # Vary per-block pattern deterministically and shuffle within the block.
    if n % 32:
        raise ValueError("admitted fixture requires complete SELL blocks")
    patterns = (
        [16]*32,
        [0,32,1,31,3,29,6,26,8,24,10,22,12,20,14,18] + [16]*16,
        [8,24]*16,
        [12,20]*16,
    )
    degrees=np.concatenate([rng.permutation(np.asarray(patterns[(trial+i)%4],dtype=np.int32))
                            for i in range(n//32)])
    layout=fixture(n,rng,degrees=degrees)
    if layout[-1] != 16*n or layout[2].size > 2*layout[-1]:
        raise AssertionError("predeclared admitted layout invariant failed")
    return layout


def bits_equal(a,b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def pointer(a):
    return ctypes.c_void_p(a.ctypes.data)


def run_emit(module, either, layout, new, weights, spikes, pending, ok, start, t, tids=None):
    ptr, deg, key, bptr, present, n, e = layout
    pe, pi = (x.copy() for x in pending)
    flags = ok.copy()
    shape = np.array([n,4,start,spikes.shape[0],2,e,key.size], dtype=np.int32)
    step = np.array([t], dtype=np.int32)
    arrays = [spikes,weights,ptr,deg,key,bptr,present,pe,pi,flags,shape,step]
    if either == "candidate":
        arrays.extend(new[:2])
    args = [pointer(a) for a in arrays]
    f = getattr(module, either)
    for i in range(n) if tids is None else tids:
        f(*args, ctypes.c_uint(i))
    return pe,pi,flags


class SerialSplitLearningProjectionHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="adelie_metal_serial_split_")
        # LIFO: Windows unloads all registered loader handles, then drops
        # CDLL references, then removes the directory. The normal directory
        # cleanup also runs when a later compiler/load step fails.
        cls.addClassCleanup(cls.temp.cleanup)
        cls.modules = {}
        if os.name == "nt":
            cls.addClassCleanup(cls.modules.clear)
        for n in (64,96,65536):
            cls.modules[n] = compile_host(n,cls.temp.name,cls.addClassCleanup)

    def test_source_isolation_and_exact_packing(self):
        for n in (64,96,65536):
            source = original_source(n)
            transformed = serial_split_source(source,n)
            self.assertEqual(source.replace(fragment(source),"<emit>"),
                             transformed.replace(fragment(transformed),"<emit>"))
            self.assertEqual(fragment(transformed).count("sum=sum+weights[row]"),1)
            self.assertEqual(fragment(transformed).count("ring[pos]=next;"),1)
            self.assertIn("const device uchar* split [[buffer(12)]]",transformed)
            self.assertIn("const device int* group_ends [[buffer(13)]]",transformed)
        rng=np.random.default_rng(SEED)
        for n in (64,96):
            layout=fixture(n,rng)
            a,b,stats=split_group_layout(*layout)
            p=layout[2].size;e=layout[-1]
            self.assertEqual(a.shape,(3*p,))
            self.assertEqual(b.shape,(2,n))
            self.assertEqual(stats["extra_resident_with_guard_bytes"],2*(3*p+8*n))
            self.assertEqual(stats["logical_new_live_key_and_end_bytes_per_step"],3*e+8*n)

    def test_exact_randomized_dynamic_rows_and_canonical_checkpoint_restore(self):
        rng=np.random.default_rng(SEED+1)
        positions=0;targets=0;cases=0
        for trial in range(200):
            n=(64,96)[trial%2]
            layout=admitted_fixture(n,rng,trial)
            e=layout[-1]
            new=split_group_layout(*layout)
            # Independent canonical-to-private permutation. The candidate
            # changes neither permutation nor stable learned row identity.
            order=rng.permutation(e)
            inverse=np.argsort(order)
            canonical=rng.random(e,dtype=np.float32)
            canonical[::7]=np.float32(-0.0)
            canonical[1::11]=np.float32(0.)
            canonical[2::13]=np.nextafter(np.float32(0.),np.float32(1.))
            weight=canonical[order].copy()
            spikes=rng.integers(0,2,size=(5,n),dtype=np.uint8)
            spikes[0]=0;spikes[1]=1
            seeds=(rng.random(4*n,dtype=np.float32),rng.random(4*n,dtype=np.float32))
            for x in seeds:
                x[::5]=np.float32(-0.)
                x[1::7]=np.float32(0.)
            flag=np.ones(n,dtype=np.int32);flag[::17]=0
            pa,pb=seeds,seeds
            fa,fb=flag,flag
            start=trial%4
            for t in range(5):
                a=run_emit(self.modules[n],"original",layout,new,weight,spikes,pa,fa,start,t)
                b=run_emit(self.modules[n],"candidate",layout,new,weight,spikes,pb,fb,start,t)
                self.assertTrue(all(bits_equal(x,y) for x,y in zip(a,b,strict=True)),(trial,t))
                self.assertTrue(np.array_equal(a[2],flag))
                pa,pb=a[:2],b[:2];fa,fb=a[2],b[2]
                positions+=8*n;targets+=n;cases+=1
                # Deterministic changed learned-weight values exercise
                # actual live row reads, not a fixed palette. The learning
                # kernel itself is unchanged, so this is not an STDP test.
                change=rng.choice(e,size=max(1,e//20),replace=False)
                weight[change]=rng.random(change.size,dtype=np.float32)
                if t==2:
                    saved=weight[inverse].copy()
                    restored=saved[order].copy()
                    self.assertTrue(bits_equal(weight,restored))
                    weight=restored
                    pa=(pa[0].copy(),pa[1].copy());pb=(pb[0].copy(),pb[1].copy())
        self.assertEqual(cases,1000)
        self.assertEqual(targets,80000)
        self.assertEqual(positions,640000)

    def test_unsigned_16_bit_source_and_255_endpoints(self):
        rng=np.random.default_rng(SEED+2)
        n=65536
        deg=np.ones(n,dtype=np.int32);deg[0]=255
        layout=fixture(n,rng,deg,present=[1,1,0,1,1,1,0,1])
        new=split_group_layout(*layout)
        self.assertEqual(new[2]["max_degree"],255)
        self.assertTrue(np.any(new[0][:2*layout[2].size].view("<u2")==65535))
        self.assertTrue(np.any(new[1]<0))  # sign-bit storage; unsigned extraction
        weight=rng.random(layout[-1],dtype=np.float32)
        spikes=np.ones((1,n),dtype=np.uint8)
        pe=np.full(4*n,np.float32(-0.),dtype=np.float32);pi=pe.copy()
        flags=np.ones(n,dtype=np.int32)
        a=run_emit(self.modules[n],"original",layout,new,weight,spikes,(pe,pi),flags,3,0)
        b=run_emit(self.modules[n],"candidate",layout,new,weight,spikes,(pe,pi),flags,3,0)
        self.assertTrue(all(bits_equal(x,y) for x,y in zip(a,b,strict=True)))
        self.assertTrue(np.all(a[2]==1))

    def test_malformed_layout_refused_before_binding(self):
        rng=np.random.default_rng(SEED+3)
        original=fixture(96,rng)
        ptr,deg,key,bptr,present,n,e=original
        # First nonempty target and its first two original live addresses.
        i=int(np.flatnonzero(deg>1)[0]);a=int(ptr[i//32]+i%32);b=a+32
        sb=max(1,(n-1).bit_length());mask=(1<<(sb+3))-1
        cases=[]
        for j,modifier in (
            (0,lambda x:x.__setitem__(1,-32)),
            (1,lambda x:x.__setitem__(i,256)),
            (2,lambda x:x.__setitem__(a,-1)),
            (2,lambda x:x.__setitem__(a,(int(x[a])&~((1<<sb)-1))|127)),
            (2,lambda x:x.__setitem__(a,(int(x[a])&mask)|(int(deg[i])<<(sb+3)))),
            (2,lambda x:x.__setitem__(b,(int(x[b])&mask)|((int(x[a])>>(sb+3))<<(sb+3)))),
            (3,lambda x:x.__setitem__(1,99999)),
            (4,lambda x:x.__setitem__(int((key[a]>>sb)&7),0)),
            (4,lambda x:x.__setitem__(0,2))):
            malformed=[x.copy() for x in original[:5]]
            modifier(malformed[j]);cases.append(malformed)
        masks=np.zeros(key.size,dtype=np.bool_)
        for j,d in enumerate(deg):
            masks[ptr[j//32]+np.arange(d)*32+j%32]=True
        pad=int(np.flatnonzero(~masks)[0])
        malformed=[x.copy() for x in original[:5]];malformed[2][pad]=1;cases.append(malformed)
        cases.append([ptr,deg,key.astype(np.int64),bptr,present])
        for i,arrays in enumerate(cases):
            with self.subTest(i=i):
                with self.assertRaises(ValueError):
                    split_group_layout(*arrays,n,e)
        with self.assertRaises(ValueError):split_group_layout(*original[:5],n,e,d=3)
        with self.assertRaises(ValueError):split_group_layout(*original[:5],n,e+1)
        with self.assertRaises(ValueError):split_group_layout(*original[:5],n,e//4)

    def test_declared_padding_cap_refuses_independent_uneven_fixture(self):
        rng=np.random.default_rng(SEED+5)
        n=64
        degrees=np.asarray(([32]+[0]*31)*2,dtype=np.int32)
        layout=fixture(n,rng,degrees=degrees)
        self.assertEqual(layout[-1],64)
        self.assertEqual(layout[2].size,2048)
        with self.assertRaisesRegex(ValueError,"padded slots exceed declared cap"):
            split_group_layout(*layout)

    def test_shader_rejects_invalid_end_source_row_and_preserves_invalid_latch(self):
        rng=np.random.default_rng(SEED+4)
        layout=fixture(96,rng)
        ptr,deg,key,bptr,present,n,e=layout
        new=split_group_layout(*layout)
        i=int(np.flatnonzero(deg>0)[0]);address=int(ptr[i//32]+i%32)
        weight=rng.random(e,dtype=np.float32)
        spikes=np.ones((1,n),dtype=np.uint8)
        pending=(np.zeros(4*n,dtype=np.float32),np.zeros(4*n,dtype=np.float32))
        flags=np.ones(n,dtype=np.int32)
        bad_ends=new[1].copy();bad_ends[0,i]=np.int32(255)
        bad_src=new[0].copy();bad_src[:2*key.size].view("<u2")[address]=np.uint16(65535)
        bad_row=new[0].copy();bad_row[2*key.size+address]=np.uint8(255)
        for planes,ends in ((new[0],bad_ends),(bad_src,new[1]),(bad_row,new[1])):
            a=run_emit(self.modules[n],"candidate",layout,(planes,ends),weight,spikes,
                       pending,flags,0,0,tids=[i])
            self.assertEqual(a[2][i],0)
            self.assertEqual(int(np.count_nonzero(a[2]==0)),1)
        # Valid static layout with invalid FP32 learned value must still
        # latch the original numeric failure in both actual bodies.
        bad=weight.copy();bad[:]=np.float32(np.inf)
        a=run_emit(self.modules[n],"original",layout,new,bad,spikes,pending,flags,0,0,tids=[i])
        b=run_emit(self.modules[n],"candidate",layout,new,bad,spikes,pending,flags,0,0,tids=[i])
        self.assertEqual(a[2][i],0);self.assertEqual(b[2][i],0)


if __name__=="__main__":
    unittest.main()
