"""Isolated native budget-partition experiment; never change the pinned baseline wrapper."""
import hashlib
from functools import lru_cache
from pathlib import Path

from evaluation.native_cuda_budget_partition import partitioned_budget_source

BASE_BLOB = "230c1a831b5d4b47cf229a6de1998c5031e1eba5"
DYNAMIC_BLOB = "df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0"
COMMON_BLOB = "fe49bb4cab64e69d5923f1805d45e8f528f743fd"
LAYOUT_BLOB = "030f1f9653163cf067e18ccc6f905db5132c2ab3"
TRANSFORM_BLOB = "62b91efc4c819f32b8ddef8160de3c5681298a04"
BASE_NAME = "connectome_native_cuda_learning_chunk_v1_active"
CANDIDATE_NAME = BASE_NAME + "_budget_inhibitory_partition"


def git_blob(path):
    raw = Path(path).read_bytes()
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def assert_candidate_sources(root):
    sources = {
        "native_cuda_learning_chunk.py": BASE_BLOB,
        "native_cuda_dynamic_projection.py": DYNAMIC_BLOB,
        "native_incoming_circuit.py": COMMON_BLOB,
        "native_cuda_budget_partition_layout.py": LAYOUT_BLOB,
        "native_cuda_budget_partition.py": TRANSFORM_BLOB,
    }
    if any(git_blob(Path(root) / name) != digest for name, digest in sources.items()):
        raise RuntimeError("exact validated base/dynamic/budget-partition source required")
    return sources


def build_kwargs(native):
    """Same ABI/compiler configuration as original active kernel; different name."""
    active = native.inactive_projection_source(native.CUDA_SOURCE)
    altered = partitioned_budget_source(active)
    return dict(name=CANDIDATE_NAME, cpp_sources=native.SIGNATURE + ";",
                cuda_sources=altered, functions=["native_learning_chunk"],
                with_cuda=True, extra_cflags=["-O3", "-ffp-contract=off", "-fno-fast-math"],
                extra_cuda_cflags=["-O3", "--fmad=false", "--prec-div=true", "--ftz=false"],
                verbose=False)


@lru_cache(maxsize=1)
def build_candidate():
    from evaluation import native_cuda_learning_chunk as native
    from torch.utils.cpp_extension import load_inline
    assert_candidate_sources(Path(native.__file__).resolve().parent)
    # The parent constructor has already compiled the ordinary active path
    # and configured its compiler jobs; nothing in the parent is modified.
    return load_inline(**build_kwargs(native))
