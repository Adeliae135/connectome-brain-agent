"""Isolated native packed-edge experiment; never change the pinned baseline wrapper."""
import hashlib
from functools import lru_cache
from pathlib import Path

from evaluation.native_cuda_packed_edge import packed_update_edge_source

BASE_BLOB = "230c1a831b5d4b47cf229a6de1998c5031e1eba5"
DYNAMIC_BLOB = "df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0"
COMMON_BLOB = "fe49bb4cab64e69d5923f1805d45e8f528f743fd"
PREPARED_BLOB = "8445756e0846bda7d20be29759bc52af1ca4f2ed"
PREPARED_PATH = "../core/execution/prepared_heterogeneous_circuit.py"
LAYOUT_BLOB = "4eb1af7c8ebff00db844ce39315d7496554dafdc"
TRANSFORM_BLOB = "50915121c2a6f84d1c8b9fddb2bd1f4da32dd215"
BASE_NAME = "connectome_native_cuda_learning_chunk_v1_active"
CANDIDATE_NAME = BASE_NAME + "_packed_edge_metadata"


def git_blob(path):
    raw = Path(path).read_bytes()
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def assert_candidate_sources(root):
    sources = {
        "native_cuda_learning_chunk.py": BASE_BLOB,
        "native_cuda_dynamic_projection.py": DYNAMIC_BLOB,
        "native_incoming_circuit.py": COMMON_BLOB,
        PREPARED_PATH: PREPARED_BLOB,
        "native_cuda_packed_edge_layout.py": LAYOUT_BLOB,
        "native_cuda_packed_edge.py": TRANSFORM_BLOB,
    }
    if any(git_blob(Path(root) / name) != digest for name, digest in sources.items()):
        raise RuntimeError("exact validated base/dynamic/packed-edge source required")
    return sources


def build_kwargs(native):
    """Same ABI/compiler configuration as original active kernel; different name."""
    active = native.inactive_projection_source(native.CUDA_SOURCE)
    altered = packed_update_edge_source(active)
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
