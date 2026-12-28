"""Opt-in local scratch comparator for the already compact CPU endpoint guard.

Original constructor, narrowing, roundtrip, graph check timing/order and
canonical state unchanged. No persistent scratch or default/native change.
"""
from __future__ import annotations
import hashlib
from pathlib import Path

# Existing compact implementation itself authenticates its original core
# source files. Pin the two exact existing compact modules additionally.
SOURCE_BLOBS = {
    "evaluation/compact_graph_guard_storage.py": "9cec894afecec2a665cebf1c33641a59f448bc61",
    "evaluation/compact_graph_guard_plan.py": "801f0beae8b50244bf54fd2d84a2bc8e334d0581",
}


def verify_source_pins(root):
    for name, expected in SOURCE_BLOBS.items():
        raw=(Path(root)/name).read_bytes()
        actual=hashlib.sha1(b"blob "+str(len(raw)).encode("ascii")+b"\0"+raw).hexdigest()
        if actual!=expected:
            raise RuntimeError("reused scratch source pin mismatch: "+name)


verify_source_pins(Path(__file__).resolve().parents[1])

import torch
from evaluation.compact_graph_guard_plan import MAX_TILE
from evaluation.compact_graph_guard_storage import (
    CompactGraphGuardLearningCPU, _compare_widened, _metadata, _require,
    _validate_tile, CONFIG_ERROR, GRAPH_ERROR, NAMES,
)


# PyTorch v2.13 removed the named-tensor prototype, including the actual
# C++ metadata representation (upstream #173895). The exact v2.16.0
# official builds observed in the failed CI are separately reviewed.
# Do not infer absence from a missing has_names method on unknown builds.
_REVIEWED_NAMELESS_TORCH=("2.16.0","2.16.0+cpu","2.16.0+cu132")
_NAME_APIS=("has_names","names","refine_names","rename","rename_","align_as","align_to")


def _known_removed_name_api(t):
    return (type(t) is torch.Tensor
            and str(torch.__version__) in _REVIEWED_NAMELESS_TORCH
            and all(not hasattr(t,name) for name in _NAME_APIS)
            and not hasattr(torch,"align_tensors"))


def _known_unnamed(t):
    if type(t) is not torch.Tensor:
        return False
    # On a named-capable build, query the actual exact Tensor class
    # descriptor, not a possibly overridden instance attribute.
    has_names=getattr(torch.Tensor,"has_names",None)
    if callable(has_names):
        return has_names(t) is False
    # Only reviewed builds with all named APIs absent are known to have
    # no named metadata. Unknown/partial capabilities delegate original.
    return _known_removed_name_api(t)


def _plain_unnamed_pair(value, compact):
    # Check BOTH exact types before any virtual tensor operation (including
    # numel, names or layout). Dispatchable subclasses must go straight to
    # the original comparator and its tile/metadata/error ordering.
    if type(value) is not torch.Tensor or type(compact) is not torch.Tensor:
        return False
    # Named/nested/non-strided tensors stay on the original comparison.
    # Do not silently drop names in the fresh-unnamed destination.
    return (value.device.type==compact.device.type=="cpu"
            and value.layout==compact.layout==torch.strided
            and not value.is_nested and not compact.is_nested
            and _known_unnamed(value) and _known_unnamed(compact))


def _ordinary_contiguous(t):
    # Called only after the exact ordinary unnamed pair check.
    return t.is_contiguous() and not t.is_neg() and not t.is_conj()


def _compare_reused_widened(value, compact, tile):
    """Exact widening equality; one local scratch per eligible multi-tile endpoint."""
    if not _plain_unnamed_pair(value,compact):
        return _compare_widened(value,compact,tile)
    _validate_tile(tile)
    _require(torch.is_tensor(value) and torch.is_tensor(compact)
             and value.device.type==compact.device.type=="cpu"
             and value.dtype==torch.int64 and compact.dtype==torch.int32
             and value.ndim==compact.ndim==1 and value.shape==compact.shape,
             GRAPH_ERROR)
    count=value.numel()
    if count<=tile or not (_ordinary_contiguous(value) and _ordinary_contiguous(compact)):
        return _compare_widened(value,compact,tile)
    # New independent scratch of the SAME maximum explicit logical size
    # as a previous full widened tile. Do not retain across checks or calls.
    scratch=torch.empty((tile,),dtype=torch.int64,device="cpu")
    for start in range(0,count,tile):
        width=min(tile,count-start)
        # All visible words are written from signed int32 exactly into
        # int64. Never narrow the current canonical int64 words.
        dest=scratch[:width]
        dest.copy_(compact[start:start+width])
        if not torch.equal(value[start:start+width],dest):
            return False
    return True


def _compare_runtime(value,compact,tile):
    # Keep all E<=4096 public endpoint checks identical, including malformed,
    # empty and small tile choices. Unsupported tensor types fall back to
    # the original validated comparator.
    if not _plain_unnamed_pair(value,compact):
        return _compare_widened(value,compact,tile)
    if value.numel()<=MAX_TILE:
        return _compare_widened(value,compact,tile)
    return _compare_reused_widened(value,compact,tile)


class ReusedScratchGraphGuardLearningCPU(CompactGraphGuardLearningCPU):
    """Separate bounded CPU experiment; does not alter original module."""

    def __init__(self,config,**kwargs):
        # Base construction (including its final _check_static_graph) must
        # run exactly the original compact constructor/roundtrip/comparison.
        self._runtime_scratch_enabled=False
        super().__init__(config,**kwargs)
        self._runtime_scratch_enabled=True

    def _check_static_graph(self):
        if not self._runtime_scratch_enabled:
            return super()._check_static_graph()
        # Exact original #588 static guard, change ONLY endpoint comparator.
        # Preserve original error labels and order; no pre/post skipped.
        if self._config is not self._bound_config:
            raise ValueError(CONFIG_ERROR)
        graph=self._config.connectivity
        if (graph.n_pre,graph.n_post)!=self._bound_dimensions:
            raise ValueError(GRAPH_ERROR)
        _require(self._graph_guard is self._compact_guard and len(self._graph_guard)==len(NAMES),
                 GRAPH_ERROR)
        for i,(name,original) in enumerate(zip(NAMES,self._graph_guard,strict=True)):
            value=getattr(graph,name)
            if i<2:
                _require(torch.is_tensor(value) and
                         _metadata(value)==self._expected_endpoint_metadata[i],GRAPH_ERROR)
                if not _compare_runtime(value,original,self._tile):
                    raise ValueError(GRAPH_ERROR)
            else:
                if (value.shape!=original.shape or value.dtype!=original.dtype
                    or value.device!=original.device or not torch.equal(value,original)):
                    raise ValueError(GRAPH_ERROR)
        if not torch.equal(torch.signbit(graph.weights_nS),self._weight_sign_guard):
            raise ValueError(GRAPH_ERROR)
        self._mode_contract()
