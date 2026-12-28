"""Test-only opt-in private endpoint-guard storage, CPU eager learned path.

Canonical graph, projector, numerical/learning state and all resource guards
remain unchanged. Original preparation first; no preparation-peak or speed
claim. Tile-wise compare widens only storage guard, never the live indices.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import weakref

from evaluation.compact_graph_guard_plan import (
    INT32_MAX, MAX_EDGES, MAX_TILE, endpoint_population_fits_i32, plan_guard_storage,
)

SOURCE_BLOBS = {
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
    "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
    "core/state/brain_state.py": "daad017e904e8d639baf3877da8beafcd471f0e2",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
    "core/_legacy/brain_state.py": "cd0ea154b8d1b777dd41aca8eae3291966ec37a0",
    "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
    "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976",
    "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "core/_legacy/prepared_heterogeneous_circuit.py": "fd9d11aba94fbc426e7a8bc8baf87106072c8cc3",
    "core/execution/compiled_dynamics.py": "d20587a3bb804570c445442f1ad84126957c7e9c",
    "core/execution/compiled_group_projection.py": "751b0c602da47b8dc79fa6b073f5611f4b889ea0",
    "core/execution/compiled_plasticity.py": "062a84da928db0c970c1ca035853cfffe3dc1976",
    "core/_legacy/compiled_dynamics.py": "774eed9b675cbbcfae1340e7fd9af4fa3a21f18d",
    "core/_legacy/compiled_group_projection.py": "609a501d6297c58c92bce46721d0900875865286",
    "core/_legacy/compiled_plasticity.py": "c40f633bda0df0280c4ce575d1282ff77a5a163b"
}


def verify_source_pins(root):
    for name,expected in SOURCE_BLOBS.items():
        raw=(Path(root)/name).read_bytes()
        actual=hashlib.sha1(b"blob "+str(len(raw)).encode("ascii")+b"\0"+raw).hexdigest()
        if actual != expected:
            raise RuntimeError("compact graph guard source pin mismatch: "+name)


# Verify these known source file bytes, not complete transitive import identity.
verify_source_pins(Path(__file__).resolve().parents[1])

import torch
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit,PreparedFixedCircuit
from core.delayed_pair_stdp import DelayedPairSTDP
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP


GRAPH_ERROR="prepared static graph changed; reprepare circuit"
CONFIG_ERROR="prepared static configuration changed; reprepare circuit"
NAMES=("pre_indices","post_indices","weights_nS","is_inhibitory")


def _require(ok,message):
    if not ok:
        raise ValueError(message)


def _storage_key(t,*,tight=False):
    _require(torch.is_tensor(t) and t.device.type=="cpu","expected existing CPU guard/storage tensor")
    storage=t.untyped_storage()
    size=int(storage.nbytes())
    if tight:
        _require(t.is_contiguous() and t.storage_offset()==0 and
                 size==t.numel()*t.element_size(),"non-tight guard backing storage")
    return None if size==0 else (str(t.device),int(storage.data_ptr()),size)


def _keys(tensors,*,tight=False):
    out=set()
    for t in tensors:
        if t is not None:
            m=_storage_key(t,tight=tight)
            if m is not None:
                out.add(m)
    return out


def _storage_bytes(tensors,*,tight=False):
    return sum(k[2] for k in _keys(tensors,tight=tight))


def unique_guard_storage_bytes(circuit):
    """Only unique existing private graph guard+sign backing stores, not RSS."""
    return _storage_bytes((*circuit._graph_guard,circuit._weight_sign_guard),tight=True)


def unique_canonical_graph_bytes(circuit):
    return _storage_bytes(tuple(getattr(circuit._config.connectivity,n) for n in NAMES),
                          tight=True)


def _metadata(t):
    return (t.shape,t.dtype,t.device)


def _validate_tile(tile):
    _require(type(tile) is int and 1<=tile<=MAX_TILE,"invalid compact guard tile")


def _compare_widened(value,compact,tile):
    """Equal logical same-shape endpoint vectors, preserving int64 value bits."""
    _validate_tile(tile)
    _require(torch.is_tensor(value) and torch.is_tensor(compact)
             and value.device.type==compact.device.type=="cpu"
             and value.dtype==torch.int64 and compact.dtype==torch.int32
             and value.ndim==compact.ndim==1 and value.shape==compact.shape,
             GRAPH_ERROR)
    # Do not narrow the current graph. This rejects modulo-2^32 aliases
    # and negative or out-of-range private writes rather than wrapping.
    for start in range(0,value.numel(),tile):
        if not torch.equal(value[start:start+tile],compact[start:start+tile].to(torch.int64)):
            return False
    return True


def compact_endpoint_guard(original, population, tile):
    """Lossless guard-only narrowing after independent domain and roundtrip."""
    _validate_tile(tile)
    _require(endpoint_population_fits_i32(population),"int32 endpoint population out of range")
    _require(torch.is_tensor(original) and original.device.type=="cpu"
             and original.dtype==torch.int64 and original.ndim==1
             and original.numel()<=MAX_EDGES,"invalid compact endpoint guard input")
    # Check actual original words before any cast, including malformed data.
    _require(not bool((original<0).any()) and not bool((original>INT32_MAX).any())
             and not bool((original>=population).any()),"endpoint guard values out of range")
    compact=original.to(dtype=torch.int32).contiguous()
    _require(_compare_widened(original,compact,tile),"endpoint guard roundtrip mismatch")
    # Dtype conversion must own an independent retained backing store.
    _require(not (_keys((original,)) & _keys((compact,),tight=True)),
             "endpoint guard storage alias")
    return compact


class CompactGraphGuardLearningCPU(PreparedLearningCircuit):
    """Explicit isolated test path, not a native or default engine."""

    def __init__(self, config, *, projection_mode="fused_active_csr_i32",
                 dynamics_mode="eager",learning_mode="eager",
                 validation_mode="reference",flat_history=False,
                 recheck_configuration=False,skip_zero_reward=True,tile=4096):
        _require(type(config) is HeterogeneousCircuitConfiguration
                 and config.plasticity_parameters is not None
                 and config.connectivity.device.type=="cpu"
                 and config.connectivity.dtype==torch.float32
                 and config.connectivity.n_pre==config.connectivity.n_post,
                 "compact graph guard requires exact CPU FP32 learned circuit")
        _require(projection_mode=="fused_active_csr_i32" and dynamics_mode=="eager"
                 and learning_mode=="eager" and validation_mode=="reference"
                 and flat_history is False and type(recheck_configuration) is bool
                 and type(skip_zero_reward) is bool,"unsupported compact graph guard combination")
        g=config.connectivity
        plan=plan_guard_storage(g.n_pre,g.n_post,g.edge_count,tile)
        super().__init__(config,projection_mode=projection_mode,dynamics_mode=dynamics_mode,
                         learning_mode=learning_mode,validation_mode=validation_mode,
                         flat_history=flat_history,recheck_configuration=recheck_configuration,
                         skip_zero_reward=skip_zero_reward)
        # Original full nonaggregated guard before disturbing its clones.
        PreparedFixedCircuit._check_static_graph(self)
        self._expected_learner=self._learner
        self._tile=tile
        self._mode_contract()
        g=self._config.connectivity
        plan=plan_guard_storage(g.n_pre,g.n_post,g.edge_count,tile)
        old=self._graph_guard
        self._expected_endpoint_metadata=tuple(_metadata(t) for t in old[:2])
        old_bytes=unique_guard_storage_bytes(self)
        canonical_bytes=unique_canonical_graph_bytes(self)
        _require(old_bytes==plan["old_guard_bytes"]
                 and canonical_bytes==plan["canonical_graph_bytes"],
                 "unexpected original graph/guard storage")
        dropped=_keys(old[:2],tight=True)
        survivors=[*old[2:],self._weight_sign_guard,
                   *(getattr(g,n) for n in NAMES),
                   self._fused_index,self._global_order,self._global_ptr,
                   *vars(self._parameters).values(),*vars(self._model._parameter_vectors).values(),
                   self._decay_exc,self._decay_inh]
        if self._learner._delay_tensor is not None:
            survivors.append(self._learner._delay_tensor)
        if isinstance(self._learner,DelayedThreeFactorSTDP) and self._learner.budget is not None:
            survivors.append(self._learner.budget)
        _require(not dropped & _keys(survivors)
                 and sum(x[2] for x in dropped)==16*g.edge_count,
                 "old endpoint guard aliases surviving state")
        pre=compact_endpoint_guard(old[0],g.n_pre,tile)
        post=compact_endpoint_guard(old[1],g.n_post,tile)
        new_keys=_keys((pre,post),tight=True)
        _require(not new_keys & (dropped|_keys(survivors))
                 and sum(x[2] for x in new_keys)==8*g.edge_count,
                 "new endpoint guard aliases surviving state")
        self._removed_refs=(weakref.ref(old[0]),weakref.ref(old[1]))
        self._graph_guard=(pre,post,old[2],old[3])
        self._compact_guard=self._graph_guard
        new_bytes=unique_guard_storage_bytes(self)
        _require(new_bytes==plan["new_guard_bytes"]
                 and old_bytes-new_bytes==plan["removed_guard_bytes"]
                 and unique_canonical_graph_bytes(self)==canonical_bytes,
                 "compact guard storage accounting mismatch")
        self._receipt=dict(plan,actual_old_unique_guard_bytes=old_bytes,
                           actual_new_unique_guard_bytes=new_bytes,
                           actual_unique_canonical_graph_bytes=canonical_bytes,
                           actual_removed_unique_guard_bytes=old_bytes-new_bytes,
                           array_allocator_memory_measured=False,preparation_peak_measured=False,
                           runtime_throughput_measured=False)
        self._check_static_graph()

    def _mode_contract(self):
        _require(self._projection_mode=="fused_active_csr_i32"
                 and type(self._learner) in (DelayedPairSTDP,DelayedThreeFactorSTDP)
                 and self._learner is self._expected_learner
                 and self._learner.graph is self._config.connectivity
                 and self._config.connectivity.device.type=="cpu"
                 and self._config.connectivity.dtype==torch.float32
                 and self._compiled_projection is None and self._compiled_learning is None
                 and self._compiled_dynamics is None and self._flat_history is False
                 and self._validation_mode=="reference"
                 and self._use_aggregate_static_graph_guard() is False
                 and not self._groups and not self._outgoing
                 and all(torch.is_tensor(t) and t.device.type=="cpu"
                         and t.dtype==torch.int32
                         for t in (self._fused_index,self._global_order,self._global_ptr)),
                 "compact graph guard mode/learner changed")

    def _check_static_graph(self):
        # Preserve original non-aggregated check sequence and error labels:
        # config identity, dimensions, pre, post, weights, inhibition, sign.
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
                if not _compare_widened(value,original,self._tile):
                    raise ValueError(GRAPH_ERROR)
            else:
                # Entire original weight and polarity predicate unchanged.
                if (value.shape!=original.shape or value.dtype!=original.dtype
                    or value.device!=original.device or not torch.equal(value,original)):
                    raise ValueError(GRAPH_ERROR)
        if not torch.equal(torch.signbit(graph.weights_nS),self._weight_sign_guard):
            raise ValueError(GRAPH_ERROR)
        self._mode_contract()

    def storage_receipt(self):
        return dict(self._receipt)

    def released_tensor_references(self):
        return all(ref() is None for ref in self._removed_refs)
