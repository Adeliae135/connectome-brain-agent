"""Isolated exact live private-group storage reduction, CPU eager learning only.

Construct using the original engine, then release unused private retained
copies. This does not reduce preparation peak or change any original state,
graph guard, numerical transaction, projection or checkpoint method.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import weakref

from evaluation.compact_active_learning_group_plan import plan_group_storage

# Original actual bridge's relevant core pins and direct prepared dependencies.
# Read bytes, not an unchecked version string, before importing actual engine.
SOURCE_BLOBS = {
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/brain_state.py": "cd0ea154b8d1b777dd41aca8eae3291966ec37a0",
    "core/_legacy/compiled_dynamics.py": "774eed9b675cbbcfae1340e7fd9af4fa3a21f18d",
    "core/_legacy/compiled_group_projection.py": "609a501d6297c58c92bce46721d0900875865286",
    "core/_legacy/compiled_plasticity.py": "c40f633bda0df0280c4ce575d1282ff77a5a163b",
    "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
    "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976",
    "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/prepared_heterogeneous_circuit.py": "fd9d11aba94fbc426e7a8bc8baf87106072c8cc3",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/execution/compiled_dynamics.py": "d20587a3bb804570c445442f1ad84126957c7e9c",
    "core/execution/compiled_group_projection.py": "751b0c602da47b8dc79fa6b073f5611f4b889ea0",
    "core/execution/compiled_plasticity.py": "062a84da928db0c970c1ca035853cfffe3dc1976",
    "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
    "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
    "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
    "core/state/brain_state.py": "daad017e904e8d639baf3877da8beafcd471f0e2"
}


def verify_source_pins(root):
    for name, expected in SOURCE_BLOBS.items():
        raw=(Path(root)/name).read_bytes()
        actual=hashlib.sha1(b"blob "+str(len(raw)).encode("ascii")+b"\0"+raw).hexdigest()
        if actual != expected:
            raise RuntimeError("compact active learning source pin mismatch: "+name)


verify_source_pins(Path(__file__).resolve().parents[1])

import torch
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.delayed_pair_stdp import DelayedPairSTDP
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _storage_key(t):
    _require(torch.is_tensor(t) and t.device.type=="cpu",
             "expected existing CPU tensor storage")
    s=t.untyped_storage()
    b=int(s.nbytes())
    return None if b==0 else (str(t.device),int(s.data_ptr()),b)


def _storage_keys(tensors, *, tight=False):
    keys=set()
    for t in tensors:
        if t is None:
            continue
        # Validate type/device before dereferencing Tensor methods even if
        # tight accounting requested. Malformed private slot must fail closed.
        key=_storage_key(t)
        if tight:
            _require(t.is_contiguous() and t.storage_offset()==0 and
                     t.untyped_storage().nbytes()==t.numel()*t.element_size(),
                     "projection tensor is not a tight contiguous backing storage")
        if key is not None:
            keys.add(key)
    return keys


def unique_projection_storage_bytes(circuit):
    """Unique retained group/outgoing backing bytes only, not allocator RSS."""
    tensors=[x for group in circuit._groups for x in group[2:]]
    tensors.extend(x for pair in circuit._outgoing for x in pair)
    return sum(k[2] for k in _storage_keys(tensors,tight=True))


def _verify_owned_topology(c):
    """Check every private group and prepared CSR against the owned graph.

    Original engine built these arrays. Prove removed copies are exactly
    what their names say, and retained rows/post/order/ptr are the stable
    topology expected by the exact existing active_csr algorithm.
    """
    graph=c._config.connectivity
    seen=set()
    keys=[]
    remove=[]
    retain=[]
    _require(len(c._groups)==len(c._outgoing),"group/outgoing mismatch")
    for group,(order,ptr) in zip(c._groups,c._outgoing,strict=True):
        delay,inh,rows,pre,post,fixed=group
        _require(type(delay) is int and delay>=1 and type(inh) is bool,
                 "invalid group key")
        keys.append((delay,inh))
        m=rows.numel()
        _require(m>0 and rows.shape==pre.shape==post.shape==fixed.shape==(m,)
                 and rows.dtype==pre.dtype==post.dtype==torch.int64
                 and fixed.dtype==torch.float32,"invalid group tensor shape/type")
        rows_list=rows.tolist()
        _require(rows_list==sorted(set(rows_list))
                 and all(0<=i<graph.edge_count and i not in seen for i in rows_list),
                 "group rows are not a stable bijection")
        _require(all(c._config.delay_steps[i]==delay for i in rows_list)
                 and bool((graph.is_inhibitory.index_select(0,rows)==inh).all()),
                 "private group delay/polarity mismatch")
        seen.update(rows_list)
        _require(torch.equal(pre,graph.pre_indices.index_select(0,rows))
                 and torch.equal(post,graph.post_indices.index_select(0,rows)),
                 "private endpoint copy mismatch")
        canonical=graph.weights_nS.index_select(0,rows)
        _require(torch.equal(fixed,canonical)
                 and torch.equal(torch.signbit(fixed),torch.signbit(canonical)),
                 "private fixed-weight copy mismatch")
        expect_order=torch.argsort(pre,stable=True)
        expect_ptr=torch.cat((torch.zeros(1,dtype=torch.int64),
                              torch.bincount(pre,minlength=graph.n_pre).cumsum(0)))
        _require(order.dtype==ptr.dtype==torch.int64 and
                 torch.equal(order,expect_order) and torch.equal(ptr,expect_ptr),
                 "outgoing CSR is not exact stable topology")
        remove.extend((pre,fixed))
        retain.extend((rows,post,order,ptr))
    _require(keys==sorted(set(keys)) and len(seen)==graph.edge_count,
             "private group keys/edge coverage mismatch")

    # Prove these storages are not shared with surviving group arrays or
    # canonical graph/integrity guards/parameter and other prepared tensors.
    # No actual removed tensor is returned, retained or published by the probe.
    dropped_keys=_storage_keys(remove,tight=True)
    external=[graph.pre_indices,graph.post_indices,graph.weights_nS,graph.is_inhibitory,
              *c._graph_guard,c._weight_sign_guard,c._decay_exc,c._decay_inh,
              *vars(c._parameters).values(), *vars(c._model._parameter_vectors).values()]
    if c._learner._delay_tensor is not None:
        external.append(c._learner._delay_tensor)
    # Three-factor learner's scalar budget is also live state in its private
    # owner. Count it as a survivor even though the ordinary constructor
    # creates it separately. Fail closed on an unexpected storage alias.
    if isinstance(c._learner,DelayedThreeFactorSTDP) and c._learner.budget is not None:
        external.append(c._learner.budget)
    _require(not (dropped_keys & _storage_keys(retain,tight=True)) and
             not (dropped_keys & _storage_keys(external)),
             "unused group copy storage aliases surviving state")
    return sum(x[2] for x in dropped_keys), tuple(weakref.ref(t) for t in remove)


class CompactActiveLearningGroups(PreparedLearningCircuit):
    """Explicit experiment only; do not pass to native/fused profile helpers."""

    def __init__(self, config, *, projection_mode="active_csr",
                 dynamics_mode="eager", learning_mode="eager",
                 validation_mode="reference", flat_history=False,
                 recheck_configuration=False, skip_zero_reward=True):
        _require(type(config) is HeterogeneousCircuitConfiguration
                 and config.plasticity_parameters is not None
                 and config.connectivity.device.type=="cpu"
                 and config.connectivity.dtype==torch.float32
                 and config.connectivity.n_pre==config.connectivity.n_post,
                 "compact active learning probe requires exact CPU FP32 learned circuit")
        _require(projection_mode=="active_csr" and dynamics_mode=="eager"
                 and learning_mode=="eager" and validation_mode=="reference"
                 and flat_history is False and type(recheck_configuration) is bool
                 and type(skip_zero_reward) is bool,
                 "unsupported compact active learning probe combination")
        # Conservative upper bound on groups before calling original
        # allocation, regardless of caller polarity; no new admission claim.
        graph=config.connectivity
        plan_group_storage(graph.n_pre, graph.edge_count,
                           min(graph.edge_count, 2*config.max_delay))
        super().__init__(config,projection_mode=projection_mode,dynamics_mode=dynamics_mode,
                         learning_mode=learning_mode,validation_mode=validation_mode,
                         flat_history=flat_history,recheck_configuration=recheck_configuration,
                         skip_zero_reward=skip_zero_reward)
        self._expected_learner=self._learner
        self._mode_contract()
        graph=self._config.connectivity
        plan=plan_group_storage(graph.n_pre,graph.edge_count,len(self._groups))
        old=unique_projection_storage_bytes(self)
        dropped,weak_refs=_verify_owned_topology(self)
        _require(old==plan["old_group_storage_bytes"]
                 and dropped==plan["removed_group_storage_bytes"],
                 "unexpected original backing storage")
        self._groups=[(delay,inh,rows,None,post,None)
                      for delay,inh,rows,_pre,post,_fixed in self._groups]
        self._compact_groups=self._groups
        new=unique_projection_storage_bytes(self)
        _require(new==plan["new_group_storage_bytes"] and old-new==dropped,
                 "retained backing storage accounting mismatch")
        self._storage_receipt=dict(plan,actual_before_unique_storage_bytes=old,
                                   actual_after_unique_storage_bytes=new,
                                   actual_removed_unique_storage_bytes=old-new,
                                   preparation_peak_measured=False,
                                   allocator_memory_measured=False)
        self._removed_tensor_refs=weak_refs

    def _mode_contract(self):
        _require(self._projection_mode=="active_csr" and
                 type(self._learner) in (DelayedPairSTDP,DelayedThreeFactorSTDP)
                 and self._learner is self._expected_learner
                 and self._learner.graph is self._config.connectivity
                 and self._config.connectivity.device.type=="cpu"
                 and self._config.connectivity.dtype==torch.float32
                 and self._compiled_learning is None and self._compiled_dynamics is None
                 and self._compiled_projection is None and self._flat_history is False
                 and self._validation_mode=="reference" and self._fused_groups==()
                 and self._fused_index is None and self._global_order is None
                 and self._global_ptr is None,"compact active learning mode/learner changed")

    def _check_static_graph(self):
        # Preserve original configuration/graph guards and failure order.
        super()._check_static_graph()
        self._mode_contract()
        _require(self._groups is self._compact_groups and len(self._groups)==len(self._outgoing)
                 and all(g[3] is None and g[5] is None for g in self._groups),
                 "compact private layout changed")

    def _run_tensor_chunk(self,current_pA,neural,syn,pending_exc,pending_inh,plasticity,
                          *,start,modulator,reward_active):
        # Valid original learning entry validates or creates plasticity before
        # reaching the numerical body; explicitly deny an unchecked/private
        # no-learning invocation before touching the caller's rings or state.
        self._mode_contract()
        _require(plasticity is not None,"compact learning cannot use fixed weights")
        return super()._run_tensor_chunk(current_pA,neural,syn,pending_exc,pending_inh,plasticity,
                                         start=start,modulator=modulator,reward_active=reward_active)

    def storage_receipt(self):
        return dict(self._storage_receipt)

    def released_tensor_references(self):
        # Weakrefs prove original removed Python tensor objects not retained;
        # they do not prove OS/GPU allocator memory is returned.
        return all(ref() is None for ref in self._removed_tensor_refs)
