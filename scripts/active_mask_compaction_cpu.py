"""Isolated CPU-only prepared circuit using canonical active-row mask compaction.

No changes to original prepared classes or defaults. Eager fixed and learning
paths only; original neuron, learning, ring, guards/checkpoint and emission-time
weight semantics remain. Experimental; no automatic workload selection.
"""
from __future__ import annotations
from hashlib import sha1
from pathlib import Path
import torch

from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit,PreparedLearningCircuit

ROOT=Path(__file__).resolve().parents[1]
MAX_MASK_EDGES=1_048_576
MAX_NEURONS=65_536
SOURCE_BLOBS={
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/state/brain_state.py": "daad017e904e8d639baf3877da8beafcd471f0e2",
    "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
    "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
    "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
    "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
    "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
    "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976",
    "core/_legacy/brain_state.py": "cd0ea154b8d1b777dd41aca8eae3291966ec37a0",
    "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "core/execution/compiled_dynamics.py": "d20587a3bb804570c445442f1ad84126957c7e9c",
    "core/execution/compiled_group_projection.py": "751b0c602da47b8dc79fa6b073f5611f4b889ea0",
    "core/execution/compiled_plasticity.py": "062a84da928db0c970c1ca035853cfffe3dc1976",
    "core/_legacy/prepared_heterogeneous_circuit.py": "fd9d11aba94fbc426e7a8bc8baf87106072c8cc3",
    "core/_legacy/compiled_dynamics.py": "774eed9b675cbbcfae1340e7fd9af4fa3a21f18d",
    "core/_legacy/compiled_group_projection.py": "609a501d6297c58c92bce46721d0900875865286",
    "core/_legacy/compiled_plasticity.py": "c40f633bda0df0280c4ce575d1282ff77a5a163b"
}


def verify_sources(root=ROOT):
    for path,want in SOURCE_BLOBS.items():
        b=(root/path).read_bytes()
        if sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=want:
            raise RuntimeError("stable mask prepared source drift: "+path)


def admit_config(config):
    verify_sources()
    if type(config) is not HeterogeneousCircuitConfiguration:
        raise ValueError("expected exact reference configuration")
    graph=config.connectivity
    if (graph.device.type!="cpu" or graph.dtype not in (torch.float32,torch.float64)
            or not 1<=graph.n_pre<=MAX_NEURONS or graph.n_post!=graph.n_pre
            or not 0<=graph.edge_count<=MAX_MASK_EDGES):
        raise ValueError("bounded CPU-only FP32/FP64 mask candidate")


class _StableMaskProjection:
    def _seal_mask_layout(self):
        graph=self._config.connectivity
        if self._projection_mode!="fused_active_csr" or self._compiled_dynamics is not None:
            raise ValueError("candidate requires exact eager fused active baseline")
        if (self._fused_index.dtype!=torch.int64 or self._fused_index.shape!=(graph.edge_count,)
                or self._fused_index.device!=graph.device or not self._fused_index.is_contiguous()):
            raise ValueError("fused index domain")
        if not (self._global_order is not None and self._global_ptr is not None):
            raise ValueError("expected original global CSR layout retained")
        # No change to canonical edge order or original graph. Independently
        # prove group-to-target offset map from the privately owned original
        # graph and delays; keep a detached exact guard for the new path.
        ids={g:i for i,g in enumerate(self._fused_groups)}
        if len(ids)!=len(self._fused_groups):
            raise ValueError("duplicate fused groups")
        expected_groups=tuple(sorted(set(zip(self._config.delay_steps,graph.is_inhibitory.tolist()))))
        if tuple(self._fused_groups)!=expected_groups:
            raise ValueError("fused group partition differs")
        group_index=torch.tensor([ids[(d,h)] for d,h in zip(self._config.delay_steps,graph.is_inhibitory.tolist())],
                        dtype=torch.int64,device=graph.device)
        expected=group_index*graph.n_post+graph.post_indices
        if not torch.equal(expected,self._fused_index):
            raise ValueError("fused canonical index mismatch")
        self._mask_index_guard=expected.detach().clone().contiguous()
        self._mask_groups_guard=tuple(self._fused_groups)

    def _check_static_graph(self):
        super()._check_static_graph()
        # Retain original graph validation and add a narrow exact guard on
        # the private projection map used by this candidate. No bounds/cap
        # loosening; extra bytes/checks are included in candidate timings.
        expected=self._mask_index_guard
        x=self._fused_index
        if (x.dtype!=expected.dtype or x.device!=expected.device or x.shape!=expected.shape
                or not x.is_contiguous() or not torch.equal(x,expected)
                or tuple(self._fused_groups)!=self._mask_groups_guard
                or self._projection_mode!="fused_active_csr"):
            raise ValueError("prepared mask projection layout changed; reprepare circuit")

    def _project_fused_active(self,current,emitted,plasticity,step,pending_exc,pending_inh):
        if not self._fused_groups:return
        graph=self._config.connectivity
        batch,count=current.shape
        # Same fresh flat sums and original chronological ring update.
        flat=current.new_zeros((batch,len(self._fused_groups)*count))
        for b,emitted_row in enumerate(emitted.unbind(0)):
            # On the controlled CPU path, 1D nonzero returns ascending
            # canonical positions. Only the row selection changes: no
            # CSR expansion/total scalar read/global sort. Full bool scan
            # costs edge_count bytes per batch, so never auto-select it.
            active_mask=emitted_row.index_select(0,graph.pre_indices)
            rows=active_mask.nonzero(as_tuple=False).flatten()
            if rows.numel()==0:continue
            weights=graph.weights_nS if plasticity is None else plasticity.weights_nS[b]
            flat[b].index_add_(0,self._fused_index.index_select(0,rows),weights.index_select(0,rows))
        grouped=flat.view(batch,len(self._fused_groups),count)
        for group,(delay,inhibitory) in enumerate(self._fused_groups):
            target=pending_inh if inhibitory else pending_exc
            target[(step+delay)%pending_exc.shape[0]].add_(grouped[:,group,:])


class StableMaskFixedCircuit(_StableMaskProjection,PreparedFixedCircuit):
    def __init__(self,config):
        admit_config(config)
        super().__init__(config,projection_mode="fused_active_csr",dynamics_mode="eager")
        self._seal_mask_layout()


class StableMaskLearningCircuit(_StableMaskProjection,PreparedLearningCircuit):
    def __init__(self,config):
        admit_config(config)
        super().__init__(config,projection_mode="fused_active_csr",dynamics_mode="eager",
                         learning_mode="eager",validation_mode="reference",skip_zero_reward=True,
                         flat_history=False)
        self._seal_mask_layout()
