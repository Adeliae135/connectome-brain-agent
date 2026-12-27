"""Explicit isolated experimental native #562 dispatch adapter.

Locally unexecuted on Torch/Metal. Existing native public/default profiles,
parent runtime, layout validation, state and checkpoint format unchanged.
"""
from hashlib import sha256
from pathlib import Path
import os
from threading import Lock
import torch

from evaluation import native_metal_learning_chunk as base
from evaluation import metal_deferred_dispatch_adapter as a
from evaluation import metal_deferred_zero_reward_emission as source
from evaluation.metal_contiguous_budget import dictionary_shader_source,contiguous_budget_source
from evaluation.native_metal_contiguous_budget import NativeMetalContiguousBudgetCircuit

ROOT=Path(__file__).resolve().parents[1]
ADAPTER_SHA256="e62b953ec38312410b3bb5eb5bc1bbd5c28c205177e553958d899938db660ae3"


def verify_adapter_sources():
    a.verify_sources(ROOT);source.verify_pins(ROOT)
    if sha256(Path(a.__file__).read_bytes()).hexdigest()!=ADAPTER_SHA256:
        raise RuntimeError("deferred dispatch adapter source drift")


def preflight_deferred_emission(n):
    """Exact original 512/256 floor/headroom plus conservative host reserve.

    Call before any new benchmark allocation. Construction also rechecks
    current admission conservatively; a later shortage is refusal, never
    a reduced cap or alternate backend.
    """
    verify_adapter_sources();a.check_domain(n,n*16)
    if (not torch.backends.mps.is_available()
            or os.environ.get("PYTORCH_MPS_FAST_MATH","0")!="0"
            or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK","0")!="0"):
        raise ValueError("actual precise MPS without fallback required")
    from evaluation.native_metal_contiguous_budget_benchmark import preflight_contiguous_budget
    p=a.tighten_admission(preflight_contiguous_budget(n))
    if p["baseline"]["native_state_elements"]!=3*n*16+5*n:
        raise RuntimeError("deferred adapter original memory state accounting changed")
    return p


class NativeMetalDeferredZeroRewardCircuit(NativeMetalContiguousBudgetCircuit):
    """Research-only competitive 4K/65K degree16, <=256 steps per chunk.

    Reuses the exact protected parent's private numerical method on this
    instance; only its original library calls are routed by the sealed
    adapter. No global class/cache/source mutation.
    """
    def __init__(self,config,*,native_guard=False,skip_zero_reward=True):
        verify_adapter_sources()
        g=config.connectivity
        a.check_domain(g.n_pre,g.edge_count)
        if (g.n_pre!=g.n_post or config.max_delay!=4 or g.device.type!="mps" or g.dtype!=torch.float32
                or type(native_guard) is not bool or type(skip_zero_reward) is not bool):
            raise ValueError("deferred adapter requires exact four-delay FP32 competitive profile")
        self.construction_preflight=preflight_deferred_emission(g.n_pre)
        if not self.construction_preflight["allowed"]:
            raise RuntimeError("unchanged native memory admission plus adapter reserve refused")
        super().__init__(config,native_guard=native_guard,skip_zero_reward=skip_zero_reward)
        self._check_deferred_profile()
        original=contiguous_budget_source(dictionary_shader_source(base,g.n_pre,config.max_delay,5))
        shader=source.append_deferred_kernel(original,source.APPROVED_BASE_SHADER_SHA256[g.n_pre])
        library=torch.mps.compile_shader(shader)
        for name in ("integrate_step","integrate_step_with_prior_emit","emit_project","update_edge",
                     "apply_budget","finish_post_history"):
            if not callable(getattr(library,name,None)):
                raise RuntimeError("deferred Metal compiled entrypoint missing: "+name)
        self._deferred_compiled_library=library
        self._deferred_adapter=a.DeferredDispatchAdapter(library)
        # Only this instance; original cached/shared libraries unchanged.
        self._library=self._deferred_adapter
        self.last_deferred_submission=None
        self._deferred_public_lock=Lock()

    def _check_deferred_profile(self):
        if (not self._native_budget or not self._contiguous_budget_rows or not self._shared_post_factor
                or not self._aggregate_edge_validity or not self._compact_neuron_parameters
                or self._fused_emit_learning or self._shared_ring_slot or self._shared_arrival_tensors
                or self._projection_group_tensors or self._group_parallel_projection or self._paired_trace
                or self._conditional_arrival_store or self._conditional_projection_store or self._vector_output
                or self._direct_bool_spikes or self._ring_mask_size is not None or self._edge_group_size!=256
                or len(self._native_layout)!=5 or len(self._target_major_tensors)!=3 or len(self._packed_edges)!=1
                or len(self._target_block_bases)!=1 or len(self._intrinsic_table_tensors)!=2
                or tuple(self._intrinsic_table_tensors[0].shape)!=(10,5)
                or tuple(self._intrinsic_table_tensors[1].shape)!=(self._config.connectivity.n_pre,)):
            raise ValueError("deferred adapter original checked profile changed")

    def simulate(self,current_pA,*,initial_state=None,modulator=None):
        # Preserve the decorated original public input, state, finiteness
        # and final checkpoint validity. A submission receipt alone never
        # permits a public return. Any failed attempt poisons this instance.
        parent=super().simulate
        return a.run_checked_public_simulation(self,self._deferred_adapter,self._deferred_public_lock,
            lambda:parent(current_pA,initial_state=initial_state,modulator=modulator))

    def _run_tensor_chunk(self,current_pA,neural,syn,pending_exc,pending_inh,plasticity,
                          *,start,modulator,reward_active):
        self._check_deferred_profile()
        steps,batch,n=current_pA.shape;e=self._config.connectivity.edge_count
        a.check_domain(n,e,steps)
        if (batch!=1 or pending_exc.shape[0]!=4 or pending_inh.shape[0]!=4
                or self._library is not self._deferred_adapter
                or self._deferred_adapter._native is not self._deferred_compiled_library):
            raise ValueError("deferred adapter private runtime binding changed")
        modes=a.exact_modes(steps,reward_active)
        static=a.StaticBinding(self._native_layout,self._target_major_tensors[2],self._packed_edges[0],
                self._target_block_bases[0],self._native_endpoints[3],self._native_endpoints[1],
                self._budget_layout[0],self._budget_layout[1],self._intrinsic_table_tensors[0],
                self._intrinsic_table_tensors[1],self._constants)
        checks=a.TensorBindingChecks(torch,current_pA.device,steps,modulator)
        parent=super()._run_tensor_chunk
        # The original parent guard, allocations, math dispatch calls,
        # output validity, inverse gathers and return stay intact.
        return a.run_checked_parent_chunk(self,self._deferred_adapter,n,e,modes,static,checks,
            lambda:parent(current_pA,neural,syn,pending_exc,pending_inh,plasticity,
                          start=start,modulator=modulator,reward_active=reward_active))
