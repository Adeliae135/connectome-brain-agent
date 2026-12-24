"""Experimental sparse state + delayed event mailbox for exact fixed AdEx.

Batch one; dense state is materialized only when a canonical checkpoint or
debug trace is requested. No default runtime selection.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch

from core.adaptive_dynamics import (
    AdExState, ConductanceState, _integrate_adex_step, _integrate_conductance_step,
)
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.quiescent_cohort_adex import QuiescentCohortAdEx, _same_bits


@dataclass(frozen=True)
class SparseValues:
    ids: torch.Tensor
    values: torch.Tensor


@dataclass(frozen=True)
class SparseCircuitResult:
    spikes: tuple
    final_state: HeterogeneousCircuitState
    active_counts: tuple
    edge_visits: tuple
    debug: tuple | None


def _union(*ids):
    return torch.unique(torch.cat(ids), sorted=True)


def _positions(union, subset):
    return torch.searchsorted(union, subset)


def _placed(ids, values, union, *, fill=0.):
    out = values.new_full((union.numel(),), fill)
    out.index_copy_(0, _positions(union, ids), values)
    return out


def _merge(old, new):
    if not old.ids.numel():
        return new
    if not new.ids.numel():
        return old
    ids = _union(old.ids, new.ids)
    values = _placed(old.ids, old.values, ids)
    # Each incoming sparse group contains unique targets; this is the
    # original old + group operation, not a reassociated multigroup sum.
    values.index_add_(0, _positions(ids, new.ids), new.values)
    return SparseValues(ids, values)


class SparseCohortCircuit(PreparedFixedCircuit):
    """Exact checked sparse current overrides, neuron state and delay rings."""
    def __init__(self, configuration, *, background_current_pA=50.):
        super().__init__(configuration, projection_mode="fused_active_csr_i32")
        graph = self._config.connectivity
        self.cohorts = QuiescentCohortAdEx(
            self._config.neurons, self._parameters, device=graph.device,
            dtype=graph.dtype, background_current_pA=background_current_pA)
        self.n = graph.n_pre
        self.device = graph.device
        self.dtype = graph.dtype
        self._empty = SparseValues(torch.empty(0, device=self.device, dtype=torch.long),
                                   torch.empty(0, device=self.device, dtype=self.dtype))
        # Precompute the full ordered membership once, not at each step.
        groups = [[] for _ in range(self.cohorts.cohorts)]
        for i,j in enumerate(self.cohorts.inverse.cpu().tolist()):
            groups[j].append(i)
        self._members = tuple(torch.tensor(g, device=self.device, dtype=torch.long) for g in groups)

    def _validate_sparse_input(self, record):
        if not isinstance(record, SparseValues):
            raise TypeError("each sparse current must be SparseValues")
        i,v = record.ids,record.values
        if (not torch.is_tensor(i) or not torch.is_tensor(v) or
                i.ndim != 1 or v.shape != i.shape or i.dtype != torch.long or
                v.dtype != self.dtype or i.device != self.device or v.device != self.device):
            raise ValueError("sparse current indices/value shape, dtype or device mismatch")
        if i.numel():
            valid = (i[0] >= 0) & (i[-1] < self.n) & (i[1:] > i[:-1]).all() & torch.isfinite(v).all()
            if not bool(valid):
                raise ValueError("sparse current indices must be sorted unique and finite in range")
        # Snapshot inputs before processing, no caller mutation of values.
        return SparseValues(i.clone(),v.clone())

    def _from_dense(self, row):
        ids = row.nonzero(as_tuple=False).flatten()
        return SparseValues(ids, row.index_select(0, ids))

    def _import(self, initial_state):
        # Sparse import is O(N) once, not part of the numerical step.
        if initial_state is None:
            p = self.cohorts.cohort_parameters
            v = p.resting_potential_mV.unsqueeze(0).clone()
            bg = AdExState(v, torch.zeros_like(v))
            z = self._empty.values.view(1,-1)
            active = self._empty.ids
            neural = AdExState(z,z)
            syn = ConductanceState(z,z)
            rings = [[self._empty for _ in range(self._config.max_delay)] for _ in range(2)]
            return 0,bg,active,neural,syn,rings
        self._validate_checkpoint(initial_state)
        state = initial_state.neuron.neuron
        if state.voltage_mV.shape != (1,self.n):
            raise ValueError("sparse circuit requires batch one")
        ex,inh = initial_state.synapse.excitatory_nS,initial_state.synapse.inhibitory_nS
        pe,pi = initial_state.pending_excitatory_nS,initial_state.pending_inhibitory_nS
        # Dense positive-zero additions can normalize negative-zero pending
        # weights. Do not silently lose an uncommon signed-zero state.
        if bool(torch.stack([torch.signbit(t).any() for t in (ex,inh,pe,pi)]).any()):
            raise ValueError("negative-zero conductance/queue checkpoint not supported by sparse probe")
        c = self.cohorts
        bg = AdExState(state.voltage_mV.index_select(1,c.representatives),
                       state.adaptation_pA.index_select(1,c.representatives))
        active_mask = (~_same_bits(state.voltage_mV,bg.voltage_mV.index_select(1,c.inverse))
                       | ~_same_bits(state.adaptation_pA,bg.adaptation_pA.index_select(1,c.inverse))
                       | (ex != 0) | (inh != 0))
        active = active_mask[0].nonzero(as_tuple=False).flatten()
        neural = AdExState(state.voltage_mV.index_select(1,active),
                           state.adaptation_pA.index_select(1,active))
        syn = ConductanceState(ex.index_select(1,active),inh.index_select(1,active))
        rings = [[self._from_dense(row[0]) for row in r] for r in (pe,pi)]
        return initial_state.neuron.logical_step,bg,active,neural,syn,rings

    def _dense_values(self,active,values):
        out = values.new_zeros((1,self.n))
        out.index_copy_(1,active,values)
        return out

    def _dense_neuron(self,bg,active,neural):
        v=bg.voltage_mV.index_select(1,self.cohorts.inverse)
        w=bg.adaptation_pA.index_select(1,self.cohorts.inverse)
        v.index_copy_(1,active,neural.voltage_mV)
        w.index_copy_(1,active,neural.adaptation_pA)
        return AdExState(v,w)

    def _materialize(self,step,bg,active,neural,syn,rings):
        dense=self._dense_neuron(bg,active,neural)
        d_syn=ConductanceState(self._dense_values(active,syn.excitatory_nS),
                               self._dense_values(active,syn.inhibitory_nS))
        queues = [torch.stack([self._dense_values(r.ids,r.values.view(1,-1))
                               for r in ring]) for ring in rings]
        state=HeterogeneousCircuitState(self._capture_neuron(dense,step),d_syn,
                                        queues[0],queues[1],self._fingerprint,None)
        self._validate_checkpoint(state)
        return state

    def _project_sparse(self, emitted, step, rings):
        if not emitted.numel() or not self._fused_groups:
            return 0
        rows=self._active_group_rows(emitted,self._global_order,self._global_ptr)
        if not rows.numel():
            return 0
        graph=self._config.connectivity
        key=self._fused_index.index_select(0,rows).long()
        ids,inverse=torch.unique(key,sorted=True,return_inverse=True)
        increments=graph.weights_nS.index_select(0,rows)
        sums=increments.new_zeros(ids.numel())
        sums.index_add_(0,inverse,increments)
        for group,(delay,inhibitory) in enumerate(self._fused_groups):
            keep=(ids//self.n)==group
            new=SparseValues(ids[keep]%self.n,sums[keep])
            slot=(step+delay)%len(rings[0])
            lane=int(inhibitory)
            rings[lane][slot]=_merge(rings[lane][slot],new)
        return rows.numel()

    def _emit(self, active, spikes, bg_spikes):
        ids=active[spikes.reshape(-1)]
        # Normal sparse case: no background spikes, no global scan. If a
        # common trajectory spikes, emitting all matching cells is necessary.
        for group in bg_spikes[0].nonzero(as_tuple=False).flatten().cpu().tolist():
            members=self._members[group]
            if active.numel():
                loc=torch.searchsorted(active,members)
                hit=(loc<active.numel()) & (active[loc.clamp(max=active.numel()-1)]==members)
                members=members[~hit]
            ids=_union(ids,members)
        return ids

    @torch.no_grad()
    def simulate_sparse(self, records, *, initial_state=None, debug=False):
        self._check_static_graph()
        if not isinstance(records,(tuple,list)) or not records:
            raise ValueError("need nonempty finite sparse current records")
        records=tuple(self._validate_sparse_input(r) for r in records)
        start,bg,active,neural,syn,rings=self._import(initial_state)
        cfg=self._config
        cohorts=self.cohorts
        zbg=bg.voltage_mV.new_zeros(bg.voltage_mV.shape)
        emitted_steps,counts,edges,debug_steps=[],[],[],[]
        valid=torch.ones((),dtype=torch.bool,device=self.device)
        for offset,record in enumerate(records):
            step=start+offset
            slot=step%len(rings[0])
            ex,inh=rings[0][slot],rings[1][slot]
            rings[0][slot]=rings[1][slot]=self._empty
            new_active=_union(active,record.ids,ex.ids,inh.ids)
            cohort_ids=cohorts.inverse.index_select(0,new_active)
            v=bg.voltage_mV.index_select(1,cohort_ids)
            w=bg.adaptation_pA.index_select(1,cohort_ids)
            previous=_positions(new_active,active)
            v.index_copy_(1,previous,neural.voltage_mV)
            w.index_copy_(1,previous,neural.adaptation_pA)
            ge=_placed(active,syn.excitatory_nS[0],new_active).view(1,-1)
            gi=_placed(active,syn.inhibitory_nS[0],new_active).view(1,-1)
            currents=bg.voltage_mV.new_empty((1,new_active.numel()))
            currents.copy_(cohorts.background_current.expand_as(currents))
            currents.index_copy_(1,_positions(new_active,record.ids),record.values.view(1,-1))
            synaptic=_integrate_conductance_step(v,ConductanceState(ge,gi),
                _placed(ex.ids,ex.values,new_active).view(1,-1),
                _placed(inh.ids,inh.values,new_active).view(1,-1),
                cfg.conductance,self._decay_exc,self._decay_inh)
            neural,spikes=_integrate_adex_step(currents,AdExState(v,w),
                cohorts._select_parameters(new_active),dt_ms=cfg.dt_ms,
                synaptic_current_pA=synaptic.total_pA,substeps=cfg.substeps)
            syn=synaptic.state
            bg_syn=_integrate_conductance_step(bg.voltage_mV,ConductanceState(zbg,zbg),
                zbg,zbg,cfg.conductance,self._decay_exc,self._decay_inh)
            bg,bg_spikes=_integrate_adex_step(cohorts.background_current.expand_as(zbg),bg,
                cohorts.cohort_parameters,dt_ms=cfg.dt_ms,
                synaptic_current_pA=bg_syn.total_pA,substeps=cfg.substeps)
            active=new_active
            emitted=self._emit(active,spikes,bg_spikes)
            edges.append(self._project_sparse(emitted,step,rings))
            emitted_steps.append(emitted)
            counts.append(active.numel()+cohorts.cohorts)
            # Validate every intermediate numeric state even without trace.
            valid=valid & torch.stack([torch.isfinite(t).all() for t in (
                neural.voltage_mV,neural.adaptation_pA,bg.voltage_mV,bg.adaptation_pA,
                syn.excitatory_nS,syn.inhibitory_nS,synaptic.excitatory_pA,synaptic.inhibitory_pA,
                synaptic.total_pA,bg_syn.excitatory_pA,bg_syn.inhibitory_pA,bg_syn.total_pA)]).all()
            if debug:
                dense=self._dense_neuron(bg,active,neural)
                e=bg_syn.excitatory_pA.index_select(1,cohorts.inverse)
                i=bg_syn.inhibitory_pA.index_select(1,cohorts.inverse)
                e.index_copy_(1,active,synaptic.excitatory_pA)
                i.index_copy_(1,active,synaptic.inhibitory_pA)
                debug_steps.append((dense.voltage_mV,dense.adaptation_pA,e,i))
        if not bool(valid):
            raise ValueError("nonfinite sparse circuit intermediate state")
        self._check_static_graph()
        final=self._materialize(start+len(records),bg,active,neural,syn,rings)
        return SparseCircuitResult(tuple(emitted_steps),final,tuple(counts),
                                   tuple(edges),tuple(debug_steps) if debug else None)
