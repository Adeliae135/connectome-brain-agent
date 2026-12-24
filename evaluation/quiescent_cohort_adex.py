"""Experimental exact cohort sharing for the AdEx numerical step.

Not a default runtime. Every neuron that differs from its cohort background
or sees a different input is integrated individually; the common-current background still evolves with the
original Euler kernel. Dense materialization remains O(N).
"""
from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace

import math
import torch

from core.adaptive_dynamics import AdExParameters, AdExState, _integrate_adex_step


def _same_bits(a, b):
    return (a == b) & (torch.signbit(a) == torch.signbit(b))


class QuiescentCohortAdEx:
    """Share exactly matching parameter/state trajectories for common-current cells without synaptic current.

    Batch-one, eager-only diagnostic. A representative is chosen once per
    parameter tuple. On restore, the representative's actual initial state
    defines the background and all differing states are marked active. No
    approximate thresholds, demotion, or assumption of stationary voltage.
    """
    def __init__(self, config, parameters, *, device, dtype, background_current_pA=0.):
        if not math.isfinite(float(background_current_pA)):
            raise ValueError('background current must be finite')
        self.background_current = torch.tensor(float(background_current_pA), device=device, dtype=dtype)
        if not torch.isfinite(self.background_current):
            raise ValueError('background current not representable')
        groups = {}
        inverse = []
        reps = []
        for i, parameter in enumerate(config.parameters):
            # Float signed-zero matters to numerical identity.
            key = tuple(float(getattr(parameter, f.name)).hex()
                        for f in fields(AdExParameters))
            j = groups.get(key)
            if j is None:
                j = len(reps)
                groups[key] = j
                reps.append(i)
            inverse.append(j)
        self.representatives = torch.tensor(reps, device=device, dtype=torch.long)
        self.inverse = torch.tensor(inverse, device=device, dtype=torch.long)
        self.parameters = parameters
        self.cohort_parameters = self._select_parameters(self.representatives)
        self.count = len(inverse)
        self.cohorts = len(reps)
        self.dtype = dtype
        self.device = device

    def _select_parameters(self, indices):
        return SimpleNamespace(**{
            f.name: getattr(self.parameters, f.name).index_select(0, indices)
            for f in fields(AdExParameters)
        })

    def begin(self, state):
        if state.voltage_mV.shape != (1, self.count):
            raise ValueError("cohort probe requires batch one and ordered neuron count")
        self.background = AdExState(
            state.voltage_mV.index_select(1, self.representatives),
            state.adaptation_pA.index_select(1, self.representatives),
        )
        v = self.background.voltage_mV.index_select(1, self.inverse)
        w = self.background.adaptation_pA.index_select(1, self.inverse)
        self.active = ~( _same_bits(state.voltage_mV, v)
                         & _same_bits(state.adaptation_pA, w) )
        self.evaluated_counts = []
        self.dense_remainder = False

    def step(self, current, neural, synaptic, *, dt_ms, substeps):
        if self.dense_remainder:
            self.evaluated_counts.append(self.count)
            return _integrate_adex_step(current, neural, self.parameters,
                dt_ms=dt_ms, synaptic_current_pA=synaptic, substeps=substeps)
        # A declared common external drive is exact-checked on every neuron.
        # The true synaptic current is already calculated by the original
        # conductance integrator. Signed negative zeros are individually kept.
        self.active |= ~_same_bits(current, self.background_current)
        self.active |= (synaptic != 0) | torch.signbit(synaptic)
        indices = self.active[0].nonzero(as_tuple=False).flatten()
        if indices.numel() + self.cohorts >= self.count:
            # Activity is monotone in this chunk; no future sharing benefit.
            self.dense_remainder = True
            self.evaluated_counts.append(self.count)
            return _integrate_adex_step(current, neural, self.parameters,
                dt_ms=dt_ms, synaptic_current_pA=synaptic, substeps=substeps)
        zero = current.new_zeros((1, self.cohorts))
        self.background, cohort_spikes = _integrate_adex_step(
            self.background_current.expand_as(zero), self.background, self.cohort_parameters,
            dt_ms=dt_ms, synaptic_current_pA=zero, substeps=substeps)
        # Background can fire autonomously; all untouched cells emit that
        # exact event. No suppression of spikes or incoming events.
        v = self.background.voltage_mV.index_select(1, self.inverse)
        w = self.background.adaptation_pA.index_select(1, self.inverse)
        emitted = cohort_spikes.index_select(1, self.inverse)
        if indices.numel():
            active_state = AdExState(neural.voltage_mV.index_select(1, indices),
                                     neural.adaptation_pA.index_select(1, indices))
            active, spikes = _integrate_adex_step(
                current.index_select(1, indices), active_state,
                self._select_parameters(indices), dt_ms=dt_ms,
                synaptic_current_pA=synaptic.index_select(1, indices),
                substeps=substeps)
            v.index_copy_(1, indices, active.voltage_mV)
            w.index_copy_(1, indices, active.adaptation_pA)
            emitted.index_copy_(1, indices, spikes)
        self.evaluated_counts.append(indices.numel() + self.cohorts)
        return AdExState(v, w), emitted


from core.adaptive_dynamics import _integrate_conductance_step
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit


class CohortFixedCircuit(PreparedFixedCircuit):
    """Isolated candidate using the stock active CSR projection/transaction."""
    def __init__(self, configuration, *, background_current_pA=0.):
        super().__init__(configuration, projection_mode="fused_active_csr_i32")
        graph = self._config.connectivity
        self.cohort_dynamics = QuiescentCohortAdEx(
            self._config.neurons, self._parameters, device=graph.device,
            dtype=graph.dtype, background_current_pA=background_current_pA
        )
        self.last_evaluated_counts = ()

    def _run_tensor_chunk(self, current_pA, neural, syn, pending_exc, pending_inh,
                          plasticity, *, start, modulator, reward_active):
        if plasticity is not None or modulator is not None or reward_active is not None:
            raise ValueError("cohort circuit supports fixed weights only")
        config = self._config
        self.cohort_dynamics.begin(neural)
        voltages, adaptations, spikes, excitatory, inhibitory = [], [], [], [], []
        for offset, current in enumerate(current_pA.unbind(0)):
            step = start + offset
            slot = step % pending_exc.shape[0]
            synaptic = _integrate_conductance_step(
                neural.voltage_mV, syn, pending_exc[slot], pending_inh[slot],
                config.conductance, self._decay_exc, self._decay_inh)
            pending_exc[slot].zero_()
            pending_inh[slot].zero_()
            syn = synaptic.state
            neural, emitted = self.cohort_dynamics.step(
                current, neural, synaptic.total_pA,
                dt_ms=config.dt_ms, substeps=config.substeps)
            self._project_fused_active(current, emitted, None, step, pending_exc, pending_inh)
            voltages.append(neural.voltage_mV)
            adaptations.append(neural.adaptation_pA)
            spikes.append(emitted)
            excitatory.append(synaptic.excitatory_pA)
            inhibitory.append(synaptic.inhibitory_pA)
        v, w, s, exc, inh = map(torch.stack, (voltages, adaptations, spikes, excitatory, inhibitory))
        finite = torch.stack(tuple(torch.isfinite(t).all() for t in (v, w, exc, inh, exc + inh))).all()
        self.last_evaluated_counts = tuple(self.cohort_dynamics.evaluated_counts)
        return (v, w, s, exc, inh, neural, syn, pending_exc, pending_inh, None, finite)
