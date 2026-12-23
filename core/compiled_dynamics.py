"""Opt-in compiled tensor-only dynamics; no learning or validation in compiler."""
from contextlib import contextmanager

import torch

from core.adaptive_dynamics import AdExState, ConductanceState, _integrate_adex_step, _integrate_conductance_step


def make_dynamics_step(p, conductance, decay_exc, decay_inh, *, dt_ms, substeps):
    """Shared wrapper used by the pure-kernel probe and prepared circuit."""
    def step(current,voltage,adaptation,g_exc,g_inh,exc_events,inh_events):
        syn=_integrate_conductance_step(voltage,ConductanceState(g_exc,g_inh),exc_events,inh_events,
                                       conductance,decay_exc,decay_inh)
        neuron,spikes=_integrate_adex_step(current,AdExState(voltage,adaptation),p,dt_ms=dt_ms,
                                         synaptic_current_pA=syn.total_pA,substeps=substeps)
        return (neuron.voltage_mV,neuron.adaptation_pA,syn.state.excitatory_nS,syn.state.inhibitory_nS,
                spikes,syn.excitatory_pA,syn.inhibitory_pA,syn.total_pA)
    return step


class CompiledDynamics:
    """Inductor fullgraph only, no eager/CPU fallback.

    Optionally preparing the compiler does not prove execution. Count actual
    backend calls, and fail closed if a successful call has not compiled.
    The owning prepared runtime keeps all normal state/checkpoint checks.
    """
    def __init__(self, step):
        import torch._dynamo as dynamo
        from torch._dynamo.backends.registry import lookup_backend
        self._dynamo=dynamo
        self.backend_compile_calls=0
        backend=lookup_backend("inductor")
        def counted_backend(gm,example_inputs):
            self.backend_compile_calls+=1
            return backend(gm,example_inputs)
        self._call=torch.compile(step,backend=counted_backend,fullgraph=True,dynamic=False)

    @contextmanager
    def guard(self):
        # Do not globally reset compilation state in a production runtime.
        options={"suppress_errors":False}
        if hasattr(self._dynamo.config,"fail_on_recompile_limit_hit"):
            options["fail_on_recompile_limit_hit"]=True
        with self._dynamo.config.patch(**options):
            yield

    def __call__(self, *args):
        result=self._call(*args)
        if self.backend_compile_calls<1:
            raise RuntimeError("compiled dynamics backend not invoked")
        return result
