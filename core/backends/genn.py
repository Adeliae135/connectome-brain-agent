"""Optional PyGeNN backend for the repository's exact-update LIF model.

The adapter intentionally supports only current-driven LIF requests. It
rejects AdEx, conductance events, and current-based synaptic traces rather
than silently dropping unsupported semantics. PyGeNN is imported only when
this backend is explicitly constructed through its plugin factory.
"""
from __future__ import annotations

from typing import Any

import torch

from core.neural_runtime import BackendCapabilities, SimulationRequest, SimulationResult
from core.neuron_dynamics import LIFParameters, LIFState


class GeNNBackendError(RuntimeError):
    """Raised when the optional GeNN backend cannot execute a request."""


def _validate_request(request: SimulationRequest) -> None:
    if request.model != "lif":
        raise NotImplementedError("GeNN adapter currently supports only LIF")
    if request.synaptic_current_pA is not None:
        raise NotImplementedError("GeNN LIF adapter does not yet support synaptic_current_pA")
    if any(value is not None for value in (
        request.excitatory_events_nS,
        request.inhibitory_events_nS,
        request.initial_synapse_state,
        request.conductance_parameters,
    )):
        raise NotImplementedError("GeNN LIF adapter does not yet support conductance synapses")
    if request.initial_state is not None and not isinstance(request.initial_state, LIFState):
        raise TypeError("LIF requests require LIFState as initial_state")
    if request.current_pA.dtype != torch.float32:
        raise TypeError("GeNN float backend currently requires torch.float32 inputs")


class GeNNLIFBackend:
    """PyGeNN implementation of the current-based LIF reference workload."""

    def __init__(self, *, backend: str = "cuda", manual_device_id: int | None = None) -> None:
        if backend not in ("cuda", "single_threaded_cpu"):
            raise ValueError("backend must be 'cuda' or 'single_threaded_cpu'")
        try:
            import numpy as np
            import pygenn
        except ImportError as exc:
            raise GeNNBackendError(
                "PyGeNN is optional and is not installed. Install a compatible "
                "GeNN/PyGeNN 5 environment before loading this backend."
            ) from exc
        self._np = np
        self._pygenn = pygenn
        self._backend = backend
        self._manual_device_id = manual_device_id

    @property
    def capabilities(self) -> BackendCapabilities:
        device = "cuda" if self._backend == "cuda" else "cpu"
        return BackendCapabilities(
            name=f"genn-{device}",
            supported_models=("lif",),
            supported_devices=(device,),
            supports_batching=True,
            supports_reproducible_execution=True,
        )

    @staticmethod
    def _custom_lif_model(pygenn: Any) -> Any:
        return pygenn.create_neuron_model(
            "ConnectomeExactLIF",
            params=["C", "gL", "Vrest", "Vreset", "Vthresh", "TauRefrac"],
            vars=[
                ("V", "scalar", pygenn.VarAccess.READ_WRITE),
                ("RefracTime", "scalar", pygenn.VarAccess.READ_WRITE),
                ("spikeFlag", "scalar", pygenn.VarAccess.READ_WRITE),
            ],
            sim_code="""
                spikeFlag = 0.0;
                if (RefracTime > dt) {
                    RefracTime -= dt;
                    V = Vreset;
                }
                else {
                    scalar activeDt = dt;
                    if (RefracTime > 0.0) {
                        activeDt = dt - RefracTime;
                    }
                    RefracTime = 0.0;
                    const scalar tau = C / gL;
                    const scalar steadyVoltage = Vrest + (Isyn / gL);
                    const scalar decay = exp(-activeDt / tau);
                    V = steadyVoltage + ((V - steadyVoltage) * decay);
                }
            """,
            threshold_condition_code="RefracTime <= 0.0 && V >= Vthresh",
            reset_code="""
                V = Vreset;
                RefracTime = TauRefrac;
                spikeFlag = 1.0;
            """,
        )

    @staticmethod
    def _current_source_model(pygenn: Any) -> Any:
        """Build a source that advances through a preloaded [time, neuron] EGP.

        Every source neuron owns its cursor. This avoids relying on an
        undocumented timestep symbol in current-source GeNNCode.
        """
        return pygenn.create_current_source_model(
            "ConnectomePreloadedCurrentTrace",
            vars=[
                ("stepIndex", "unsigned int", pygenn.VarAccess.READ_WRITE),
            ],
            extra_global_params=[("currentTrace", "scalar*")],
            injection_code="""
                const unsigned int traceOffset = stepIndex * num_neurons;
                injectCurrent(currentTrace[traceOffset + id]);
                stepIndex++;
            """,
        )

    def simulate(self, request: SimulationRequest) -> SimulationResult:
        _validate_request(request)
        np = self._np
        pygenn = self._pygenn
        parameters = LIFParameters()
        currents = request.current_pA.detach().to(device="cpu").numpy()
        squeeze_batch = currents.ndim == 1
        if squeeze_batch:
            currents = currents[:, None]
        currents = np.ascontiguousarray(currents, dtype=np.float32)
        time_steps, batch_size = currents.shape

        if request.initial_state is None:
            initial_voltage = np.full(batch_size, parameters.resting_potential_mV, dtype=np.float32)
            initial_refractory = np.zeros(batch_size, dtype=np.float32)
        else:
            initial_voltage = request.initial_state.voltage_mV.detach().to(
                device="cpu", dtype=torch.float32
            ).numpy().copy()
            initial_refractory = request.initial_state.refractory_remaining_ms.detach().to(
                device="cpu", dtype=torch.float32
            ).numpy().copy()
            if initial_voltage.shape != (batch_size,) or initial_refractory.shape != (batch_size,):
                raise ValueError("initial LIF state must match the request batch dimension")

        model_kwargs: dict[str, Any] = {"backend": self._backend}
        if self._manual_device_id is not None:
            if self._backend != "cuda":
                raise ValueError("manual_device_id is valid only for the CUDA backend")
            model_kwargs["manual_device_id"] = self._manual_device_id

        model = pygenn.GeNNModel(
            "float", f"connectome_exact_lif_{time_steps}_{batch_size}", **model_kwargs
        )
        model.dt = float(request.dt_ms)
        population = model.add_neuron_population(
            "lif_population",
            int(batch_size),
            self._custom_lif_model(pygenn),
            {
                "C": parameters.capacitance_pF,
                "gL": parameters.leak_conductance_nS,
                "Vrest": parameters.resting_potential_mV,
                "Vreset": parameters.reset_potential_mV,
                "Vthresh": parameters.threshold_potential_mV,
                "TauRefrac": parameters.refractory_period_ms,
            },
            {
                "V": initial_voltage,
                "RefracTime": initial_refractory,
                "spikeFlag": np.zeros(batch_size, dtype=np.float32),
            },
        )
        current_source = model.add_current_source(
            "external_current",
            self._current_source_model(pygenn),
            population,
            {},
            {"stepIndex": np.zeros(batch_size, dtype=np.uint32)},
        )
        # EGP storage must be allocated and initialised before build/load.
        # Flattening in C order makes time the outer dimension and neuron id
        # the inner dimension, matching stepIndex * num_neurons + id.
        current_source.extra_global_params["currentTrace"].set_init_values(
            currents.reshape(-1)
        )

        voltage_trace = np.empty((time_steps, batch_size), dtype=np.float32)
        spike_trace = np.empty((time_steps, batch_size), dtype=np.bool_)
        try:
            model.build()
            model.load()
            for step in range(time_steps):
                model.step_time()
                # Output trace capture remains deliberately explicit. A later
                # output-EGP path can remove this per-step device synchronization.
                population.pull_state_from_device()
                voltage_trace[step] = population.vars["V"].current_values
                spike_trace[step] = population.vars["spikeFlag"].current_values >= 0.5
        except Exception as exc:
            raise GeNNBackendError(f"GeNN simulation failed: {exc}") from exc

        final_state = LIFState(
            voltage_mV=torch.from_numpy(
                np.asarray(population.vars["V"].current_values, dtype=np.float32).copy()
            ),
            refractory_remaining_ms=torch.from_numpy(
                np.asarray(population.vars["RefracTime"].current_values, dtype=np.float32).copy()
            ),
        )
        voltage_tensor = torch.from_numpy(voltage_trace)
        spike_tensor = torch.from_numpy(spike_trace)
        if squeeze_batch:
            voltage_tensor = voltage_tensor.squeeze(-1)
            spike_tensor = spike_tensor.squeeze(-1)

        return SimulationResult(
            model="lif",
            voltage_mV=voltage_tensor,
            spikes=spike_tensor,
            final_state=final_state,
            adaptation_pA=None,
            synaptic_current_pA=None,
            excitatory_current_pA=None,
            inhibitory_current_pA=None,
            final_synapse_state=None,
            metadata={
                "backend": self.capabilities.name,
                "backend_target": self._backend,
                "precision": "float32",
                "dt_ms": float(request.dt_ms),
                "time_steps": int(time_steps),
                "batch_size": int(batch_size),
                "input_transfer": "single host-to-device EGP preload before simulation",
                "voltage_trace_transfer": "device-to-host each timestep",
                "model_semantics": "exact passive membrane update; discrete threshold/reset",
            },
        )


def create_backend(*, backend: str = "cuda", manual_device_id: int | None = None) -> GeNNLIFBackend:
    """Entry-point factory; importing this module does not import PyGeNN."""
    return GeNNLIFBackend(backend=backend, manual_device_id=manual_device_id)
