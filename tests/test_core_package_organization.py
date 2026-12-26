"""Legacy and canonical paths must resolve to the same module object."""
import importlib
import pickle
import subprocess
import sys

import pytest

MOVED = {
    "biological_circuit": "anatomy",
    "biological_circuit_compiler": "anatomy",
    "biological_adex_adapter": "anatomy",
    "laminar_connectivity": "anatomy",
    "context_sequence_memory": "memory",
    "cortical_memory_attention": "memory",
    "cortical_memory_retrieval": "memory",
    "hippocampal_cortical_consolidation": "memory",
    "sleep_runtime": "memory",
    "basal_ganglia": "cognition",
    "brain_model": "cognition",
    "connectome_moe": "cognition",
    "contextual_recurrent_circuit": "cognition",
    "dynamic_circuits": "cognition",
    "online_predictive_model": "cognition",
    "oscillatory_ssm": "cognition",
    "predictive_conductance_circuit": "cognition",
    "predictive_sparse_runtime": "cognition",
    "recurrent_predictive_conductance_circuit": "cognition",
    "tokenizer_io": "cognition",
    "volume_transmission": "cognition",
    "world_model": "cognition",
    "cortical_activity_events": "cortical",
    "cortical_local_plasticity": "cortical",
    "cortical_plasticity_bank": "cortical",
    "cortical_plasticity_runtime": "cortical",
    "backend_plugins": "runtime_support",
    "runtime": "runtime_support",
    "safety_policy": "runtime_support",
    "compiled_dynamics": "execution",
    "compiled_group_projection": "execution",
    "compiled_plasticity": "execution",
    "event_driven_conductance": "execution",
    "event_driven_conductance_plasticity": "execution",
    "event_driven_lif": "execution",
    "event_driven_runtime": "execution",
    "fixed_execution": "execution",
    "learning_execution": "execution",
    "prepared_heterogeneous_circuit": "execution",
    "neural_runtime": "execution",
    "adaptive_execution": "multiscale",
    "adaptive_multiscale_runtime": "multiscale",
    "adaptive_resolution": "multiscale",
    "cross_scale_feedback": "multiscale",
    "cross_scale_signals": "multiscale",
    "macro_rate_runtime": "multiscale",
    "meso_recurrent_executor": "multiscale",
    "micro_multicompartment_executor": "multiscale",
    "brain_state": "state",
    "neural_state": "state",
    "coordinated_runtime_checkpoint": "state",
    "runtime_state_checkpoint": "state",
    "adaptive_dynamics": "dynamics",
    "neuron_dynamics": "dynamics",
    "multicompartment": "dynamics",
    "heterogeneous_adex": "dynamics",
    "adex_runtime_state": "dynamics",
    "heterogeneous_adex_runtime_state": "dynamics",
    "heterogeneous_adex_circuit": "dynamics",
    "neural_population_runtime": "dynamics",
    "sparse_connectivity": "connectivity",
    "synaptic_plasticity": "plasticity",
    "eligibility_traces": "plasticity",
    "delayed_pair_stdp": "plasticity",
    "delayed_three_factor_stdp": "plasticity",
    "delayed_reward_queue": "plasticity",
    "plasticity_engine": "plasticity",
    "prediction_error_plasticity": "plasticity",
    "three_factor_population_runtime": "plasticity",
}


@pytest.mark.parametrize("old,package", MOVED.items())
def test_compatibility_alias_identity(old, package):
    historical = importlib.import_module(f"core.{old}")
    canonical = importlib.import_module(f"core.{package}.{old}")
    assert historical is canonical
    assert getattr(importlib.import_module("core"), old) is canonical


@pytest.mark.parametrize("canonical_first", [False, True])
def test_cold_import_order_and_legacy_pickle(canonical_first):
    code = r"""
import importlib
import pickle
import sys
import core
assert "torch" not in sys.modules
names = ["core.biological_circuit", "core.anatomy.biological_circuit"]
if {canonical_first!r}:
    names.reverse()
a, b = map(importlib.import_module, names)
assert a is b
assert a.Species is b.Species
assert pickle.loads(b"ccore.biological_circuit\nSpecies\n.") is a.Species
assert pickle.loads(pickle.dumps(a.Species.HUMAN)) is a.Species.HUMAN
assert "torch" not in sys.modules
""".format(canonical_first=canonical_first)
    subprocess.run([sys.executable, "-c", code], check=True)
