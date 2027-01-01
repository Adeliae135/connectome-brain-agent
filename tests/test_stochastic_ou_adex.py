"""Fabricated CPU-only invariants for the opt-in sampled OU AdEx reference."""
from dataclasses import replace
import math

import pytest
import torch

from core.dynamics.adaptive_dynamics import AdExParameters, AdExState
from core.dynamics.heterogeneous_adex import (
    HeterogeneousAdExConfiguration, HeterogeneousAdExNeuron,
)
from core.dynamics.stochastic_ou_adex import (
    SECTION, StochasticOUAdExConfiguration, StochasticOUAdExRuntimeState,
    initialize_stochastic_ou_adex, run_stochastic_ou_adex_chunk,
)
from core.state.brain_state import BrainStateManager, BrainStateSnapshot


def config(*, sigma=30.0, tau=2.0, dt=0.5, substeps=4, single=False):
    neurons = HeterogeneousAdExConfiguration(
        ("fixture-a",) if single else ("fixture-a", "fixture-b"),
        (AdExParameters(),) if single else (
            AdExParameters(), AdExParameters(capacitance_pF=95.0, leak_conductance_nS=5.0),
        ),
    )
    return StochasticOUAdExConfiguration(neurons, dt, substeps, tau, sigma)


def init(c, *, seed=12345, batch=3, dtype=torch.float64, neuron=None):
    return initialize_stochastic_ou_adex(
        c, batch_size=batch, seed=seed, dtype=dtype, initial_neuron=neuron,
    )


def run(c, x, state, syn=None):
    return run_stochastic_ou_adex_chunk(
        c, x, initial_runtime_state=state, max_trace_elements=4*x.numel(),
        synaptic_current_pA=syn,
    )


def assert_exact(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    if a.dtype in (torch.float32, torch.float64):
        integer_dtype = torch.int32 if a.dtype == torch.float32 else torch.int64
        assert torch.equal(a.contiguous().view(integer_dtype), b.contiguous().view(integer_dtype))
    else:
        assert torch.equal(a, b)


def trace_equal(a, b):
    for name in ("voltage_mV", "adaptation_pA", "spikes", "applied_noise_pA"):
        assert_exact(getattr(a, name), getattr(b, name))


def state_equal(a, b):
    assert a.logical_step == b.logical_step
    assert a.rng_draw_steps == b.rng_draw_steps
    assert a.seed == b.seed
    assert a.rng_context == b.rng_context
    assert a.config_fingerprint == b.config_fingerprint
    assert a.neuron_ids == b.neuron_ids
    assert a.genesis_batch_size == b.genesis_batch_size
    assert a.genesis_dtype == b.genesis_dtype
    assert a.trajectory_fingerprint == b.trajectory_fingerprint
    assert_exact(a.neuron.voltage_mV, b.neuron.voltage_mV)
    assert_exact(a.neuron.adaptation_pA, b.neuron.adaptation_pA)
    assert_exact(a.noise_current_pA, b.noise_current_pA)
    assert_exact(a.rng_state, b.rng_state)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("substeps", [1, 4])
def test_zero_noise_exact_reference_and_no_rng_consumption(dtype, substeps):
    c = config(sigma=0.0, substeps=substeps)
    s = init(c, dtype=dtype)
    global_before = torch.random.get_rng_state().clone()
    x = torch.full((40, 3, 2), 700.0, dtype=dtype)
    syn = torch.linspace(0.0, 25.0, 40, dtype=dtype).view(-1, 1, 1).expand_as(x).clone()
    baseline = HeterogeneousAdExNeuron(c.neurons).simulate(
        x, dt_ms=c.dt_ms, substeps=substeps, synaptic_current_pA=syn,
        initial_state=s.neuron,
    )
    t = run(c, x, s, syn)
    assert baseline.spikes.any().item()
    assert_exact(t.voltage_mV, baseline.voltage_mV)
    assert_exact(t.adaptation_pA, baseline.adaptation_pA)
    assert_exact(t.spikes, baseline.spikes)
    assert torch.count_nonzero(t.applied_noise_pA).item() == 0
    assert torch.equal(t.final_state.rng_state, s.rng_state)
    assert t.final_state.rng_draw_steps == 0
    assert t.final_state.logical_step == 40
    assert torch.equal(torch.random.get_rng_state(), global_before)


def test_left_sample_first_tick_and_exact_sampled_transition():
    c = config(sigma=20.0, dt=0.5, tau=2.0)
    s = init(c, seed=9123)
    assert torch.count_nonzero(s.noise_current_pA).item() == 0
    g = torch.Generator(device="cpu").manual_seed(9123)
    a = math.exp(-0.5/2.0)
    b = 20.0 * math.sqrt(-math.expm1(-2.0*0.5/2.0))
    # Independently reproduce fixed shaped draws from the caller's seed.
    eta0 = torch.zeros((3, 2), dtype=torch.float64)
    eta1 = a * eta0 + b * torch.randn((3, 2), dtype=torch.float64, generator=g, device="cpu")
    eta2 = a * eta1 + b * torch.randn((3, 2), dtype=torch.float64, generator=g, device="cpu")
    x = torch.full((2, 3, 2), 100.0, dtype=torch.float64)
    m = HeterogeneousAdExNeuron(c.neurons)
    n1, e1 = m.step(x[0], s.neuron, dt_ms=0.5, substeps=4)
    n2, e2 = m.step(torch.where(eta1 == 0, x[1], x[1]+eta1), n1, dt_ms=0.5, substeps=4)
    t = run(c, x, s)
    assert_exact(t.applied_noise_pA, torch.stack((eta0, eta1)))
    assert_exact(t.final_state.noise_current_pA, eta2)
    assert_exact(t.voltage_mV, torch.stack((n1.voltage_mV, n2.voltage_mV)))
    assert_exact(t.adaptation_pA, torch.stack((n1.adaptation_pA, n2.adaptation_pA)))
    assert_exact(t.spikes, torch.stack((e1, e2)))
    assert torch.equal(t.final_state.rng_state, g.get_state())
    assert t.final_state.rng_draw_steps == t.final_state.logical_step == 2


def test_seed_reproducibility_different_seed_and_no_global_rng():
    c = config()
    global_before = torch.random.get_rng_state().clone()
    x = torch.full((28, 3, 2), 220.0, dtype=torch.float64)
    s = init(c, seed=423)
    t1 = run(c, x, s)
    t2 = run(c, x, init(c, seed=423))
    t3 = run(c, x, init(c, seed=424))
    trace_equal(t1, t2)
    state_equal(t1.final_state, t2.final_state)
    assert not torch.equal(t1.applied_noise_pA[1:], t3.applied_noise_pA[1:])
    assert not torch.equal(t1.voltage_mV[1:], t3.voltage_mV[1:])
    assert torch.equal(torch.random.get_rng_state(), global_before)
    # Running a chunk is not an in-place consumption of caller state.
    assert s.logical_step == 0 and s.rng_draw_steps == 0
    state_equal(s, init(c, seed=423))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_positive_genesis_and_later_zero_noise_lanes_preserve_drive_bits(monkeypatch, dtype):
    c = config(sigma=20.0)
    s = init(c, dtype=dtype)
    original = HeterogeneousAdExNeuron.step
    actual_drives = []

    def spy(self, current_pA, state, **kwargs):
        actual_drives.append(current_pA.detach().clone())
        return original(self, current_pA, state, **kwargs)

    monkeypatch.setattr(HeterogeneousAdExNeuron, "step", spy)
    x = torch.tensor([[[-0.0, 0.0], [0.0, -0.0], [1.0, -1.0]]], dtype=dtype)
    first = run(c, x, s)
    assert_exact(actual_drives[0], x[0])
    assert torch.signbit(actual_drives[0][0, 0]).item()
    assert not torch.signbit(actual_drives[0][0, 1]).item()

    # Deliberately manufacture zero latent lanes in a caller-owned progressed
    # fixture. This is a transition test, not an authenticated trajectory.
    eta = first.final_state.noise_current_pA.clone()
    eta[0, 0] = 0.0
    eta[0, 1] = -0.0
    progressed = replace(first.final_state, noise_current_pA=eta)
    expected = torch.where(eta == 0, x[0], x[0] + eta)
    run(c, x, progressed)
    assert_exact(actual_drives[1], expected)
    assert torch.signbit(actual_drives[1][0, 0]).item()
    assert not torch.signbit(actual_drives[1][0, 1]).item()


def test_fixed_ensemble_ou_transient_moments_and_neural_variability():
    # Manufactured engineering fixture, not a statistical fit/biological test.
    c = config(sigma=30.0, tau=2.0, dt=0.5, substeps=1, single=True)
    batch, steps = 4096, 8
    s = init(c, batch=batch, seed=20841)
    x = torch.zeros((steps, batch, 1), dtype=torch.float64)
    t = run(c, x, s)
    prev = t.applied_noise_pA[-1, :, 0]
    final = t.final_state.noise_current_pA[:, 0]
    expected_var = 30.0**2 * (-math.expm1(-2.0*steps*0.5/2.0))
    # Wide fixed finite-ensemble smoke bands; no claim of inferred parameters.
    assert abs(final.mean().item()) < 2.5
    assert abs(final.var(unbiased=False).item()/expected_var - 1.0) < 0.15
    centered_prev = prev - prev.mean()
    centered_final = final - final.mean()
    slope = (centered_prev * centered_final).sum() / centered_prev.square().sum()
    assert abs(slope.item() - math.exp(-0.5/2.0)) < 0.07
    assert t.voltage_mV[-1, :, 0].std(unbiased=False).item() > 0.01
    assert t.final_state.rng_draw_steps == steps


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_checkpoint_disk_restore_and_chunk_equivalence(tmp_path, dtype):
    c = config(sigma=35.0)
    x = torch.linspace(100.0, 800.0, 36, dtype=dtype).view(-1, 1, 1).expand(-1, 3, 2).clone()
    syn = torch.linspace(-20.0, 10.0, 36, dtype=dtype).view(-1, 1, 1).expand_as(x).clone()
    s = init(c, dtype=dtype, seed=1789)
    full = run(c, x, s, syn)
    first = run(c, x[:13], s, syn[:13])
    mgr = BrainStateManager(tmp_path / "ou-adex")
    mgr.save(BrainStateSnapshot(
        sections=first.final_state.to_sections(config=c), logical_step=13,
        model_version="stochastic-ou-adex-v2",
    ))
    snapshot = mgr.load()
    restored = StochasticOUAdExRuntimeState.from_sections(
        snapshot.sections, config=c, expected_logical_step=snapshot.logical_step,
    )
    state_equal(first.final_state, restored)
    second = run(c, x[13:], restored, syn[13:])
    for name in ("voltage_mV", "adaptation_pA", "spikes", "applied_noise_pA"):
        assert_exact(torch.cat((getattr(first, name), getattr(second, name))), getattr(full, name))
    state_equal(full.final_state, second.final_state)
    assert restored.logical_step == restored.rng_draw_steps == 13
    assert full.final_state.logical_step == full.final_state.rng_draw_steps == 36


def test_checkpoint_is_deep_owned_without_implicit_dtype_or_input_mutation():
    c = config()
    v = torch.full((3, 2), -65.0, dtype=torch.float64, requires_grad=True)
    w = torch.zeros_like(v)
    before = v.detach().clone()
    s = init(c, neuron=AdExState(v, w))
    with torch.no_grad():
        v.fill_(-60.0)
    assert torch.equal(s.neuron.voltage_mV, before)
    assert not s.neuron.voltage_mV.requires_grad
    x = torch.full((3, 3, 2), 300.0, dtype=torch.float64, requires_grad=True)
    x_before = x.detach().clone()
    t = run(c, x, s)
    assert torch.equal(x, x_before)
    assert not t.voltage_mV.requires_grad
    sections = t.final_state.to_sections(config=c)
    restored = StochasticOUAdExRuntimeState.from_sections(sections, config=c)
    before_restored = restored.to_sections(config=c)
    for key in ("voltage_mV", "adaptation_pA", "noise_current_pA", "rng_state"):
        sections[SECTION][key].zero_()
        assert torch.equal(restored.to_sections(config=c)[SECTION][key], before_restored[SECTION][key])
        assert torch.equal(t.final_state.to_sections(config=c)[SECTION][key], before_restored[SECTION][key])
    saved = t.final_state.neuron.voltage_mV.clone()
    t.voltage_mV[-1].fill_(99.0)
    assert torch.equal(t.final_state.neuron.voltage_mV, saved)


@pytest.mark.parametrize("change", ["tau", "sigma", "dt", "substeps", "order"])
def test_checkpoint_configuration_mismatch_is_rejected(change):
    c = config()
    checkpoint = run(c, torch.zeros((2, 3, 2), dtype=torch.float64), init(c)).final_state
    if change == "tau":
        wrong = replace(c, noise_tau_ms=3.0)
    elif change == "sigma":
        wrong = replace(c, noise_stationary_std_pA=25.0)
    elif change == "dt":
        wrong = replace(c, dt_ms=0.25)
    elif change == "substeps":
        wrong = replace(c, substeps=1)
    else:
        wrong = replace(c, neurons=HeterogeneousAdExConfiguration(
            c.neurons.neuron_ids[::-1], c.neurons.parameters[::-1],
        ))
    with pytest.raises(ValueError, match="configuration"):
        StochasticOUAdExRuntimeState.from_sections(checkpoint.to_sections(config=c), config=wrong)
    with pytest.raises(ValueError, match="configuration"):
        run(wrong, torch.zeros((1, 3, 2), dtype=torch.float64), checkpoint)


@pytest.mark.parametrize("kwargs", [
    {"sigma": -1.0}, {"sigma": float("nan")}, {"sigma": True}, {"tau": 0.0},
    {"tau": float("inf")}, {"dt": 0.0}, {"substeps": True}, {"substeps": 0},
])
def test_invalid_explicit_configuration(kwargs):
    with pytest.raises((TypeError, ValueError)):
        config(**kwargs)


@pytest.mark.parametrize("sigma,tau,dtype", [
    (1.0, 1e20, torch.float64), (1e-100, 2.0, torch.float32),
])
def test_unrepresentable_positive_noise_is_rejected(sigma, tau, dtype):
    with pytest.raises(ValueError, match="not representable"):
        init(config(sigma=sigma, tau=tau), dtype=dtype)


def test_invalid_checkpoint_fields_counters_rng_and_typed_context():
    c = config()
    ck = run(c, torch.zeros((2, 3, 2), dtype=torch.float64), init(c)).final_state
    bad_context = list(ck.rng_context)
    bad_context[1] += "-different"
    wrong_seed = torch.Generator(device="cpu").manual_seed(54321).get_state()
    for key, wrong in [
        ("schema_version", True), ("logical_step", True), ("rng_draw_steps", 0),
        ("rng_draw_steps", True), ("seed", True), ("seed", 9999),
        ("neuron_ids", ["fixture-b", "fixture-a"]), ("config_fingerprint", "wrong"),
        ("trajectory_fingerprint", "wrong"),
        ("rng_context", bad_context), ("batch_size", True), ("dtype", "torch.float32"),
        ("noise_current_pA", torch.zeros((3, 1), dtype=torch.float64)),
        ("noise_current_pA", torch.full((3, 2), float("nan"), dtype=torch.float64)),
        ("voltage_mV", torch.zeros((3, 2), dtype=torch.int64)),
        ("rng_state", torch.zeros(1, dtype=torch.uint8)),
        ("rng_state", wrong_seed),
    ]:
        sections = ck.to_sections(config=c)
        sections[SECTION][key] = wrong
        with pytest.raises((ValueError, TypeError)):
            StochasticOUAdExRuntimeState.from_sections(sections, config=c)
    sections = ck.to_sections(config=c)
    sections[SECTION]["unexpected"] = 1
    with pytest.raises(ValueError, match="fields"):
        StochasticOUAdExRuntimeState.from_sections(sections, config=c)
    with pytest.raises(ValueError, match="enclosing"):
        StochasticOUAdExRuntimeState.from_sections(
            ck.to_sections(config=c), config=c, expected_logical_step=3,
        )


def test_progressed_state_cannot_change_genesis_geometry_or_dtype():
    c = config()
    ck = run(c, torch.zeros((2, 3, 2), dtype=torch.float64), init(c)).final_state
    for shape, dtype in [((4, 2), torch.float64), ((3, 2), torch.float32)]:
        neuron = AdExState(torch.zeros(shape, dtype=dtype), torch.zeros(shape, dtype=dtype))
        noise = torch.zeros(shape, dtype=dtype)
        wrong = replace(ck, neuron=neuron, noise_current_pA=noise)
        with pytest.raises(ValueError, match="genesis geometry"):
            run(c, torch.zeros((1, *shape), dtype=dtype), wrong)
        # Changing all checkpoint tensors and the advertised geometry is
        # additionally rejected by the unchanged trajectory fingerprint.
        sections = ck.to_sections(config=c)
        sec = sections[SECTION]
        sec["voltage_mV"], sec["adaptation_pA"] = neuron.voltage_mV, neuron.adaptation_pA
        sec["noise_current_pA"] = noise
        sec["batch_size"], sec["dtype"] = shape[0], str(dtype)
        with pytest.raises(ValueError, match="trajectory fingerprint"):
            StochasticOUAdExRuntimeState.from_sections(sections, config=c)


def test_zero_noise_rejects_nonzero_state_or_consumed_generator():
    c = config(sigma=0.0)
    ck = run(c, torch.zeros((2, 3, 2), dtype=torch.float64), init(c)).final_state
    sections = ck.to_sections(config=c)
    sections[SECTION]["noise_current_pA"][0, 0] = 1.0
    with pytest.raises(ValueError, match="zero noise"):
        StochasticOUAdExRuntimeState.from_sections(sections, config=c)
    g = torch.Generator(device="cpu").manual_seed(ck.seed)
    torch.randn((3, 2), generator=g, device="cpu")
    sections = ck.to_sections(config=c)
    sections[SECTION]["rng_state"] = g.get_state()
    with pytest.raises(ValueError, match="unconsumed"):
        StochasticOUAdExRuntimeState.from_sections(sections, config=c)


def test_failed_inputs_and_trace_cap_do_not_mutate_state_or_rng():
    c = config()
    ck = init(c)
    saved = init(c)
    global_before = torch.random.get_rng_state().clone()
    x = torch.zeros((2, 3, 2), dtype=torch.float64)
    with pytest.raises(ValueError, match="cap"):
        run_stochastic_ou_adex_chunk(c, x, initial_runtime_state=ck, max_trace_elements=47)
    with pytest.raises(ValueError, match="shape"):
        run(c, torch.zeros((2, 3, 1), dtype=torch.float64), ck)
    with pytest.raises(ValueError, match="dtype"):
        run(c, x.float(), ck)
    with pytest.raises(ValueError, match="finite"):
        run(c, x, ck, torch.full_like(x, float("nan")))
    with pytest.raises(ValueError, match="CPU"):
        run(c, torch.empty((2, 3, 2), dtype=torch.float64, device="meta"), ck)
    for seed in (-1, True, 2**63):
        with pytest.raises(ValueError, match="seed"):
            init(c, seed=seed)
    state_equal(ck, saved)
    assert torch.equal(torch.random.get_rng_state(), global_before)
