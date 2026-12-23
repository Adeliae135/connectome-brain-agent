"""Validate the probe itself without compiling at ordinary test time."""
import pytest
import torch
from core.adaptive_dynamics import AdExState, ConductanceState, _integrate_adex_step, _integrate_conductance_step
from evaluation.compiled_dynamics_probe import workload, stream, threshold_inputs, errors


def test_wrapper_matches_shared_dynamics():
    cfg,step,p,state,drive,exc,inh=workload(32,torch.device("cpu"))
    syn=_integrate_conductance_step(state[0],ConductanceState(*state[2:]),exc[0],inh[0],cfg.conductance,
        torch.exp(drive.new_tensor(-cfg.dt_ms/cfg.conductance.excitatory_decay_ms)),
        torch.exp(drive.new_tensor(-cfg.dt_ms/cfg.conductance.inhibitory_decay_ms)))
    neuro,spikes=_integrate_adex_step(drive[0],AdExState(*state[:2]),p,dt_ms=cfg.dt_ms,
                                    synaptic_current_pA=syn.total_pA,substeps=cfg.substeps)
    ref=(neuro.voltage_mV,neuro.adaptation_pA,syn.state.excitatory_nS,syn.state.inhibitory_nS,
         spikes,syn.excitatory_pA,syn.inhibitory_pA,syn.total_pA)
    got=step(drive[0],*state,exc[0],inh[0])
    assert all(torch.equal(x,y) for x,y in zip(ref,got,strict=True))
    trace=stream(step,state,drive,exc,inh,trace=True)
    assert len(trace)==16 and errors(trace,trace)["passed"]


def test_threshold_probe_and_mismatch_detection():
    cfg,step,p,state,drive,exc,inh=workload(32,torch.device("cpu"))
    args=threshold_inputs(p,state,cfg)
    assert all(t.shape==(1,32) and torch.isfinite(t).all() for t in args)
    ref=step(*args)
    bad=list(ref)
    bad[4]=~bad[4]
    report=errors([ref],[tuple(bad)])
    assert not report["passed"] and report["spike_mismatches"]==32
    bad=list(ref)
    bad[0]=torch.full_like(ref[0],float("nan"))
    report=errors([ref],[tuple(bad)])
    assert not report["passed"] and not report["finite_and_nonnegative"]
    bad=list(ref)
    bad[2]=torch.full_like(ref[2],-1.)
    assert not errors([ref],[tuple(bad)])["passed"]
