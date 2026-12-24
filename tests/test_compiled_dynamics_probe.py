"""Validate the probe itself without compiling at ordinary test time."""
import pytest
import torch
from core.adaptive_dynamics import AdExState, ConductanceState, _integrate_adex_step, _integrate_conductance_step
from evaluation.compiled_dynamics_probe import workload, stream, threshold_inputs, errors, threshold_voltage_details, make_step, run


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


def test_voltage_diagnostic_detects_same_spike_divergence():
    cfg,step,p,state,drive,exc,inh=workload(32,torch.device("cpu"))
    args=threshold_inputs(p,state,cfg)
    ref=step(*args)
    bad=list(ref)
    bad[0]=ref[0].clone()
    bad[0][0,7]+=1.
    detail=threshold_voltage_details(ref,tuple(bad),args)
    assert detail["outside_tolerance"]==1
    assert detail["outside_tolerance_same_spike"]==1
    assert detail["worst"]["neuron_index"]==7
    assert detail["worst"]["perturbation_index"]==3
    assert detail["worst"]["reference_spike"]==detail["worst"]["candidate_spike"]
    assert not errors([ref],[tuple(bad)])["passed"]
    assert threshold_voltage_details(ref,ref,args)["outside_tolerance"]==0
    bad[0][0,7]=float("nan")
    assert threshold_voltage_details(ref,tuple(bad),args)=={"status":"nonfinite"}


def test_first_substep_uses_outer_conductance_decay_and_half_timestep():
    cfg,_,p,state,drive,exc,inh=workload(32,torch.device("cpu"))
    first,_=make_step(cfg,first_substep=True)
    state=(state[0],state[1],torch.full_like(state[2],.25),torch.full_like(state[3],.5))
    syn=_integrate_conductance_step(state[0],ConductanceState(*state[2:]),exc[1],inh[1],cfg.conductance,
        torch.exp(drive.new_tensor(-cfg.dt_ms/cfg.conductance.excitatory_decay_ms)),
        torch.exp(drive.new_tensor(-cfg.dt_ms/cfg.conductance.inhibitory_decay_ms)))
    neuron,spikes=_integrate_adex_step(drive[1],AdExState(*state[:2]),p,dt_ms=cfg.dt_ms/cfg.substeps,
                                      synaptic_current_pA=syn.total_pA,substeps=1)
    ref=(neuron.voltage_mV,neuron.adaptation_pA,syn.state.excitatory_nS,syn.state.inhibitory_nS,
         spikes,syn.excitatory_pA,syn.inhibitory_pA,syn.total_pA)
    assert all(torch.equal(x,y) for x,y in zip(ref,first(drive[1],*state,exc[1],inh[1]),strict=True))
    with pytest.raises(ValueError,match="requires CUDA"):
        run(torch.device("cpu"),sizes=(32,),cuda_no_fp_fusion=True)
