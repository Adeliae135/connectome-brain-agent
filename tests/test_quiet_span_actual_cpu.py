"""Mandatory actual CPU Torch fixed-circuit reference proof (no skip)."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch

from core.brain_state import BrainStateManager,BrainStateSnapshot
from core.synaptic_plasticity import PairSTDPParameters
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.heterogeneous_adex_circuit import (
    HeterogeneousCircuitState,simulate_heterogeneous_circuit,
)
from scripts import quiet_span_actual_cpu as q


def zeros(config,length,batch=2):
    return torch.zeros((length,batch,config.connectivity.n_pre),dtype=config.connectivity.dtype)


def evaluate(config,state,length):
    source=zeros(config,length,state.neuron.neuron.voltage_mV.shape[0])
    return q.attempt_quiet_span(config,state,source)


class ActualQuietSpanCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        q.verify_sources()
        cls.old_threads=torch.get_num_threads()
        cls.old_deterministic=torch.are_deterministic_algorithms_enabled()
        cls.old_warn_only=torch.is_deterministic_algorithms_warn_only_enabled()
        # Strict controlled CPU execution, restored after this test class.
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True,warn_only=False)

    @classmethod
    def tearDownClass(cls):
        torch.use_deterministic_algorithms(cls.old_deterministic,warn_only=cls.old_warn_only)
        torch.set_num_threads(cls.old_threads)

    def test_actual_all_phases_fp32_and_fp64(self):
        counts={}
        for dtype in (torch.float32,torch.float64):
            cfg=q.fixture(dtype);period=cfg.max_delay
            n=reference_steps=replayed=0
            for phase in range(period):
                # Each origin comes from an actual prior reference run.
                prefix=simulate_heterogeneous_circuit(cfg,zeros(cfg,period+phase))
                state=prefix.final_state
                self.assertEqual(state.neuron.logical_step%period,phase)
                for length in (5,17,65):
                    with self.subTest(dtype=str(dtype),phase=phase,length=length):
                        drive=zeros(cfg,length)
                        before=state.to_sections(cfg)
                        result,reason=q.attempt_quiet_span(cfg,state,drive)
                        self.assertEqual(reason,"certified_actual_reference_span")
                        self.assertIsNotNone(result)
                        # Dense, uninterrupted per-step actual reference
                        # trajectory. Independent invocation from same
                        # origin, not formed from witness outputs.
                        ref=simulate_heterogeneous_circuit(cfg,drive,initial_state=state)
                        self.assertTrue(q.compare_traces(ref,result.trace,cfg))
                        self.assertTrue(q.same_tree(before,state.to_sections(cfg)))
                        self.assertEqual(result.trace.final_state.neuron.logical_step,period+phase+length)
                        self.assertEqual(result.evaluated_reference_steps,period)
                        self.assertEqual(result.replayed_logical_steps,length-period)
                        self.assertFalse(bool(result.trace.spikes.any()))
                        self.assertTrue(q.positive_zero(result.trace.excitatory_current_pA))
                        self.assertTrue(bool(torch.signbit(result.trace.inhibitory_current_pA).all()))
                        self.assertTrue(bool((result.trace.inhibitory_current_pA==0).all()))
                        # Independent output and final-state ownership.
                        result.trace.voltage_mV[0,0,0]=-5.
                        self.assertTrue(q.bitwise_tensor(result.trace.voltage_mV[1:],
                                                       ref.voltage_mV[1:]))
                        self.assertTrue(q.same_tree(result.trace.final_state.to_sections(cfg),
                                                    ref.final_state.to_sections(cfg)))
                        n+=1;reference_steps+=result.evaluated_reference_steps
                        replayed+=result.replayed_logical_steps
            self.assertEqual((n,reference_steps,replayed),(12,48,300))
            counts[str(dtype)]={"certified_spans":n,"phase_reference_steps":reference_steps,
                                "logical_steps_replayed":replayed}
        print(json.dumps({"actual_engine_executed":True,"all_phase_results":counts},sort_keys=True))

    def test_actual_checkpoint_disk_restore_active_reentry_from_every_phase(self):
        count=0
        for dtype in (torch.float32,torch.float64):
            cfg=q.fixture(dtype);p=cfg.max_delay
            for phase in range(p):
                with self.subTest(dtype=str(dtype),phase=phase):
                    prefix=simulate_heterogeneous_circuit(cfg,zeros(cfg,p+phase))
                    qdrive=zeros(cfg,31)
                    state=prefix.final_state
                    result,reason=q.attempt_quiet_span(cfg,state,qdrive)
                    self.assertEqual(reason,"certified_actual_reference_span")
                    end=result.trace.final_state.neuron.logical_step
                    sections=result.trace.final_state.to_sections(cfg)
                    # Actual repo portable checkpoint manager, disk-backed
                    # payload SHA256 and decoded canonical sections.
                    with tempfile.TemporaryDirectory(prefix="adelie-quiet-span-cpu-") as d:
                        manager=BrainStateManager(Path(d))
                        manifest=manager.save(BrainStateSnapshot(
                            sections=sections,logical_step=end,model_version="quiet-span-actual-proof-v1",
                            metadata={"scope":"bounded_actual_cpu_correctness"}))
                        self.assertGreater(manifest.payload_bytes,0)
                        self.assertEqual(manager.verify().payload_sha256,manifest.payload_sha256)
                        snap=manager.load(map_location="cpu")
                        self.assertEqual(snap.logical_step,end)
                        self.assertEqual(snap.model_version,"quiet-span-actual-proof-v1")
                        self.assertEqual(snap.metadata,{"scope":"bounded_actual_cpu_correctness"})
                        restored=HeterogeneousCircuitState.from_sections(dict(snap.sections),cfg,expected_logical_step=end)
                    self.assertTrue(q.same_tree(sections,restored.to_sections(cfg)))
                    reentry=zeros(cfg,12)
                    pulse=1000.*cfg.neurons.parameters[0].capacitance_pF
                    reentry[0,0,0]=pulse
                    reentry[3,0,2]=pulse
                    resumed=simulate_heterogeneous_circuit(cfg,reentry,initial_state=restored)
                    # Whole prefix + quiet + active, no checkpoint or
                    # phase witness on oracle; all traces and final state.
                    ref=simulate_heterogeneous_circuit(cfg,torch.cat((zeros(cfg,p+phase),qdrive,reentry)))
                    for name in q.TRACE_FIELDS:
                        actual=torch.cat((getattr(prefix,name),getattr(result.trace,name),getattr(resumed,name)))
                        self.assertTrue(q.bitwise_tensor(actual,getattr(ref,name)),name)
                    self.assertTrue(q.same_tree(resumed.final_state.to_sections(cfg),ref.final_state.to_sections(cfg)))
                    self.assertTrue(bool(resumed.spikes.any()))
                    self.assertTrue(bool((resumed.excitatory_current_pA!=0).any()))
                    self.assertTrue(bool((resumed.inhibitory_current_pA!=0).any()))
                    # The inhibitory and excitatory current signs remain
                    # validated against real projector output, not fabricated.
                    self.assertEqual(resumed.final_state.neuron.logical_step,p+phase+31+12)
                    count+=1
        self.assertEqual(count,8)
        print(json.dumps({"actual_disk_restore_active_reentry_cases":count,
                          "nonvacuous_spikes_and_E_I_current":True},sort_keys=True))

    def test_actual_default_rest_is_not_assumed(self):
        out={}
        for dtype in (torch.float32,torch.float64):
            cfg=q.fixture(dtype,stationary=False);s=q.initial_state(cfg)
            drive=zeros(cfg,17)
            result,reason=q.attempt_quiet_span(cfg,s,drive)
            dense=simulate_heterogeneous_circuit(cfg,drive,initial_state=s)
            one=simulate_heterogeneous_circuit(cfg,drive[:1],initial_state=s)
            if result is not None:self.assertTrue(q.compare_traces(dense,result.trace,cfg))
            else:
                self.assertIn(reason,("nonstationary_actual_reference_state",
                                      "spontaneous_or_other_spike_under_zero_input"))
                # Independently verify refusal in an actual phase;
                # do not assume that only phase zero can fail.
                onset=s.to_sections(cfg);step_state=s;seen=[]
                for i in range(cfg.max_delay):
                    ref_phase=simulate_heterogeneous_circuit(cfg,drive[i:i+1],initial_state=step_state)
                    if bool(ref_phase.spikes.any()):seen.append("spontaneous_or_other_spike_under_zero_input")
                    elif not q.same_state_except_step(onset,ref_phase.final_state.to_sections(cfg),i+1):
                        seen.append("nonstationary_actual_reference_state")
                    if seen:break
                    step_state=ref_phase.final_state
                self.assertEqual(seen,[reason])
            out[str(dtype)]={"reason":reason,"actual_initial_voltage":float(s.neuron.neuron.voltage_mV[0,0]),
                             "actual_first_voltage":float(one.voltage_mV[0,0,0]),
                             "actual_first_adaptation":float(one.adaptation_pA[0,0,0])}
        print(json.dumps({"default_rest_actual_observation":out},sort_keys=True))

    def test_actual_silent_nonstationary_and_spontaneous_spike_refusals(self):
        for dtype in (torch.float32,torch.float64):
            cfg=q.fixture(dtype,stationary=False)
            for voltage,reason in ((-55.,"nonstationary_actual_reference_state"),
                                   (5.,"spontaneous_or_other_spike_under_zero_input")):
                with self.subTest(dtype=str(dtype),voltage=voltage):
                    s=q.initial_state(cfg);s.neuron.neuron.voltage_mV[0,0]=voltage
                    before=s.to_sections(cfg);drive=zeros(cfg,12)
                    actual=simulate_heterogeneous_circuit(cfg,drive[:1],initial_state=s)
                    result,why=q.attempt_quiet_span(cfg,s,drive)
                    self.assertIsNone(result);self.assertEqual(why,reason)
                    self.assertTrue(q.same_tree(before,s.to_sections(cfg)))
                    self.assertFalse(q.same_state_except_step(before,actual.final_state.to_sections(cfg),1))
                    if voltage==-55.:
                        self.assertFalse(bool(actual.spikes.any()))
                        self.assertNotEqual(float(actual.voltage_mV[0,0,0]),voltage)
                        self.assertNotEqual(float(actual.adaptation_pA[0,0,0]),0.)
                    else:self.assertTrue(bool(actual.spikes[0,0,0]))

    def test_future_drive_ring_and_stored_conductance_refusal(self):
        for dtype in (torch.float32,torch.float64):
            cfg=q.fixture(dtype)
            s=q.initial_state(cfg,step=1);drive=zeros(cfg,12)
            pulse=1000.*cfg.neurons.parameters[0].capacitance_pF
            drive[8,0,0]=pulse
            candidate,why=q.attempt_quiet_span(cfg,s,drive)
            self.assertIsNone(candidate);self.assertEqual(why,"drive_not_canonical_zero_for_entire_span")
            dense=simulate_heterogeneous_circuit(cfg,drive,initial_state=s)
            self.assertTrue(bool(dense.spikes[8,0,0]))
            # Later queued E/I arrivals, not the current slot.
            drive=zeros(cfg,12)
            slot=(s.neuron.logical_step+2)%cfg.max_delay
            s.pending_excitatory_nS[slot,0,1]=.5
            s.pending_inhibitory_nS[slot,0,2]=.5
            before=s.to_sections(cfg)
            result,reason=q.attempt_quiet_span(cfg,s,drive)
            self.assertIsNone(result);self.assertEqual(reason,"pending_ring_not_canonical_empty")
            dense=simulate_heterogeneous_circuit(cfg,drive,initial_state=s)
            self.assertEqual(float(dense.excitatory_current_pA[0,0,1]),0.)
            self.assertGreater(float(dense.excitatory_current_pA[2,0,1]),0.)
            self.assertLess(float(dense.inhibitory_current_pA[2,0,2]),0.)
            self.assertTrue(q.same_tree(before,s.to_sections(cfg)))
            s=q.initial_state(cfg);s.synapse.excitatory_nS[0,0]=.75
            self.assertEqual(evaluate(cfg,s,12)[1],"stored_conductance_not_canonical_zero")

    def test_signed_zero_short_empty_graph_and_uncertain_mode(self):
        for dtype in (torch.float32,torch.float64):
            cfg=q.fixture(dtype);s=q.initial_state(cfg)
            drive=zeros(cfg,12);drive[-1,0,0]=-0.
            self.assertEqual(q.attempt_quiet_span(cfg,s,drive)[1],"drive_not_canonical_zero_for_entire_span")
            s=q.initial_state(cfg);s.pending_inhibitory_nS[1,0,0]=-0.
            self.assertEqual(evaluate(cfg,s,12)[1],"pending_ring_not_canonical_empty")
            s=q.initial_state(cfg);s.synapse.inhibitory_nS[0,0]=-0.
            self.assertEqual(evaluate(cfg,s,12)[1],"stored_conductance_not_canonical_zero")
            s=q.initial_state(cfg);self.assertEqual(evaluate(cfg,s,cfg.max_delay)[1],"no_steps_beyond_full_phase_witness")
            g=deepcopy(cfg.connectivity);g.weights_nS[0]=-0.
            bad=replace(cfg,connectivity=g);s=q.initial_state(bad)
            self.assertEqual(evaluate(bad,s,12)[1],"noncanonical_weight_zero")
            empty=q.fixture(dtype,empty=True);s=q.initial_state(empty)
            result,why=evaluate(empty,s,8)
            self.assertEqual(why,"certified_actual_reference_span")
            self.assertEqual(result.evaluated_reference_steps,1)
            self.assertEqual(result.replayed_logical_steps,7)
            self.assertTrue(q.compare_traces(result.trace,simulate_heterogeneous_circuit(empty,zeros(empty,8),initial_state=s),empty))
        cfg=q.fixture(torch.float32);s=q.initial_state(cfg)
        noncontiguous=torch.zeros((12,3,2),dtype=torch.float32).transpose(1,2)
        self.assertFalse(noncontiguous.is_contiguous())
        self.assertEqual(q.attempt_quiet_span(cfg,s,noncontiguous)[1],"uncertain_reference_tensor_layout")
        torch.use_deterministic_algorithms(False)
        try:self.assertEqual(evaluate(cfg,s,12)[1],"uncertain_cpu_execution_mode")
        finally:torch.use_deterministic_algorithms(True,warn_only=False)

    def test_learning_mode_and_zero_modulation_refused(self):
        for p in (PairSTDPParameters(),ThreeFactorSTDPParameters()):
            cfg=replace(q.fixture(torch.float32),plasticity_parameters=p)
            s=q.initial_state(cfg);drive=zeros(cfg,12)
            before=s.to_sections(cfg)
            result,reason=q.attempt_quiet_span(cfg,s,drive)
            self.assertIsNone(result);self.assertEqual(reason,"learning_requires_regular_runtime")
            # Nonvacuous quiet actual learning control: an arrival trace
            # already present must decay even with zero emissions/reward.
            s.plasticity.arrival_trace[:,0]=.75
            old=float(s.plasticity.arrival_trace[0,0])
            if isinstance(p,ThreeFactorSTDPParameters):
                s.plasticity.eligibility[:,0]=.25
                mod=torch.zeros((drive.shape[0],drive.shape[1]),dtype=drive.dtype)
                result,reason=q.attempt_quiet_span(cfg,s,drive,modulator=mod)
                self.assertIsNone(result);self.assertEqual(reason,"modulation_requires_regular_runtime")
                real=simulate_heterogeneous_circuit(cfg,drive,initial_state=s,modulator=mod)
                self.assertLess(float(real.final_state.plasticity.eligibility[0,0]),.25)
            else:real=simulate_heterogeneous_circuit(cfg,drive,initial_state=s)
            self.assertFalse(bool(real.spikes.any()))
            self.assertLess(float(real.final_state.plasticity.arrival_trace[0,0]),old)
            self.assertTrue(q.bitwise_tensor(s.plasticity.weights_nS,real.final_state.plasticity.weights_nS))
            self.assertEqual(before[q.CIRCUIT_SECTION]["logical_step"],s.neuron.logical_step)

    def test_invalid_binding_input_time_and_state_refusal(self):
        cfg=q.fixture(torch.float32);s=q.initial_state(cfg)
        drive=zeros(cfg,12)
        for bad in (drive.to(torch.float64),drive[:0],drive[:,:,:1]):
            with self.assertRaises(ValueError):q.attempt_quiet_span(cfg,s,bad)
        invalid=drive.clone();invalid[0,0,0]=float("nan")
        with self.assertRaises(ValueError):q.attempt_quiet_span(cfg,s,invalid)
        s=q.initial_state(cfg,step=q.MAX_STEP-3)
        with self.assertRaises(ValueError):q.attempt_quiet_span(cfg,s,drive)
        s=q.initial_state(cfg);s.pending_excitatory_nS[0,0,0]=-.1
        with self.assertRaises(ValueError):q.attempt_quiet_span(cfg,s,drive)
        s=q.initial_state(cfg);changed=deepcopy(cfg);changed.connectivity.weights_nS[0]=.9
        with self.assertRaises(ValueError):q.attempt_quiet_span(changed,s,drive)


if __name__=="__main__":
    unittest.main(verbosity=2)
