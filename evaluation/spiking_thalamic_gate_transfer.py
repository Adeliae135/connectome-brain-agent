"""Disabled, preregistered fabricated A/B sensory-fusion transfer runner.

The cases and provenance helpers are standard-library sources. Normal
evaluation package import may itself import Torch; no solver or held
scores may run. The numerical worker cannot be launched in this release.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from hashlib import sha1, sha256
from io import BytesIO
from math import ceil, exp
from pathlib import Path
from statistics import median
import platform
import time
from types import SimpleNamespace
from unittest.mock import patch

from evaluation import spiking_thalamic_gate_transfer_cases as c
from evaluation import spiking_thalamic_gate_transfer_provenance as provenance


RELEASE_ENABLED = False
RELEASE_BASE = "704131dd2c8ac7a7bf77cbc9bd8a4bad6622d9b5"
SOURCE_PINS = {
    "perception/thalamus_gate.py": "6efaa105f254681417bf26020cccfeecc34a2d1c",
    "perception/sensory_agent.py": "0db1eb37405a82a1fea0377d9194f420717d92aa",
    "perception/sensory_cortex.py": "9bae7b284d0a3b99d41c4fcef540ee0da3105312",
    "main_agent.py": "03d65ad449bf42cf7b891b2607d322bfa0bb6b46",
    "runtime/daemon.py": "615507ffe9ff1c4d3ba2398e84fa5e185abcffd0",
    "core/execution/fixed_execution.py": "c86f68bdeea8ae191c8e246a96a08166171f5331",
    "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/multiscale/adaptive_resolution.py": "5d7ee8feac080669260e59fb78ca079ced77e924",
    "core/multiscale/cross_scale_signals.py": "45c0a6c1bfa68c737f39010ab1e33b15ff654e73",
    "tests/test_prepared_heterogeneous_circuit.py": "08ab3dd18241aa8c211831d6d35f633e3df504b5",
    "perception/spiking_thalamic_gate.py": "d115c7710193204a33206a4abb10169e8cdb9f5c",
    "tests/test_spiking_thalamic_gate.py": "e1d5314be0db7f0b4ebcb0fd562e2fd22b845711",
    "docs/SPIKING_THALAMIC_GATE_BRIDGE.md": "bea3252b63db092b04d626f96fbbff76a1639cff"
}
# Supplementary directly used package/compatibility paths on the same exact base.
EXTRA_RUNTIME_PINS = {
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/prepared_heterogeneous_circuit.py": "fd9d11aba94fbc426e7a8bc8baf87106072c8cc3",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/adaptive_resolution.py": "bbcdbac3dc2ca48c2221f17a4f54457d7bdae2d8",
    "core/_legacy/cross_scale_signals.py": "5776d5997c4522d47876485b7f2055ee79946b9f",
    "perception/contracts.py": "dd50b77818c4748b471678fa91b1f95c862cb204",
    "perception/__init__.py": "e91093044854cfc9bd30be30a45da08273ad5bea",
    "evaluation/__init__.py": "0283fa07b604aa69a6325556912cd9c1351a6526",
    "core/execution/__init__.py": "6c76687cb0abccfdada099fd921caa1ccd6e152b",
    "core/dynamics/__init__.py": "8297da51dd6f8746130ca6de017f4f67b759cc3f",
    "core/multiscale/__init__.py": "9f4023eee246b750a4ffa1b4eb7dae1b26006457"
}
CASES_SOURCE_SHA256 = "7ad4ad26467ef635068bc19481e107aa55ac310e93f47255ce4072da2cdbbe4e"
FIXED_SOURCE = "manufactured two-neuron gate fixture v1"
ZERO_SOURCE = "manufactured two-neuron gate zero recurrence control v1"
READY = "READY"
ABSENT = "NO_VALID_MODALITY"
SILENT = "NO_SPIKE_RATE"
ARM_STATES = c.CONTINUOUS_B_ARMS


def verify_sources(root):
    """Selected historical pins only; not a complete transitive import proof."""
    pins={**SOURCE_PINS,**EXTRA_RUNTIME_PINS}
    for name, expected in pins.items():
        payload = (root / name).read_bytes()
        actual = sha1(f"blob {len(payload)}\0".encode("ascii") + payload).hexdigest()
        c.require(actual == expected, f"source pin mismatch: {name}")
    case_path=root / "evaluation/spiking_thalamic_gate_transfer_cases.py"
    c.require(sha256(case_path.read_bytes()).hexdigest()==CASES_SOURCE_SHA256,"case generator source mismatch")
    return pins


def metadata():
    return {**c.metadata(), "base":RELEASE_BASE,"source_pins":{**SOURCE_PINS,**EXTRA_RUNTIME_PINS},"cases_source_sha256":CASES_SOURCE_SHA256,
            "release_enabled":False,"primary_timing_measurement_executed":False,
            "exact_final_checkout_verified":False,"loader_closure_verified":False,
            "selected_source_pins_not_import_closure":True,
            "first_recovery_schedule":{"glitch:4":6,"absence:4":6},
            "planned_b_window_upper_bound":2849,"planned_b_step_upper_bound":11396,
            "planned_b_neuron_update_upper_bound":22792}


def _value_digest(value, torch):
    """Exact tensor-byte digest for fabricated values; no alias or mutation."""
    def rep(x):
        if torch.is_tensor(x):
            c.require(x.device.type=="cpu" and x.layout==torch.strided,"non-CPU/sparse value")
            raw = bytes(x.detach().contiguous().reshape(-1).view(torch.uint8).tolist())
            return ["tensor",str(x.dtype),list(x.shape),sha256(raw).hexdigest()]
        if type(x) is dict:
            return ["dict",[[k,rep(v)] for k,v in sorted(x.items())]]
        if type(x) in (tuple,list):
            return [type(x).__name__,[rep(y) for y in x]]
        c.require(x is None or type(x) in (str,int,float,bool),"unsupported envelope type")
        return ["value",x]
    return c.sha(rep(value))


class Budget:
    """Cooperative clocks, not an independent hard supervisor."""
    def __init__(self):
        self.started=time.perf_counter_ns()
        self.totals={(phase,a):0 for phase in ("correctness","timing") for a in c.ARMS}
        self.active=None

    def check(self):
        now=time.perf_counter_ns()
        c.require(now-self.started < c.TOTAL_CAP_NS,"total wall cap")
        if self.active is not None:
            phase,arm,since=self.active
            limit=c.ARM_CORRECTNESS_CAP_NS if phase=="correctness" else c.ARM_TIMING_CAP_NS
            c.require(self.totals[phase,arm]+now-since < limit,"arm wall cap")

    @contextmanager
    def segment(self,phase,arm):
        c.require(self.active is None,"nested budget segment")
        self.active=(phase,arm,time.perf_counter_ns())
        try:
            self.check()
            yield
            self.check()
        finally:
            _,_,since=self.active
            self.totals[phase,arm]+=time.perf_counter_ns()-since
            self.active=None


@dataclass
class Meter:
    requested_windows:int=0
    requested_steps:int=0
    completed_windows:int=0
    completed_steps:int=0
    failed_calls:int=0
    trace_records:list=field(default_factory=list)


@contextmanager
def _observe_native(adapter,meter):
    """Correctness-only observation of the actual prepared instance calls.

    Call the original method unchanged. Include failed call attempts. Timed
    calls deliberately do not use this observer.
    """
    with ExitStack() as stack:
        for i,prepared in enumerate(adapter._prepared):
            original=prepared.simulate
            def call(current,*args,_original=original,_lane=i,**kwargs):
                steps=int(current.shape[0])
                item={"lane":_lane,"requested_steps":steps,"status":"STARTED"}
                meter.trace_records.append(item)
                meter.requested_windows+=1
                meter.requested_steps+=steps
                try:
                    result=_original(current,*args,**kwargs)
                except Exception:
                    meter.failed_calls+=1
                    item["status"]="FAILED"
                    raise
                meter.completed_windows+=1
                meter.completed_steps+=int(result.spikes.shape[0])
                item.update(status="COMPLETE",completed_steps=int(result.spikes.shape[0]),
                            spike_count=int(result.spikes.sum()),
                            active_neurons=int(result.spikes.any(dim=0).sum()))
                return result
            stack.enter_context(patch.object(prepared,"simulate",side_effect=call))
        yield


@dataclass
class Output:
    status:str
    fused:object
    weights:object
    baseline:object
    rates:object
    mask:object
    state:object


class Runtime:
    """A fixed projection fixture and the three exact B adapters."""
    def __init__(self, torch):
        c.require(RELEASE_ENABLED,"transfer_model_construction_release_disabled")
        from core.connectivity.sparse_connectivity import SparseConnectivity
        from core.dynamics.adaptive_dynamics import AdExParameters
        from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration
        from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
        from perception.contracts import SensorModality
        from perception.sensory_cortex import EncoderDescriptor, EncodedSensorySignal, SensoryCortex
        from perception.sensory_agent import SensoryAgentCoordinator
        from perception.spiking_thalamic_gate import FixedSpikingThalamicGate
        from perception.thalamus_gate import ThalamusAttentionGate
        self.t=torch
        self.Signal=EncodedSensorySignal
        self.modalities=(SensorModality.SCREEN,SensorModality.CAMERA,SensorModality.MICROPHONE)
        self.forbidden_calls=0
        def forbidden(*args,**kwargs):
            self.forbidden_calls+=1
            raise RuntimeError("capture/action/encoding forbidden")
        self.agent=torch.nn.Module()
        self.agent.thalamus=ThalamusAttentionGate(2).double().eval()
        self.agent.step=forbidden
        self.agent.eval()
        registry=SensoryCortex()
        for modality in self.modalities:
            descriptor=EncoderDescriptor(modality=modality,encoder_id=f"synthetic-gate:{modality.value}",
                                         version="v1",output_dim=2)
            registry.register_encoder(SimpleNamespace(descriptor=descriptor,encode=forbidden))
        self.registry=registry
        stream=SimpleNamespace(cortex=registry,step=forbidden)
        self.coordinator=SensoryAgentCoordinator(self.agent,stream).eval()
        self.thalamus=self.agent.thalamus
        self.layers=(self.thalamus.screen_proj,self.thalamus.camera_proj,self.thalamus.audio_proj)
        with torch.no_grad():
            for layer in (*self.coordinator.projections.values(),*self.layers):
                layer.weight.copy_(torch.eye(2,dtype=torch.float64))
                layer.bias.zero_()
            self.thalamus.spotlight_gate.weight.zero_()
            self.thalamus.spotlight_gate.bias.zero_()
            for i in range(3):
                self.thalamus.spotlight_gate.weight[i,2*i+1]=1.
        self._gate_type=FixedSpikingThalamicGate
        self._configs={}
        for kind,source,weights in (("fixed",FIXED_SOURCE,(.2,.1)),("zero",ZERO_SOURCE,(0.,0.))):
            p=AdExParameters(capacitance_pF=20.,leak_conductance_nS=1.,spike_cutoff_mV=-40.,
                             adaptation_coupling_nS=0.,spike_adaptation_pA=0.)
            neurons=HeterogeneousAdExConfiguration(("fixture-e","fixture-i"),(p,p))
            graph=SparseConnectivity(torch.tensor([0,1]),torch.tensor([1,0]),
                     torch.tensor(weights,dtype=torch.float64),torch.tensor([False,True]),2,2)
            fingerprint=sha256(source.encode("ascii")).hexdigest()
            self._configs[kind]=HeterogeneousCircuitConfiguration(
                neurons,graph,(1,2),1.,substeps=1,provenance_fingerprint=fingerprint)
        self.a_sha=self.model_digest()
        self.adapters={arm:self._new_adapter(arm) for arm in c.B_ARMS}
        self.bindings={arm:self.binding(g) for arm,g in self.adapters.items()}
        c.require(self.bindings[c.B_ARMS[0]]==self.bindings[c.B_ARMS[1]],"reset control not matched")
        c.require(self.bindings[c.B_ARMS[0]]!=self.bindings[c.B_ARMS[2]],"zero control not distinct")
        self.config_manifest={kind:config.fingerprint() for kind,config in self._configs.items()}

    @property
    def descriptor_manifest(self):
        return [{ "modality":d.modality.value,"id":d.encoder_id,"version":d.version,
                  "width":d.output_dim,"kind":d.output_kind}
                for d in (self.registry.encoder_descriptor(m) for m in self.modalities)]

    def model_digest(self):
        c.require(not self.agent.training and not self.thalamus.training and not self.coordinator.training
                  and self.coordinator.plasticity_runtime is None
                  and self.coordinator.top_down_learning_runtime is None
                  and self.forbidden_calls==0,"A model disabled-path mutation")
        states={"projectors":dict(self.coordinator.state_dict()),"thalamus":dict(self.thalamus.state_dict())}
        for state in states.values():
            for value in state.values():
                c.require(value.device.type=="cpu" and value.dtype==self.t.float64
                          and bool(self.t.isfinite(value).all()),"A parameter precision")
        return _value_digest({"states":states,"descriptors":self.descriptor_manifest,
                              "channels":list(c.CHANNELS),"mode":"eval"},self.t)

    def verify_model(self):
        c.require(self.model_digest()==self.a_sha,"A parameter/descriptor seal changed")

    def _new_adapter(self, arm):
        kind="zero" if arm==c.ARMS[3] else "fixed"
        config=self._configs[kind]
        return self._gate_type(config,synthetic_source_sha256=config.provenance_fingerprint,
                               window_steps=c.WINDOW_STEPS,current_offset_pA=0.,current_gain_pA=1000.)

    def binding(self,adapter):
        sections=adapter.to_sections(adapter.initial_state("fixture-pin"))
        return sections["fixed_spiking_thalamic_gate"]["payload"]["binding"]

    def new_adapter(self,arm):
        g=self._new_adapter(arm)
        c.require(self.binding(g)==self.bindings[arm],"new adapter binding mismatch")
        return g

    def signals(self,case):
        return tuple(self.Signal(modality=self.modalities[p.channel], source=p.source,
                                 sequence=p.sequence,timestamp_ns=p.timestamp_ns,
                                 encoder_id=p.encoder_id,encoder_version=p.encoder_version,
                                 representation=self.t.tensor(p.vector,dtype=self.t.float64))
                      for p in case.packets)

    def verify_signals(self,case,signals):
        c.require(type(signals) is tuple and len(signals)==len(case.packets),"signal inventory")
        for p,s in zip(case.packets,signals,strict=True):
            v=s.representation
            c.require(type(s) is self.Signal and s.modality is self.modalities[p.channel]
                      and (s.source,s.sequence,s.timestamp_ns,s.encoder_id,s.encoder_version)==
                          (p.source,p.sequence,p.timestamp_ns,p.encoder_id,p.encoder_version)
                      and self.t.is_tensor(v) and v.device.type=="cpu" and v.dtype==self.t.float64
                      and v.shape==(2,) and bool(self.t.isfinite(v).all())
                      and tuple(v.tolist())==p.vector,"packet/source/sequence mismatch")

    def _channels(self,signals):
        ch,mask,local=self.coordinator.project_signals(signals)
        c.require(not local,"unexpected projection update")
        return ch,mask

    def _projected(self,ch,mask):
        projected=self.t.stack([module(ch[:,i]) for i,module in enumerate(self.layers)],dim=1)
        return projected.masked_fill(~mask.unsqueeze(-1),0.)

    def _reference(self,signals):
        # Independent debug/reference calculation, never inside timed legacy/B.
        ch,mask=self._channels(signals)
        if not bool(mask.any()):
            return None,None,None,mask
        fused,baseline,_=self.thalamus(ch[:,0],ch[:,1],ch[:,2],modality_mask=mask)
        return fused,baseline,self._projected(ch,mask),mask

    def call(self,arm,signals,session_id,state,adapter=None):
        """One actual boundary call. Labels never enter this signature."""
        t=self.t
        if arm in c.B_ARMS:
            before=None if arm==c.ARMS[2] else state
            z=self.coordinator.project_signals_through_spiking_gate(
                signals,circuit_gate=adapter,session_id=session_id,initial_state=before)
            return Output(z.status,z.fused,z.weights,z.baseline_weights,z.rates_hz,z.modality_mask,z.final_state)
        ch,mask=self._channels(signals)
        if not bool(mask.any()):
            return Output(ABSENT,None,None,None,None,mask,state)
        if arm==c.ARMS[0]:
            # Actual legacy gate exactly once; no extra projection or debug
            # reference work is counted in the legacy timing.
            fused,baseline,_=self.thalamus(ch[:,0],ch[:,1],ch[:,2],modality_mask=mask)
            return Output(READY,fused,baseline,baseline,None,mask,None)
        c.require(arm==c.ARMS[4],"unexpected arm")
        projected=self._projected(ch,mask)
        logits=self.thalamus.spotlight_gate(projected.flatten(start_dim=1))
        baseline=t.softmax(logits.masked_fill(~mask,t.finfo(t.float64).min),dim=-1)
        values=list((None,None,None) if state is None else state)
        alpha=1.-exp(-4./20.)
        for i in range(3):
            if bool(mask[0,i]):
                p=float(baseline[0,i])
                values[i]=p if values[i] is None else (1-alpha)*values[i]+alpha*p
        z=t.tensor([[values[i] if bool(mask[0,i]) else 0. for i in range(3)]],dtype=t.float64)
        total=z.sum()
        if not bool(total>0):
            return Output("NO_EMA_WEIGHT",None,None,baseline,None,mask,tuple(values))
        weights=z/total
        return Output(READY,(weights.unsqueeze(-1)*projected).sum(dim=1),weights,baseline,None,mask,tuple(values))

    def native(self,adapter,state):
        return None if state is None else adapter.to_sections(state)

    def native_channels(self,sections):
        return None if sections is None else sections["fixed_spiking_thalamic_gate"]["payload"]["channels"]

    def _tensor_check(self,x,shape):
        t=self.t
        c.require(t.is_tensor(x) and x.device.type=="cpu" and x.dtype==t.float64
                  and tuple(x.shape)==shape and bool(t.isfinite(x).all()),"invalid output tensor")

    def verify_result(self,arm,case,signals,out,before_sections,adapter,old_cursor,new_cursor,episode_rows):
        t=self.t
        self.verify_model()
        self.verify_signals(case,signals)
        baseline_fused,baseline,projected,mask=self._reference(signals)
        expected_mask=t.tensor([case.mask],dtype=t.bool)
        c.require(t.equal(mask,expected_mask) and t.equal(out.mask,expected_mask),"mask disagreement")
        if not any(case.mask):
            c.require(out.status==ABSENT and out.fused is None and out.weights is None
                      and out.baseline is None,"absent fallback")
        else:
            self._tensor_check(out.baseline,(1,3))
            c.require(t.equal(out.baseline,baseline) and bool((out.baseline[~mask]==0).all()),
                      "baseline mismatch")
            if out.status==READY:
                self._tensor_check(out.weights,(1,3));self._tensor_check(out.fused,(1,2))
                c.require(bool((out.weights>=0).all()) and bool((out.weights[~mask]==0).all())
                          and abs(float(out.weights.sum())-1.)<=1e-12,"invalid fused weight support")
                naive=(out.weights.unsqueeze(-1)*projected).sum(dim=1)
                c.require(t.equal(out.fused,naive),"fusion disagrees with actual projected features")
            else:
                c.require(out.status in (SILENT,"NO_EMA_WEIGHT") and out.weights is None
                          and out.fused is None,"unexpected nonready status")
        if arm in c.B_ARMS:
            self._tensor_check(out.rates,(1,3))
            c.require(bool((out.rates>=0).all()) and bool((out.rates[~mask]==0).all()),"invalid B rate")
            if out.status==READY:
                c.require(float(out.rates.sum())>0 and t.equal(out.weights,out.rates/out.rates.sum()),
                          "not actual rate-normalized weight")
            elif out.status==SILENT:
                c.require(any(case.mask) and float(out.rates.sum())==0.,"incorrect silence")
            else:
                c.require(out.status==ABSENT and float(out.rates.sum())==0.,"invalid B status")
            expected=(tuple(c.WINDOW_STEPS*int(x) for x in case.mask) if arm==c.ARMS[2]
                      else c.expected_clocks(episode_rows,new_cursor.next_tick))
            c.require(out.state.session_id==new_cursor.session_id and out.state.logical_steps==expected,
                      "B session clock mismatch")
            sections=self.native(adapter,out.state)
            prior=self.native_channels(before_sections)
            after=self.native_channels(sections)
            if arm in ARM_STATES:
                for i in range(3):
                    if not case.mask[i]:
                        if prior is None:
                            c.require(after[i]["native"] is None,"absent lane initialized")
                        else:
                            c.require(_value_digest(prior[i],t)==_value_digest(after[i],t),"paused state changed")
        else:
            sections=None
            c.require(out.rates is None,"non-B arm reports spikes")
            if arm==c.ARMS[0] and any(case.mask):
                c.require(t.equal(out.fused,baseline_fused) and t.equal(out.weights,baseline),"legacy output changed")
        self.verify_model()
        return sections


def _prediction(out):
    return c.readout_scalar(None if out.fused is None else float(out.fused[0,0]))


def _snapshot(runtime,out,sections):
    t=runtime.t
    native=None if sections is None else runtime.native_channels(sections)
    numerical={"status":out.status,"fused":out.fused,"weights":out.weights,
               "baseline":out.baseline,"rates":out.rates,"mask":out.mask,
               "state":native if native is not None else out.state}
    value=lambda x:None if x is None else x.detach().tolist()
    return {"status":out.status,"fused":value(out.fused),"weights":value(out.weights),
            "baseline":value(out.baseline),"rates":value(out.rates),"mask":value(out.mask),
            "prediction":_prediction(out),"numeric_sha256":_value_digest(numerical,t),
            "native_sha256":None if sections is None else _value_digest(sections,t),
            "logical_steps":list(out.state.logical_steps) if sections is not None else None,
            "active_rate_channels":None if out.rates is None else int((out.rates>0).sum()),
            "zero_firing_valid_channels":None if out.rates is None else int(((out.rates==0)&out.mask).sum())}


def _verified_step(runtime,arm,episode_rows,cursor,state,case,signals,adapter,meter,budget,*,timing=False):
    new_cursor=c.next_cursor(cursor,episode_rows,case)
    budget.check();runtime.verify_model();runtime.verify_signals(case,signals)
    if arm in c.B_ARMS:
        if cursor.next_tick==0:
            c.require(state is None,"nonempty state at episode start")
        else:
            before_clocks=(c.expected_clocks(episode_rows,cursor.next_tick) if arm in ARM_STATES
                           else tuple(c.WINDOW_STEPS*int(v) for v in episode_rows[cursor.next_tick-1].mask))
            c.require(state is not None and state.session_id==cursor.session_id
                      and state.logical_steps==before_clocks,"incoming B state/cursor mismatch")
    before=runtime.native(adapter,state) if arm in c.B_ARMS else None
    before_sha=_value_digest(before if arm in c.B_ARMS else state,runtime.t)
    if timing:
        start=time.perf_counter_ns()
        out=runtime.call(arm,signals,cursor.session_id,state,adapter)
        prediction=_prediction(out)
        elapsed=time.perf_counter_ns()-start
    elif arm in c.B_ARMS:
        previous_windows,previous_steps=meter.completed_windows,meter.completed_steps
        previous_requested=meter.requested_windows
        first_trace=len(meter.trace_records)
        with _observe_native(adapter,meter):
            out=runtime.call(arm,signals,cursor.session_id,state,adapter)
        count=sum(case.mask)
        c.require(meter.completed_windows-previous_windows==count
                  and meter.requested_windows-previous_requested==count
                  and meter.completed_steps-previous_steps==count*c.WINDOW_STEPS,"native work mismatch")
        elapsed=None
    else:
        out=runtime.call(arm,signals,cursor.session_id,state,adapter)
        elapsed=None
    budget.check()
    unchanged=runtime.native(adapter,state) if arm in c.B_ARMS else state
    c.require(_value_digest(unchanged,runtime.t)==before_sha,"incoming state mutated")
    sections=runtime.verify_result(arm,case,signals,out,before,adapter,cursor,new_cursor,episode_rows)
    record=_snapshot(runtime,out,sections)
    if arm in c.B_ARMS and not timing:
        traces=meter.trace_records[first_trace:]
        c.require([r["lane"] for r in traces]==[i for i,v in enumerate(case.mask) if v],
                  "native call lane inventory")
        record["native_traces"]=[dict(x) for x in traces]
    if arm==c.ARMS[4]:
        old=(None,None,None) if state is None else state
        new=(None,None,None) if out.state is None else out.state
        for i in range(3):
            if not case.mask[i]:
                c.require(new[i]==old[i],"EMA absent state changed")
    if timing:
        c.require(record["prediction"]==prediction,"timed readout changed")
    budget.check()
    # State/cursor advance only after all checks succeed.
    return new_cursor,out.state,record,elapsed


def _seal_checkpoint(runtime,arm,cursor,episode_rows,adapter,state,outer_binding):
    runtime.verify_model();c.validate_cursor(cursor,episode_rows)
    c.require(arm in ARM_STATES and cursor.arm==arm and state.session_id==cursor.session_id
              and state.logical_steps==c.expected_clocks(episode_rows,cursor.next_tick),"checkpoint state binding")
    payload={"schema":1,"outer_binding":outer_binding,"a_sha":runtime.a_sha,"arm":arm,
             "adapter_binding":runtime.bindings[arm],"cursor":asdict(cursor),
             "native":adapter.to_sections(state)}
    return {"payload":payload,"sha256":_value_digest(payload,runtime.t)}


def _restore_checkpoint(runtime,arm,record,cursor,episode_rows,adapter,outer_binding):
    runtime.verify_model();c.validate_cursor(cursor,episode_rows)
    c.require(type(record) is dict and set(record)=={"payload","sha256"},"checkpoint envelope")
    p=record["payload"]
    c.require(type(p) is dict and set(p)=={"schema","outer_binding","a_sha","arm","adapter_binding","cursor","native"}
              and type(p["schema"]) is int and p["schema"]==1
              and p["outer_binding"]==outer_binding and p["a_sha"]==runtime.a_sha
              and p["arm"]==arm and p["adapter_binding"]==runtime.bindings[arm]
              and _value_digest(p["cursor"],runtime.t)==_value_digest(asdict(cursor),runtime.t)
              and _value_digest(p,runtime.t)==record["sha256"],"checkpoint seal or sequence mismatch")
    restored=adapter.from_sections(p["native"],session_id=cursor.session_id)
    c.require(restored.logical_steps==c.expected_clocks(episode_rows,cursor.next_tick)
              and _value_digest(adapter.to_sections(restored),runtime.t)==_value_digest(p["native"],runtime.t),
              "restored native clock/state mismatch")
    return restored


def _compare_record(a,b,*,same_session=True):
    c.require(a["numeric_sha256"]==b["numeric_sha256"] and a["logical_steps"]==b["logical_steps"]
              and (not same_session or a["native_sha256"]==b["native_sha256"]),"continuity/ambiguity mismatch")


def _continuity(runtime,arm,episodes,prepared_signals,series,meter,budget,outer_binding,receipts,report):
    t=runtime.t
    for name in c.RESUME_EPISODES:
        rows=episodes[name];cursor=c.initial_cursor(rows,arm);state=None
        g=runtime.new_adapter(arm)
        for case in rows:
            report["progress"]={"phase":"continuity_resume","arm":arm,"episode":name,"tick":case.tick}
            cursor,state,record,_=_verified_step(runtime,arm,rows,cursor,state,case,prepared_signals[name,case.tick],
                                                   g,meter,budget)
            _compare_record(record,series[name,case.tick])
            if case.tick==3:
                start=time.perf_counter_ns()
                sealed=_seal_checkpoint(runtime,arm,cursor,rows,g,state,outer_binding)
                stream=BytesIO();t.save(sealed,stream);save_ns=time.perf_counter_ns()-start
                stream.seek(0)
                fresh=runtime.new_adapter(arm)
                start=time.perf_counter_ns()
                restored=t.load(stream,weights_only=True,map_location="cpu")
                state=_restore_checkpoint(runtime,arm,restored,cursor,rows,fresh,outer_binding)
                load_ns=time.perf_counter_ns()-start
                g=fresh
                receipts.append({"episode":name,"checkpoint_after_tick":3,"save_ns":save_ns,
                                 "restore_ns":load_ns,"checkpoint_sha256":sealed["sha256"]})
    g=runtime.new_adapter(arm)
    cursors={name:c.initial_cursor(episodes[name],arm) for name in c.INTERLEAVE_EPISODES}
    states=dict.fromkeys(c.INTERLEAVE_EPISODES,None)
    for tick in range(8):
        for name in c.INTERLEAVE_EPISODES:
            rows=episodes[name]
            report["progress"]={"phase":"continuity_interleave","arm":arm,"episode":name,"tick":tick}
            cursor,state,record,_=_verified_step(runtime,arm,rows,cursors[name],states[name],rows[tick],
                                      prepared_signals[name,tick],g,meter,budget)
            _compare_record(record,series[name,tick])
            cursors[name]=cursor;states[name]=state
    receipts.append({"interleaved":list(c.INTERLEAVE_EPISODES),"exact":True})


def _score(records,targets):
    counts={"correct":0,"classified":0,"glitch_correct":0,"switch_correct":0,
            "stable_correct":0,"unsupported_classified":0}
    families={}
    ticks={}
    details={"correct":0,"wrong":0,"abstain":0,"unavailable_classified":0,
             "unavailable_abstain":0,"ambiguous_classified":0,"ambiguous_abstain":0}
    errors={}
    for y in targets:
        row=records[y.episode,y.tick];prediction=row["prediction"]
        if y.category=="SUPPORTED":
            outcome="abstain" if prediction is None else "correct" if prediction==y.label else "wrong"
            if prediction is not None: counts["classified"]+=1
            if outcome=="correct":
                counts["correct"]+=1
                if y.family=="stable": counts["stable_correct"]+=1
                if y.challenge=="GLITCH":counts["glitch_correct"]+=1
                if y.challenge=="SWITCH":counts["switch_correct"]+=1
        else:
            kind="ambiguous" if y.category=="AMBIGUOUS" else "unavailable"
            outcome=kind+("_abstain" if prediction is None else "_classified")
            if prediction is not None:counts["unsupported_classified"]+=1
        details[outcome]+=1
        def add(table,key):
            group=table.setdefault(key,{})
            group[outcome]=group.get(outcome,0)+1
        add(families,y.family);add(ticks,f"{y.family}:{y.tick}")
        status=row["status"] if row["status"]!=READY else "READOUT_MARGIN_ABSTAIN" if prediction is None else "CLASSIFIED"
        errors[status]=errors.get(status,0)+1
    return {"gate_counts":counts,"outcomes":details,"by_family":families,"by_family_tick":ticks,
            "statuses":errors,"correct_over_supported":counts["correct"]/180.,
            "coverage":counts["classified"]/180.,
            "conditional_accuracy":None if not counts["classified"] else counts["correct"]/counts["classified"]}


def _first_recovery(records,targets):
    """Evaluator-only fixed first-recovery diagnostics, including missing rows."""
    result={}
    for family in ("glitch","absence"):
        selected=[y for y in targets if y.family==family and y.tick==4]
        c.require(len(selected)==6 and all(y.category=="SUPPORTED" for y in selected),
                  "first-recovery schedule")
        rows=[];counts={"correct":0,"wrong":0,"abstain":0,"missing":0}
        for y in selected:
            row=records.get((y.episode,4))
            prior=records.get((y.episode,3))
            if row is None:
                counts["missing"]+=1
                rows.append({"episode":y.episode,"tick":4,"outcome":"missing"})
                continue
            prediction=row["prediction"]
            outcome="abstain" if prediction is None else "correct" if prediction==y.label else "wrong"
            counts[outcome]+=1
            rows.append({"episode":y.episode,"tick":4,"outcome":outcome,
                         "prediction":prediction,"target":y.label,"true_channel":y.true_channel,
                         "status":row["status"],"mask":row["mask"],"rates":row["rates"],
                         "weights":row["weights"],"logical_steps":row["logical_steps"],
                         "prior_tick":3,"prior_status":None if prior is None else prior["status"],
                         "prior_logical_steps":None if prior is None else prior["logical_steps"]})
        result[family]={"scheduled":6,"completed":6-counts["missing"],"counts":counts,"rows":rows}
    return result


def _timing_summary(rows):
    def stat(values):
        if not values:return {"count":0,"median_ns":None,"p95_ns":None}
        values=sorted(values)
        return {"count":len(values),"median_ns":median(values),"p95_ns":values[ceil(.95*len(values))-1]}
    return {"overall":stat([r["ns"] for r in rows]),
            "by_valid_channels":{str(i):stat([r["ns"] for r in rows if r["valid"]==i]) for i in range(4)},
            "by_repetition":{str(i):stat([r["ns"] for r in rows if r["repetition"]==i])
                              for i in range(c.TIMING_REPETITIONS)}}


def _run_timing(runtime,episodes,signals,report,budget):
    report["timing_raw"]={arm:[] for arm in c.ARMS}
    # Separate, non-dataset warmup packet vector and discarded state.
    warm_packets=tuple(c.Packet(i,c.MODALITIES[i],f"manufactured-gate/warmup/{c.MODALITIES[i]}",
                    0,4_000_000,f"synthetic-gate:{c.MODALITIES[i]}","v1",(.25,.125)) for i in range(3))
    warm=c.InputTick("warmup",0,warm_packets);warm_signals=runtime.signals(warm)
    for arm in c.ARMS:
        with budget.segment("timing",arm):
            runtime.verify_signals(warm,warm_signals)
            out=runtime.call(arm,warm_signals,f"warmup:{arm}",None,runtime.adapters.get(arm))
            c.require(tuple(out.mask[0].tolist())==(True,True,True),"warmup mask")
            if arm in c.B_ARMS:
                c.require(out.state.logical_steps==(4,4,4),"warmup clocks")
            runtime.verify_model()
            report.setdefault("warmup",{})[arm]={"timed":False,"valid_channels":3,"status":out.status}
    for rep in range(c.TIMING_REPETITIONS):
        arms=c.ARMS[rep:]+c.ARMS[:rep]
        for arm in arms:
            with budget.segment("timing",arm):
                adapter=runtime.adapters.get(arm)
                for name in c.TIMING_EPISODES:
                    rows=episodes[name];cursor=c.initial_cursor(rows,arm,replica=f"timing:{rep}");state=None
                    for case in rows:
                        report["progress"]={"phase":"timing","arm":arm,"episode":name,"tick":case.tick,"repetition":rep}
                        cursor,state,record,elapsed=_verified_step(runtime,arm,rows,cursor,state,case,
                            signals[name,case.tick],adapter,None,budget,timing=True)
                        report["timing_raw"][arm].append(dict(repetition=rep,episode=name,tick=case.tick,
                            valid=sum(case.mask),ns=elapsed,status=record["status"]))
    for arm,rows in report["timing_raw"].items():
        c.require(len(rows)==80 and sum(x["valid"] for x in rows)==200,"timing denominator")
    report["timing_summary"]={arm:_timing_summary(rows) for arm,rows in report["timing_raw"].items()}
    report["timing_completed_windows_from_verified_clocks"]={arm:200 for arm in c.B_ARMS}


def _worker(admission_receipt=None,approved_receipt_sha256=None):
    c.require(RELEASE_ENABLED,"transfer_release_disabled_pending_separate_admission")
    budget=Budget()
    report={"state":"NOT_COMPARABLE","metadata":metadata(),"primary":{},"continuity":{},
            "native_accounting":{arm:Meter() for arm in c.B_ARMS},"failures":[],
            "functional_correctness":False,"default_promoted":False,"actual_transfer_executed":False}
    phase="preflight";location=None
    try:
        root=Path(__file__).resolve().parents[1]
        source_pins=verify_sources(root)
        # Requires a separately observed/sealed PRE-IMPORT clean final checkout
        # and complete loader/environment receipt; these guards do not issue it.
        tree=provenance.verify_checkout(root,admission_receipt,approved_receipt_sha256,source_pins)
        report["checkout_binding"]={"commit":admission_receipt["commit"],"tree":admission_receipt["tree"],
                                   "tree_inventory_sha256":admission_receipt["tree_inventory_sha256"],
                                   "admission_receipt_sha256":approved_receipt_sha256,
                                   "environment_sha256":admission_receipt["environment_sha256"],
                                   "observed_loader_receipt_sha256":admission_receipt["observed_loader_receipt_sha256"],
                                   "pre_import_supervisor_required":True}
        import torch
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        report["environment"]={"python":platform.python_version(),"torch":torch.__version__,
                               "platform":platform.platform(),"processor":platform.processor(),
                               "device":"cpu","dtype":"float64","threads":1,"interop_threads":1}
        inputs,targets=c.generate();counts=c.verify_cases(inputs,targets)
        c.require(c.input_sha(inputs)==report["metadata"]["inputs_sha256"]
                  and c.target_sha(targets)==report["metadata"]["targets_sha256"],"fixture seal")
        episodes={name:c.episode_inputs(inputs,name) for name in dict.fromkeys(x.episode for x in inputs)}
        start=time.perf_counter_ns()
        runtime=Runtime(torch)
        preparation_ns=time.perf_counter_ns()-start
        report["loaded_repo_module_pre_task_checkpoint"]=provenance.verify_active_repo_modules(
            root,admission_receipt,tree,complete=True)
        signals={(x.episode,x.tick):runtime.signals(x) for x in inputs}
        binding={"protocol":c.PROTOCOL_SHA256,"amendment":c.PIN_AMENDMENT_SHA256,
                 "inputs_sha256":c.input_sha(inputs),"a_sha":runtime.a_sha,
                 "descriptor_manifest":runtime.descriptor_manifest,
                 "b_configurations":runtime.config_manifest,"b_bindings":runtime.bindings,
                 "sources":source_pins,"exact_checkout_binding":report["checkout_binding"],
                 "runner_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
                 "cases_source_sha256":sha256(Path(c.__file__).read_bytes()).hexdigest()}
        report["preparation_ns"]=preparation_ns;report["binding"]=binding
        outer_binding=c.sha(binding);report["binding_sha256"]=outer_binding
        phase="correctness";report["actual_transfer_executed"]=True
        with torch.no_grad():
            for arm in c.ARMS:
                adapter=runtime.adapters.get(arm);meter=report["native_accounting"].get(arm)
                series={};report["primary"][arm]=series
                with budget.segment("correctness",arm):
                    for name,rows in episodes.items():
                        cursor=c.initial_cursor(rows,arm);state=None
                        for case in rows:
                            location=(arm,name,case.tick)
                            report["progress"]={"phase":"correctness","arm":arm,"episode":name,"tick":case.tick}
                            cursor,state,record,_=_verified_step(runtime,arm,rows,cursor,state,case,
                                signals[name,case.tick],adapter,meter,budget)
                            series[name,case.tick]=record
                    c.require(len(series)==240,"incomplete arm")
                    if meter is not None:
                        c.require(meter.completed_windows==672 and meter.completed_steps==2688
                                  and meter.requested_windows==672 and not meter.failed_calls,"base work denominator")
                        report.setdefault("primary_native_accounting",{})[arm]=asdict(meter)
                    for k in range(3):
                        for tick in range(8):
                            _compare_record(series[f"ambiguity:{2*k}",tick],
                                            series[f"ambiguity:{2*k+1}",tick],same_session=False)
                    if arm in ARM_STATES:
                        receipts=[];report["continuity"][arm]=receipts
                        _continuity(runtime,arm,episodes,signals,series,meter,budget,outer_binding,receipts,report)
                        c.require(meter.completed_windows==784 and meter.completed_steps==3136
                                  and meter.requested_windows==784,"continuity native work denominator")
            runtime.verify_model();budget.check()
            report["functional_correctness"]=True
            report["metrics"]={arm:_score(rows,targets) for arm,rows in report["primary"].items()}
            report["decision"]=c.decisions({arm:x["gate_counts"] for arm,x in report["metrics"].items()})
            phase="timing";location=None
            _run_timing(runtime,episodes,signals,report,budget)
            runtime.verify_model();budget.check()
            # Independently observed full loader trace is still required even
            # when every currently loaded repository module is verified.
            provenance.verify_checkout(root,admission_receipt,approved_receipt_sha256,source_pins)
            report["loaded_repo_module_final_checkpoint"]=provenance.verify_active_repo_modules(
                root,admission_receipt,tree,complete=True)
            budget.check()
            report["state"]="COMPLETE_TOY_ONLY"
    except Exception as exc:
        report["failures"].append({"phase":phase,"location":location,"progress":report.get("progress"),
                                   "reason":str(exc),"type":type(exc).__name__})
        report["state"]="NOT_COMPARABLE"
    report["native_accounting"]={arm:asdict(m) for arm,m in report["native_accounting"].items()}
    report["budget_wall_ns"]={f"{phase}:{arm}":ns for (phase,arm),ns in budget.totals.items()}
    report["total_wall_ns"]=time.perf_counter_ns()-budget.started
    # Convert tuple-keyed primary inventory into ordered evaluator-labelled rows.
    _,targets=c.generate();labels={(y.episode,y.tick):asdict(y) for y in targets}
    report["first_recovery"]={arm:_first_recovery(report["primary"].get(arm,{}),targets) for arm in c.ARMS}
    report["inventory"]={arm:{"scheduled":240,"completed":len(report["primary"].get(arm,{})),
                              "missing":240-len(report["primary"].get(arm,{}))}
                         for arm in c.ARMS}
    def labelled(key,row):
        target=labels[key]
        lane=target["true_channel"]
        weights=row["weights"]
        return {"target":target,**row,"true_lane_weight":None if weights is None or lane is None else weights[0][lane],
                "distractor_weights":None if weights is None or lane is None else
                [weights[0][i] for i in range(3) if i!=lane and row["mask"][0][i]]}
    report["primary"]={arm:[labelled(key,row) for key,row in series.items()]
                       for arm,series in report["primary"].items()}
    if report["total_wall_ns"]>=c.TOTAL_CAP_NS:
        report["state"]="NOT_COMPARABLE"
        report["failures"].append({"phase":"receipt","reason":"global wall cap"})
    # A worker receipt cannot independently attest its own complete loader
    # history, hard resource exit/serialization or environment. The separate
    # supervisor must verify them before any decision is admissible.
    report["worker_checks_passed"]=report["state"]=="COMPLETE_TOY_ONLY" and report["functional_correctness"]
    report["decision_admissible"]=False
    report["external_final_admission_required"]=True
    return report


def execute_transfer(*args,**kwargs):
    raise RuntimeError("transfer_release_disabled; separate exact-source/free-resource/one-shot admission required")


if __name__=="__main__":
    # The public entry point is metadata-only, not a task execution.
    print(c.canonical(metadata()).decode("utf-8"))
