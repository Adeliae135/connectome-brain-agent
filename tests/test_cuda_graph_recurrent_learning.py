"""CPU prerequisites for the captured recurrent numerical body."""
import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
from evaluation.cuda_graph_recurrent_learning import encode,decode_output,capture_body,GraphLearningDiagnostic,run,MODES,validate_warmed_counts
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition,_check_prepared
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.heterogeneous_realtime_profile import parity
from evaluation.heterogeneous_circuit_benchmark import _assert_sections


class EncodedBodyForTest(PreparedLearningCircuit):
    """Exercise capture operands/output conversion on CPU without fake capture."""
    reject=False
    def _run_tensor_chunk(self,current_pA,neural,syn,pending_exc,pending_inh,plasticity,
                          *,start,modulator,reward_active):
        reward_mode=isinstance(self._learner,DelayedThreeFactorSTDP)
        plan=tuple(reward_active) if reward_mode else (False,)*current_pA.shape[0]
        signal=modulator if reward_mode else current_pA.new_zeros(current_pA.shape[:2])
        initial=encode(neural,syn,pending_exc,pending_inh,plasticity)
        original=tuple(x.clone() for x in initial)
        outputs=capture_body(self,start,plan)(initial,current_pA,signal)
        assert all(torch.equal(a,b) for a,b in zip(initial,original,strict=True))
        decoded=decode_output(outputs,"reward" if reward_mode else "pair")
        if self.reject:
            return (*decoded[:-1],torch.tensor(False,device=current_pA.device))
        return decoded


@pytest.mark.parametrize("mode",MODES)
def test_encoded_body_preserves_public_validation_and_restore(mode):
    base,drive,reward,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,signal=condition(base,reward,budget,mode)
    drive=torch.cat((drive,drive.flip(0)*.75),dim=1)
    if signal is not None:
        signal=torch.cat((signal,-signal),dim=1)
    ref=_ref(cfg)
    runtime=EncodedBodyForTest(cfg)
    first_ref=ref(drive,modulator=signal)
    result=parity(cfg,first_ref,runtime.simulate,drive,signal,8)
    assert result["full_trace_and_final_checkpoint"]=="passed" and result["restored_continuation"]=="passed"
    changed=drive.flip(0)*.5
    changed_signal=None if signal is None else -signal
    result=parity(cfg,ref(changed,modulator=changed_signal),runtime.simulate,changed,changed_signal,8)
    assert result["spike_mismatches"]==0
    r1=None if signal is None else signal[:8]
    first=runtime.simulate(drive[:8],modulator=r1)
    snapshot=first.final_state.to_sections(cfg)
    reference=ref(drive[:8],modulator=r1)
    runtime.reject=True
    with pytest.raises(ValueError,match="chunk rejected"):
        runtime.simulate(changed[:8],initial_state=first.final_state,
                         modulator=None if changed_signal is None else changed_signal[:8])
    _assert_sections(first.final_state.to_sections(cfg),snapshot,rtol=0,atol=0)
    _check_prepared(reference,first,cfg)
    with pytest.raises(ValueError,match="current must be finite"):
        runtime.simulate(drive[:8].clone().fill_(float("nan")),modulator=r1)


def test_no_fake_cpu_graph():
    base,_,reward,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,reward,budget,"pair")
    with pytest.raises(RuntimeError,match="actual CUDA"):
        GraphLearningDiagnostic(cfg)
    with pytest.raises(RuntimeError,match="actual CUDA"):
        run(torch.device("cpu"))


def test_compiler_count_gate_rejects_missing_paths():
    good={"dynamics":1,"projection":1,"learning":{"reward_zero":1,"reward_active":1}}
    validate_warmed_counts(good,{"reward_zero","reward_active"})
    for bad in ({"dynamics":0,"projection":1,"learning":good["learning"]},
                {"dynamics":1,"projection":0,"learning":good["learning"]},
                {"dynamics":1,"projection":1,"learning":{"reward_zero":1}}):
        with pytest.raises(RuntimeError,match="required kernels"):
            validate_warmed_counts(bad,{"reward_zero","reward_active"})
    base,_,reward,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,reward,budget,"pair")
    with pytest.raises(RuntimeError,match="actual CUDA"):
        GraphLearningDiagnostic(cfg,capture_compiled=True)
    with pytest.raises(RuntimeError,match="actual CUDA"):
        run(torch.device("cpu"),capture_compiled=True)
