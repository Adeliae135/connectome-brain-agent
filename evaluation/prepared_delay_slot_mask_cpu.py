"""Bounded four-delay CPU eager experiment, no default or speed claim."""
import ast,inspect,math
from hashlib import sha1
from pathlib import Path
from textwrap import dedent
ROOT=Path(__file__).resolve().parents[1]
raw=(ROOT/'evaluation/prepared_delay_max_cache_plan.py').read_bytes()
if sha1(b'blob '+str(len(raw)).encode('ascii')+b'\0'+raw).hexdigest()!='6592d7e7c55d7aa5f8ade4b70f9cdd02cf4b1a2e':
    raise RuntimeError('source manifest drift')
from evaluation.prepared_delay_max_cache_plan import verify_source_pins
verify_source_pins(ROOT)
import torch
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.delayed_pair_stdp import DelayedPairSTDP
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
from core.synaptic_plasticity import PairSTDPParameters
from core.eligibility_traces import ThreeFactorSTDPParameters

class _SlotMaskLocal:
    def _local_step_unchecked(self, emitted, state, *, logical_step, dt_ms):
        g, p = self.graph, self.config
        if self._delay_tensor is None:
            self._delay_tensor = torch.tensor(self.delays, device=g.device, dtype=torch.int64)
        slots = ((logical_step % self.max_delay - self._delay_tensor).bitwise_and(3)
                 if type(self.max_delay) is int and self.max_delay == 4
                 and type(self._delay_tensor) is torch.Tensor
                 and self._delay_tensor.dtype == torch.int64
                 and self._delay_tensor.device.type == 'cpu'
                 and self._delay_tensor.shape == (g.edge_count,)
                 else (logical_step % self.max_delay - self._delay_tensor).remainder(self.max_delay))
        arrivals = state.spike_history.permute(1, 0, 2)[:, slots, g.pre_indices]
        event = arrivals.to(g.dtype)
        post = emitted.to(g.dtype)
        arrival_trace = state.arrival_trace * math.exp(-dt_ms / p.tau_plus_ms)
        post_trace = state.post_trace * math.exp(-dt_ms / p.tau_minus_ms)
        delta = (p.a_plus * arrival_trace * post.index_select(1, g.post_indices)
                 - p.a_minus * post_trace.index_select(1, g.post_indices) * event)
        history = state.spike_history.clone()
        history[logical_step % self.max_delay] = emitted
        return arrival_trace + event, post_trace + post, delta, history

def _verify_step():
    old=ast.parse(dedent(inspect.getsource(DelayedPairSTDP._local_step_unchecked))).body[0]
    new=ast.parse(dedent(inspect.getsource(_SlotMaskLocal._local_step_unchecked))).body[0]
    def positions(f):
        return [i for i,s in enumerate(f.body) if isinstance(s,ast.Assign) and len(s.targets)==1
                and isinstance(s.targets[0],ast.Name) and s.targets[0].id=='slots']
    a,b=positions(old),positions(new)
    if len(a)!=1 or a!=b: raise RuntimeError('local slot statement drift')
    expected=ast.parse("""slots = ((logical_step % self.max_delay - self._delay_tensor).bitwise_and(3)
if type(self.max_delay) is int and self.max_delay == 4 and type(self._delay_tensor) is torch.Tensor
and self._delay_tensor.dtype == torch.int64 and self._delay_tensor.device.type == 'cpu'
and self._delay_tensor.shape == (g.edge_count,)
else (logical_step % self.max_delay - self._delay_tensor).remainder(self.max_delay))""").body[0]
    if ast.dump(new.body[b[0]])!=ast.dump(expected): raise RuntimeError('unexpected slot expression')
    old.body[a[0]]=expected
    if ast.dump(old)!=ast.dump(new): raise RuntimeError('non-slot local-step change')
_verify_step()

class _SlotMaskPair(_SlotMaskLocal,DelayedPairSTDP): pass
class _SlotMaskReward(_SlotMaskLocal,DelayedThreeFactorSTDP): pass

class DelaySlotMaskLearningCPU(PreparedLearningCircuit):
    def __init__(self,config):
        if type(config) is not HeterogeneousCircuitConfiguration:
            raise ValueError('exact original configuration required')
        g=config.connectivity;p=config.plasticity_parameters
        if (g.device.type!='cpu' or g.dtype!=torch.float32 or g.n_pre!=g.n_post
                or not 1<=g.n_pre<=2048 or not 0<=g.edge_count<=32768
                or not 1<=config.max_delay<=4 or type(p) not in (PairSTDPParameters,ThreeFactorSTDPParameters)):
            raise ValueError('bounded CPU FP32 eager learned profile')
        self._flat_history=False
        self._validation_mode='reference'
        self._skip_zero_reward=True
        self._prepare(config,False,'fused_active_csr_i32','eager')
        c=self._config;p=c.plasticity_parameters
        if type(p) is ThreeFactorSTDPParameters:
            self._learner=_SlotMaskReward(c.connectivity,c.delay_steps,p,excitatory_budget_nS=c.excitatory_budget_nS)
        else:
            self._learner=_SlotMaskPair(c.connectivity,c.delay_steps,p)
