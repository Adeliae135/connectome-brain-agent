import os, yaml, torch
import torch.nn as nn
from data.connectome_loader import ConnectomeGraphBuilder
from core.brain_model import NeuromodulatorAndMetabolism, HemisphericDualCortex
from core.dynamic_circuits import CerebellumFastTrack
from core.world_model import LatentWorldModelAndACC
from core.volume_transmission import VolumeTransmissionField
from core.oscillatory_ssm import MultiTimescaleOscillatorySSM
from core.tokenizer_io import UniversalByteTokenizer, LanguageCortexIO
from core.basal_ganglia import BasalGangliaGate
from perception.thalamus_gate import ThalamusAttentionGate
from evolution.adversarial_curriculum import AdversarialSelfPlayEngine
from evolution.neurogenesis import StructuralPlasticityManager
from evolution.persistence import BrainPersistenceManager
from perception.top_down_learning import TopDownSensoryLearningRuntime, TopDownPredictionRequest

def load_brain_config(path: str = "configs/brain_config.yaml") -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}

class FullConnectomeAGIAgent(nn.Module):
    def __init__(self, hidden_dim: int = None, action_dim: int = 128, config_path: str = "configs/brain_config.yaml", *, data_mode: str | None = None):
        super().__init__()
        self.cfg = load_brain_config(config_path)
        m_cfg = self.cfg.get("model") or {}
        d_cfg = self.cfg.get("dynamics") or {}
        hidden_dim = hidden_dim or m_cfg.get("hidden_dim", 1024)
        num_experts = int(m_cfg.get("num_experts", 16))
        top_k_experts = int(m_cfg.get("top_k_experts", 2))
        block_size = int(m_cfg.get("block_size", 32))
        b = ConnectomeGraphBuilder(
            num_regions=num_experts,
            hidden_dim=hidden_dim,
            block_size=block_size,
            data_mode=data_mode or (self.cfg.get("data") or {}).get("mode", "empirical"),
        )
        self.cereb_thresh = d_cfg.get("cerebellum_confidence_thresh", 0.90)
        self.err_thresh = d_cfg.get("predictive_error_threshold", 0.35)
        self.max_loops = d_cfg.get("max_recurrent_loops", 3)

        self.tokenizer = UniversalByteTokenizer()
        self.lang_io = LanguageCortexIO(hidden_dim)
        self.oscillatory_ssm = MultiTimescaleOscillatorySSM(hidden_dim, theta_period=8)
        self.thalamus = ThalamusAttentionGate(hidden_dim)
        self.modulator = NeuromodulatorAndMetabolism(hidden_dim)
        self.cortex = HemisphericDualCortex(
            hidden_dim,
            num_experts,
            b.build_hcp_macro_adjacency(),
            b.build_h01_block_sparse_mask(),
            top_k=top_k_experts,
            fatigue_decay=float(d_cfg.get("synaptic_fatigue_decay", 0.85)),
            memory_lr=float(d_cfg.get("hebbian_lr", 0.01)),
        )
        self.volume_field = VolumeTransmissionField(hidden_dim)
        self.cerebellum = CerebellumFastTrack(hidden_dim, action_dim)
        self.world_model = LatentWorldModelAndACC(hidden_dim, action_dim)
        self.basal_ganglia = BasalGangliaGate(hidden_dim, action_dim, go_threshold=0.45)
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def forward_language_logits(
        self, token_seq: torch.Tensor, cortex_state=None, *,
        update_state: bool = False, return_state: bool = False,
        cortical_associative_memory_state=None,
    ):
        """Process tokens in temporal order without flattening batch and time."""
        ssm_out, _ = self.oscillatory_ssm(self.lang_io.embed_tokens(token_seq))
        batch_size, seq_len, _ = ssm_out.shape
        if cortex_state is None:
            cortex_state = self.cortex.initial_state(
                batch_size, device=ssm_out.device, dtype=ssm_out.dtype
            )
        logits = []
        for token_index in range(seq_len):
            h = ssm_out[:, token_index, :]
            eg, fg, _ = self.modulator(h)
            cortical, cortex_state = self.cortex(
                h, surprise=0.3, focus_gain=fg, explore_gain=eg,
                state=cortex_state, update_state=update_state, return_state=True,
                associative_memory_state=cortical_associative_memory_state,
            )
            logits.append(self.lang_io.decode_logits(self.volume_field(cortical)))
        result = torch.stack(logits, dim=1)
        return (result, cortex_state) if return_state else result

    @torch.no_grad()
    def process_text_sequence(
        self, prompt: str, ssm_state=None, max_new_bytes: int = 32,
        cortex_state=None, *, return_cortex_state: bool = False,
        cortical_associative_memory_state=None,
    ):
        dev = next(self.parameters()).device
        token_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not token_ids:
            token_ids = [self.tokenizer.BOS_ID]
        x_seq = torch.tensor([token_ids], dtype=torch.long, device=dev)
        ssm_out, ssm_state = self.oscillatory_ssm(self.lang_io.embed_tokens(x_seq), ssm_state)
        h = ssm_out[:, -1, :]
        if cortex_state is None:
            cortex_state = self.cortex.initial_state(1, device=dev, dtype=h.dtype)
        gen_ids = []
        for _ in range(max_new_bytes):
            eg, fg, _ = self.modulator(h)
            cortical, cortex_state = self.cortex(
                h, surprise=0.3, focus_gain=fg, explore_gain=eg,
                state=cortex_state, update_state=True, return_state=True,
                associative_memory_state=cortical_associative_memory_state,
            )
            ch = self.volume_field(cortical)
            nid = int(torch.argmax(self.lang_io.decode_logits(ch)[:, :259], dim=-1).item())
            if nid == self.tokenizer.EOS_ID:
                break
            if nid < 256:
                gen_ids.append(nid)
            h, ssm_state = self.oscillatory_ssm(
                self.lang_io.embed_tokens(torch.tensor([nid], device=dev)), ssm_state
            )
        result = (self.tokenizer.decode(gen_ids), h, ssm_state)
        return (*result, cortex_state) if return_cortex_state else result

    def step_encoded_spiking(self, coordinator, signals, *, circuit_gate, session_id,
                             continuation=None, initial_gate_state=None):
        """Opt-in offline encoded-sensory to fixed-SNN to actual ANN cortex.

        Separate proposal-free research boundary. Normal step(), text, daemon,
        checkpoint schema and motor paths are unchanged.
        """
        from perception.spiking_cortex_bridge import advance_fixed_spiking_cortex
        return advance_fixed_spiking_cortex(
            self, coordinator, signals, circuit_gate=circuit_gate,
            session_id=session_id, continuation=continuation,
            initial_gate_state=initial_gate_state,
        )

    @torch.no_grad()
    def step(
        self, s_emb, c_emb, a_emb, text_ctx=None, prev_s=None, prev_p=None,
        ssm_s=None, cortex_state=None, *, return_cortex_state: bool = False,
        cortical_associative_memory_state=None,
        cortical_plasticity_runtime=None,
        plasticity_stream_ids=None,
        plasticity_dt_ms=None,
        plasticity_modulator=None,
        top_down_learning_runtime: TopDownSensoryLearningRuntime | None = None,
        top_down_prediction_requests: tuple[TopDownPredictionRequest, ...] = (),
        modality_mask: torch.Tensor | None = None,
        text_token_ids: torch.Tensor | None = None,
    ):
        language_context = text_ctx
        if text_token_ids is not None:
            if not torch.is_tensor(text_token_ids) or text_token_ids.ndim not in (1, 2):
                raise ValueError("text_token_ids must be an integer [batch, sequence] tensor")
            if text_token_ids.ndim == 1:
                text_token_ids = text_token_ids.unsqueeze(0)
            if text_token_ids.shape[0] != s_emb.shape[0] or text_token_ids.shape[1] < 1:
                raise ValueError(
                    "text_token_ids batch must match sensor embeddings and sequence must be non-empty"
                )
            if text_token_ids.dtype not in (
                torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
            ):
                raise TypeError("text_token_ids must use an integer dtype")
            token_embeddings = self.lang_io.embed_tokens(
                text_token_ids.to(device=s_emb.device, dtype=torch.long)
            )
            text_sequence, ssm_s = self.oscillatory_ssm(token_embeddings, ssm_s)
            token_context = text_sequence[:, -1, :]
            language_context = (
                token_context if language_context is None
                else language_context + token_context
            )

        if language_context is not None:
            if language_context.shape != s_emb.shape:
                raise ValueError("text context must match sensor batch and hidden dimensions")
            if language_context.device != s_emb.device or language_context.dtype != s_emb.dtype:
                raise ValueError("text context must match sensor embedding device and dtype")

        valid = (
            torch.ones((s_emb.shape[0], 3), device=s_emb.device, dtype=torch.bool)
            if modality_mask is None else modality_mask.to(device=s_emb.device, dtype=torch.bool)
        )
        if valid.shape != (s_emb.shape[0], 3):
            raise ValueError("modality_mask must have shape [batch, 3]")
        has_sensor = valid.any(dim=-1)
        if torch.all(has_sensor):
            fused, _, surp = self.thalamus(
                s_emb, c_emb, a_emb, prev_s, modality_mask=valid
            )
        elif not torch.any(has_sensor) and language_context is not None:
            # Text-only input bypasses the sensory gate; zero channels are not
            # marked as valid observations.
            fused = torch.zeros_like(s_emb)
            surp = 1.0
        else:
            raise ValueError(
                "each batch item must contain a valid sensor or language input"
            )
        if language_context is not None:
            fused = fused + 0.5 * language_context
        fused, ssm_s = self.oscillatory_ssm(fused, ssm_s)
        if cortex_state is None:
            cortex_state = self.cortex.initial_state(
                fused.shape[0], device=fused.device, dtype=fused.dtype
            )

        def pack(action, state, prediction, next_ssm, score, mode, next_cortex):
            base = (action, state, prediction, next_ssm, score, mode)
            return (*base, next_cortex) if return_cortex_state else base

        tot_surp = max(surp, self.world_model.compute_prediction_error(prev_p, fused))
        if tot_surp < 0.05:
            return pack(None, fused, None, ssm_s, 0.0, "IDLE_SKIP", cortex_state)
        eg, fg, bg = self.modulator(fused)
        ca, conf = self.cerebellum(fused)
        if conf.mean().item() > self.cereb_thresh and tot_surp < self.err_thresh:
            pn, val = self.world_model.simulate_and_evaluate(fused, ca)
            return pack(ca, fused, pn, ssm_s, val, "CEREBELLUM_FAST", cortex_state)
        loops = self.max_loops if (tot_surp > 0.65 and bg.mean().item() > 0.4) else 1
        h = fused
        for _ in range(loops):
            cortical, cortex_state = self.cortex(
                h, surprise=tot_surp, focus_gain=fg, explore_gain=eg,
                state=cortex_state, update_state=True, return_state=True,
                associative_memory_state=cortical_associative_memory_state,
                plasticity_runtime=cortical_plasticity_runtime,
                plasticity_stream_ids=plasticity_stream_ids,
                plasticity_dt_ms=plasticity_dt_ms,
                plasticity_modulator=plasticity_modulator,
            )
            h = self.volume_field(cortical)
        if top_down_prediction_requests:
            if top_down_learning_runtime is None:
                raise ValueError(
                    "top_down_prediction_requests require top_down_learning_runtime"
                )
            top_down_learning_runtime.publish_from_cortical_contexts(
                cortical, top_down_prediction_requests
            )
        elif top_down_learning_runtime is not None and not isinstance(
            top_down_learning_runtime, TopDownSensoryLearningRuntime
        ):
            raise TypeError(
                "top_down_learning_runtime must be a TopDownSensoryLearningRuntime"
            )
        branches = 4 if loops > 1 else 1
        act, pn, val = self.world_model.search_best_action(h, self.action_head, num_branches=branches)
        is_go, score = self.basal_ganglia.evaluate_gate(h, act, val)
        if not is_go:
            return pack(None, h, pn, ssm_s, score, "BASAL_GANGLIA_NOGO", cortex_state)
        return pack(act, h, pn, ssm_s, score, f"DUAL_CORTEX_GO(x{loops},b{branches})", cortex_state)

def run_main():
    dev = ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    agent = FullConnectomeAGIAgent().to(dev)
    ev_cfg = agent.cfg.get("evolution") or {}
    neuro = StructuralPlasticityManager(
        error_threshold=ev_cfg.get("neurogenesis_error_thresh", 0.65),
        max_experts=ev_cfg.get("max_experts"),
        min_experts=ev_cfg.get("min_experts", 1),
    )
    persist = BrainPersistenceManager("checkpoints")
    dim = agent.lang_io.token_emb.embedding_dim
    sp = AdversarialSelfPlayEngine(dim).to(dev)
    sp.skill_library = persist.load_all(agent, neuro)

    opt = torch.optim.AdamW(agent.parameters(), lr=1e-4)
    persist.load_optimizer_state(agent, opt)
    agent.eval()

    prompt = "질문: 파이썬 두 수 덧셈 코드 -> "
    reply, t_ctx, ssm_s = agent.process_text_sequence(prompt, max_new_bytes=28)
    print(f"[Brain Output] '{prompt}' => {repr(reply)}")
    sp.auto_synthesize_from_reply(reply)

    print(
        "[Perception] Disabled: no trained SensorBatchEncoder is configured. "
        "Random-feature projections are not treated as sensory understanding."
    )

    wl = type("W", (), {"experts": agent.cortex.left_experts, "router": agent.cortex.left_router})()
    wr = type("W", (), {"experts": agent.cortex.right_experts, "router": agent.cortex.right_router})()
    changed = neuro.maybe_prune_expert(wl, optimizer=opt)
    changed = neuro.maybe_prune_expert(wr, optimizer=opt) or changed
    if changed:
        print('[Structural plasticity] Pruned low-usage experts based on router fatigue.')
    persist.save_all(agent, sp.skill_library, optimizer=opt)
    print(f"[Saved] L/R Experts: {len(agent.cortex.left_experts)}/{len(agent.cortex.right_experts)}")

if __name__ == "__main__":
    run_main()
