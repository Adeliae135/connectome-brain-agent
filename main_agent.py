import torch
import torch.nn as nn
from data.connectome_loader import ConnectomeGraphBuilder
from core.brain_model import NeuromodulatorAndMetabolism, HemisphericDualCortex
from core.dynamic_circuits import CerebellumFastTrack
from core.world_model import LatentWorldModelAndACC
from core.volume_transmission import VolumeTransmissionField
from core.oscillatory_ssm import MultiTimescaleOscillatorySSM
from core.tokenizer_io import UniversalByteTokenizer, LanguageCortexIO
from perception.thalamus_gate import ThalamusAttentionGate
from perception.stream_capture import MultimodalStreamCapture
from effectors.action_executor import MotorActionExecutor
from evolution.sleep_consolidator import SleepConsolidator
from evolution.adversarial_curriculum import AdversarialSelfPlayEngine
from evolution.neurogenesis import StructuralPlasticityManager

class FullConnectomeAGIAgent(nn.Module):
    def __init__(self, hidden_dim: int = 1024, action_dim: int = 128):
        super().__init__()
        builder = ConnectomeGraphBuilder(hidden_dim=hidden_dim)
        hcp_adj = builder.build_hcp_macro_adjacency()[:16, :16]
        h01_mask = builder.build_h01_block_sparse_mask()

        self.tokenizer = UniversalByteTokenizer()
        self.lang_io = LanguageCortexIO(hidden_dim)
        self.oscillatory_ssm = MultiTimescaleOscillatorySSM(hidden_dim, theta_period=8)

        self.thalamus = ThalamusAttentionGate(hidden_dim)
        self.modulator = NeuromodulatorAndMetabolism(hidden_dim)
        self.cortex = HemisphericDualCortex(hidden_dim, num_experts=16, hcp_adj=hcp_adj, h01_mask=h01_mask)
        self.volume_field = VolumeTransmissionField(hidden_dim)
        self.cerebellum = CerebellumFastTrack(hidden_dim, action_dim)
        self.world_model = LatentWorldModelAndACC(hidden_dim, action_dim)
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def process_text_sequence(self, prompt_text: str, ssm_state=None, max_new_bytes: int = 24):
        device = next(self.parameters()).device
        token_ids = self.tokenizer.encode(prompt_text)
        x_seq = torch.tensor([token_ids], dtype=torch.long, device=device)

        emb_seq = self.lang_io.embed_tokens(x_seq)
        ssm_out, ssm_state = self.oscillatory_ssm(emb_seq, ssm_state)
        context_vec = ssm_out[:, -1, :]

        generated_ids = []
        h = context_vec
        for _ in range(max_new_bytes):
            _, focus_gain, _ = self.modulator(h)
            h = self.cortex(h, surprise=0.45, focus_gain=focus_gain)
            h = self.volume_field(h)

            logits = self.lang_io.decode_logits(h)
            next_id = int(torch.argmax(logits[:, :256], dim=-1).item())
            generated_ids.append(next_id)

            next_emb = self.lang_io.embed_tokens(torch.tensor([next_id], device=device))
            h, ssm_state = self.oscillatory_ssm(next_emb, ssm_state)

        return self.tokenizer.decode(generated_ids), h, ssm_state

    def step(self, screen_emb, camera_emb, audio_emb, text_context=None, prev_state=None, prev_pred_state=None, ssm_state=None):
        fused, _, surprise = self.thalamus(screen_emb, camera_emb, audio_emb, prev_state)
        if text_context is not None:
            fused = fused + 0.5 * text_context

        fused, ssm_state = self.oscillatory_ssm(fused, ssm_state)

        env_error = self.world_model.compute_prediction_error(prev_pred_state, fused)
        total_surprise = max(surprise, env_error)

        if total_surprise < 0.05:
            return None, fused, None, ssm_state, 0.0, "IDLE_SKIP"

        _, focus_gain, budget = self.modulator(fused)

        cereb_action, confidence = self.cerebellum(fused)
        if confidence.mean().item() > 0.90 and total_surprise < 0.35:
            pred_next, val = self.world_model.simulate_and_evaluate(fused, cereb_action)
            return cereb_action, fused, pred_next, ssm_state, val, "CEREBELLUM_FAST_TRACK"

        loops = 3 if (total_surprise > 0.65 and budget.mean().item() > 0.4) else 1
        h = fused
        for _ in range(loops):
            h = self.cortex(h, surprise=total_surprise, focus_gain=focus_gain)
            h = self.volume_field(h)

        candidate_action = self.action_head(h)
        pred_next, val = self.world_model.simulate_and_evaluate(h, candidate_action)
        return candidate_action, h, pred_next, ssm_state, val, f"DUAL_CORTEX_SSM_LOOP(x{loops})"

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = FullConnectomeAGIAgent().to(device)
    sensors = MultimodalStreamCapture(hidden_dim=1024, device=device)
    effector = MotorActionExecutor(dry_run=True)

    optimizer = torch.optim.AdamW(agent.parameters(), lr=1e-4)
    sleep_engine = SleepConsolidator(agent)
    self_play = AdversarialSelfPlayEngine(hidden_dim=1024).to(device)
    proposer_opt = torch.optim.AdamW(self_play.proposer.parameters(), lr=1e-4)
    neurogenesis = StructuralPlasticityManager(error_threshold=0.70)

    print(f"[FullConnectomeAGIAgent] Course A Booted (Device: {device})")

    sample_prompt = "목표: 화면 분석 후 파이썬 코드 생성 -> def solve(x): return x * 2"
    raw_out, text_ctx, ssm_state = agent.process_text_sequence(sample_prompt, max_new_bytes=16)
    encoded_len = len(agent.tokenizer.encode(sample_prompt))
    print(f"[Language+SSM] Tokens: {encoded_len} | Untrained Sample: {repr(raw_out)}")

    episodic_buffer = []
    prev_state, prev_pred = None, None
    for tick in range(5):
        s_emb, c_emb, a_emb = sensors.read_all()
        action, prev_state, prev_pred, ssm_state, val, mode = agent.step(
            s_emb, c_emb, a_emb, text_ctx, prev_state, prev_pred, ssm_state
        )
        exec_log = effector.execute(action, self_play.skill_library)
        print(f"Tick {tick:02d} | Mode: {mode} | SSM Step: {ssm_state[2]} | Value: {val:.3f} | {exec_log}")

        if action is not None:
            episodic_buffer.append((prev_state.detach(), action.detach(), val))

    p_reward = self_play.train_proposer_step(prev_state.detach(), solver_success_rate=0.52, optimizer=proposer_opt)
    code_reward = self_play.verify_code_in_sandbox("def solve(x): return x * 2\nassert solve(21) == 42")
    sleep_engine.consolidate(episodic_buffer, optimizer)
    print(f"[Cycle Complete] Proposer Reward: {p_reward:.2f} | Sandbox RLVR: {code_reward}")
