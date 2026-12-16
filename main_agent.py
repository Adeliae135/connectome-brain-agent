import torch
import torch.nn as nn
from data.connectome_loader import ConnectomeGraphBuilder
from core.brain_model import NeuromodulatorAndMetabolism, HemisphericDualCortex
from core.dynamic_circuits import CerebellumFastTrack
from core.world_model import LatentWorldModelAndACC
from core.volume_transmission import VolumeTransmissionField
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

        self.thalamus = ThalamusAttentionGate(hidden_dim)
        self.modulator = NeuromodulatorAndMetabolism(hidden_dim)
        self.cortex = HemisphericDualCortex(hidden_dim, num_experts=16, hcp_adj=hcp_adj, h01_mask=h01_mask)
        self.volume_field = VolumeTransmissionField(hidden_dim)
        self.cerebellum = CerebellumFastTrack(hidden_dim, action_dim)
        self.world_model = LatentWorldModelAndACC(hidden_dim, action_dim)
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def step(self, screen_emb, camera_emb, audio_emb, prev_state=None, prev_pred_state=None):
        fused, _, surprise = self.thalamus(screen_emb, camera_emb, audio_emb, prev_state)
        env_error = self.world_model.compute_prediction_error(prev_pred_state, fused)
        total_surprise = max(surprise, env_error)

        if total_surprise < 0.05:
            return None, fused, None, 0.0, "IDLE_SKIP"

        _, focus_gain, budget = self.modulator(fused)

        cereb_action, confidence = self.cerebellum(fused)
        if confidence.mean().item() > 0.90 and total_surprise < 0.35:
            pred_next, val = self.world_model.simulate_and_evaluate(fused, cereb_action)
            return cereb_action, fused, pred_next, val, "CEREBELLUM_FAST_TRACK"

        loops = 3 if (total_surprise > 0.65 and budget.mean().item() > 0.4) else 1
        h = fused
        for _ in range(loops):
            h = self.cortex(h, surprise=total_surprise, focus_gain=focus_gain)
            h = self.volume_field(h)  # 비시냅스 부피 전달 확산 동기화

        candidate_action = self.action_head(h)
        pred_next, val = self.world_model.simulate_and_evaluate(h, candidate_action)
        return candidate_action, h, pred_next, val, f"DUAL_CORTEX_LOOP(x{loops})"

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

    episodic_buffer = []
    prev_state, prev_pred = None, None

    print(f"[FullConnectomeAGIAgent] 전체 모듈 통합 부팅 완료 (Device: {device})")
    for tick in range(6):
        s_emb, c_emb, a_emb = sensors.read_all()
        action, prev_state, prev_pred, val, mode = agent.step(s_emb, c_emb, a_emb, prev_state, prev_pred)
        exec_log = effector.execute(action, self_play.skill_library)
        print(f"Tick {tick:02d} | Mode: {mode} | Value: {val:.3f} | {exec_log}")

        if action is not None:
            episodic_buffer.append((prev_state.detach(), action.detach(), val))
            neurogenesis.maybe_grow_expert(
                type("Wrapper", (), {"experts": agent.cortex.left_experts, "router": agent.cortex.left_router})(),
                recent_surprise=0.75 if tick == 3 else 0.2
            )

    # 적대적 출제자 경계 난이도 보상 & 샌드박스 검증 & 수면 공고화
    p_reward = self_play.train_proposer_step(prev_state.detach(), solver_success_rate=0.55, optimizer=proposer_opt)
    code_reward = self_play.verify_code_in_sandbox("assert 2 * 3 == 6")
    if code_reward == 1.0:
        self_play.register_verified_skill("math_check", "print('verified')")

    sleep_engine.consolidate(episodic_buffer, optimizer)
    print(f"[Evolution Complete] Proposer Frontier Reward: {p_reward:.2f} | Sandbox Reward: {code_reward}")
