import torch
import torch.nn as nn
from data.connectome_loader import ConnectomeGraphBuilder
from core.brain_model import NeuromodulatorAndMetabolism, HemisphericDualCortex
from core.dynamic_circuits import CerebellumFastTrack
from core.world_model import LatentWorldModelAndACC
from perception.thalamus_gate import ThalamusAttentionGate
from perception.stream_capture import MultimodalStreamCapture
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
        self.cerebellum = CerebellumFastTrack(hidden_dim, action_dim)
        self.world_model = LatentWorldModelAndACC(hidden_dim, action_dim)
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def step(self, screen_emb, camera_emb, audio_emb, prev_state=None, prev_pred_state=None):
        fused, _, surprise = self.thalamus(screen_emb, camera_emb, audio_emb, prev_state)
        env_error = self.world_model.compute_prediction_error(prev_pred_state, fused)
        total_surprise = max(surprise, env_error)

        # 변화 및 예측 오차가 미미하면 연산 생략
        if total_surprise < 0.05:
            return None, fused, None, 0.0, "IDLE_SKIP"

        _, focus_gain, budget = self.modulator(fused)

        # 1단계: 소뇌 고속 반사 경로 확인
        cereb_action, confidence = self.cerebellum(fused)
        if confidence.mean().item() > 0.90 and total_surprise < 0.35:
            pred_next, val = self.world_model.simulate_and_evaluate(fused, cereb_action)
            return cereb_action, fused, pred_next, val, "CEREBELLUM_FAST_TRACK"

        # 2단계: 전대상피질(ACC) 난이도 판별 → 좌/우뇌 순환 추론 + 잠재 세계 시뮬레이션
        loops = 3 if (total_surprise > 0.65 and budget.mean().item() > 0.4) else 1
        h = fused
        for _ in range(loops):
            h = self.cortex(h, surprise=total_surprise, focus_gain=focus_gain)

        candidate_action = self.action_head(h)
        pred_next, val = self.world_model.simulate_and_evaluate(h, candidate_action)
        return candidate_action, h, pred_next, val, f"DUAL_CORTEX_LOOP(x{loops})"

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = FullConnectomeAGIAgent().to(device)
    sensors = MultimodalStreamCapture(hidden_dim=1024, device=device)
    optimizer = torch.optim.AdamW(agent.parameters(), lr=1e-4)

    sleep_engine = SleepConsolidator(agent)
    self_play = AdversarialSelfPlayEngine(hidden_dim=1024).to(device)
    neurogenesis = StructuralPlasticityManager(error_threshold=0.70)

    episodic_buffer = []
    prev_state, prev_pred = None, None

    print(f"[FullConnectomeAGIAgent] 부팅 완료 (Device: {device})")
    for tick in range(6):
        s_emb, c_emb, a_emb = sensors.read_all()
        action, prev_state, prev_pred, val, mode = agent.step(s_emb, c_emb, a_emb, prev_state, prev_pred)
        print(f"Tick {tick:02d} | Mode: {mode} | Simulated Value: {val:.3f}")

        if action is not None:
episodic_buffer.append((prev_state.detach(), action.detach(), val))
# 필요 시 좌반구 전문가 신경발생(Neurogenesis) 트리거
neurogenesis.maybe_grow_expert(
type("DummyWrapper", (), {"experts": agent.cortex.left_experts, "router": agent.cortex.left_router})(),
recent_surprise=0.75 if tick == 3 else 0.2
)
# 샌드박스 코드 검증 & 수면 기억 공고화 실행
reward = self_play.verify_code_in_sandbox("assert 1 + 1 == 2")
print(f"[Sandbox RLVR] 자가 검증 보상: {reward}")
sleep_engine.consolidate(episodic_buffer, optimizer)
print("[SleepConsolidator] 수면 기억 공고화 및 소뇌 지식 증류 완료.")
