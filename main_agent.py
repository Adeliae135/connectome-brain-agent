import torch
import torch.nn as nn
from data.connectome_loader import ConnectomeGraphBuilder
from core.connectome_moe import H01MicroExpert, HCPConnectomeRouter
from core.dynamic_circuits import HippocampalFastMemory, CerebellumFastTrack
from perception.thalamus_gate import ThalamusAttentionGate
from evolution.sleep_consolidator import SleepConsolidator

class ConnectomeBrainAgent(nn.Module):
    def __init__(self, hidden_dim=1024, action_dim=128):
        super().__init__()
        builder = ConnectomeGraphBuilder(hidden_dim=hidden_dim)
        hcp_adj = builder.build_hcp_macro_adjacency()
        h01_mask = builder.build_h01_block_sparse_mask()

        self.thalamus = ThalamusAttentionGate(hidden_dim)
        self.router = HCPConnectomeRouter(hidden_dim, num_experts=16, top_k=2, hcp_adj=hcp_adj[:16, :16])
        self.experts = nn.ModuleList([H01MicroExpert(hidden_dim, h01_mask) for _ in range(16)])
        self.hippocampus = HippocampalFastMemory(hidden_dim)
        self.cerebellum = CerebellumFastTrack(hidden_dim, action_dim)
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def step(self, screen_emb, camera_emb, audio_emb, prev_state=None):
        fused, _, surprise = self.thalamus(screen_emb, camera_emb, audio_emb, prev_state)
        if surprise < 0.05:
            return None, fused, "IDLE_SKIP"

        cereb_action, confidence = self.cerebellum(fused)
        if confidence.mean().item() > 0.90 and surprise < 0.35:
            return cereb_action, fused, "CEREBELLUM_FAST_TRACK"

        loops = 3 if surprise > 0.65 else 1
        h = fused
        for _ in range(loops):
            top_idx, weights = self.router(h)
            expert_out = sum(weights[0, i] * self.experts[top_idx[0, i].item()](h) for i in range(top_idx.shape[-1]))
            h = h + expert_out + 0.3 * self.hippocampus(h, surprise_error=surprise)
            k = max(1, int(h.shape[-1] * 0.05))
            _, indices = torch.topk(h.abs(), k, dim=-1)
            h = h * torch.zeros_like(h).scatter_(-1, indices, 1.0)

        return self.action_head(h), h, f"CORTEX_DEEP_LOOP(x{loops})"

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = ConnectomeBrainAgent().to(device)
    optimizer = torch.optim.AdamW(agent.parameters(), lr=1e-4)
    sleep_engine = SleepConsolidator(agent)
    episodic_buffer = []
    prev_state = None

    for tick in range(5):
        action, prev_state, mode = agent.step(
            torch.randn(1, 1024, device=device),
torch.randn(1, 1024, device=device),
torch.randn(1, 1024, device=device),
prev_state
)
print(f"Tick {tick:02d} | Mode: {mode}")
if action is not None:
episodic_buffer.append((prev_state.detach(), action.detach(), 0.9))
sleep_engine.consolidate(episodic_buffer, optimizer)
print("Sleep consolidation complete.")
