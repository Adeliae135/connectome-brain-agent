import torch
import torch.nn as nn

class BasalGangliaGate(nn.Module):
    def __init__(self, hidden_dim: int, action_dim: int, go_threshold: float = 0.45):
        super().__init__()
        self.go_threshold = go_threshold
        self.direct_go = nn.Linear(hidden_dim + action_dim, 1)
        self.indirect_nogo = nn.Linear(hidden_dim + action_dim, 1)

    def evaluate_gate(self, state: torch.Tensor, action: torch.Tensor, sim_val: float):
        joint = torch.cat([state, action], dim=-1)
        go = torch.sigmoid(self.direct_go(joint)).mean().item()
        nogo = torch.sigmoid(self.indirect_nogo(joint)).mean().item()
        score = 0.5 * sim_val + 0.5 * (go - 0.5 * nogo)
        return (score >= self.go_threshold), score
