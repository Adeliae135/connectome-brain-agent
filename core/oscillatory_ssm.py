import math
import torch
import torch.nn as nn

class MultiTimescaleOscillatorySSM(nn.Module):
    def __init__(self, hidden_dim: int, theta_period: int = 8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.theta_period = theta_period

        self.gamma_decay = nn.Parameter(torch.full((hidden_dim,), 0.65))
        self.gamma_in = nn.Linear(hidden_dim, hidden_dim)
        self.gamma_gate = nn.Linear(hidden_dim, hidden_dim)

        self.theta_decay = nn.Parameter(torch.full((hidden_dim,), 0.94))
        self.theta_in = nn.Linear(hidden_dim, hidden_dim)

        self.phase_coupling = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, seq_x: torch.Tensor, prev_states=None):
        is_single_step = (seq_x.dim() == 2)
        if is_single_step:
            seq_x = seq_x.unsqueeze(1)

        batch_size, seq_len, dim = seq_x.shape
        if prev_states is None:
            gamma_h = torch.zeros(batch_size, dim, device=seq_x.device)
            theta_h = torch.zeros(batch_size, dim, device=seq_x.device)
            step_idx = 0
        else:
            gamma_h, theta_h, step_idx = prev_states

        g_decay = torch.sigmoid(self.gamma_decay)
        t_decay = torch.sigmoid(self.theta_decay)

        outputs = []
        for t in range(seq_len):
            xt = seq_x[:, t, :]
            current_step = step_idx + t

            u_gamma = torch.tanh(self.gamma_in(xt)) * torch.sigmoid(self.gamma_gate(xt))
            gamma_h = g_decay * gamma_h + (1.0 - g_decay) * u_gamma

            phase_angle = 2.0 * math.pi * (current_step % self.theta_period) / self.theta_period
            phase_mod = 0.5 * (1.0 + math.cos(phase_angle))
            u_theta = torch.tanh(self.theta_in(xt))
            theta_h = t_decay * theta_h + (1.0 - t_decay) * phase_mod * u_theta

            coupled = self.phase_coupling(torch.cat([gamma_h, theta_h], dim=-1))
            outputs.append(self.norm(xt + coupled))

        out_tensor = torch.stack(outputs, dim=1)
        next_states = (gamma_h.detach(), theta_h.detach(), step_idx + seq_len)

        if is_single_step:
            return out_tensor.squeeze(1), next_states
        return out_tensor, next_states
