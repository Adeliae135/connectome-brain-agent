import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class LatentWorldModelAndACC(nn.Module):
    def __init__(self, hidden_dim: int, action_dim: int):
        super().__init__()
        # [LOCAL-GPU TODO]: 로컬 워크스테이션에서는 단순 MLP 대신 물리 엔진(Isaac Gym / MuJoCo) 상태나
        # 실제 화면 프레임 변화(JEPA 방식 잠재 비전 예측기)로 교체하면 물리·GUI 인과 추론력이 대폭 향상됩니다.
        self.transition_model = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.value_critic = nn.Linear(hidden_dim, 1)

    def simulate_and_evaluate(self, state: torch.Tensor, candidate_action: torch.Tensor):
        pred_next = self.transition_model(torch.cat([state, candidate_action], dim=-1))
        val = torch.sigmoid(self.value_critic(pred_next)).mean().item()
        return pred_next, val

    def search_best_action(self, state: torch.Tensor, action_head: nn.Module, num_branches: int = 4):
        """Score a small set of action candidates; this is not tree-search MCTS.

        The transition model and critic require task feedback/training before
        their scores can be interpreted as meaningful action values.
        """
        num_branches = max(1, int(num_branches))
        base_act = action_head(state)
        best_act, best_next, best_val = base_act, None, -1.0
        for b in range(num_branches):
            noise = torch.zeros_like(base_act) if b == 0 else torch.randn_like(base_act) * 0.15
            cand = base_act + noise
            p_next, val = self.simulate_and_evaluate(state, cand)
            if val > best_val:
                best_act, best_next, best_val = cand, p_next, val
        return best_act, best_next, best_val

    def compute_prediction_error(self, predicted_state: torch.Tensor, actual_next_state: torch.Tensor) -> float:
        """Compare an observed latent with its exactly aligned prior prediction.

        A missing pair supplies no prediction error, as before. Never allow a
        stale batch/hidden shape or implicit dtype conversion to stand in for
        an observed transition. The existing scalar MSE is also the only
        device-to-host reduction: a nonfinite operand or an overflowing
        squared difference cannot yield a finite nonempty MSE.
        """
        if predicted_state is None or actual_next_state is None:
            return 0.0
        if not torch.is_tensor(predicted_state) or not torch.is_tensor(actual_next_state):
            raise TypeError("prediction and observation must be tensors")
        if not predicted_state.is_floating_point() or not actual_next_state.is_floating_point():
            raise TypeError("prediction and observation must be floating-point tensors")
        if predicted_state.shape != actual_next_state.shape:
            raise ValueError("prediction and observation shapes must match exactly")
        if predicted_state.device != actual_next_state.device:
            raise ValueError("prediction and observation must be on the same device")
        if predicted_state.dtype != actual_next_state.dtype:
            raise ValueError("prediction and observation must have the same dtype")
        if predicted_state.numel() == 0:
            raise ValueError("prediction and observation must not be empty")
        error = F.mse_loss(predicted_state, actual_next_state).item()
        if not math.isfinite(error):
            raise ValueError("prediction error must be finite")
        return error
