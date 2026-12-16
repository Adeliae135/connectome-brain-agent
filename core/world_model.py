import torch
import torch.nn as nn
import torch.nn.functional as F

class LatentWorldModelAndACC(nn.Module):
    """전대상피질(ACC) 갈등 모니터링 + 잠재 세계 모델(Mental Replay) 미래 상태 시뮬레이터"""
    def __init__(self, hidden_dim: int, action_dim: int):
        super().__init__()
        self.transition_model = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.value_critic = nn.Linear(hidden_dim, 1)

    def simulate_and_evaluate(self, state: torch.Tensor, candidate_action: torch.Tensor):
        """행동 실행 전 1스텝 뒤 미래 상태를 머릿속으로 시뮬레이션하고 기대 가치 산출"""
        pred_next_state = self.transition_model(torch.cat([state, candidate_action], dim=-1))
        expected_value = torch.sigmoid(self.value_critic(pred_next_state))
        return pred_next_state, expected_value.mean().item()

    def compute_prediction_error(self, predicted_state: torch.Tensor, actual_next_state: torch.Tensor) -> float:
        if predicted_state is None or actual_next_state is None:
            return 0.0
        return F.mse_loss(predicted_state, actual_next_state).item()
