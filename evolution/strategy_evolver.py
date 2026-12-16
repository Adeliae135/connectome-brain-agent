import random

class DarwinianStrategyEvolver:
    """라우팅 피로 계수·소뇌 임계값·오차 기준을 미세 변이(Mutation)시켜 최고 효율 설정을 자가 채택"""
    def __init__(self):
        self.best_score = -1e9
        self.best_params = None

    def evolve_step(self, agent, recent_avg_reward: float):
        cur = {
            "cereb_thresh": agent.cereb_thresh,
            "err_thresh": agent.err_thresh,
            "fatigue_l": agent.cortex.left_router.fatigue_decay,
            "fatigue_r": agent.cortex.right_router.fatigue_decay,
        }
        if recent_avg_reward >= self.best_score:
            self.best_score = recent_avg_reward
            self.best_params = dict(cur)
        elif self.best_params is not None:
            cur = dict(self.best_params)

        agent.cereb_thresh = min(0.98, max(0.70, cur["cereb_thresh"] + random.uniform(-0.02, 0.02)))
        agent.err_thresh = min(0.60, max(0.15, cur["err_thresh"] + random.uniform(-0.02, 0.02)))
        new_f = min(0.95, max(0.65, cur["fatigue_l"] + random.uniform(-0.02, 0.02)))
        agent.cortex.left_router.fatigue_decay = new_f
        agent.cortex.right_router.fatigue_decay = new_f
        return agent.cereb_thresh, agent.err_thresh
