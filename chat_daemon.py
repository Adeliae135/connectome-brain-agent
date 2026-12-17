import glob, sys, select, torch
from main_agent import FullConnectomeAGIAgent
from perception.stream_capture import MultimodalStreamCapture
from effectors.action_executor import MotorActionExecutor
from evolution.adversarial_curriculum import AdversarialSelfPlayEngine
from evolution.neurogenesis import StructuralPlasticityManager
from evolution.persistence import BrainPersistenceManager
from evolution.hive_mind_sync import CollectiveHiveMindSync
from evolution.web_forager import AutonomousWebForager

def run_daemon(max_cycles: int = None):
    dev = ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    agent = FullConnectomeAGIAgent().to(dev)
    ev_cfg = agent.cfg.get("evolution") or {}
    idle_wait = ev_cfg.get("idle_sleep_seconds", 5)

    neuro = StructuralPlasticityManager(
        error_threshold=ev_cfg.get("neurogenesis_error_thresh", 0.65),
        max_experts=ev_cfg.get("max_experts", 64),
        min_experts=ev_cfg.get("min_experts", 4),
    )
    persist = BrainPersistenceManager("checkpoints")
    forager = AutonomousWebForager()
    dim = agent.lang_io.token_emb.embedding_dim
    sp = AdversarialSelfPlayEngine(dim).to(dev)
    sp.skill_library = persist.load_all(agent, neuro)

    sensors = MultimodalStreamCapture(dim, dev)
    eff = MotorActionExecutor(dry_run=True)
    opt = torch.optim.AdamW(agent.parameters(), lr=1e-4)
    persist.load_optimizer_state(agent, opt)
    agent.eval()

    ps, pp, ssm_s = None, None, None
    wl = type("W", (), {"experts": agent.cortex.left_experts, "router": agent.cortex.left_router})()
    wr = type("W", (), {"experts": agent.cortex.right_experts, "router": agent.cortex.right_router})()
    print(f"[24/7 Brain Daemon] Started on {dev}. Active Curiosity Foraging Enabled.")

    cycle = 0
    while True:
        cycle += 1
        if max_cycles and cycle > max_cycles:
            break
        wait_sec = 0.5 if max_cycles else min(idle_wait, 10)
        rlist, _, _ = select.select([sys.stdin], list(), list(), wait_sec)
        if rlist and not max_cycles:
            line = sys.stdin.readline().strip()
            if line in ("/quit", "exit"):
                break
            s, c, a = sensors.read_all()
            # 1. 먼저 현재 놀람/호기심 수준 측정 후, 모르는 개념이면 즉시 웹 자율 탐색 먼저 수행!
            with torch.no_grad():
                _, _, pre_surprise = agent.thalamus(s, c, a, ps)
            hunt_log = forager.active_curiosity_hunt(line, max(pre_surprise, 0.55), agent, opt, None)
            if hunt_log:
                print(f"  -> {hunt_log}")

            # 2. 외부 자료는 자동 학습하지 않고, 수집 사실만 로그에 남긴 뒤 응답 생성
            reply, t_ctx, ssm_s = agent.process_text_sequence(line, ssm_s, max_new_bytes=40)
            sp.auto_synthesize_from_reply(reply)
            act, ps, pp, ssm_s, val, mode = agent.step(s, c, a, t_ctx, ps, pp, ssm_s)
            print(f"Brain ({mode}) > {reply} | {eff.execute(act, sp.skill_library)}")
        else:
            s, c, a = sensors.read_all()
            act, ps, pp, ssm_s, val, _ = agent.step(s, c, a, None, ps, pp, ssm_s)
            # Do not train the adversarial proposer with a fabricated success label.
            # A real solver outcome metric must be collected before this is enabled.

            # 유휴 상태에서도 호기심 큐에 남은 꼬리 질문들을 스스로 계속 파고듦
            hunted = forager.digest_into_brain(agent, opt, None)

            peer_ckpts = glob.glob("checkpoints/peers/*.pt")
            peer_skills = glob.glob("checkpoints/peers/*.json")
            if peer_ckpts:
                CollectiveHiveMindSync.merge_checkpoints(agent, peer_ckpts)
            if peer_skills:
                sp.skill_library = CollectiveHiveMindSync.merge_skill_libraries(sp.skill_library, peer_skills)

            # Pruning uses observed router activity. Growth and reward-based learning
            # remain disabled until real task-error and success feedback are available.
            changed = neuro.maybe_prune_expert(wl, optimizer=opt)
            changed = neuro.maybe_prune_expert(wr, optimizer=opt) or changed
            persist.save_all(agent, sp.skill_library, optimizer=opt)
            print(f"[Idle cycle] {cycle} | Discovery queue: {len(forager.curiosity_queue)} | New material collected: {hunted > 0}")

if __name__ == "__main__":
    test_mode = 2 if "--test" in sys.argv else None
    run_daemon(max_cycles=test_mode)
