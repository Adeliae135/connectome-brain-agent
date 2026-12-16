import os, glob, sys, select, torch
from main_agent import FullConnectomeAGIAgent
from perception.stream_capture import MultimodalStreamCapture
from effectors.action_executor import MotorActionExecutor
from evolution.sleep_consolidator import SleepConsolidator
from evolution.adversarial_curriculum import AdversarialSelfPlayEngine
from evolution.neurogenesis import StructuralPlasticityManager
from evolution.persistence import BrainPersistenceManager
from evolution.strategy_evolver import DarwinianStrategyEvolver
from evolution.hive_mind_sync import CollectiveHiveMindSync

def run_daemon(max_cycles: int = None):
    dev = ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    agent = FullConnectomeAGIAgent().to(dev)
    ev_cfg = agent.cfg.get("evolution", dict())
    idle_wait = ev_cfg.get("idle_sleep_seconds", 5)

    neuro = StructuralPlasticityManager(ev_cfg.get("neurogenesis_error_thresh", 0.65))
    persist = BrainPersistenceManager("checkpoints")
    evolver = DarwinianStrategyEvolver()
    dim = agent.lang_io.token_emb.embedding_dim
    sp = AdversarialSelfPlayEngine(dim).to(dev)
    sp.skill_library = persist.load_all(agent, neuro)

    sensors = MultimodalStreamCapture(dim, dev)
    eff = MotorActionExecutor(dry_run=True)
    opt = torch.optim.AdamW(agent.parameters(), lr=1e-4)
    p_opt = torch.optim.AdamW(sp.proposer.parameters(), lr=1e-4)
    sleep_eng = SleepConsolidator(agent, rigidity=ev_cfg.get("metaplasticity_rigidity", 0.92))

    buf = list()
    ps, pp, ssm_s = None, None, None
    wl = type("W", (), {"experts": agent.cortex.left_experts, "router": agent.cortex.left_router})()
    wr = type("W", (), {"experts": agent.cortex.right_experts, "router": agent.cortex.right_router})()
    print(f"[24/7 Brain Daemon] Started on {dev}. Type prompt or '/quit'.")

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
            reply, t_ctx, ssm_s = agent.process_text_sequence(line, ssm_s, max_new_bytes=40)
            sp.auto_synthesize_from_reply(reply)
            s, c, a = sensors.read_all()
            act, ps, pp, ssm_s, val, mode = agent.step(s, c, a, t_ctx, ps, pp, ssm_s)
            print(f"Brain ({mode}) > {reply} | {eff.execute(act, sp.skill_library)}")
            if act is not None:
                buf.append((ps.detach(), act.detach(), val))
        else:
            s, c, a = sensors.read_all()
            act, ps, pp, ssm_s, val, _ = agent.step(s, c, a, None, ps, pp, ssm_s)
            if act is not None:
                buf.append((ps.detach(), act.detach(), max(val, 0.6)))
            if ps is not None:
                sp.train_proposer_step(ps.detach(), solver_success_rate=0.5, optimizer=p_opt)

            peer_ckpts = glob.glob("checkpoints/peers/*.pt")
            peer_skills = glob.glob("checkpoints/peers/*.json")
            if peer_ckpts:
                CollectiveHiveMindSync.merge_checkpoints(agent, peer_ckpts)
            if peer_skills:
                sp.skill_library = CollectiveHiveMindSync.merge_skill_libraries(sp.skill_library, peer_skills)

            avg_r = sum(item[2] for item in buf) / max(len(buf), 1)
            evolver.evolve_step(agent, avg_r)
            sleep_eng.consolidate(buf, opt)
            neuro.maybe_grow_expert(wl, recent_surprise=val if act is not None else 0.2)
            neuro.maybe_grow_expert(wr, recent_surprise=val if act is not None else 0.2)
            neuro.maybe_prune_expert(wl)
            neuro.maybe_prune_expert(wr)
            persist.save_all(agent, sp.skill_library)
            buf.clear()
            print(f"[Auto-Sleep] Cycle {cycle} | L/R Experts: {len(agent.cortex.left_experts)}/{len(agent.cortex.right_experts)} | Skills: {len(sp.skill_library)}")

if __name__ == "__main__":
    test_mode = 2 if "--test" in sys.argv else None
    run_daemon(max_cycles=test_mode)
