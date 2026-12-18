"""Cross-platform command-line entry point for the brain daemon."""
from __future__ import annotations

import argparse
import asyncio
import logging

import torch

from core.runtime import select_device
from effectors.action_executor import MotorActionExecutor
from evolution.adversarial_curriculum import AdversarialSelfPlayEngine
from evolution.neurogenesis import StructuralPlasticityManager
from evolution.persistence import BrainPersistenceManager
from evolution.web_forager import AutonomousWebForager
from main_agent import FullConnectomeAGIAgent
from perception.stream_capture import MultimodalStreamCapture
from runtime import BrainDaemon


def build_daemon(idle_interval: float = 5.0) -> BrainDaemon:
    device = select_device()
    agent = FullConnectomeAGIAgent().to(device)
    evolution_cfg = agent.cfg.get("evolution") or {}
    neuro = StructuralPlasticityManager(
        error_threshold=evolution_cfg.get("neurogenesis_error_thresh", 0.65),
        max_experts=evolution_cfg.get("max_experts", 64),
        min_experts=evolution_cfg.get("min_experts", 4),
    )
    persistence = BrainPersistenceManager("checkpoints")
    forager = AutonomousWebForager()
    hidden_dim = agent.lang_io.token_emb.embedding_dim
    self_play = AdversarialSelfPlayEngine(hidden_dim).to(device)
    self_play.skill_library = persistence.load_all(agent, neuro)

    sensors = MultimodalStreamCapture(hidden_dim, device)
    executor = MotorActionExecutor(dry_run=True)
    optimizer = torch.optim.AdamW(agent.parameters(), lr=1e-4)
    persistence.load_optimizer_state(agent, optimizer)
    agent.eval()

    async def idle_maintenance():
        # External knowledge remains untrusted and is never directly imprinted.
        collected = await asyncio.to_thread(
            forager.digest_into_brain, agent, optimizer, None
        ) if forager.curiosity_queue else 0
        if collected:
            logging.info("Collected unverified external material; no training performed.")

        left = type("Hemisphere", (), {
            "experts": agent.cortex.left_experts,
            "router": agent.cortex.left_router,
        })()
        right = type("Hemisphere", (), {
            "experts": agent.cortex.right_experts,
            "router": agent.cortex.right_router,
        })()
        changed = neuro.maybe_prune_expert(left, optimizer=optimizer)
        changed = neuro.maybe_prune_expert(right, optimizer=optimizer) or changed
        if changed:
            logging.info("Pruned experts based on observed router activity.")

    return BrainDaemon(
        agent=agent,
        sensors=sensors,
        executor=executor,
        skill_library=self_play.skill_library,
        idle_interval=idle_interval,
        idle_callback=idle_maintenance,
        persistence=persistence,
        optimizer=optimizer,
    )


async def _run_cli(daemon: BrainDaemon) -> None:
    runner = asyncio.create_task(daemon.run())
    print("Brain daemon ready. Type a message; use /quit to stop.")
    try:
        while not runner.done():
            line = await asyncio.to_thread(input, "you> ")
            if line.strip().lower() in {"/quit", "/exit", "exit"}:
                await daemon.stop()
                break
            if line.strip():
                await daemon.submit_text(line)
    except (EOFError, KeyboardInterrupt):
        await daemon.stop()
    finally:
        if not runner.done():
            await daemon.stop()
        await runner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Connectome Brain Agent daemon.")
    parser.add_argument("--idle-interval", type=float, default=5.0)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--test", action="store_true", help="Run two deterministic idle cycles.")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    daemon = build_daemon(args.idle_interval)
    if args.test:
        asyncio.run(daemon.run(max_cycles=2))
    else:
        asyncio.run(_run_cli(daemon))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
