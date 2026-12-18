"""Cross-platform command-line entry point for the brain daemon."""
from __future__ import annotations

import argparse
import asyncio
import logging

from core.runtime import select_device
from effectors.action_executor import MotorActionExecutor
from evolution.neurogenesis import StructuralPlasticityManager
from evolution.persistence import BrainPersistenceManager
from main_agent import FullConnectomeAGIAgent
from perception.stream_capture import MultimodalStreamCapture
from runtime import BrainDaemon


def build_daemon(
    idle_interval: float = 5.0,
    *,
    data_mode: str | None = None,
) -> BrainDaemon:
    device = select_device()
    agent = FullConnectomeAGIAgent(data_mode=data_mode).to(device)
    evolution_cfg = agent.cfg.get("evolution") or {}
    neuro = StructuralPlasticityManager(
        error_threshold=evolution_cfg.get("neurogenesis_error_thresh", 0.65),
        max_experts=evolution_cfg.get("max_experts", 64),
        min_experts=evolution_cfg.get("min_experts", 4),
    )
    persistence = BrainPersistenceManager("checkpoints")
    skill_library = persistence.load_all(agent, neuro)

    hidden_dim = agent.lang_io.token_emb.embedding_dim
    sensors = MultimodalStreamCapture(hidden_dim, device)
    executor = MotorActionExecutor(dry_run=True)
    agent.eval()

    def idle_maintenance():
        # Pruning is retained as a structural maintenance operation. Growth and
        # weight training stay disabled until independently measured task feedback
        # is available.
        left = type("Hemisphere", (), {
            "experts": agent.cortex.left_experts,
            "router": agent.cortex.left_router,
        })()
        right = type("Hemisphere", (), {
            "experts": agent.cortex.right_experts,
            "router": agent.cortex.right_router,
        })()
        changed = neuro.maybe_prune_expert(left)
        changed = neuro.maybe_prune_expert(right) or changed
        if changed:
            logging.info("Pruned experts based on observed router activity.")

    def display_response(response):
        print(
            "Brain ({}) > {} | {}".format(
                response["mode"], response["reply"], response["action"]
            )
        )

    return BrainDaemon(
        agent=agent,
        sensors=sensors,
        executor=executor,
        skill_library=skill_library,
        idle_interval=idle_interval,
        idle_callback=idle_maintenance,
        on_response=display_response,
        persistence=persistence,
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
    parser.add_argument(
        "--data-mode",
        choices=("empirical", "synthetic_demo"),
        default=None,
        help="Override the configured connectome data source; synthetic_demo is for development only.",
    )
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--test", action="store_true", help="Run two deterministic idle cycles.")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    selected_data_mode = args.data_mode or ("synthetic_demo" if args.test else None)
    daemon = build_daemon(args.idle_interval, data_mode=selected_data_mode)
    if args.test:
        asyncio.run(daemon.run(max_cycles=2))
    else:
        asyncio.run(_run_cli(daemon))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
