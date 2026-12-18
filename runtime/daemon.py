"""Async orchestration layer for the Connectome Brain Agent.

The daemon owns lifecycle, input scheduling, serialized model access and
checkpoint shutdown. It deliberately does not own neural computations.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

from runtime.session import BrainSessionState

logger = logging.getLogger(__name__)
IdleCallback = Callable[[], Any | Awaitable[Any]]
ResponseCallback = Callable[[dict[str, Any]], Any | Awaitable[Any]]


class BrainDaemon:
    """Run one stateful brain instance behind a serialized asynchronous queue."""

    def __init__(
        self,
        *,
        agent: Any,
        sensors: Any,
        executor: Any,
        skill_library: list | None = None,
        session: BrainSessionState | None = None,
        idle_interval: float = 5.0,
        idle_callback: IdleCallback | None = None,
        on_response: ResponseCallback | None = None,
        persistence: Any = None,
        checkpoint_store: Any = None,
        checkpoint_metadata: dict[str, Any] | None = None,
        optimizer: Any = None,
    ) -> None:
        if idle_interval <= 0:
            raise ValueError("idle_interval must be positive")
        self.agent = agent
        self.sensors = sensors
        self.executor = executor
        self.skill_library = skill_library if skill_library is not None else []
        self.session = session or BrainSessionState()
        self.idle_interval = float(idle_interval)
        self.idle_callback = idle_callback
        self.on_response = on_response
        self.persistence = persistence
        self.checkpoint_store = checkpoint_store
        self.checkpoint_metadata = dict(checkpoint_metadata or {})
        self.optimizer = optimizer
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        # A single worker keeps CUDA/MPS model calls on one thread and guarantees
        # that mutable model buffers are never accessed concurrently.
        self._model_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="brain-model"
        )
        self._has_run = False
        self._running = False
        self._stop_requested = False
        self._cycle_count = 0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def cycle_count(self) -> int:
        return self._cycle_count

    async def submit_text(self, text: str) -> None:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if self._stop_requested:
            raise RuntimeError("daemon is stopping")
        await self._queue.put(text.strip())

    async def stop(self) -> None:
        self._stop_requested = True
        await self._queue.put(None)

    async def run(self, *, max_cycles: int | None = None) -> None:
        if self._running or self._has_run:
            raise RuntimeError("daemon instances are single-use")
        self._has_run = True
        self._running = True
        self._stop_requested = False
        logger.info("Brain daemon started (session=%s)", self.session.session_id)
        try:
            while not self._stop_requested:
                if max_cycles is not None and self._cycle_count >= max_cycles:
                    break
                try:
                    item = await asyncio.wait_for(
                        self._queue.get(), timeout=self.idle_interval
                    )
                except asyncio.TimeoutError:
                    try:
                        await self._run_idle_cycle()
                    except Exception:
                        logger.exception("Brain daemon idle cycle failed")
                else:
                    try:
                        if item is None:
                            break
                        await self._handle_text(item)
                    except Exception:
                        logger.exception("Brain daemon request processing failed")
                    finally:
                        self._queue.task_done()
                self._cycle_count += 1
        finally:
            self._running = False
            try:
                await self._persist()
            finally:
                self._model_executor.shutdown(wait=True)
            logger.info("Brain daemon stopped after %d cycles", self._cycle_count)

    async def _run_model(self, function, *args, **kwargs):
        loop = asyncio.get_running_loop()
        call = partial(function, *args, **kwargs)
        return await loop.run_in_executor(self._model_executor, call)

    async def _read_sensors(self):
        if self.sensors is None:
            return None
        return await asyncio.to_thread(self.sensors.read_all)

    async def _handle_text(self, text: str) -> dict[str, Any]:
        sensory = await self._read_sensors()
        if sensory is None:
            raise RuntimeError("text processing requires a configured sensor adapter")
        screen, camera, audio = sensory

        reply, text_context, ssm_state, cortex_state = await self._run_model(
            self.agent.process_text_sequence,
            text,
            self.session.ssm_state,
            40,
            self.session.cortex_state,
            return_cortex_state=True,
        )
        result = await self._run_model(
            self.agent.step,
            screen,
            camera,
            audio,
            text_context,
            self.session.previous_sensory_state,
            self.session.previous_prediction,
            ssm_state,
            cortex_state,
            return_cortex_state=True,
        )
        action, next_state, prediction, next_ssm_state, score, mode, next_cortex_state = result

        # Commit temporal state only after the complete inference step succeeds.
        self.session.previous_sensory_state = next_state
        self.session.previous_prediction = prediction
        self.session.ssm_state = next_ssm_state
        self.session.cortex_state = next_cortex_state
        self.session.text_context = text_context
        self.session.mark_turn()

        action_result = await asyncio.to_thread(
            self.executor.execute, action, self.skill_library
        )
        response = {
            "reply": reply,
            "mode": mode,
            "score": float(score),
            "action": action_result,
            "session_id": self.session.session_id,
            "turn": self.session.turn_count,
        }
        # Do not put prompt or response text into persistent logs.
        logger.info(
            "Processed session=%s turn=%d mode=%s score=%.4f",
            self.session.session_id,
            self.session.turn_count,
            mode,
            float(score),
        )
        if self.on_response is not None:
            callback_result = self.on_response(response)
            if inspect.isawaitable(callback_result):
                await callback_result
        return response

    async def _run_idle_cycle(self) -> None:
        sensory = await self._read_sensors()
        if sensory is not None:
            screen, camera, audio = sensory
            result = await self._run_model(
                self.agent.step,
                screen,
                camera,
                audio,
                None,
                self.session.previous_sensory_state,
                self.session.previous_prediction,
                self.session.ssm_state,
                self.session.cortex_state,
                return_cortex_state=True,
            )
            _, next_state, prediction, next_ssm_state, _, _, next_cortex_state = result
            self.session.previous_sensory_state = next_state
            self.session.previous_prediction = prediction
            self.session.ssm_state = next_ssm_state
            self.session.cortex_state = next_cortex_state

        if self.idle_callback is not None:
            callback_result = self.idle_callback()
            if inspect.isawaitable(callback_result):
                await callback_result

    async def _persist(self) -> None:
        if self.checkpoint_store is not None:
            await self._run_model(
                self.checkpoint_store.save,
                self.agent,
                session=self.session,
                optimizer=self.optimizer,
                metadata=self.checkpoint_metadata,
            )
        # Compatibility path for the legacy skill-library/evolution checkpoint.
        if self.persistence is not None:
            await self._run_model(
                self.persistence.save_all,
                self.agent,
                self.skill_library,
                optimizer=self.optimizer,
            )
