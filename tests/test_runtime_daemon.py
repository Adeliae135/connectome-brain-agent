import asyncio
import threading

import pytest

from runtime import BrainDaemon, BrainSessionState


class FakeSensors:
    def read_all(self):
        return ("screen", "camera", "audio")


class FakeAgent:
    def __init__(self):
        self.text_calls = []
        self.step_calls = []
        self.worker_threads = []

    def process_text_sequence(
        self, text, ssm_state, max_new_bytes, cortex_state=None,
        return_cortex_state=False,
    ):
        self.worker_threads.append(threading.current_thread().name)
        self.text_calls.append((text, ssm_state, max_new_bytes, cortex_state))
        result = ("response:" + text, "context", "ssm-next")
        return (*result, "cortex-text-next") if return_cortex_state else result

    def step(
        self, screen, camera, audio, text_context,
        prev_state, prev_prediction, ssm_state, cortex_state=None,
        return_cortex_state=False
    ):
        self.worker_threads.append(threading.current_thread().name)
        self.step_calls.append(
            (screen, camera, audio, text_context, prev_state, prev_prediction, ssm_state)
        )
        result = ("action", "state-next", "prediction-next", "ssm-step-next", 0.75, "TEST_MODE")
        return (*result, "cortex-step-next") if return_cortex_state else result


class FakeExecutor:
    def execute(self, action, skills):
        return f"{action}:{len(skills)}"


class FakePersistence:
    def __init__(self):
        self.calls = []

    def save_all(self, agent, skills, optimizer=None):
        self.calls.append((agent, list(skills), optimizer))


def test_session_reset_clears_only_temporal_fields():
    session = BrainSessionState(session_id="test")
    session.turn_count = 3
    session.ssm_state = "state"
    session.cortex_state = "cortical-state"
    session.reset_temporal_state()
    assert session.turn_count == 3
    assert session.ssm_state is None
    assert session.cortex_state is None
    assert session.session_id == "test"


def test_daemon_serializes_text_and_persists_on_shutdown():
    async def scenario():
        agent = FakeAgent()
        persistence = FakePersistence()
        responses = []
        skills = [{"task": "demo"}]
        daemon = BrainDaemon(
            agent=agent,
            sensors=FakeSensors(),
            executor=FakeExecutor(),
            skill_library=skills,
            persistence=persistence,
            on_response=responses.append,
            idle_interval=10,
        )
        runner = asyncio.create_task(daemon.run(max_cycles=2))
        await daemon.submit_text("hello")
        await daemon.submit_text("world")
        await runner

        assert [call[0] for call in agent.text_calls] == ["hello", "world"]
        assert agent.text_calls[1][1] == "ssm-step-next"
        assert agent.text_calls[0][3] is None
        assert agent.text_calls[1][3] == "cortex-step-next"
        assert daemon.session.cortex_state == "cortex-step-next"
        assert daemon.session.turn_count == 2
        assert daemon.session.previous_sensory_state == "state-next"
        assert persistence.calls == [(agent, skills, None)]
        assert daemon.cycle_count == 2
        assert len(set(agent.worker_threads)) == 1
        assert agent.worker_threads[0].startswith("brain-model")
        assert [item["reply"] for item in responses] == [
            "response:hello", "response:world"
        ]
        assert not daemon.is_running

    asyncio.run(scenario())


def test_daemon_rejects_empty_input_and_invalid_interval():
    with pytest.raises(ValueError, match="idle_interval"):
        BrainDaemon(agent=None, sensors=None, executor=None, idle_interval=0)

    daemon = BrainDaemon(agent=None, sensors=None, executor=None)
    with pytest.raises(ValueError, match="non-empty"):
        asyncio.run(daemon.submit_text("  "))


def test_stop_wakes_daemon_waiting_for_input():
    async def scenario():
        daemon = BrainDaemon(
            agent=FakeAgent(),
            sensors=FakeSensors(),
            executor=FakeExecutor(),
            idle_interval=60,
        )
        runner = asyncio.create_task(daemon.run())
        await asyncio.sleep(0)
        await daemon.stop()
        await asyncio.wait_for(runner, timeout=1)
        assert not daemon.is_running

    asyncio.run(scenario())


def test_daemon_continues_after_a_failed_request_without_partial_state_commit():
    async def scenario():
        agent = FakeAgent()
        original_step = agent.step
        calls = {"count": 0}

        def flaky_step(*args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("temporary cortical failure")
            return original_step(*args, **kwargs)

        agent.step = flaky_step
        responses = []
        daemon = BrainDaemon(
            agent=agent,
            sensors=FakeSensors(),
            executor=FakeExecutor(),
            on_response=responses.append,
            idle_interval=10,
        )
        runner = asyncio.create_task(daemon.run(max_cycles=2))
        await daemon.submit_text("first")
        await daemon.submit_text("second")
        await runner
        assert [item["reply"] for item in responses] == ["response:second"]
        assert agent.text_calls[1][1] is None
        assert agent.text_calls[1][3] is None
        assert daemon.session.ssm_state == "ssm-step-next"
        assert daemon.cycle_count == 2

    asyncio.run(scenario())



def test_daemon_persists_versioned_session_checkpoint_on_shutdown():
    class Store:
        def __init__(self):
            self.calls = []

        def save(self, model, *, session, optimizer=None, metadata=None):
            self.calls.append((model, session, optimizer, metadata))

    async def scenario():
        store = Store()
        session = BrainSessionState(session_id="persistent-session")
        session.turn_count = 4
        daemon = BrainDaemon(
            agent=object(),
            sensors=None,
            executor=object(),
            session=session,
            checkpoint_store=store,
            checkpoint_metadata={"data_mode": "empirical", "dataset_id": "human-connectome"},
        )
        await daemon.run(max_cycles=0)
        assert len(store.calls) == 1
        model, saved_session, optimizer, metadata = store.calls[0]
        assert model is daemon.agent
        assert saved_session is session
        assert optimizer is None
        assert metadata == {"data_mode": "empirical", "dataset_id": "human-connectome"}

    asyncio.run(scenario())
