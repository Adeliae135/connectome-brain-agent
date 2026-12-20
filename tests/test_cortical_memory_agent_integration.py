import torch

from core.hippocampal_cortical_consolidation import (
    CorticalAssociativeMemoryState,
    HippocampalCorticalConsolidator,
)
from main_agent import FullConnectomeAGIAgent


def make_agent(tmp_path):
    config = tmp_path / "tiny-brain.yaml"
    config.write_text(
        "model:\n"
        "  hidden_dim: 32\n"
        "  num_experts: 4\n"
        "  top_k_experts: 1\n"
        "  block_size: 32\n",
        encoding="utf-8",
    )
    return FullConnectomeAGIAgent(
        hidden_dim=32,
        action_dim=4,
        config_path=str(config),
        data_mode="synthetic_demo",
    ).eval()


def make_memory_state():
    base = HippocampalCorticalConsolidator().initial_state(1, 32)
    return CorticalAssociativeMemoryState(
        slow_weights=torch.eye(32).unsqueeze(0),
        consolidation_counts=base.consolidation_counts,
    )


def test_teacher_forced_language_path_supports_memory_and_no_memory(tmp_path):
    torch.manual_seed(17)
    agent = make_agent(tmp_path)
    tokens = torch.tensor([[1, 2, 3, 4]])

    agent.last_memory_attention = None
    without_memory = agent.forward_language_logits(tokens)
    assert without_memory.shape[:2] == tokens.shape
    assert agent.last_memory_attention is None

    with_memory = agent.forward_language_logits(
        tokens, cortical_memory_state=make_memory_state()
    )
    assert with_memory.shape == without_memory.shape
    assert agent.last_memory_attention is not None
    assert agent.last_memory_attention.fused.shape == (1, 32)


def test_autoregressive_text_path_supports_memory_and_no_memory(tmp_path):
    torch.manual_seed(19)
    agent = make_agent(tmp_path)

    agent.last_memory_attention = None
    without_memory = agent.process_text_sequence(
        "remember this", max_new_bytes=2
    )
    assert len(without_memory) == 3
    assert agent.last_memory_attention is None

    with_memory = agent.process_text_sequence(
        "remember this", max_new_bytes=2,
        cortical_memory_state=make_memory_state(),
    )
    assert len(with_memory) == 3
    assert agent.last_memory_attention is not None
    assert agent.last_memory_attention.fused.shape == (1, 32)


def test_agent_action_step_supports_memory_and_no_memory(tmp_path):
    torch.manual_seed(23)
    agent = make_agent(tmp_path)
    sensors = [torch.randn(1, 32) for _ in range(3)]

    agent.last_memory_attention = None
    without_memory = agent.step(*sensors)
    assert len(without_memory) == 6
    assert agent.last_memory_attention is None

    with_memory = agent.step(
        *sensors, cortical_memory_state=make_memory_state()
    )
    assert len(with_memory) == 6
    assert agent.last_memory_attention is not None
    assert agent.last_memory_attention.fused.shape == (1, 32)
