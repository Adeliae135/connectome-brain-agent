import torch

from core.hippocampal_cortical_consolidation import CorticalAssociativeMemoryState
from data.connectome_loader import ConnectomeGraphBuilder
from main_agent import FullConnectomeAGIAgent


def test_language_logits_use_consolidated_cortical_associations(monkeypatch):
    torch.manual_seed(2026)
    monkeypatch.setattr(
        ConnectomeGraphBuilder,
        "build_h01_block_sparse_mask",
        lambda self: torch.eye(32),
    )
    agent = FullConnectomeAGIAgent(
        hidden_dim=32,
        action_dim=4,
        data_mode="synthetic_demo",
    ).eval()
    token_ids = torch.tensor([[ord("A")]], dtype=torch.long)

    # Reproduce the deterministic pre-attention cortical query for this token.
    with torch.no_grad():
        embedded = agent.lang_io.embed_tokens(token_ids)
        sequence, _ = agent.oscillatory_ssm(embedded)
        hidden = sequence[:, 0, :]
        explore, focus, _ = agent.modulator(hidden)
        cortical_query, _ = agent.cortex(
            hidden,
            surprise=0.3,
            focus_gain=focus,
            explore_gain=explore,
            state=agent.cortex.initial_state(
                1, device=hidden.device, dtype=hidden.dtype
            ),
            update_state=False,
            return_state=True,
        )

    memory = CorticalAssociativeMemoryState(
        keys=cortical_query.unsqueeze(0),
        values=torch.full_like(cortical_query.unsqueeze(0), 0.25),
        trace_ids=("trace:language-integration",),
        provenance=("test:agent-language-path",),
    )
    logits = agent.forward_language_logits(
        token_ids,
        cortical_associative_memory_state=memory,
    )

    assert logits.shape[:2] == token_ids.shape
    assert torch.isfinite(logits).all()
    retrieval = agent.cortex.memory_attention.last_retrieval
    assert retrieval is not None
    assert retrieval.accepted.all()
    assert retrieval.trace_ids == (("trace:language-integration",),)
