# Neural state isolation

The cortical model no longer stores mutable, stream-specific activity in shared
module buffers. Runtime state is created by the model and owned by the caller.

## State ownership

- `HippocampalMemoryState`: one fast-weight matrix per batch row.
- `AstrocyteState`: one context vector per batch row.
- `RouterState`: one expert-fatigue vector per batch row.
- `CortexState`: groups both hemispheric router states, astrocyte state, and
  hippocampal memory state.
- `BrainSessionState.cortex_state`: owns the state for one daemon session.

State objects provide `clone()` and `detach()`. They are runtime values and
are intentionally not model parameters or entries in `state_dict()`.

## Read/write contract

- Router `route()`, hippocampal `read()`, and astrocyte forward computation are
  read-only.
- Router `update_state()`, hippocampal `update()`, and astrocyte's explicit
  `update_state=True` path return new state objects; they do not mutate the
  input state.
- Surprise modulation in fast-memory writes is clamped to a bounded range.
- Each batch row has independent state. No averaging across rows is performed.
- `HemisphericDualCortex.forward(..., state=..., update_state=True,
  return_state=True)` returns both output and next state.
- Language logits process time steps sequentially rather than flattening
  batch and sequence dimensions together.
- The daemon passes the session's cortical state through text generation and
  subsequent action inference, committing it only after successful inference.

## Limitations

This is an engineering state-isolation contract, not a claim that the modeled
astrocyte, hippocampus, or router dynamics reproduce biological physiology.
Session state is not yet part of the canonical versioned persistence format;
that is the next persistence-stage concern. Training code must explicitly
choose whether to advance fast state, rather than relying on hidden writes.
