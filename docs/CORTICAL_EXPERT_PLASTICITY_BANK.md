# Cortical Expert Plasticity Bank

## Purpose

The cortical local-plasticity adapter updates a shared H01MicroExpert input
weight tensor. A single state object cannot safely represent multiple streams:
each stream has its own temporal history, while all streams act on the same
synapses.

## State ownership

- **Shared model state:** `expert.w_in` is the sole authoritative synaptic
  weight tensor and remains part of the normal model checkpoint.
- **Per-stream learning state:** pre/post traces, eligibility, Hebbian trace,
  and logical step are keyed by a stable stream ID.
- **Before every update:** the bank refreshes the stream state's cached edge
  weights from the current shared expert parameter, preserving that stream's
  traces and eligibility.
- **After every update:** the local rule updates the current shared parameter
  and stores the stream's next temporal state.

This prevents a stream that resumes later from writing an old weight snapshot
over updates made by another stream.

## API

```python
bank = CorticalExpertPlasticityBank(adapter)
bank.initial_state("conversation-1")
result = bank.step(
    "conversation-1",
    pre_spikes,
    post_spikes,
    dt_ms=1.0,
    modulator=third_factor,
)
checkpoint_sections = bank.to_sections()
bank.load_sections(checkpoint_sections)
```

The bank rejects empty/duplicate stream IDs and unknown streams. Checkpoints
carry a format version and engine fingerprint; restored trace dimensions are
checked against the current expert topology.

## Execution contract and limitations

- Updates through one bank instance are serialized.
- This does not coordinate multiple bank instances, processes, or external
  optimizers that mutate the same expert parameter. Do not concurrently update
  the same parameter through gradient optimization and local plasticity.
- The expert weight tensor is not duplicated as authoritative state in each
  stream checkpoint. Restore the model checkpoint first, then restore bank
  traces; the next update synchronizes each stream to the restored weights.
- The current adapter remains single-example per update. Stream IDs represent
  independent temporal histories, not a batched shared-weight update.
- The caller still supplies spike events and the third-factor signal. No
  dopamine, reward, or prediction error is inferred here.
- This is a sequential shared-synapse policy, not a claim that biological
  cortical synapses are updated serially in this exact way.
