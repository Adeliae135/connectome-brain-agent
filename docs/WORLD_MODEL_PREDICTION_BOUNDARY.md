# Live latent prediction-error boundary

## The correctness gap

At the reviewed revision `4cb642b3b854703aeb7c7517910d570d0a85c99f`,
the sensory/action path of `FullConnectomeAGIAgent.step` in
`main_agent.py` evaluates

```python
tot_surp = max(surp, self.world_model.compute_prediction_error(prev_p, fused))
```

before choosing the idle, fast-track or cortical/action path. The previous
prediction is caller/session state: the daemon and lifecycle runtime carry
it to the next step, and runtime checkpoint storage preserves it as a
tensor. The ordinary text-only daemon does not invent sensory embeddings
just to exercise this path.

Previously the world-model method called `F.mse_loss` directly. A stale
`[1, hidden]` prediction could broadcast over a current
`[2, hidden]` observation, or a stale single hidden coordinate could
broadcast across a latent vector. The resulting scalar is not an error
for the same observed transition. Empty and nonfinite comparisons could
also produce a nonfinite scalar; a NaN must not silently disappear when
the caller takes the maximum with the sensory surprise. These are
boundary correctness failures, not evidence about the model's ability
to predict.

## Minimal change

Only `LatentWorldModelAndACC.compute_prediction_error` in the canonical
`core/cognition/world_model.py` is changed (plus the standard-library
`math` import). Require floating tensors with the same exact shape,
device and dtype, and at least one element. Do not broadcast, cast,
reshape, resize, impute values or invent a missing observation. If
either operand is `None`, retain the existing zero-error short
circuit rather than invent a transition or change caller semantics.

For every otherwise valid pair, perform the **same** original
`F.mse_loss(predicted_state, actual_next_state).item()` once. The
metadata checks do not inspect device contents. Check finiteness of the
resulting Python scalar with `math.isfinite`: for the nonempty
floating-point MSE, a nonfinite operand, invalid difference or
overflowing squared error cannot yield a valid finite mean. This
avoids adding a separate tensor scan, reduction or device-to-host
synchronization. Valid values and the existing reduction semantics
are preserved; nonfinite results fail explicitly. This is not a
measured latency or throughput change.

The valid runtime uses ordered latents of matching shape and a common
model dtype/device. The normal single-device FP32 agent still follows
the same path. Mismatched mixed-precision or stale session tensors are
now an error rather than implicitly aligned; callers must supply a
properly matched latent pair. No restriction is added to the shape
rank of already valid nonempty equal-shape comparisons. The method
still produces a Python float, does not train, write state, change
parameter gradients, or alter the caller's tensors.

## Preserved architecture and evidence

The previous canonical world-model source blob is
`65f901569ed2e43c79f02432267da68c6d281d65`. Historical evidence using
that source remains at its immutable recorded revisions. The old
`core.world_model` forwarder remains exact
(`bf8a38c2d1ee6640785e6a8f82546f896a1004b5`): it forwards the module
object to `core.cognition.world_model`, not a second model class.
No neural module name, parameter, state_dict key or checkpoint
schema is changed. The state-free metric does not alter the
transition model, value critic, action sampling, branch selection,
reward, cortical feedback logic, numerical precision or default
runtime.

The existing frozen `main_agent.py` blob
`03d65ad449bf42cf7b891b2607d322bfa0bb6b46` remains unchanged,
including the call above. Neither runtime session/persistence nor
the frozen A/B transfer source and gates are modified. Any future
actual transfer still requires the independently pinned final tree,
observed import closure and resource admission. This change does
not claim that the latent spaces are semantically calibrated or the
world model is trained; that remains a separate Phase 5 milestone.

## Regression

The new CPU tests exercise the actual class method without allocating
an agent or model: exact original MSE for valid float32/float64 and
noncontiguous/vector/scalar cases, missing-pair behavior, rejection
before the numerical function for broadcastable stale shapes, bad
type/dtype/device and empty inputs, explicit nonfinite-result and
finite-input-overflow rejection, unchanged operands/autograd state,
and exact historical/canonical class identity. The meta-device
fixture detects a mismatch without allocating a GPU. No real
sensory input, training, held task, checkpoint deserialization or
benchmark is involved.

Independent review and all six actual CPU Torch tests on the
ordinary three-OS CI are required; no new workflow, native hardware
or source-pin migration. Do not infer accuracy, model generality,
biological behavior or performance from this correctness fix.
