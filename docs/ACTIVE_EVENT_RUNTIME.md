# Active-event runtime foundation

## Scope

This milestone adds validity-aware modality masking to the thalamic attention
gate and sparse event projection with a deterministic integer-step queue.

## Sparse execution behavior

ActiveEventProjector builds a CSR-like outgoing-edge index once. Each projection
takes explicit event indices shaped [event, 2] with columns (batch, pre-neuron).
The projection gathers only outgoing edges of supplied events and validates
only the gathered plastic weights; it does not rescan the full edge-weight
tensor on each call. Immutable connectivity is validated once when constructed.
It does not inspect inactive configured edges or allocate dense
[batch, n_post] outputs unless to_dense() is explicitly requested.

Callers should pass event indices directly from a spike-producing kernel.
Converting a dense spike matrix with torch.nonzero scans that matrix and is
only an adapter path, not a fully sparse input path.

## Boundaries

- This is a sparse synaptic routing/delivery foundation, not yet a full
  event-driven neural integrator.
- The recurrent LIF backend still updates every neuron each timestep, and its
  pair-STDP path still uses the existing population-wide implementation.
- The queue models integer-step delays, not continuous-time synaptic delays or
  stochastic vesicle release.
- Variable-length tensor creation and event-count extraction (including the
  active-edge count needed to allocate output tensors) can synchronize
  accelerators. CPU performance does not establish CUDA/MPS speedup.
- Sparse routing wins only at sufficiently low event/outgoing-edge density;
  dense execution remains the reference for correctness and crossover tests.
- The modality mask columns are [screen, camera, audio]. Microphone and
  system-loopback audio must be selected or fused upstream into the audio
  embedding represented by the third column.

## Validation

Tests compare sparse event routing with the dense projector, including
batch-specific plastic weights, empty event sets, and explicit delayed delivery.
Attention tests verify that invalid modalities receive zero weight and cannot
affect the fused embedding.

## Next milestone

Integrate the sparse queue with an event-driven LIF state updater. It must
lazily advance inactive membrane and refractory state without changing the
current discrete-threshold semantics, preserve delayed conductance state, and
match dense reference spikes and final state before performance claims.
