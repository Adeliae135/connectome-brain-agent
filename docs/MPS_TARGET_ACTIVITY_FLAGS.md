# Exact sparse target-group activity flags (fixed inference)

The existing split-key kernel skips a complete emission step when no neuron
emits, but still examines all relevant incoming keys when any neuron emits.
This experiment adds exact outgoing source-to-(target, delay/polarity group)
CSR and packs eight group bits per target, four targets per atomic word.
The same emitter dispatch marks those bits only for emitted sources; duplicate
edges OR the same bit, making the result order independent. Every gather uses
only earlier emission steps (delay >=1), never same-dispatch marks. The pending
reconstruction reads the completed marks as usual. Earlier-chunk contributions
remain represented by the canonical seed; no new checkpoint state.

Empty groups skip key reads while retaining the original +0 group addition.
Positive groups use the identical stable original order, weights, FP32
arithmetic, spike/analog traces and validity. No approximate reductions.

Untimed independent NumPy OR over the original graph and observed spikes
checks every word, including padded lanes and emissions whose delivery occurs
after the chunk. Matched exact native/dense and restored checkpoint checks,
threshold and five paired timings are mandatory. Count within-chunk original
edges examined; this excludes pending reconstruction and the additional
outgoing marking cost (which is included in actual timing).

Retain all earlier memory reservations and add 128B/edge, 64B/neuron, and five
full flag matrices for the new layout, device/host buffers and independent
validation. Refuse insufficient measured memory. Fixed FP32, 4K/65K, degree
16, 512/256 steps, same regional weight profile and low/high inputs as #494.
All paths opt-in; no change to defaults or biological fidelity claim.
