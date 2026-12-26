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

## Actual free Metal results (PR #496)

macOS 15.8.3 ARM64, three logical CPUs, PyTorch 2.16.0, real MPS.
Both sizes completed all independent exact word, native spike/analog,
checkpoint, threshold and restoration checks, with no memory refusals.

| Neurons | Activity | Baseline logical visits | Target logical visits | Base steps/s | Target steps/s | Faster pairs | Qualified |
|---:|---|---:|---:|---:|---:|---:|---|
| 4,096 | low | 11,075,584 | 399,769 | 15,396.20 | 15,858.23 | 2/5 | no |
| 4,096 | high | 11,075,584 | 7,907,369 | 10,720.55 | 10,084.17 | 0/5 | no |
| 65,536 | low | 186,646,528 | 6,415,434 | 2,536.67 | 2,816.56 | 5/5 | yes |
| 65,536 | high | 228,589,568 | 126,620,865 | 2,426.63 | 2,275.38 | 1/5 | no |

At 65K low activity, within-chunk original edge visits fell 96.56%,
with total measured throughput up 11.03%. These counts are cumulative
visits over 512 steps, not unique synapses. High activity was slower,
so no default or general speed claim. Each 65K condition independently
validated 8,388,608 flag words. Byte-pinned raw reports are archived.
