# Fixed CPU inference: named tensor storage inventory

Use this read-only diagnostic to answer "which prepared tensors own or share backing
bytes?" before discussing an optimization. It targets the existing fixed-weight
FP32 CPU, eager, active-CSR prepared engine. It is not a runtime mode, a speed
benchmark, a cold-page implementation, or a change in checkpoint acceptance.

```python
from evaluation.fixed_cpu_storage_inventory import fixed_cpu_inventory, linux_process_memory

engine_only = fixed_cpu_inventory(engine)
# If the caller already holds a checkpoint from this same circuit:
with_checkpoint = fixed_cpu_inventory(engine, checkpoint=checkpoint)
# Linux only; never substitute storage bytes if this is unavailable:
process = linux_process_memory()
```

## What is counted

- `graph.*`: canonical pre/post indices, FP32 weights, and inhibitory flags.
- `guard.*`: graph snapshots and the distinct weight sign-bit guard. They remain
  resident and unchanged; signed zero is meaningful to the guard.
- `group.*` and `csr.*`: group row, pre and post indices, weights, outgoing
  order, and pointer table. The group is **(delay, inhibitory, rows, pre,
  post, weights)**. Comparing post-index bytes as if they were weight bytes
  misreports an int64 index as an FP32 weight. Do not infer this layout from
  a cached proposal or count one member by a numeric slot alone.
- `neuron_parameter.*` and `decay.*`: cached AdEx parameter vectors and the
  two prepared decay factors.
- Optional `checkpoint.*`: voltage, adaptation, two synaptic conductance arrays,
  and both pending delay rings belonging to one live caller-supplied checkpoint.

For each label, logical bytes sum tensor element count times element width.
Backing bytes instead take the union of half-open process-virtual **whole storage**
ranges for the named CPU tensors. Views can report fewer logical bytes than their
storage; broadcasts can report more. Duplicate views, complete aliases and
partial overlaps between distinct storage wrappers are not charged twice in the
union. A zero-length view can retain nonempty backing. The overall
`unique_named_backing_bytes` is a union across *all* labels, not a sum of the
per-name values; `cross_name_overlap_bytes` is the excess of that sum.
Distinct virtual mappings of the same physical pages are *not* deduplicated.
Addresses are not emitted.

This inventory does not count Python objects, allocator reserves, validation
temporaries, trace tensors, caller-held pre-preparation copies, separate
cold-reader caches, on-disk payloads or the kernel file cache. It is not a lower
bound on physical RAM: virtual storage may be nonresident. Do not infer any RSS
saving by dropping a nominal number of bytes from this table.

## RSS, comparison and integrity

`linux_process_memory()` reads the current process's Linux `/proc/self/status`.
`current_process_rss_bytes` and `process_lifetime_peak_rss_bytes` are kernel
VmRSS and VmHWM values (reported kB times 1024), **not** exact attributable tensor
residency. Peak means since process creation, not since the sample or inference.
Unsupported, missing or malformed measurements raise instead of becoming zeros.
Use separate equivalent processes and report the exact phase and workload for
any subsequent empirical comparison. Keep allocator and I/O context separate;
do not treat these counters as GPU VRAM.

The diagnostic calls the engine's existing full static graph guard and, when
supplied, its normal checkpoint validator. It rejects unsupported engine classes,
modes, dtypes, devices and oversized fixtures; it does not accept unvalidated
foreign checkpoints, simulate anything, serialize checkpoints, alter weights or
remove guards. Bounds: 65,536 pre/post neurons, 1,048,576 edges, 256 projection
groups, 4,096 named tensor slots, and 8,388,608 checkpoint logical elements.
Calling it while another thread mutates the engine or state is unsupported.

The source layout has been reviewed against prepared engine git blob
`8445756e0846bda7d20be29759bc52af1ca4f2ed`; checkpoint configuration/state
`fb3f43d84ffed2abf0539391c293c72ab313eea0`. Cold reader
`ba5a5cd2bcc11960d36457045d60d4f3c539eb5e` is a separate evaluation utility.
This adds no default behavior, learning/offload mechanism, speed, whole-model
memory improvement or scale claim.

Run the new tests only: `python -m unittest discover -s tests -p test_fixed_cpu_storage_inventory.py`.
The alias, boundary, schema and OS-reader tests run without PyTorch. The tiny
three-neuron, five-edge CPU tensor/checkpoint tests require PyTorch; when
unavailable, explicit skips are not evidence that integration passed.
