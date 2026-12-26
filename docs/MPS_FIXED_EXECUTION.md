# Explicit fixed-weight Metal profiles

The prepared reference remains the default. Fixed FP32 full-analog inference
can now opt into measured native Metal kernels via
`core.fixed_execution.prepare_fixed_circuit(config, profile=...)`:

* `reference`: unchanged prepared reference.
* `metal-packed`: four-delay packed group ends and exact activity flags.
* `metal-intrinsic`: identical path with an exact intrinsic parameter dictionary.
* `metal-block-palette`: also uses independently exact local weight dictionaries.
* `metal-split-palette`: 3-byte exact split keys (up to 65,536 sources and 256
  local IDs per block). On the matched 65K low-activity experiment, 2,170 to
  2,526 steps/s (+16.4%, all five pairs faster); the high-activity result
  did not satisfy the speed acceptance gate. No automatic selection.

Native paths require an actual MPS device, precise FP32, and their original
verified domain checks. Invalid layouts are rejected, not silently approximated
or silently run on CPU. Full spike/analog output and canonical checkpoints are
retained across profile switches. These are opt-in numerical backends, not
automatic choices or claims of biological performance. Published speed results
are synthetic and hardware-specific; see the respective benchmark reports.
