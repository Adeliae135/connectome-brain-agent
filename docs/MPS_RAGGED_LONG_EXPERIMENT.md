# Matched ragged long-chunk learning experiment

This opt-in diagnostic investigates a longer chunk without changing the
qualified public Metal learning profile. It compares the same 2,560-step
synthetic circuit (262,144 neurons, 2,097,152 edges, average degree 8,
full FP32 competitive learning, scalar edge group 256, exact five-row
intrinsic parameter dictionary) in two temporal schedules:

- base: 1,024 + 1,024 + 512 steps
- candidate: 1,280 + 1,280 steps

Both execute identical logical inputs and signed modulation (160 positive
and 160 negative reward steps). The tail is explicitly checked. One fewer
chunk boundary is a hypothesis, not a measured speed improvement. The
previous measured 1,258.34 steps/s remains a different 2,048-step horizon.

Both variants compare all 671,088,640 spike positions and 2,684,354,560
analog positions against independently advanced 64-step reference tiles
using the existing tolerances and zero spike mismatches; validate restored
continuation and exact final native checkpoint; verify threshold spikes
and five counterbalanced timing samples. No state caps, numeric precision,
learning rules or defaults change. The previous reserve ledger increases
for 1,280-step traces/drive to 19,265,508,752 bytes at 262K; admission
requires live host and Metal recommended memory. No reduced reserves.
The 4K actual Metal regression is functional validation only.

A larger free M4 Pro virtual measurement is required before reporting
throughput. If memory admission or free credit constraints prevent it,
leave the evidence unresolved rather than estimating a speedup.
