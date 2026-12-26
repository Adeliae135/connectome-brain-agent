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

## Actual free M4 Pro virtual result (2026-12-26)

[CircleCI pipeline 369](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/369)
completed on Apple M4 Pro (Virtual), six logical CPUs, 28 GiB memory,
PyTorch 2.16.0, macOS 15.3.2, with actual MPS execution and CPU proof.
Source head `16a75a3b5bba345a64d0ab919fdb3b2f0bc762aa`, tree
`3cbf1a6b6c2a40c61733c104eec343fa5c4c622f`, config head
`90c149e4b95a664f4c8c174fd7f500c962fa6b58`, job
`de7c6410-eaea-499f-9241-360da95eeabf`, build 19.

| Chunk schedule | Median steps/s | Tested steps |
| :--- | ---: | ---: |
| 1024 + 1024 + 512 | 1199.641 | 2560 |
| 1280 + 1280 | 1243.405 | 2560 |

Five of five paired trials improved; median throughput +3.648%, paired
median +3.844%. Both paths compared 671,088,640 spike and 2,684,354,560
analog positions against independent references; zero spike mismatches;
exact native final checkpoint and restored continuation passed. Required
19,265,508,752 bytes, actual recommended 20,043,186,176 bytes. Candidate
did **not** reach the minimum 5% gain; keep base selection and public
defaults unchanged. The earlier 1,258.34 steps/s at the 2048-step horizon
remains the highest observed on this circuit; different horizon.

Raw evidence and source manifest are retained under
`evaluation/results/native_metal_ragged_long_dictionary_m4pro_qc.json`
and `evaluation/results/native_metal_ragged_long_dictionary_m4pro_manifest.json`.
The test pins both SHA256 digests and reruns the strict report validator.
