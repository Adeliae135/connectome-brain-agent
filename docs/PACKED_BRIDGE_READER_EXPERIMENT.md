# Isolated packed read-only bridge lookup

**Preregistered question**: Can a read-only consumer of the bounded #642 synthetic checkpoint keep its existing little-endian bytes instead of the deserialized local and bridge override tuple trees and still report the same FP32 words? Current main: `5ade09d1df37464af1711493b9e304197e818642`, #642 and #649 already merged. No new checkpoint codec, production engine wiring, mutable state, training, biological data, inference performance claim, or #649 benchmark here.

**Experiment before measurement**: fabricate 0-, 2-, 64-, and 256-override single-step frames with half the overrides in each of the two namespaces. For each, checkpoint an ordinary state. Build the ordinary comparator via authoritative restore and the proposed reader from exactly those bytes. Report the exact frame length. On this interpreter, sum `sys.getsizeof` of the two ordinary outer tuple shells and all unique nested pair tuple shells, suppressing duplicated identities. This is a *lower bound on the ordinary Python payload*, omitting integer objects, state wrappers, dictionaries and caches. Charge the reader its entire raw bytes object, slotted wrapper, retained outer checksum and step even if inputs were shared; exclude the manifest which each side receives. Compare that reader subtotal against the conservative lower bound, including the empty/small cases with no savings. No RSS, peak, allocator reservation, or speed measurement. Initial admission still allocates the entire ordinary restore transiently.

**Preservation checks**: exact ordinary bit gather over the full small ID space and mixed, repeated ordered subsets; +0, -0, smallest positive subnormal and unchanged inhibitory weights; both partitions at high IDs; empty/prefix-limited/invalid inputs; changed manifest, step, truncated frame and rehashed forbidden contents still rejected by original admission. Every scientific topology, step and state here is fabricated. An additional dense-small fixture overwrites every permitted excitatory word, preserves all inhibitory bases and compares the exact input frame to an independent byte snapshot after success and refusal. No push or promotion.

## Measured local outcome (CPython 3.12.16, Linux x86_64)

| Changed words (local+bridge) | Frame bytes | Original tuple shells only | Packed charged objects | Shells minus packed |
|---:|---:|---:|---:|---:|
|0|174|40|364|−324|
|2|198|208|388|−180|
|64|942|4,176|1,132|3,044|
|256|3,246|16,464|3,436|13,028|

Only the last two cases establish a positive margin versus even the original tuple-shell lower bound. The negative margins are inconclusive for a comparison to the *entire* original representation. Both readers returned exactly the 322 updated words across the four synthetic cases. Local and bridge namespaces share the manifest on both sides. No assertion of linear improvement beyond this measurement. Rechecking the frame seal on reads scans bounded bytes; this design trades away write support and still pays admission and base-generation costs. Process RSS, peak and latency were not compared. The admission digest detects accidental alteration relative to the retained seal and is not a statement of authenticity or history.

Reproduce from repo root with stock Python:
- `python -B -m unittest discover -s tests -p 'test_packed_bridge_reader.py' -v` (8 new methods).
- `python -B -m unittest discover -s tests -p 'test_procedural_bridge_manifest.py' -v` (10 exact baseline methods).
- `python -B -m scripts.measure_packed_bridge_records`.

The isolated fixture here held only those two test files and an authenticated three-file source closure. All 18 methods passed; there was no full-repository or cross-platform run and no change to the project default. Before integration obtain independent source review, file/pin checks, and ordinary platform CI. Constant Python object sizes depend on interpreter/build; they are evidence rather than cross-platform test constants.
