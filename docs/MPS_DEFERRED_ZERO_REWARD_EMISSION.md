# Deferred zero-reward emission into the next target integration: host proof

Prospective **source-level experiment only**, based on current main
`a0e2688e7a40660ca139f03486d712e19eb24060`. No wrapper, production
runtime, public profile, numerical contract, default or admission
change. No actual Metal compile, MPS timing, GPU booking or claim.

## Distinct mechanism and frozen scope

At the proven contiguous-budget scalar dictionary, separate native
FP32 competitive profile, integrate and emit both launch one thread
per target. The original winning edge aggregate latch and contiguous
budget are retained. #449 fused *edge learning* into projection
(-49.42%), which serialized work normally parallel over edges; this
experiment never moves edge learning or budget nor changes their
parallelism. It is unrelated to #526 register-bin (below gate),
direct-bool, conditional stores, group-parallel, or the protected
serial split-key/group-end branch. #545/#555 are CPU experiments,
not evidence for native Metal. Prior stage-marker intervals motivate
projection/integration work but are not additive uninstrumented time.

Only a non-final mode1 step (zero-reward skip, no weight update and
no budget dispatch) may postpone its original projection to precisely
the next integration. The helper is mechanically extracted from the
exact original contiguous packed projection kernel, retaining all
ordered FP32 additions, source/row/group and finite/nonnegative
checks, globally-present empty local +0 and bitwise signed-zero
behavior. It uses the same previous-step spike slice and unchanged
emission-time weights. Each target thread is the unique writer of
its own delay-ring cells and current state. The fused helper executes
before the next integration consumes/clears any slot, and before
its post/history update, with unchanged chronological ordering.
Every original edge update still runs after its integration and
can read only spike/history/post/arrival/eligibility and weight
state, never pending conductance rings. At mode1 it never writes
weights. Mode2 and pair mode0 emissions are immediate; final step
of every chunk is immediate irrespective of mode, then the original
finish-post-history dispatch occurs. Transitions in either direction,
consecutive mode1 and mode2, odd split sizes, arbitrary restored
ring offsets, and late E/I delivery are essential cases. No pending
deferred emission may cross a checkpoint or chunk boundary.

Add a separate kernel (existing source prefix byte-identical) using
the identical original integration body, with a prior-emission helper
call before it. Refuse t<=0, out-of-range t or prior mode not1 before
new buffer reads. No global monkeypatch or live wrapper adaptation.
Actual integration would require explicit host dispatch and six static
projection buffer bindings plus the existing modes table, actual
same-source 4K parity/fault tests and an independently observed 65K
matched speed/evidence gate. Existing protected wrappers/qualification
must not be broken to publish it. This local packet only emits shader
source and a pure dispatch plan; it does **not** expose a usable device
circuit.

## Predeclared host validation (no timings)

Pinned original exact shader builder and contiguous budget helper
compose the baseline. Mechanically translate only Metal syntax to
C++17 on Dot CPU, disable FP contraction/fast math. Execute the
same original integration, packed projection, edge update, budget,
and finish functions and added fused integration against independent
chronological dispatch at identical FP32 inputs/state, across small
bounded seeded random and adversarial graphs. Shuffle per-dispatch
target order to expose potential cross-target dependencies. Compare
all actual host analog/spike positions, every final/resumed state
field and all rings by raw bytes after each public-like chunk and
copied-state continuation, including signed zero, nonzero excitatory
and inhibitory currents, weight/eligibility/history changes, duplicate
edges, globally absent groups, zero-degree targets, late ring wrap,
arbitrary initial history and delay offsets. Mid-chunk pending rings
are intentionally not a public boundary. Refuse unsupported schedules,
source drift, malformed projection and invalid prior-mode/t=0 fused
dispatch; both original/candidate must fail on injected invalid data.
No claims about actual Torch checkpoint serialization, concurrency,
Metal compiler, hardware throughput or physical bytes; these require
separate actual validation.

Logical launch reduction equals the count of non-final mode1 steps.
In the existing 512-step/256-chunk synthetic reward schedule, mode2
at global step 5 mod8, 64 rewarded steps; both chunk ends are mode1.
Exactly 446 of 512 emission launch calls could disappear; total
native calls 1602 to 1156 across both chunks (~27.84%). No skipped
neuron updates, edge learning, delay sums, budget checks or final
state validation; actual savings may be smaller or negative because
of shader resources/dispatch binding/CPU overhead. No preflight cap
relaxation; same full trace/state and all old layout guards required.

Frozen proof sizes before execution: original source profiles 4K,
65K and 131K (12-, 16-, 17-bit source fields), four delays and five
intrinsic rows. Each is compiled only as host C++ with 64 neurons
and 80 small graph trajectories (seed 20261227 plus source bits),
including fixed all-mode, alternating/paired/repeated schedules and
random 1–24-step runs, 1–8-step chunks, three group-presence patterns,
independent shuffled dispatch thread order, eight malformed/prior
mode refusals per profile. Exhaust all 9,840 mode strings of lengths
1–8 and the original 512-step reward schedule. All exact outputs,
copied/restored state, nonvacuity and refusal predicates are mandatory.
No timing collected.

## Actual local result (host-equivalent only)

All three local unittest gates passed using g++ 14.2.0 with
`-ffp-contract=off -fno-fast-math`. The exact mechanically translated
shaders (three source bit domains) executed 240 small 64-neuron graph
trials, 889 copied-state chunk boundaries, 3,045 total steps, 194,880
spike positions and 779,520 analog positions. All outputs and every
state/late pending-ring field, including signed bits, matched exactly.
There were 46,707 actual host-computed spikes, nonzero E/I currents,
208 changed-weight trials, 210 changed-eligibility and 240
changed-history trials. All 24 adversarial malformed input/prior
mode refusals passed; 3,192 negative-zero pending positions were
preserved. The 964 fewer calls in the tiny host schedule are a
logical counter, not elapsed performance. The exact 9,840 schedule
proof and 446 logical removals for the original 512-step benchmark
also passed. Raw parsed marker strings and all per-profile counters
are in the companion host receipt; not original raw log bytes.
No time measurement or actual MPS benchmark was made, and the
copied-state host model is not a Torch disk checkpoint test.

## Explicit future integration blocker

The original native wrapper and contiguous-budget extension both
remain byte-identical. A live implementation would need an explicit
opt-in dispatch branch beginning from their reviewed private ABI:

    for t, mode in original_modes:
        if t > 0 and original_modes[t-1] == 1:
            launch integrate_step_with_prior_emit(original_integrate_args,
                    warg, ptr, degree, key, target_ptr, present, mode_table)
        else:
            launch original integrate_step(original_integrate_args)
        if mode != 1 or t == steps - 1:
            launch original emit_project(original_emit_args)
        launch original update_edge(original_edge_args)
        if original_budget_condition:
            launch original apply_budget(original_budget_args)
    launch original finish_post_history(original_finish_args)

This pseudocode is not an implementation; actual dispatch counters
must count submitted launches, compiler/argument binding must be
verified, the original per-chunk guards and memory cap retained, and
actual source/4K fault/restore and matched 65K all-trace/independent
reference/speed gates required. Never mutate global library/cache,
monkeypatch shared classes, weaken the existing pinned-source
contract, or interpret original adjacent-stage marker intervals as
a measured speedup. In particular, do not alter the existing
contiguous-budget wrapper or protected serial split-key qualification
merely to publish this source-only experiment. If those conditions
cannot be met with an independently reviewed isolated integration,
retain this packet only.
