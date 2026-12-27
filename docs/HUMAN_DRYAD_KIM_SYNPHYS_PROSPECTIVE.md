# Prospective human cortical synaptic-train calibration (Dryad Kim 2023)

Status: **source metadata/preview verified, acquisition deferred, synthetic
contract only**. No original README download bytes, ZIP bytes, human trace,
fit, biological reproduction, or default/model promotion. The signed-in
provider explicitly imposes a new-account download waiting period; no API,
alternate account, alternate endpoint, or repeated request is a workaround.
This is a different endpoint from the locked human single-cell long-square
firing criteria, which are unchanged.

## Exact public source boundary

- [Dryad DOI 10.5061/dryad.jdfn2z3dm](https://datadryad.org/dataset/doi:10.5061/dryad.jdfn2z3dm),
  release July 13, 2023; landing page explicitly labels Public domain
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- Provider lists connectivity_data.zip (file 2410166, displayed 2.01 GB)
  and README.txt (file 2410168, displayed 3.34 KB). These are displayed
  rounded sizes, not exact byte pins/digests.
- Official ZIP preview reports 392 files, 50 shown. The previewed 20 Hz
  subfolder has 25 *_struct_qc.mat and 25 *_amp_results.mat entries,
  displayed original sizes 1.24–3.88 MB and 949 B–1.26 KB respectively.
  The complete inventory, 50 Hz counts and byte hashes remain unknown;
  there is no per-member download control in the preview.
- Official README preview describes human supragranular pyramidal-to-interneuron
  synaptic recordings, 20/50 Hz trains of eight initial and four recovery
  EPSP pulses; combined3 fields pre_cell, post_cell, stim_name,
  stim_pretraces, pulse_start, recovery_interval, pretraces, posttraces, qc;
  processed amplitude fields amp, amp_avg, recovery, recovery_amp and
  classifier PVALB/pv_prob. Source also includes clinical and preparation
  metadata, which this proposal excludes. The README does not establish
  trace/amplitude/time units, dt, sample origin, array orientation, QC
  semantics, unique cell/session grouping, or amplitude-repeat alignment.
- The paper describes target-cell-specific depression/facilitation; this
  is the reported study result, not an Adelie result. See
  [eLife 81863](https://elifesciences.org/articles/81863).

## Reuse and implementation separation

Pinned source: main e557d5db85cfba32d3b80251523dfd964706c077,
tree 0b7bfb7821ffaad3c40171fe741d95492fc48cd4. Existing
data/empirical/allen_synphys/aggregate_database.py implements strict allowlist,
bounded finite scalar QC and minimum-five summaries, but its source is
a separate derived SQLite dataset. Reuse its missing/invalid/median/IQR
principles, not its field units or source identities. Existing
core/execution/event_driven_conductance.py is a first-order conductance
baseline and core/plasticity/synaptic_plasticity.py is pair-STDP; neither
provides measured short-term train dynamics. Do not use long-term STDP as
the recovery model, or change the existing runtime.

Proposed additive data/empirical/dryad_kim_synaptic/contract.py validates
explicitly normalized synthetic fixtures only and rejects every real-origin
convention, including a purported verified_source. It is not a MAT reader.
Its synthetic tests prove shape/QC/units/split/ratio mechanics, not the
provider schema or the existence of presynaptic spikes. The deliberately
flat simulated fixture must never qualify as a successful physiological
trace. No raw file or arbitrary source struct serialization.

## Future actual source admission (separate review before waveforms)

1. After provider allows ordinary downloading, verify exact official file
   ID/version/content length, source digest if published, local SHA256 and
   byte round-trip. ZIP stays private, directory 0700/file 0600. Check
   central directory counts, path traversal, symlink/encryption, duplicated
   names, declared expanded-byte and per-member bounds before any decoding.
   Stream bounded members only; no extractall, no bulk publication.
2. Inspect official MATLAB format, metadata, units, sampling rate/origin,
   orientation, per-repeat/per-event manual QC meaning, recovery timing
   and pre/post/spike/response correspondence before any fit. For v5 MAT,
   use header inspection and explicit top-level variable_names for approved
   numeric fields only. For nested combined3, verify its nested schema
   with a bounded format-appropriate reader before reading values; if
   safe selective access is unavailable, abstain (calling loadmat with
   variable_names alone cannot whitelist nested fields). HDF5/v7.3 needs
   separately reviewed schema/reader. Reject MATLAB object/function/opaque
   payloads or unexpected variables. No guessed units or shape inference.
3. Whitelist only neural signals, pulse times, recovery intervals, manual
   QC and amplitudes needed for the exact endpoint. Optional molecular
   target labels are used only if source-defined and provenance verified.
   Exclude clinical, demographic, donor and other personal fields; retain
   necessary electrode/session identity only as private opaque keyed hashes
   in a prespecified grouping manifest. No names/IDs/raw values in logs.
4. Before outcomes, establish a source-supported presynaptic/group crosswalk.
   Repeats, both frequencies and all pairs sharing a presynaptic cell must
   stay in one split; sessions/shared cells conservatively grouped together.
   If repeated cells span sessions, use their connected components. Unknown
   donor grouping must not be represented as independent donor evidence.
   Require at least 25 defensible groups, stable private keyed hash order,
   60/20/20 group-level split (at least five test and validation groups),
   no re-seeding after QC/outcomes; report aggregate group counts only.
   If source cannot establish groups or each endpoint has fewer than five
   qualified groups, abstain from that transfer claim.
5. Normalized synthetic contract expects (repeat, sample) aligned pre/post
   voltage, explicit V/mV and s/ms units, verified dt <=0.5 ms, zero-based
   pulse time axis with exactly 8 train + 4 recovery events, positive
   documented consecutive recovery intervals, pulse sample alignment,
   finite arrays and explicit per-event Boolean QC. Bounds of 64 repeats,
   2M samples and 16M signal values per pair prevent uncontrolled allocation.
   These are proposed normalization requirements, *not* statements about
   original MAT layout. Unknown/unsupported mapping is a hard stop.
   Confirm actual presynaptic action potentials and stimulus trace timing
   using separately preregistered thresholds and independent QC before
   fitting; not implemented here. Baseline/amplitude extraction windows,
   artifact masking, latency and overlap handling require source-verified
   definition and independent synthetic/real QC before any fitting.
6. Keep signed absolute amplitudes and QC failures; do not impute from
   averages. Ratios conditional on a positive first response only; missing,
   zero/negative-first and rejected repeat counts are reported separately.
   Near-zero positive first responses require a fixed noise floor specified
   from training/source evidence, not tuned on heldout. Real qualification
   requires independently verified raw and processed amplitude correspondence.

## Model and held-out evaluation proposal (not executed)

Use the measured actual inter-event intervals, not nominal frequency alone.
A static ratio baseline predicts 1 for each subsequent event, conditional on
the observed first response. A minimal Tsodyks–Markram-inspired candidate
updates facilitation/utilization and resource availability between events:
u^- = u_prev exp(-delta/tau_fac); u^+ = u^- + U(1-u^-);
R^- = 1-(1-R_prev) exp(-delta/tau_rec);
q = u^+ R^-; R^+ = R^- - q. Initial u=0, R=1; tau_fac=0 resets
carry. Ratio = q/U. Bounds U in [0.01,0.95], tau_rec 5–5000ms,
tau_fac 0–5000ms. These ratios are NOT conductance parameters or neuronal
firing predictions. A separate absolute-amplitude model may use only
training-derived scale and must not imply the initial amplitude was predicted
when it was observed for ratio normalization. Freeze optimization, comparator,
parameter-identifiability gates and readout before source outcomes.

Train-only group-equal fit; validation only selects prespecified complexity.
Test once across locked independent groups, separately for 20/50Hz, induction
pulses 2–8 and recovery 1–4. Report group-equal MAE, repeat dispersion,
absolute-unit metrics only with explicit units, finite/missing counts,
paired group uncertainty, boundary and identifiability failures. Proposed
qualification requires >=10% group-equal MAE benefit vs static for induction
and recovery in each eligible frequency, with five or more groups per
endpoint and uncertainty reported; preserve failures, no post-test retuning
or threshold weakening. This prospective gate is not the unchanged single-
cell long-square/spike-timing gate and cannot establish biological fidelity.

## Synthetic-only verification

Fourteen deterministic unit tests passed via in-memory Python module
compilation and unittest discovery (no original waveforms). Tests cover
20/50Hz and SI conversion parity; unknown units, dt and real-source refusal;
pulse/recovery order, count, frequency, sample and shape mismatch; finite
numeric arrays; explicit manual QC, zero-first abstention, signed EPSP;
unapproved-field poison probes and aggregate-only summary/repr; repeat
group split determinism and minimum group count; synthetic TM depression,
facilitation, recovery and invalid bounds. No fit, source acquisition,
distribution transfer, GPU, runtime or default change.
