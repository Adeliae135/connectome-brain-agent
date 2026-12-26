# Current evidence and brain-region integration plan

Snapshot: 2026-12-26, main at `5bf95195b4cd680a407c0640ffb58584e723eec0` (PR #511). This is a dated evidence index, not a declaration that a research phase is complete. The canonical acceptance criteria remain in [AGI roadmap](AGI_ROADMAP.md). Update the snapshot only from checked source reports, not planned PRs.

## Development status

The engineering foundations of Phases 0–2 and bounded Phase 3 experiments are present. Phase 1 continues in parallel as new region-specific data is required. Phase 2 biological acceptance is not met across human spiking cohorts. Phase 3 local-learning and memory prototypes are not a validated integrated human circuit. Phase 4–8 have software prototypes and evaluation plans, not demonstrated human-like intelligence.

| Evidence | What is established | What remains unestablished |
|---|---|---|
| [H01 unsigned graph](H01_UNSIGNED_PROOF.md) / [soma linkage](H01_SOMA_LINK_PROOF.md) | One pinned human cortical shard: 1,638,507 segmentation IDs, 962,391 directed pairs, 962,656 valid annotations; 1,005 pyramidal/interneuron-labeled participating segments, 549 directed pairs / 557 annotations | Complete cells, complete brain, physiological weights and activity. [Annotation identity audit](H01_ANNOTATION_IDENTITY.md) verified five selected raw/display-code disagreements; no blanket E/I mapping |
| [FlyWire v783](FLYWIRE_SHIU_V783.md) / [scale proof](FLYWIRE_SCALE.md) | Author model: 138,639 completed cells, 15,091,983 signed model pairs, 54,492,922 synapse multiplicity; induced LIF circuits up to 257 neurons/1,940 pairs/16,635 multiplicity, exact dense/sparse traces, 100 undriven spikes vs 0 without recurrence | Predicted signs are not measured physiology; induced hub-centered samples are not full-animal behavior or human cortex |
| [Human Patch-seq calibration](HUMAN_000142_PROSPECTIVE.md) / [holding initialization](HUMAN_HOLDING_INITIALIZATION.md) | Three of five new human cells passed passive comparison; human recordings and strictly validated stimulus-response data exist | No full active criterion pass in two comparable cells; five spike-bearing held-out sweeps in the subsequent initialization study were missed. No model promotion |
| [Allen synaptic physiology](ALLEN_SYNAPTIC_PHYSIOLOGY_SOURCE.md) | 487 human chemical synapse rows, 284 short-term dynamics QC passes, median latency 1.639 ms excitatory / 1.351 ms inhibitory | Descriptive research-only aggregates, not blanket parameter calibration or H01 edge labels; comply with source terms |
| [Human functional activity](HUMAN_FUNCTIONAL_SOURCE_SELECTION.md) | Four working-memory originals, 51 units and 99,451 spike timestamps; within-session local-history predictor improved counts; independent replication improved pooled MAE 2.94% but only one of two sessions met criteria | No replicated general-learning or cognition claim; 20,000 valid partial ECoG positions do not constitute a complete recording |
| [Rat CA1 replay source](HIPPOCAMPAL_REPLAY_SOURCE_SELECTION.md) | Two bounded windows, 23,968 finite signal values; ripple-band projection above time-permuted controls | No identified replay events, behavioral validation, or full-source verification |
| [FlyWire timing transfer](FLYWIRE_TIMING_TRANSFER.md) | Matched held-out coarse vs timing backoff 30/120 vs 39/120 | Accepted predictions 3/6 at 5% coverage; qualification failed, no default promotion |

The registry has 60 top-level entries at this snapshot: 1 connectome-pipeline ingestion, 11 verified acquisition without simulator integration, 47 metadata-registered, 1 catalog with no selected dataset. These are labels, not counts of all acquired files; partial acquisition and verified child evidence can exist under metadata-only parent entries. HCP Young Adult remains metadata-only; no complete human connectome exists in the project.

## Performance evidence (separate workloads)

| Workload and hardware | Actual result | Evidence |
|---|---:|---|
| Synthetic 65,536 neurons / 1,048,576 edges, fixed-weight CUDA on free Tesla T4, low/high activity | 5,950 / 5,402 simulation steps/s | [Heterogeneous profile](HETEROGENEOUS_REALTIME_PROFILE.md), #423 |
| Synthetic 65,536 / 1,048,576 FP32 competitive full learning, T4, 1,024-step horizon | 1,062.686 steps/s | [Heterogeneous profile](HETEROGENEOUS_REALTIME_PROFILE.md), #435 |
| Synthetic 262,144 / 2,097,152 FP32 full learning, M4 Pro Virtual, 2,048 horizon / 1,024 chunk | 1,258.34 steps/s | [MPS optimization](MPS_LEARNING_OPTIMIZATION.md), #476 |
| Actual H01 shard, unsigned graph projection, Linux CPU, 0.1% activity | 42.78 → 5,433.69 projections/s (127×) | [Sparse transport](H01_SPARSE_TRANSPORT.md), #511 |
| Same H01 benchmark, 100% activity | 31.22 → 2.37 projections/s (regression) | #511 |

Different hardware, circuit scale, activity, learning modes and timing scope prevent direct ranking across rows. A graph projection is not a full neural step; a neural step is not an LLM token. No claimed token-generation, human cognitive equivalence, or universal energy advantage. The real-time target is timestep-specific (5,000 steps/s at 0.2 ms); it has been met for certain fixed-weight synthetic workloads only. CUDA 131K long-horizon attempts #437/#479 remain blocked/unmeasured; no paid GPU substitution. Large-scale benchmarks use verified free external or Dot cloud resources; CI uses bounded regression fixtures. Existing default profiles remain unchanged unless qualified.

## Anatomically grounded integration after circuit construction

Phase 3 onward must use explicit evidence-linked regional circuits rather than merely naming generic modules after brain structures. The following are target designs, not current implementations or claims of known human-wide wiring.

| Region / pathway | Candidate empirical constraints (species kept separate) | Planned validation |
|---|---|---|
| Neocortex, especially V1 layers and local interneurons | Mouse MICrONS structure/functional imaging and Allen Cell Types; human H01/ human Patch-seq as separate model | Cell-type and layer-specific dynamics; held-out stimuli; perturbation, recurrence and matched shuffled-topology controls |
| Hippocampus: entorhinal–DG–CA3–CA1 pathways | Rat DANDI 000115 (access/license not verified) and 000629 (bounded partial signals); atlas connectivity and cell physiology to be acquired | Sequence encoding, pattern separation/completion, cue-triggered replay, retention and interference; replay identified against annotated events |
| Thalamus and basal ganglia | Atlas-based connectivity candidates (Allen mouse), DANDI 000009 frontal-thalamocortical activity, 000971 striatal dopamine; HCP macro context | Competing input selection, delayed reward and action gating vs matched ablations; no assumption of one exact human microcircuit |
| Prefrontal/executive and association cortex | Human DANDI 000469 working memory, DANDI 000055 partial ECoG; region identity must be verified per recording; HCP contextual macro network | Persistent activity, distractor resistance, working-memory transfer, calibration and held-out generalization |
| Visual pathway: retina/LGN/V1/higher cortex | MICrONS + Allen Visual Coding (DANDI 000728 registered); retinal and LGN sources to be selected separately | Stimulus response, spatial/temporal coding, screen/camera alignment; compare engineered encoders and source-grounded circuit |
| Auditory pathway: brainstem/MGB/A1/higher cortex | Allen connectivity and DANDI discovery requiring exact auditory recordings and release verification | Sound timing and frequency coding, speech/non-speech distinction, microphone vs loopback alignment |
| Somatosensory pathway: thalamus/S1/S2 | DANDI 000013 active touch, 001687 whisker brainstem (mouse, registered); human source selection pending | Touch response and sensorimotor prediction; do not relabel whisker data as human tactile perception |
| Cross-region and multimodal integration | HCP/Allen Human Brain Atlas contextual evidence; no HCP originals acquired | Explicit atlas mappings, long-range routing, modality absence, temporal binding, recurrent prediction and action feedback |

For each circuit, declare species, area, layer, cell type, source IDs/version, edge direction and sign evidence, delays, parameter units, uncertainty and missingness. Keep measured topology, predicted annotations, cross-source priors and synthetic controls as different evidence categories. No inferred edge or E/I label may masquerade as directly measured. Actual measured and inferred data must remain separable. Preserve source licenses, identifiers, consent and permitted redistribution. The next implementation after graph transport is a bounded recurrent model on verified topology, with explicit unknown signs/weights and appropriate ablations before adding local learning. Integrate plasticity, hippocampal memory, hierarchical prediction and control only after circuit-level gates; scale with matched full-dynamics benchmarks. Then connect sensor inputs, world model and grounded language, and measure same-task accuracy, latency, memory and energy against conventional baselines.

## Gap to human intelligence

Present models simplify cell morphology, dendritic computations, receptor and modulation kinetics, developmental processes and structural plasticity. Human-like generalization, semantic grounding, embodiment, planning, self-monitoring and long-horizon learning cannot be inferred from structural fidelity or throughput. They require independent behavioral evaluations, distribution-shift tests, matched compute/data budgets and cross-region ablations. Never treat an anatomical connection as proof of a functional or cognitive role.
