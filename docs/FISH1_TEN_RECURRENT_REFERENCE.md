# Fish1 TEN bounded recurrent reference and prospective AdEx bridge

## Scope and source

This small Phase 1 roadmap step isolates the difference between
**source-verified observed structural recurrence** and a modeled response.
It uses only the previously acquired private Fish1 TEN analysis archive
([paper-data source](https://fish1-release.storage.googleapis.com/paper.html),
[data policy](https://fish1-release.storage.googleapis.com/data_policy.html),
[associated preprint DOI 10.1101/2025.06.10.658982](https://doi.org/10.1101/2025.06.10.658982)).
The original archive, graph and source IDs remain private. The associated
paper's license does not automatically license the source data archive.
No fetch, CAVE refresh, source code execution or cross-archive ID join.

The exact prior #548 positive-pair receipt is replayed as an admission gate,
not a second result on that same cross-check. The strict source graph
contains only positive pairs for which both endpoints had eligible complete
outgoing query rows and source list multiplicity exactly matched the
valid size-table row multiplicity. This does not identify matched individual
synapses, source physiological signs, efficacy, delays or completeness.

## Frozen structural selection

Before selection the protocol and code/test hashes were recorded with the
coordinator. Compute SCCs over the strict graph with an independent
within-component forward/reverse reachability check and condensation DAG
check. Choose the largest nontrivial SCC of 2–64 vertices; ties by sorted
exact source IDs, no graph modification. Retain all observed strict
induced edges. If no such component is available, report the blocker.
The cap is not increased after observing results.

Actual private structural receipt: 720 eligible query vertices, 1,411
strict positive directed pairs and 2,101 list entries. There are 628 SCCs:
624 singleton, three with two vertices, one with 90 vertices. The 90-vertex
component is outside the predeclared 64 cap. The frozen selector chose a
two-vertex reciprocal motif: two positive directed pairs with six source
list entries in total, zero self-edges. The selected motif is not
representative of larger or complete Fish1 circuits.

## Frozen integer model

Only topology is evidence-derived. All dynamics are engineering assumptions:
dimensionless integer threshold 2, modeled current magnitude 2 per edge
regardless of list multiplicity, leak by 1 toward zero, one abstract step
delay and one step refractory after a spike. When refractory, voltage
resets and input does not carry across the blocked step. Run 64 abstract
steps, one threshold pulse separately at each anonymous vertex at step zero,
plus no-pulse control. Evaluate both all-positive and all-negative modeled
signs: actual physiological polarity is unknown and neither scenario is
promoted. Compare independent dense matrix and sparse adjacency projection
with exact full integer voltage, refractory, spike, pending-current state
each step. Serialize at step 32 and verify independent dense and sparse
continuations exactly against uninterrupted simulation, including config
binding and corruption rejection.

Controls: empty/disconnected graph and deterministic acyclic subset
retaining only observed strict edges with increasing anonymous source to
target slot. The acyclic arm removes feedback and is not a matched-edge-count
control. Silent state must remain zero. No time unit/physiology,
learning, cognitive memory or speed benchmark is implied.

## Actual modeled results

The two-node motif under the manufactured all-positive input/current
assumption showed 126 post-initial modeled spikes across the two starts,
two of two returning starts and two of two active at the final abstract
step. Under all-negative modeled signs there were zero post-initial spikes.
The positive feedback-cut acyclic arm showed one post-initial modeled spike,
zero returns and no final activity; disconnected and silent controls
showed no post-initial spikes. Both negative control arms had zero
post-initial spikes.

All six graph/sign combinations completed 1,152 dense/sparse full-state
checks, 36 exact checkpoint roundtrips and 1,152 resumed full-state checks
without mismatch. The ten CPU synthetic tests passed before empirical
selection. This is a demonstration of a **constructed dimensionless
model** applied to source-observed reciprocal structure, not an observation
of real reciprocal neuronal activity, general recurrence, human physiology,
functional integration, or an actual Adelie AdEx engine result.

The precise private receipt includes an anonymous graph digest and control
source-multiplicity subtotal that, for a two-edge motif, could disclose
individual anonymous edge multiplicities. Do not publish the exact receipt,
its private binding digest or per-edge/control-multiplicity data to a public
repository. Keep it and the original files in an authorized private
workspace; only the safe pooled source counts/model results above are
reported here.

## Prospective engine bridge (unexecuted)

The existing runtime accepts the unchanged anonymous selected graph via
`SparseConnectivity`, `HeterogeneousCircuitConfiguration`,
`simulate_heterogeneous_circuit` and `PreparedFixedCircuit` in dense and
active CSR projection modes. The opt-in adaptor re-extracts the graph from
the private verified archive, checks equality with the exact private
reference receipt supplied by digest, and passes each observed pair once in
canonical anonymous order. The source multiplicity remains provenance only.
A single assumed weight 2 nS, synthetic delay 1, CPU float64 default AdEx
parameters, 0.2 ms step, substeps 4, and all-positive/all-negative modeled
signs are used solely as engineering fixtures. A 1e6 pA step-zero impulse
drives each seed in a distinct batch, with an additional silent batch;
64 steps, no learning. This is a separate numerical engine experiment
under different state equations and units, not a comparison with the
integer model's firing counts.

The adaptor requires reference/dense/active CSR trace and final-section
exactness, signed-zero agreement, nonzero correct-polarity delayed current,
no silent batch delivery, nonvacuous pending events at the first split,
and cross-mode section restore at splits 1 and 32. Disconnected arms
also compare to independent AdEx neurons. All gate failures remain visible;
no tolerance or model changes are applied to make a result pass.
Only an unrelated three-node synthetic fixture is supplied for future
normal small CPU CI. No selected source edge list, individual source counts,
private binding or source data is committed.

The existing code paths were read against the pinned main commit
`a815f95eea764206be98bd0edefc26538930a90c`, and the adaptor and fixture
compiled as Python. Torch is absent in the current Dot CPU environment,
so neither the synthetic engine fixture nor actual-source AdEx probe
was executed. No dependency install, external compute or GPU booking
occurred. Actual engine validation on the private graph still requires
a legitimate environment with Torch and the authorized input. A synthetic
CI result alone cannot establish actual-source engine parity.

## Reproduction (private authorized files only)

```sh
python -m unittest discover -s tests -p test_fish1_ten_recurrent_reference.py
python -m scripts.fish1_ten_recurrent_reference \
  --ten /private/source/TEN_analysis.zip \
  --prior-report /private/ten_pair_crosscheck_actual.json > /private/new_reference_receipt.json
```

Keep the output private and preserve its exact bytes. In an already
eligible CPU environment with Torch, after the synthetic fixture passes:

```sh
python -m unittest discover -s tests -p test_fish1_ten_adex_opt_in.py
python -m scripts.fish1_ten_adex_opt_in \
  --ten /private/source/TEN_analysis.zip \
  --prior-report /private/ten_pair_crosscheck_actual.json \
  --private-reference-receipt /private/new_reference_receipt.json \
  --private-reference-sha256 <verified_private_receipt_sha256>
```

The adapter emits only aggregate modeled behavior and parity/restore
counts; no source edge values or binding fingerprints.
No production runtime or default configuration is changed.
