# Causal prehistory estimator: internal residual hardening

**Synthetic-only revision, prior v1 evidence preserved.** Prior exact
code blob 3bedf4f1428fc2df5dbfab773c7a9ef34de350a4 and tests
b5a946d4cdf5b6b1b33a8df1e265370875aef114; historical receipt
9c2a6243c1e49a6ba17c61426ff2f676b15a1355 unchanged. No raw or
real source read or fit in this packet. Original thresholds,
frozen adaptation formula, prehistory length, controls and causal
no-future restrictions unchanged.

The held-last-window residual and leave-one onset-state spread can
both pass when the first four fitting windows contain inconsistent
membrane balance charges. In particular, with short adaptation time
constant, uncertainty at the beginning of the prehistory can decay
strongly before onset, making leave-one w0 spread look small while
internal model mismatch remains substantial. Therefore add a third
fixed engineering diagnostic: first-four per-window charge residual
RMSE divided by window duration <=5pA, in addition to held-last
absolute residual <=5pA and leave-one onset-state spread<=5pA.
No extra parameter, window reweight, clipping or solver change.
All three thresholds are prospective engineering admission, not
biological thresholds. Inconsistent history abstains.

Actual tests: original seven retained, one additional independent
small synthetic adversarial prehistory with triangular early
voltage discrepancy over first two windows under quiet current,
tau_w=20ms; first-four residual RMSE9.182708705pA,
held-last residual0.303272160pA and leave-one onset spread
0.516330551pA. The two old consistency checks would permit an
estimate, but new internal residual gate correctly returns
abstain_prehistory_balance_or_identifiability without w0.
Eight discoverable tests passed in0.048s on own CPU. No real fit
or modification of previous exact receipt.

For any separately authorized real training-only diagnostic, use
same exact fixed default parameters and frozen passive, original
zero/instantaneous holding controls and causal state estimate.
All locked TRAIN prehistories must qualify; not a selective
complete-case acceptance. No heldout response, no parameter search,
no original validation change, no candidate promotion. No actual
real adapter in this synthetic packet.
