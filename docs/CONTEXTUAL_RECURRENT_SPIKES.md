# Contextual prediction of actual recurrent circuit output spikes

#501 validated local conditional-context counts on exact authored sparse
patterns. This opt-in adapter advances the existing recurrent predictive
conductance circuit unchanged, then extracts its **actual output spike**
indices (not its input or predicted output). Each stream owns its context
state. A confirmed silent step uses a reserved symbol outside the neural
population; nonfiring events are not treated as spikes. Unknown or uncertain
predictions remain explicit abstention and produce no error signal. Shape,
index, duplicates, storage/capacity limits, and checkpoint logical step/config
alignment are checked. No state deletion, no implicit persistent writes,
no gating or injected reward; even if the auxiliary predictor is wrong,
the original neural output and plasticity must be identical.

Small CPU evaluation: 8 neurons, 72 training steps then 72 held-out steps
without learned count updates; same recurrent circuit weights/parameters,
same stimulation and observed spike trace for depth1 and depth2.
Report forced prediction accuracy, acceptance coverage, accepted accuracy
and signed residual magnitude; never assume higher-depth wins. Includes
actual circuit-vs-sidecar exact state/trace checks on 2 streams, checkpoint
restore, invalid/silent events, and existing recurrent regression tests.
Not a validated human or animal connectome, nor general inference.
Further work: use spike observations from calibrated/real graph when
available and examine novelty and noisy sequences before any prediction
feedback. Existing sensory predictive control is not replaced.

Final #502 CPU run 51962897188, actual 11 tests passed. Exact sidecar
identity and restore successful. All 144 model output spike patterns were
the complete population (0,1,2,3,4,5,6,7). Both depth1 and depth2
predicted 72/72 held-out, coverage100%; no contextual benefit
demonstrated because the circuit was saturated. Raw pinned evidence.
