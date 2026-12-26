# Non-saturated contextual spike experiment

#502 sidecar checks established faithful extraction of actual output spikes,
but the 8-neuron 200nS afferent /20nS recurrent test saturated. Every neuron
fired at every timestep, so both context depths predicted perfectly and
the experiment cannot establish a contextual benefit. Preserve this
negative result, not only the accuracy.

Predeclare a second engineering workload, not a biological fit:
25nS afferent, 0.5nS recurrent with same ordered ring and delay, excitatory
decay 1ms, dt5ms. High routing threshold with explicit one-feature
mandatory stimulus, leaving existing initial warmup semantics intact.
Alternating shared-cue sequence includes explicit blank steps
(0,1,2,blank,3,1,4,blank). Train 80, freeze for 80, same actual neural spike
output across depth1/2, not labels. No core or default changes. Report
actual diversity, silence and full population firing, confidence coverage
and prediction correctness; informative only if at least three distinct
test patterns and neither total saturation nor total silence. No claimed
advantage if this test fails, no tuning on held-out scores. No data/model
promotion or real brain claim. Real connectome data must be independently
licensed, identified and validated and parameters have explicit provenance.

#503 actual CPU run 51964208581, 6 tests passed, 80/80 train/test,
test6 distinct actual spike patterns,20 silent,0 full-population steps,
identical trajectory between depths, informative true. One-context forced
accuracy 60/80=75%, accepted40/80 coverage50%, all40 correct. Two-context
80/80 forced and accepted coverage100%, all80 correct, frozen counts.
Deliberate repeated learned sequence, not novel cognition performance.
Archive exact raw.
