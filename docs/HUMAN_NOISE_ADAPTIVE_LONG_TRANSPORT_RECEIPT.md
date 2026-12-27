# Independent 19-second adaptive synthetic reference: transport-lost receipt

**Incomplete numerical comparison, not a scientific failure or pass.**
The original one-second adaptive synthetic numerical result remains a
limited positive result. The earlier 19s Euler and localized RK4
negative comparisons remain intact. This new attempt used an entirely
synthetic fixture and no human recording, parameter fitting, runtime
change, original validation-gate change or model promotion.

The new independent fixture was sealed before long-module construction,
2135 bytes SHA256
23e151a02c50a53928755198a277d29e3b38d0f2c4d06627d468cf09d20edd15.
Verify exact fixture bytes before parsing. Generate all 950,000 current
bins in order, updating integer LCG state every bin INCLUDING baseline.
For each half-open nonoverlapping active block, use q=(state>>16)%81-40
and z=min(phase,period-phase), then the exact integer triangular
modulation (4*amplitude*z)//period-amplitude. Absolute current is
base+q*noise_scale+modulation, not the sum with baseline. Outside active
blocks use fixed baseline. Fixed parameters and initial state exactly
as fixture. Command SHA256 over contiguous little-endian int32 pA:
e24579442da9249aa14b9517d9c5f568520da2e7f93c7a9e7f0c58be12071b74;
after conversion to little-endian float64 pA:
dcce227411662f5734a82b2897afd2a26760060d7a852773265f179ff297ff80.

Long module SHA256
a75624fc38c95d6d7df2350222522e9a5e1f4fb37f811ebc6f3239c7f06c51b4.
Constructed separately from exact original short solver blob
cf00c66e87b2a8efec52c0e233a5c1917dad8ca5. Inverse text and AST equality
verified; changes only 19,000-ms horizon, 950,000 samples, 1800-second
and 150M-RHS shared budget, docstring and scope labels. Same DOP853
profiles, native current boundaries, event/root/ambiguity guards and
equal nonzero counts, max ordered time difference <=0.5 ms, full
common voltage RMSE <=0.5 mV. Seven short unit tests passed (0.144s)
before fixture release. No fixture outcomes used for implementation.

One run started at 2026-12-27T19:33:30.865844Z. Candidate completed
210 detected events, 30,546,230 RHS calls, 421.786712942s. The finer
reference began in the same process. The exec transport subsequently
disconnected and session recovery timed out. One authorized same
environment reconnection and status-only check found no surviving
matching original process. No completed finer result or post-run
fixture hash verification remained available. The candidate result
does not establish a comparison. Finer count, timing, voltage, work and
exit status remain unknown; **do not classify the missing comparison
as numerical failure, success or evidence of biological firing**.
No retry, alternate execution, new fixture or budget/tolerance change
was performed. Preserve confirmed partial evidence and explicit
abstention, no candidate adoption or real-source fitting.

For any prospective new attempt, first resolve durable process/result
persistence within authorized workspace and bounded free CPU, retain
the original one-shot record and root-sealed fixture. This record is
not itself a permission to rerun. No later completed run may silently
overwrite this transport-lost evidence or be called fresh independent
qualification if its fixture has been disclosed. The user-facing result
must distinguish infrastructure interruption from numerical convergence.
