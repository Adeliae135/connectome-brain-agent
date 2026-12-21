# Cortical Runtime Local Plasticity

## Scope

This integration connects the existing cortical activity-event bridge, local
synaptic plasticity adapter, and per-stream plasticity bank to the live
HemisphericDualCortex expert execution path.

Local plasticity is opt-in. Calls that do not provide a
CorticalPlasticityRuntime retain the existing forward path and do not mutate
expert synapses. FullConnectomeAGIAgent.step exposes the same optional runtime,
stream IDs, timestep, and modulator arguments and forwards them to the cortex.

## Example

\`\`\`python
import torch

from core.brain_model import HemisphericDualCortex
from core.cortical_activity_events import ThresholdActivitySpikeEncoder
from core.cortical_plasticity_runtime import CorticalPlasticityRuntime

cortex = HemisphericDualCortex(
    hidden_dim=128,
    num_experts=8,
    hcp_adj=hcp_adjacency,
    h01_mask=h01_mask,
).eval()

plasticity = CorticalPlasticityRuntime(
    cortex,
    encoder=ThresholdActivitySpikeEncoder(threshold=0.1),
)

with torch.no_grad():
    output, next_state = cortex(
        hidden_state,
        surprise=0.0,
        focus_gain=focus_gain,
        state=cortex_state,
        return_state=True,
        plasticity_runtime=plasticity,
        plasticity_stream_ids=("conversation-17",),
        plasticity_dt_ms=1.0,
        plasticity_modulator=caller_supplied_signed_third_factor,
    )
\`\`\`

The stream identifier must remain stable for the lifetime of that stream and
must be unique within one input batch. A separate temporal trace is maintained
for every stream and expert. Shared expert weights remain authoritative.

## Learning signal contract

The caller must explicitly provide:
- stable per-example stream identifiers;
- a positive simulation time step in milliseconds;
- a finite signed third-factor signal (or one value per batch row).

The runtime does not infer reward, dopamine, prediction error, salience, or
neuromodulator semantics. A positive signal potentiates eligible synapses and
a negative signal depresses them according to the configured three-factor
rule. The meaning and timing of that signal belong to the upstream system.

## Execution and optimizer separation

Local updates mutate the live expert input-synapse parameter in-place without
autograd. The integrated path therefore requires torch.no_grad(). It rejects
experts with pending gradients, which helps detect an unfinished gradient
optimizer step. Do not schedule a gradient optimizer to update the same expert
parameters while local plasticity is active; clear or complete gradient-based
updates before switching learning modes.

## Checkpointing

The runtime's to_sections() payload stores per-expert, per-stream traces,
encoder threshold, and learning configuration fingerprints. The expert weight
tensors are part of the normal model checkpoint and are not duplicated in this
payload. Serializing the traces does not require entering no-grad mode.

Restore the model checkpoint first, construct a runtime against that restored
cortex with the same encoder and learning configuration, and then call
load_sections() with the runtime payload. Incompatible expert topology or
configuration is rejected rather than silently attaching traces to a different
expert.

The runtime currently binds to the expert module objects present at
construction. Structural replacement or reordering invalidates the binding.
After a structural evolution event, rebuild the runtime and explicitly migrate
only those stream states whose expert topology is known to be compatible.

## Biological interpretation and limitations

ThresholdActivitySpikeEncoder converts analog ANN activity into boolean events.
This is an engineering bridge, not a biological action-potential model.
The integrated update currently targets each H01MicroExpert's input synapses;
it does not locally update output weights, routers, corpus-callosum weights,
or other cortical subsystems.

The caller-provided third factor is not automatically dopamine. The runtime
does not remove gradient-based training from the rest of the model, and it
does not establish that local learning is more biologically accurate or more
computationally efficient. Those claims require separate experiments.
