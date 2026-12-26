# Runtime and daemon architecture

## Responsibility boundaries

The runtime is the process-level coordinator. It owns startup/shutdown, serialized
request scheduling, session lifetime, sensor polling cadence, and checkpoint
shutdown. It does not implement neural computation or directly mutate model
weights.

The cognitive model remains in `main_agent.py` and `core/`. Sensor capture
remains behind `perception/`, action translation behind `effectors/`, and
persistence behind `evolution/persistence.py`.

## Current runtime modules

- `runtime/session.py`: explicit temporal state for one conversation, including
  SSM state and previous sensory/prediction states.
- `runtime/daemon.py`: asynchronous queue, serialized model access, idle cycles,
  lifecycle, and checkpoint-on-shutdown.
- `runtime/cli.py`: platform-neutral CLI bootstrap and command loop.
- `chat_daemon.py`: compatibility entry point only.

Run the daemon with:

    python chat_daemon.py

Run a short lifecycle smoke test with:

    python chat_daemon.py --test

For development without verified empirical datasets, explicitly request:

    python chat_daemon.py --data-mode synthetic_demo

Synthetic mode is for development diagnostics only and must not be used for
biological fitting or empirical claims. The default is the data mode configured
in `configs/brain_config.yaml`.

## State and concurrency contract

The daemon uses one queue consumer and serializes calls into the current
stateful model. `BrainSessionState` now owns explicit cortical state as well as
SSM, text context and previous sensory/prediction state. The model is passed this
state explicitly; the old module-global fast-memory/glial/router-fatigue buffer
limitation is no longer the documented design.

This is not evidence of a concurrent multi-session service. Keep the existing
serialized daemon boundary until model mutation, isolation, resource admission
and parallel scheduling are explicitly validated.

CPU-bound or blocking model/sensor calls are dispatched through
`asyncio.to_thread`; model operations are still sequential and are never run
concurrently against the same model instance.

## Deliberately excluded from the daemon core

- Peer checkpoint averaging: no stable neuron/expert identity mapping exists
  between independently evolved instances.
- Automatic web-to-weight imprinting: collected web text is untrusted and no
  independent fact-verification pipeline exists.
- Unsupervised online weight updates: the current runtime has no grounded task
  reward/quality signal.
- Generated-code execution: action executor remains inert/dry-run and never
  executes arbitrary generated Python.

These can return only as separately tested services with explicit provenance,
identity alignment, validation, and safety contracts.
