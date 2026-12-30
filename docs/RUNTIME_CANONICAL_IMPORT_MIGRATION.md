# Runtime CLI canonical import migration

**Scope:** one import-only maintenance step. No change to model behavior,
device selection logic, runtime orchestration, checkpoint format, data
access, safety policy or public entry points.

## Exact reviewed base

Reviewed revision: `04f031f04fb4217a517f9eaf9c87995553983d68` (final #641).
At this revision:

| Historical import | Canonical owning module |
|---|---|
| `core.runtime` | `core.runtime_support.runtime` |
| `core.brain_model` | `core.cognition.brain_model` |
| `core.dynamic_circuits` | `core.cognition.dynamic_circuits` |
| `core.world_model` | `core.cognition.world_model` |
| `core.volume_transmission` | `core.cognition.volume_transmission` |
| `core.oscillatory_ssm` | `core.cognition.oscillatory_ssm` |
| `core.tokenizer_io` | `core.cognition.tokenizer_io` |
| `core.basal_ganglia` | `core.cognition.basal_ganglia` |

The top-level `core` package extends only its own package search path
with `core/_legacy`; it does not add those folders to `sys.path`.
Each historical shim forwards the **module object** itself via
`sys.modules[__name__] = import_module(canonical_name)`.
The owning cognition and runtime_support package initializers are
docstring-only. The canonical runtime module directly defines
`RuntimeInfo` and `select_device`.

This change switches `runtime/cli.py` from the historical runtime
shim to the canonical module. It leaves the original compatibility
directory, every alias, all canonical module definitions and
`runtime/__init__.py` exports unchanged. Explicit historical imports
therefore still resolve to the canonical module and its exact class
and function objects. A canonical import need not eagerly populate
an otherwise unused historical alias in the package; consumers
that need the compatibility path should explicitly import it.

Before this change, the CLI blob was
`a3250f072137b220cddfc87672542a280ac4392a`. The unchanged compatibility
shim blob is `8cd774327459746dd9032f74b49da6820da28dd8` and canonical
runtime module blob is `ed8ae793dde641e6ce03a56533def30854a2e746`.
Historical evidence remains tied to its original Git revision.

## Deliberately deferred

The other seven rows are imports still used by `main_agent.py`.
They are not migrated here: that exact source blob
`03d65ad449bf42cf7b891b2607d322bfa0bb6b46` is a selected immutable
source pin of the unexecuted spiking-thalamic transfer registration.
Changing it now would invalidate that candidate's pin rather than
improve its scientific soundness. The nested cognition modules also
have historical imports of their own; this maintenance step does
not claim to eliminate transitive compatibility use.

Preserve the old registrations, source pins, all public historical
import paths, canonical class definitions and checkpoint/pickle
qualified names. If a later migration is wanted, review and freeze
any required source-pin amendment before new outcomes, in a separate
candidate. The disabled transfer's independent exact final-checkout
and actual loader-closure admission is still required; this change
neither admits it nor proves that closure.

## Non-numerical regression boundary

Two stdlib-only tests inspect the actual CLI import and compatibility
shim source statically. The second uses a fabricated import finder
and a fake class/function, redirecting only the shim's canonical
target string into an isolated fixture namespace. In both explicit
import orders, the old and canonical module, function, and class
objects must be identical; a manufactured protocol-0 GLOBAL class
reference must resolve through the historical alias. This is a small
Python import mechanism test, not actual runtime import qualification,
Torch execution, or a real checkpoint/pickle restoration.

No live main agent, biological circuit, sensory input, model
construction, device allocation, training, measurements, arbitrary
checkpoint data or default changes. Normal CI is required before
merging. The runtime and compatibility pins retained here do not
constitute a claim about general import closure.
