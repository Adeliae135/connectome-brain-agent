# Cross-platform runtime

The runtime helper in `core/runtime_support/runtime.py` centralizes PyTorch device selection and
portable state-dict checkpoint handling.

## Device selection

```python
from core.runtime import select_device, runtime_info

device = select_device()                 # CUDA -> MPS -> CPU
model = model.to(device)
print(runtime_info(device).to_dict())
```

Explicit device requests fail when the requested accelerator is unavailable.
Use `select_device("cuda", allow_fallback=True)` only when a CPU fallback is
intended; this avoids silently changing the compute backend in experiments.

Device availability does not guarantee that every PyTorch operator is supported
on that backend. Operators requiring CPU fallback must be handled explicitly by
the calling model or data pipeline, with transfers and synchronization tested.

## Portable checkpoints

```python
from core.runtime import save_checkpoint, load_checkpoint

save_checkpoint("checkpoints/model.pt", model, optimizer=optimizer,
                metadata={"experiment": "baseline", "seed": 123})
report = load_checkpoint("checkpoints/model.pt", model, optimizer=optimizer,
                         map_location=device)
```

Checkpoints contain model/optimizer state dictionaries, JSON-only experiment
metadata, and source runtime metadata. Loading uses `weights_only=True` and
`map_location`; do not load untrusted legacy pickle checkpoints. Checkpoint
metadata records the source runtime and does not claim numerical identity across
CUDA, MPS, and CPU. Validate with tolerance-based comparisons.
