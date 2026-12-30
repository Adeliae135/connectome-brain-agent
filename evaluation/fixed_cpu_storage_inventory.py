"""Opt-in, read-only inventory of named tensor backings for fixed CPU inference.

Tensor storage address ranges are process-virtual bytes, not resident memory.
Use linux_process_memory() separately for process-wide OS-reported values.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
import sys

MAX_SLOTS = 4096
MAX_EDGES = 1_048_576
MAX_NEURONS = 65_536
MAX_GROUPS = 256
MAX_CHECKPOINT_ELEMENTS = 8_388_608
_GRAPH = ("pre_indices", "post_indices", "weights_nS", "is_inhibitory")
_LABEL = re.compile(r"[a-zA-Z][a-zA-Z0-9_.]{0,95}")


def _union_bytes(ranges):
    """Length of the union of half-open addresses; handles overlap and aliases."""
    size = 0
    previous_end = 0
    for start, end in sorted(ranges):
        size += max(0, end - max(start, previous_end))
        previous_end = max(previous_end, end)
    return size


def _summarize_spans(spans):
    """Reduce live named storage spans. Never include addresses in the result."""
    groups = defaultdict(list)
    logical = defaultdict(int)
    counts = defaultdict(int)
    all_ranges = []
    for index, (label, address, nbytes, logical_bytes) in enumerate(spans):
        if index >= MAX_SLOTS:
            raise ValueError("too many tensor slots")
        if type(label) is not str or _LABEL.fullmatch(label) is None:
            raise ValueError("invalid storage label")
        if any(type(x) is not int or x < 0 for x in (address, nbytes, logical_bytes)):
            raise ValueError("invalid storage extent")
        if (nbytes and address == 0) or (logical_bytes and not nbytes):
            raise ValueError("missing nonempty tensor backing")
        counts[label] += 1
        logical[label] += logical_bytes
        if nbytes:
            interval = (address, address + nbytes)
            groups[label].append(interval)
            all_ranges.append(interval)
    by_name = {
        key: {
            "tensor_slots": counts[key],
            "logical_tensor_bytes": logical[key],
            "unique_backing_bytes": _union_bytes(groups[key]),
        }
        for key in sorted(counts)
    }
    unique = _union_bytes(all_ranges)
    return {
        "by_name": by_name,
        "logical_tensor_bytes": sum(logical.values()),
        "unique_named_backing_bytes": unique,
        "cross_name_overlap_bytes": sum(
            value["unique_backing_bytes"] for value in by_name.values()
        ) - unique,
    }


def summarize_named_tensors(named):
    """Inventory real CPU strided tensors; retain all references until addresses are reduced."""
    import torch

    tensors = []
    spans = []
    for label, tensor in named:
        if len(tensors) >= MAX_SLOTS:
            raise ValueError("too many tensor slots")
        if type(tensor) is not torch.Tensor or tensor.device.type != "cpu" or tensor.layout != torch.strided:
            raise ValueError("ordinary strided CPU tensor required")
        tensors.append(tensor)  # prevents allocator address reuse when named is a generator
        storage = tensor.untyped_storage()
        spans.append((label, storage.data_ptr(), storage.nbytes(), tensor.numel() * tensor.element_size()))
    return _summarize_spans(spans)


def _group_slots(groups, outgoing):
    if len(groups) > MAX_GROUPS or len(outgoing) != len(groups):
        raise ValueError("unsupported group inventory")
    for group, csr in zip(groups, outgoing, strict=True):
        # Pinned engine group is a SIX-tuple. Slot 4 is post, NOT weights.
        delay, inhibitory, rows, pre, post, weights = group
        order, ptr = csr
        if type(delay) is not int or type(inhibitory) is not bool:
            raise ValueError("unexpected projection-group schema")
        yield from (
            ("group.row_indices", rows), ("group.pre_indices", pre),
            ("group.post_indices", post), ("group.weights_nS", weights),
            ("csr.order", order), ("csr.ptr", ptr),
        )


def fixed_cpu_inventory(engine, *, checkpoint=None):
    """Measure selected persistent tensor backings, optionally including one live checkpoint.

    No simulation, compilation, checkpoint serialization/deserialization, or file access.
    Guards run before publishing results; temporary validation buffers are not inventoried.
    """
    import torch
    from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
    from core.heterogeneous_adex_circuit import HeterogeneousCircuitState

    if type(engine) is not PreparedFixedCircuit:
        raise ValueError("exact original PreparedFixedCircuit required")
    cfg = engine._config
    graph = cfg.connectivity
    if (engine._projection_mode != "active_csr" or graph.device.type != "cpu"
            or graph.dtype != torch.float32 or cfg.plasticity_parameters is not None
            or any(v is not None for v in (engine._learner, engine._compiled_dynamics,
                                           engine._compiled_projection, engine._compiled_learning))):
        raise ValueError("fixed CPU FP32 eager active_csr profile required")
    if (not 0 <= graph.edge_count <= MAX_EDGES or
            not 1 <= graph.n_pre <= MAX_NEURONS or not 1 <= graph.n_post <= MAX_NEURONS):
        raise ValueError("circuit exceeds diagnostic bounds")
    group_slots = list(_group_slots(engine._groups, engine._outgoing))
    engine._check_static_graph()
    named = [("graph." + k, getattr(graph, k)) for k in _GRAPH]
    named.extend(("guard." + k, t) for k, t in zip(_GRAPH, engine._graph_guard, strict=True))
    named.append(("guard.weight_sign", engine._weight_sign_guard))
    named.extend(group_slots)
    named.extend(("neuron_parameter." + key, t) for key, t in vars(engine._parameters).items())
    named.extend((("decay.excitatory", engine._decay_exc), ("decay.inhibitory", engine._decay_inh)))
    if checkpoint is not None:
        if type(checkpoint) is not HeterogeneousCircuitState or checkpoint.plasticity is not None:
            raise ValueError("ordinary fixed circuit checkpoint required")
        ns = checkpoint.neuron.neuron
        state = (
            ("checkpoint.voltage_mV", ns.voltage_mV),
            ("checkpoint.adaptation_pA", ns.adaptation_pA),
            ("checkpoint.excitatory_nS", checkpoint.synapse.excitatory_nS),
            ("checkpoint.inhibitory_nS", checkpoint.synapse.inhibitory_nS),
            ("checkpoint.pending_excitatory_nS", checkpoint.pending_excitatory_nS),
            ("checkpoint.pending_inhibitory_nS", checkpoint.pending_inhibitory_nS),
        )
        if any(type(t) is not torch.Tensor or t.device.type != "cpu" for _, t in state):
            raise ValueError("ordinary CPU checkpoint tensors required")
        if sum(t.numel() for _, t in state) > MAX_CHECKPOINT_ELEMENTS:
            raise ValueError("checkpoint exceeds diagnostic bounds")
        engine._validate_checkpoint(checkpoint)
        named.extend(state)
    result = summarize_named_tensors(named)
    result.update(profile="fixed_cpu_fp32_eager_active_csr", checkpoint_included=checkpoint is not None)
    return result


def _parse_linux_status(text):
    found = {}
    names = {"VmRSS": "current_process_rss_bytes", "VmHWM": "process_lifetime_peak_rss_bytes"}
    for line in text.splitlines():
        key = line.partition(":")[0]
        if key not in names:
            continue
        match = re.fullmatch(r"(VmRSS|VmHWM):\s*([0-9]+)\s+kB\s*", line)
        if not match or key in found:
            raise ValueError("invalid Linux resident-memory field")
        found[key] = int(match[2]) * 1024
    if set(found) != set(names) or found["VmHWM"] < found["VmRSS"]:
        raise ValueError("missing or inconsistent Linux resident-memory fields")
    return {names[key]: found[key] for key in names}


def linux_process_memory():
    """Read this Linux process's OS-reported RSS/HWM. Never estimate a missing value."""
    if sys.platform != "linux":
        raise RuntimeError("Linux /proc/self/status required")
    # Read bytes, not arbitrary UTF-8 process names; metric keys and values are ASCII.
    with Path("/proc/self/status").open("rb") as f:
        raw = f.read(65537)
    if len(raw) > 65536:
        raise ValueError("oversize Linux status")
    return _parse_linux_status(raw.decode("ascii", errors="replace"))
