"""Opt-in experimental sharing of exactly equal immutable fixed CPU CSR orders."""
from __future__ import annotations

from pathlib import Path
import hashlib
import weakref

# Exact #633 project import closure except the unrelated scaling entry point.
SOURCE_PINS = {
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/__init__.py": "8f135acb6a6300987414104e8924a502d2c62814",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/compiled_dynamics.py": "774eed9b675cbbcfae1340e7fd9af4fa3a21f18d",
    "core/_legacy/compiled_group_projection.py": "609a501d6297c58c92bce46721d0900875865286",
    "core/_legacy/compiled_plasticity.py": "c40f633bda0df0280c4ce575d1282ff77a5a163b",
    "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
    "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976",
    "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
    "core/connectivity/__init__.py": "3a268510c1693681a3b52860a164d145247a2651",
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/dynamics/__init__.py": "8297da51dd6f8746130ca6de017f4f67b759cc3f",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/execution/__init__.py": "6c76687cb0abccfdada099fd921caa1ccd6e152b",
    "core/execution/compiled_dynamics.py": "d20587a3bb804570c445442f1ad84126957c7e9c",
    "core/execution/compiled_group_projection.py": "751b0c602da47b8dc79fa6b073f5611f4b889ea0",
    "core/execution/compiled_plasticity.py": "062a84da928db0c970c1ca035853cfffe3dc1976",
    "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "core/plasticity/__init__.py": "e5be4a0bd3ebfa8dd30cb514f94d3e724a262757",
    "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
    "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
    "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
    "evaluation/__init__.py": "0283fa07b604aa69a6325556912cd9c1351a6526",
    "evaluation/fixed_cpu_storage_inventory.py": "4c5296d11cbfda19066c5764eb42d4608bd0bf4c",
    "evaluation/learning_dynamics.py": "973c47cc080af9ecdba48254c414062305d0462c",
    "evaluation/task_benchmark.py": "b632c49cd2b15d4300268aaa0e1b1eab58ee4249"
}
MAX_NEURONS = 4096
MAX_EDGES = 65536
MAX_GROUPS = 32
MAX_DELAY = 16
MAX_STEPS = 64
MAX_BATCH = 4


def _verify_pins():
    root = Path(__file__).resolve().parents[1]
    for name, expected in SOURCE_PINS.items():
        path = root / name
        if not path.is_file() or path.stat().st_size > 1_000_000:
            raise ValueError("missing or oversized shared CSR source pin: " + name)
        raw = path.read_bytes()
        actual = hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()
        if actual != expected:
            raise ValueError("shared CSR source pin mismatch: " + name)


def _representatives(orders):
    """Stable first exact representative, not a hash-only match."""
    if type(orders) is not tuple or len(orders) > MAX_GROUPS:
        raise ValueError("unsupported order domain")
    seen = {}
    reps = []
    removed_elements = 0
    total = 0
    for i, order in enumerate(orders):
        if type(order) is not tuple or not order:
            raise ValueError("nonempty exact order required")
        n = len(order)
        total += n
        if total > MAX_EDGES or any(type(v) is not int or not 0 <= v < n for v in order):
            raise ValueError("invalid order row domain")
        if len(set(order)) != n:
            raise ValueError("order must be a complete permutation")
        rep = seen.setdefault(order, i)  # tuple equality resolves hash collisions
        reps.append(rep)
        if rep != i:
            removed_elements += n
    return tuple(reps), removed_elements


def _assert_inventory_delta(before, after, removed_bytes):
    """Only within-name CSR order backing may decrease; all other categories invariant."""
    if type(removed_bytes) is not int or removed_bytes <= 0:
        raise ValueError("no positive exact order-sharing candidate")
    wanted = {**before, "by_name": {name: dict(row) for name, row in before["by_name"].items()}}
    wanted["by_name"]["csr.order"]["unique_backing_bytes"] -= removed_bytes
    wanted["unique_named_backing_bytes"] -= removed_bytes
    if min(wanted["by_name"]["csr.order"]["unique_backing_bytes"],
           wanted["unique_named_backing_bytes"]) < 0 or wanted != after:
        raise ValueError("unexpected named-storage/alias difference")


def _tensor_meta(t):
    storage = t.untyped_storage()
    return (storage.data_ptr(), storage.nbytes(), t.storage_offset(), tuple(t.shape),
            tuple(t.stride()), t.dtype, t.device)


def _named_slots(engine):
    from evaluation.fixed_cpu_storage_inventory import _GRAPH, _group_slots
    graph = engine._config.connectivity
    named = [("graph." + k, getattr(graph, k)) for k in _GRAPH]
    named.extend(("guard." + k, t) for k, t in zip(_GRAPH, engine._graph_guard, strict=True))
    named.append(("guard.weight_sign", engine._weight_sign_guard))
    named.extend(_group_slots(engine._groups, engine._outgoing))
    named.extend(("neuron_parameter." + key, t) for key, t in vars(engine._parameters).items())
    named.extend((("decay.excitatory", engine._decay_exc), ("decay.inhibitory", engine._decay_inh)))
    return named


def _exact_array(t, dtype, shape):
    import torch
    if (type(t) is not torch.Tensor or t.device.type != "cpu" or t.layout != torch.strided
            or t.dtype != dtype or tuple(t.shape) != shape or not t.is_contiguous()
            or t.storage_offset() != 0 or t.untyped_storage().nbytes() != t.numel() * t.element_size()):
        raise ValueError("unexpected exact private CSR tensor layout")


def _verify_layout(engine):
    import torch
    from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
    if type(engine) is not PreparedFixedCircuit:
        raise ValueError("exact original fixed engine required")
    cfg = engine._config
    graph = cfg.connectivity
    if (engine._projection_mode != "active_csr" or graph.device.type != "cpu"
            or graph.dtype != torch.float32 or cfg.plasticity_parameters is not None
            or any(v is not None for v in (engine._learner, engine._compiled_dynamics,
                                           engine._compiled_projection, engine._compiled_learning))):
        raise ValueError("only fixed CPU FP32 eager active_csr is supported")
    if (not 1 <= graph.n_pre <= MAX_NEURONS or graph.n_pre != graph.n_post
            or not 0 <= graph.edge_count <= MAX_EDGES or not 1 <= cfg.max_delay <= MAX_DELAY):
        raise ValueError("bounded fixed circuit required")
    engine._check_static_graph()  # original exact snapshots and distinct sign-bit guard unchanged

    # Independently derive all expected group rows from the canonical metadata.
    expected = {}
    flags = graph.is_inhibitory.tolist()
    canonical_pre = graph.pre_indices.tolist()
    canonical_post = graph.post_indices.tolist()
    for row, (delay, flag) in enumerate(zip(cfg.delay_steps, flags, strict=True)):
        expected.setdefault((delay, flag), []).append(row)
    groups = engine._groups
    outgoing = engine._outgoing
    if not len(groups) == len(outgoing) == len(expected) or len(groups) > MAX_GROUPS:
        raise ValueError("unexpected exact group partition")
    for group, pair, (key, expected_rows) in zip(groups, outgoing, sorted(expected.items()), strict=True):
        delay, flag, rows, pre, post, weights = group
        order, ptr = pair
        if type(delay) is not int or type(flag) is not bool or (delay, flag) != key:
            raise ValueError("unexpected group key")
        n = len(expected_rows)
        for field in (rows, pre, post, order):
            _exact_array(field, torch.int64, (n,))
        _exact_array(weights, torch.float32, (n,))
        _exact_array(ptr, torch.int64, (graph.n_pre + 1,))
        expected_pre = [canonical_pre[row] for row in expected_rows]
        expected_post = [canonical_post[row] for row in expected_rows]
        if rows.tolist() != expected_rows or pre.tolist() != expected_pre or post.tolist() != expected_post:
            raise ValueError("group row/endpoints changed")
        w = graph.weights_nS.index_select(0, rows)
        if not torch.equal(weights, w) or not torch.equal(torch.signbit(weights), torch.signbit(w)):
            raise ValueError("group weight/sign changed")
        # Python stable sort/prefix counts, independent of Torch argsort/bincount.
        expected_order = sorted(range(n), key=expected_pre.__getitem__)
        counts = [0] * graph.n_pre
        for source in expected_pre:
            counts[source] += 1
        expected_ptr = [0]
        for count in counts:
            expected_ptr.append(expected_ptr[-1] + count)
        if order.tolist() != expected_order or ptr.tolist() != expected_ptr:
            raise ValueError("CSR order/pointer changed")


def _check_binding_identity(bindings, current, describe):
    if len(current) != len(bindings):
        raise ValueError("shared CSR tensor binding changed")
    for (name, t), (original_name, original, meta) in zip(current, bindings, strict=True):
        if name != original_name or t is not original or describe(t) != meta:
            raise ValueError("shared CSR tensor binding changed")


def _require_disjoint_order_spans(spans, ordered):
    for i in ordered:
        start, stop = spans[i]
        if start >= stop:
            raise ValueError("empty order backing")
        for j, (a, b) in enumerate(spans):
            if i != j and max(a, start) < min(b, stop):
                raise ValueError("original order backing is not independent")


def _check_original_order_ownership(engine):
    # Original order storage must not overlap any other counted array or another order.
    import torch
    slots = _named_slots(engine)
    ordered = [i for i, (name, _) in enumerate(slots) if name == "csr.order"]
    spans = []
    for _, t in slots:
        if type(t) is not torch.Tensor or t.device.type != "cpu" or t.layout != torch.strided:
            raise ValueError("unsupported named backing")
        p, size, *_ = _tensor_meta(t)
        if size and not p:
            raise ValueError("invalid named backing")
        spans.append((p, p + size))
    _require_disjoint_order_spans(spans, ordered)


def _share_orders(engine):
    orders = tuple(order for order, _ in engine._outgoing)
    plan, elements = _representatives(tuple(tuple(order.tolist()) for order in orders))
    if elements == 0:
        raise ValueError("no exactly equal CSR orders; original remains separate")
    removed = tuple(weakref.ref(orders[i]) for i, rep in enumerate(plan) if rep != i)
    engine._outgoing = [(orders[rep], ptr) for rep, (_, ptr) in zip(plan, engine._outgoing, strict=True)]
    # No removed tensor or backing is retained in the returned bookkeeping.
    return plan, elements * 8, removed


class SharedEqualFixedCSROrders:
    """Private opt-in evaluation wrapper; not a replacement for the default engine.

    No caller-held engine mutation. Unsupported/invalid or no-gain cases refuse.
    Full original simulate plus additional exact layout and identity checks at
    both transaction boundaries; concurrent/private mutation unsupported.
    """
    def __init__(self, config):
        _verify_pins()
        import torch
        from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
        from evaluation.fixed_cpu_storage_inventory import fixed_cpu_inventory
        from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
        if type(config) is not HeterogeneousCircuitConfiguration:
            raise ValueError("exact original circuit config required")
        g = config.connectivity
        if (g.device.type != "cpu" or g.dtype != torch.float32 or config.plasticity_parameters is not None
                or not 1 <= g.n_pre == g.n_post <= MAX_NEURONS or not 0 <= g.edge_count <= MAX_EDGES
                or not 1 <= config.max_delay <= MAX_DELAY):
            raise ValueError("unsupported fixed CPU configuration")
        engine = PreparedFixedCircuit(config, projection_mode="active_csr", dynamics_mode="eager")
        _verify_layout(engine)
        _check_original_order_ownership(engine)
        before = fixed_cpu_inventory(engine)
        representatives, removed_bytes, weak = _share_orders(engine)
        if any(ref() is not None for ref in weak):
            raise ValueError("discarded order tensor remains retained")
        _verify_layout(engine)
        after = fixed_cpu_inventory(engine)
        _assert_inventory_delta(before, after, removed_bytes)
        # Keep only references to surviving tensors (same backing), plus descriptors.
        self._engine = engine
        self._bindings = tuple((name, t, _tensor_meta(t)) for name, t in _named_slots(engine))
        self._representatives = representatives
        self._removed_bytes = removed_bytes

    def _validate(self):
        # Verify full graph/layout before publishing any state or inventory.
        _verify_layout(self._engine)
        _check_binding_identity(self._bindings, _named_slots(self._engine), _tensor_meta)

    def simulate(self, current_pA, *, initial_state=None):
        import torch
        if (type(current_pA) is not torch.Tensor or current_pA.ndim != 3
                or not 1 <= current_pA.shape[0] <= MAX_STEPS
                or not 1 <= current_pA.shape[1] <= MAX_BATCH):
            raise ValueError("bounded experimental current required")
        self._validate()
        trace = self._engine.simulate(current_pA, initial_state=initial_state)
        self._validate()
        return trace

    def inventory(self, *, checkpoint=None):
        from evaluation.fixed_cpu_storage_inventory import fixed_cpu_inventory
        self._validate()
        report = fixed_cpu_inventory(self._engine, checkpoint=checkpoint)
        self._validate()
        return report

    @property
    def retained_order_bytes_removed(self):
        # Exact initial inventory check, not process RSS or throughput.
        return self._removed_bytes
