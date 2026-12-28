"""Pure contracts for an isolated immutable-delay maximum cache experiment.

No Torch, circuit execution, timing, allocator measurement, or default change.
"""
from dataclasses import fields, is_dataclass
import hashlib
from pathlib import Path


# These known source file bytes, not the complete transitive import identity,
# are pinned at the reviewed #596 base.
SOURCE_BLOBS = {
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
    "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
    "core/state/brain_state.py": "daad017e904e8d639baf3877da8beafcd471f0e2",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
    "core/_legacy/brain_state.py": "cd0ea154b8d1b777dd41aca8eae3291966ec37a0",
    "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
    "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976",
    "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "core/_legacy/prepared_heterogeneous_circuit.py": "fd9d11aba94fbc426e7a8bc8baf87106072c8cc3",
    "core/execution/compiled_dynamics.py": "d20587a3bb804570c445442f1ad84126957c7e9c",
    "core/execution/compiled_group_projection.py": "751b0c602da47b8dc79fa6b073f5611f4b889ea0",
    "core/execution/compiled_plasticity.py": "062a84da928db0c970c1ca035853cfffe3dc1976",
    "core/_legacy/compiled_dynamics.py": "774eed9b675cbbcfae1340e7fd9af4fa3a21f18d",
    "core/_legacy/compiled_group_projection.py": "609a501d6297c58c92bce46721d0900875865286",
    "core/_legacy/compiled_plasticity.py": "c40f633bda0df0280c4ce575d1282ff77a5a163b"
}

MAX_FIXTURE_NEURONS = 4096
MAX_FIXTURE_EDGES = 65536


def verify_source_pins(root, pins=SOURCE_BLOBS):
    for name, expected in pins.items():
        raw = (Path(root) / name).read_bytes()
        actual = hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()
        if actual != expected:
            raise RuntimeError("delay maximum cache source pin mismatch: " + name)


def delay_scan_plan(edges, fresh_chunks, continuation_chunks):
    """Logical source-level proposal, not timings or physical reads.

    Original pending_shape evaluates max_delay twice; a fresh public chunk
    has two shape calls and a continued one three. These are valid chunks on
    the reviewed eager learned path, not a count of all max calls or learner
    scans, checkpoint encoding, preparation, or failing chunks.
    """
    if (type(edges) is not int or not 0 <= edges <= MAX_FIXTURE_EDGES
            or type(fresh_chunks) is not int or not 0 <= fresh_chunks <= 32
            or type(continuation_chunks) is not int or not 0 <= continuation_chunks <= 32
            or not 1 <= fresh_chunks + continuation_chunks <= 32):
        raise ValueError("outside bounded delay cache analysis")
    requests = 4 * fresh_chunks + 6 * continuation_chunks
    return {
        "edges": edges, "fresh_chunks": fresh_chunks,
        "continuation_chunks": continuation_chunks,
        "original_config_max_requests": requests,
        "original_config_tuple_scans": requests,
        "proposed_config_cache_hits": requests,
        "proposed_config_tuple_scans": 0,
        "original_tuple_entries_visited": requests * edges,
        "physical_memory_traffic_measured": False,
        "runtime_throughput_measured": False,
    }


def _bind_immutable_delay_configuration(config, base_type, original_descriptor):
    """Private prevalidated dataclass wrapper; retain a single tuple identity.

    This helper neither changes the base type nor mutates the supplied
    instance. The original frozen dataclass constructor and its ordinary
    post-init validation still run. The owning prepared engine subsequently
    takes its original detached graph/record copy using dataclasses.replace.
    """
    if type(config) is not base_type or not is_dataclass(base_type):
        raise ValueError("expected exact original delay configuration")
    if type(original_descriptor) is not property:
        raise ValueError("expected original delay maximum property")
    delay_tuple = config.delay_steps
    if type(delay_tuple) is not tuple or any(type(d) is not int or d < 1 for d in delay_tuple):
        raise ValueError("expected immutable positive integer delay tuple")
    if len(delay_tuple) > MAX_FIXTURE_EDGES:
        raise ValueError("outside bounded delay cache fixture")
    data_fields = fields(base_type)
    if any(not f.init for f in data_fields):
        raise ValueError("unsupported original delay configuration fields")
    delay_maximum = max(delay_tuple, default=1)

    class _DelayBoundConfiguration(base_type):
        __slots__ = ()

        @property
        def max_delay(self):
            if (type(self) is _DelayBoundConfiguration
                    and self.delay_steps is delay_tuple
                    and base_type.__dict__.get("max_delay") is original_descriptor):
                return delay_maximum
            # No equality/hash/version shortcut and no stale result on a
            # different tuple (even equal content), malformed replacement,
            # derived subclass or changed base property descriptor.
            return super().max_delay

    wrapper = _DelayBoundConfiguration(**{f.name: getattr(config, f.name) for f in data_fields})
    if wrapper.delay_steps is not delay_tuple:
        raise ValueError("original delay initialization did not preserve tuple identity")
    return wrapper
