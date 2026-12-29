"""Prospective, evaluation-only single-owned cached-configuration contract.

Pure stdlib. The exact source witness permits one constructor-site change,
not a change to numerical execution, default modes, or original validators.
"""
import ast
from copy import deepcopy
from dataclasses import fields, is_dataclass
import hashlib
from pathlib import Path

SOURCE_COMMIT = "282239e1e8bf2abfe232bead82467dee6f614ac5"
SOURCE_BLOBS = {
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/__init__.py": "8f135acb6a6300987414104e8924a502d2c62814",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/brain_state.py": "cd0ea154b8d1b777dd41aca8eae3291966ec37a0",
    "core/_legacy/compiled_dynamics.py": "774eed9b675cbbcfae1340e7fd9af4fa3a21f18d",
    "core/_legacy/compiled_group_projection.py": "609a501d6297c58c92bce46721d0900875865286",
    "core/_legacy/compiled_plasticity.py": "c40f633bda0df0280c4ce575d1282ff77a5a163b",
    "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
    "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976",
    "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
    "core/_legacy/event_driven_conductance.py": "39083c69d1c43fac2da7ffea4b03de06c08fcab0",
    "core/_legacy/event_driven_runtime.py": "66ea23039ce828317be477a5072314c3b3a34f1f",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/neuron_dynamics.py": "752e7b01f881c04ed00b516e99e15cddfd7f0de2",
    "core/_legacy/prepared_heterogeneous_circuit.py": "fd9d11aba94fbc426e7a8bc8baf87106072c8cc3",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
    "core/connectivity/__init__.py": "3a268510c1693681a3b52860a164d145247a2651",
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/dynamics/__init__.py": "8297da51dd6f8746130ca6de017f4f67b759cc3f",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/dynamics/neuron_dynamics.py": "e9ae3a27b5de4c5f57a67decdbb4dacb05ab030b",
    "core/execution/__init__.py": "6c76687cb0abccfdada099fd921caa1ccd6e152b",
    "core/execution/compiled_dynamics.py": "d20587a3bb804570c445442f1ad84126957c7e9c",
    "core/execution/compiled_group_projection.py": "751b0c602da47b8dc79fa6b073f5611f4b889ea0",
    "core/execution/compiled_plasticity.py": "062a84da928db0c970c1ca035853cfffe3dc1976",
    "core/execution/event_driven_conductance.py": "c0fdfdf641c552062060173bfd12af740253e2e7",
    "core/execution/event_driven_runtime.py": "bb8e6b973d7e245d9459fcaae7f8705d25c157a9",
    "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "core/plasticity/__init__.py": "e5be4a0bd3ebfa8dd30cb514f94d3e724a262757",
    "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
    "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
    "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
    "core/state/__init__.py": "611654d7f130c5a3f7c8e987afeded9958fbedf8",
    "core/state/brain_state.py": "daad017e904e8d639baf3877da8beafcd471f0e2",
    "evaluation/__init__.py": "0283fa07b604aa69a6325556912cd9c1351a6526",
    "evaluation/compact_active_learning_group_plan.py": "7826ad37959d09b542abd2ea24d0442514e8b840",
    "evaluation/compact_active_learning_group_storage.py": "109732214692df2fd969846c2cb6e2a802d17712",
    "evaluation/compact_graph_guard_plan.py": "801f0beae8b50244bf54fd2d84a2bc8e334d0581",
    "evaluation/compact_graph_guard_storage.py": "9cec894afecec2a665cebf1c33641a59f448bc61",
    "evaluation/fused_active_projection_benchmark.py": "94883ddf5702c17d7683a2f129dff5ace3b085ca",
    "evaluation/heterogeneous_circuit_benchmark.py": "13702ea72861458b448cb37d8a41f476b9314a1e",
    "evaluation/heterogeneous_learning_benchmark.py": "fc1a4f0192377a49c6b5b6a6ea555e819ad825e1",
    "evaluation/heterogeneous_learning_scaling.py": "9b91e3439c87873b7d8d6715684f3b5cbb6bfa6c",
    "evaluation/matched_neural_step_benchmark.py": "0e8b3d70e3d5e2e5975c9df6a861beef5cd65ea5",
    "evaluation/compact_cpu_storage_measurement.py": "1fa2a840cc8d5ea9aea930e582a481ef89ea0e46",
    "evaluation/compact_cpu_storage_measurement_plan.py": "1e28dfe515aa0d0938b143e2dd860e4f62eab50d",
    "evaluation/prepared_delay_max_cache.py": "8d5b8e2b49d9f51e27fcd13be30bcce4585639fb",
    "evaluation/prepared_delay_max_cache_plan.py": "6592d7e7c55d7aa5f8ade4b70f9cdd02cf4b1a2e",
    "evaluation/prepared_delay_max_cache_measurement.py": "9ede58231080a13c63afc844c76b1d9ce2088922",
    "evaluation/prepared_delay_max_cache_measurement_plan.py": "82ce5e51dd14689c50c931e81471f471e885c8d6",
    "evaluation/prepared_delay_max_cache_measurement_receipt.py": "85b8dcf268da535821cdfc40d8de19d58b8be588",
    "evaluation/learning_dynamics.py": "973c47cc080af9ecdba48254c414062305d0462c",
    "evaluation/task_benchmark.py": "b632c49cd2b15d4300268aaa0e1b1eab58ee4249"
}
MAX_FIXTURE_NEURONS = 4096
MAX_FIXTURE_EDGES = 65536
CONFIG_FIELDS = ("neurons", "connectivity", "delay_steps", "dt_ms", "substeps",
                 "conductance", "provenance_fingerprint", "plasticity_parameters",
                 "excitatory_budget_nS")
CORE_PREPARED = "core/execution/prepared_heterogeneous_circuit.py"
OLD_CACHE = "evaluation/prepared_delay_max_cache.py"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def git_blob(raw):
    _require(type(raw) is bytes, "source bytes required")
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()


def verify_source_pins(root):
    _require(len(SOURCE_BLOBS) == 60, "unexpected original pin count")
    for name, expected in SOURCE_BLOBS.items():
        if git_blob((Path(root) / name).read_bytes()) != expected:
            raise RuntimeError("single-owned cache source pin mismatch: " + name)


def make_bound_type(config, base_type, original_descriptor):
    """Validate the immutable delay binding without constructing a config."""
    if type(config) is not base_type or not is_dataclass(base_type):
        raise ValueError("expected exact original delay configuration")
    if type(original_descriptor) is not property:
        raise ValueError("expected original delay maximum property")
    delay_tuple = config.delay_steps
    if type(delay_tuple) is not tuple or any(type(d) is not int or d < 1 for d in delay_tuple):
        raise ValueError("expected immutable positive integer delay tuple")
    if len(delay_tuple) > MAX_FIXTURE_EDGES:
        raise ValueError("outside bounded delay cache fixture")
    if any(not f.init for f in fields(base_type)):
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
            return super().max_delay

    return _DelayBoundConfiguration, delay_tuple


def construct_owned_config(config, graph, bound_type, delay_tuple):
    """Construct only the ordinary final detached configuration.

    The graph has already been copied by the unchanged preparation body.
    All normal dataclass post-init validation still runs on this object.
    """
    base = type(config)
    _require(is_dataclass(base) and tuple(f.name for f in fields(base)) == CONFIG_FIELDS
             and all(f.init for f in fields(base)), "original configuration fields changed")
    _require(type(bound_type) is type and bound_type.__base__ is base
             and config.delay_steps is delay_tuple and type(delay_tuple) is tuple,
             "invalid single-owned class or delay binding")
    overrides = {"connectivity": graph, "neurons": deepcopy(config.neurons),
                 "conductance": deepcopy(config.conductance),
                 "plasticity_parameters": deepcopy(config.plasticity_parameters)}
    owned = bound_type(**{f.name: overrides[f.name] if f.name in overrides
                          else getattr(config, f.name) for f in fields(base)})
    _require(type(owned) is bound_type and owned.delay_steps is delay_tuple
             and owned.connectivity is graph, "ordinary owned construction changed binding")
    return owned


def _only(nodes, kind, name):
    matches = [node for node in nodes if isinstance(node, kind) and node.name == name]
    _require(len(matches) == 1, "missing or duplicated AST definition: " + name)
    return matches[0]


def _method(tree, cls, name):
    return _only(_only(tree.body, ast.ClassDef, cls).body, ast.FunctionDef, name)


def _canonical(node):
    return ast.dump(node, include_attributes=False)


def _parse_one(source):
    return ast.parse(source).body[0]


def _replace_statement(body, old_text, new_text):
    old = _canonical(_parse_one(old_text))
    matches = [i for i, statement in enumerate(body) if _canonical(statement) == old]
    _require(len(matches) == 1, "constructor AST anchor is not unique")
    body[matches[0]] = _parse_one(new_text)


def verify_ast_witness(original_source, old_cache_source, new_source):
    """AST equality apart from the explicit construction-site/binding deltas."""
    original = ast.parse(original_source)
    old = ast.parse(old_cache_source)
    new = ast.parse(new_source)
    prepare = _method(original, "PreparedFixedCircuit", "_prepare")
    prepare.name = "_prepare_owned_snapshot"
    expected = _parse_one("def f(self, config, recheck_configuration, projection_mode, dynamics_mode): pass")
    _require(_canonical(prepare.args) == _canonical(expected.args), "original prepare signature changed")
    prepare.args.args.extend((ast.arg(arg="bound_type"), ast.arg(arg="delay_tuple")))
    _replace_statement(
        prepare.body,
        """self._config = config = replace(
            config, connectivity=graph, neurons=deepcopy(config.neurons),
            conductance=deepcopy(config.conductance),
            plasticity_parameters=deepcopy(config.plasticity_parameters))""",
        "self._config = config = construct_owned_config(config, graph, bound_type, delay_tuple)",
    )
    proposal = _only(new.body, ast.FunctionDef, "_prepare_owned_snapshot")
    _require(_canonical(prepare) == _canonical(proposal), "owned preparation body drifted")

    old_method = _method(old, "DelayMaxCacheLearningCPU", "_prepare")
    _replace_statement(
        old_method.body,
        """wrapper = _bind_immutable_delay_configuration(
            config, HeterogeneousCircuitConfiguration, _ORIGINAL_MAX_DELAY)""",
        """bound_type, delay_tuple = make_bound_type(
            config, HeterogeneousCircuitConfiguration, _ORIGINAL_MAX_DELAY)""",
    )
    _replace_statement(
        old_method.body,
        """PreparedFixedCircuit._prepare(
            self, wrapper, recheck_configuration, projection_mode, dynamics_mode)""",
        """_prepare_owned_snapshot(
            self, config, recheck_configuration, projection_mode, dynamics_mode,
            bound_type, delay_tuple)""",
    )
    _replace_statement(
        old_method.body,
        """if (type(self._config) is not type(wrapper)
                or self._config is not self._bound_config
                or self._config.delay_steps is not config.delay_steps
                or self._config.connectivity is graph):
            raise RuntimeError("original preparation did not preserve private delay binding")""",
        """if (type(self._config) is not bound_type
                or self._config is not self._bound_config
                or self._config.delay_steps is not config.delay_steps
                or self._config.connectivity is graph):
            raise RuntimeError("original preparation did not preserve private delay binding")""",
    )
    cls = _only(new.body, ast.ClassDef, "SingleOwnedDelayCacheLearningCPU")
    _require(len(cls.bases) == 1
             and _canonical(cls.bases[0]) == _canonical(ast.Name(id="DelayMaxCacheLearningCPU", ctx=ast.Load()))
             and not cls.keywords and not cls.decorator_list, "new class base drifted")
    _require(len(cls.body) == 2 and isinstance(cls.body[0], ast.Expr)
             and isinstance(cls.body[0].value, ast.Constant)
             and type(cls.body[0].value.value) is str
             and isinstance(cls.body[1], ast.FunctionDef) and cls.body[1].name == "_prepare"
             and _canonical(cls.body[1]) == _canonical(old_method), "candidate preparation restrictions drifted")
    return True
