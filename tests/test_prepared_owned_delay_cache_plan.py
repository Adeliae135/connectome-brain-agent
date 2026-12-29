"""Pure fabricated contracts and static source witnesses; no neural execution."""
import builtins
from dataclasses import dataclass, replace
from pathlib import Path
import unittest
from unittest.mock import patch

from evaluation.prepared_owned_delay_cache_plan import (
    CONFIG_FIELDS, CORE_PREPARED, OLD_CACHE, SOURCE_BLOBS, construct_owned_config,
    git_blob, make_bound_type, verify_ast_witness,
)

ROOT = Path(__file__).resolve().parents[1]
NEW = "evaluation/prepared_owned_delay_cache.py"
EVENTS = []


def read_source(path):
    return (ROOT / path).read_text(encoding="utf-8")


@dataclass(frozen=True)
class FabricatedConfig:
    neurons: object
    connectivity: object
    delay_steps: tuple
    dt_ms: float
    substeps: int = 2
    conductance: object = None
    provenance_fingerprint: str | None = None
    plasticity_parameters: object = None
    excitatory_budget_nS: float | None = None

    def __post_init__(self):
        EVENTS.append(type(self))
        object.__setattr__(self, "delay_steps", tuple(self.delay_steps))

    @property
    def max_delay(self):
        return max(self.delay_steps, default=1)

    def pending_shape(self, batch):
        if 2 * self.max_delay * batch > 16:
            raise ValueError("fabricated cap")
        return (self.max_delay, batch)


def fixture(delays=(1, 4, 2)):
    return FabricatedConfig(["neuron"], {"edges": 3}, delays, .2,
                            conductance={"decay": 3}, plasticity_parameters={"rule": 1})


class TestSingleOwnedPlan(unittest.TestCase):
    def test_bound_type_has_no_constructor(self):
        cfg = fixture()
        EVENTS.clear()
        typ, delays = make_bound_type(cfg, FabricatedConfig, FabricatedConfig.__dict__["max_delay"])
        self.assertEqual(EVENTS, [])
        self.assertIs(typ.__base__, FabricatedConfig)
        self.assertIs(delays, cfg.delay_steps)
        self.assertIsNot(typ, FabricatedConfig)

    def test_one_owned_constructor_and_detached_records(self):
        cfg = fixture()
        graph = {"edges": 3}
        EVENTS.clear()
        typ, delays = make_bound_type(cfg, FabricatedConfig, FabricatedConfig.__dict__["max_delay"])
        owned = construct_owned_config(cfg, graph, typ, delays)
        self.assertEqual(EVENTS, [typ])
        self.assertIs(type(owned), typ)
        self.assertIs(owned.connectivity, graph)
        self.assertIsNot(owned.connectivity, cfg.connectivity)
        self.assertIs(owned.delay_steps, cfg.delay_steps)
        for name in ("neurons", "conductance", "plasticity_parameters"):
            self.assertEqual(getattr(owned, name), getattr(cfg, name))
            self.assertIsNot(getattr(owned, name), getattr(cfg, name))
        # Fabricated old-style wrapper + ordinary replacement takes two calls.
        EVENTS.clear()
        temp = typ(**{n: getattr(cfg, n) for n in CONFIG_FIELDS})
        replaced = replace(temp, connectivity=graph)
        self.assertEqual(EVENTS, [typ, typ])
        self.assertIs(replaced.delay_steps, owned.delay_steps)

    def test_exact_maxima_and_cap(self):
        for ds in ((), (1,), (1, 4, 2), (7, 7)):
            with self.subTest(ds=ds):
                cfg = fixture(ds)
                typ, d = make_bound_type(cfg, FabricatedConfig, FabricatedConfig.__dict__["max_delay"])
                owned = construct_owned_config(cfg, {}, typ, d)
                self.assertEqual(owned.max_delay, max(ds, default=1))
                self.assertEqual(owned.pending_shape(1), cfg.pending_shape(1))
        cfg = fixture((5,))
        typ, d = make_bound_type(cfg, FabricatedConfig, FabricatedConfig.__dict__["max_delay"])
        owned = construct_owned_config(cfg, {}, typ, d)
        with self.assertRaisesRegex(ValueError, "fabricated cap"):
            owned.pending_shape(2)

    def test_tuple_identity_and_descriptor_fallback(self):
        cfg = fixture()
        desc = FabricatedConfig.__dict__["max_delay"]
        typ, d = make_bound_type(cfg, FabricatedConfig, desc)
        owned = construct_owned_config(cfg, {}, typ, d)
        self.assertEqual(owned.max_delay, 4)
        with patch.object(FabricatedConfig, "max_delay", property(lambda obj: desc.fget(obj) + 1)):
            self.assertEqual(owned.max_delay, 5)
        self.assertIs(FabricatedConfig.__dict__["max_delay"], desc)
        new = tuple(list(d))
        self.assertIsNot(new, d)
        scans = []
        original_max = builtins.max
        def spy(*args, **kwargs):
            if len(args) == 1 and args[0] is new:
                scans.append(args[0])
            return original_max(*args, **kwargs)
        with patch("builtins.max", spy):
            self.assertEqual(owned.max_delay, 4)
            self.assertEqual(scans, [])
            object.__setattr__(owned, "delay_steps", new)
            self.assertEqual(owned.max_delay, 4)
            self.assertEqual(scans, [new])
        for changed in ((9, 1), [], ()):
            object.__setattr__(owned, "delay_steps", changed)
            self.assertEqual(owned.max_delay, max(changed, default=1))
        object.__setattr__(owned, "delay_steps", (1, "invalid"))
        with self.assertRaises(TypeError):
            _ = owned.max_delay
        object.__setattr__(owned, "delay_steps", d)
        class Child(typ):
            pass
        descendant = Child(**{n: getattr(owned, n) for n in CONFIG_FIELDS})
        with patch.object(FabricatedConfig, "max_delay", property(lambda obj: desc.fget(obj) + 2)):
            self.assertEqual(descendant.max_delay, 6)

    def test_delay_and_type_refusals(self):
        d = FabricatedConfig.__dict__["max_delay"]
        for bad in ((True,), (0,), (-1,), (1.0,), ("1",), (1,) * 65537, [1]):
            cfg = fixture()
            object.__setattr__(cfg, "delay_steps", bad)
            with self.subTest(bad_type=type(bad).__name__), self.assertRaises(ValueError):
                make_bound_type(cfg, FabricatedConfig, d)
        class Derived(FabricatedConfig):
            pass
        cfg = fixture()
        derived = Derived(**{n: getattr(cfg, n) for n in CONFIG_FIELDS})
        with self.assertRaises(ValueError):
            make_bound_type(derived, FabricatedConfig, d)
        with self.assertRaises(ValueError):
            make_bound_type(cfg, FabricatedConfig, None)

    def test_construct_refuses_changed_binding(self):
        cfg = fixture()
        typ, d = make_bound_type(cfg, FabricatedConfig, FabricatedConfig.__dict__["max_delay"])
        with self.assertRaises(ValueError):
            construct_owned_config(cfg, {}, typ, tuple(list(d)))
        with self.assertRaises(ValueError):
            construct_owned_config(cfg, {}, FabricatedConfig, d)

    def test_exact_source_witness_and_blob_pins(self):
        a, b, c = (read_source(x) for x in (CORE_PREPARED, OLD_CACHE, NEW))
        self.assertEqual(git_blob(a.encode("utf-8")), SOURCE_BLOBS[CORE_PREPARED])
        self.assertEqual(git_blob(b.encode("utf-8")), SOURCE_BLOBS[OLD_CACHE])
        self.assertTrue(verify_ast_witness(a, b, c))
        self.assertEqual(len(SOURCE_BLOBS), 60)
        self.assertEqual(git_blob(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")

    def test_static_witness_refuses_extra_changes(self):
        a, b, c = (read_source(x) for x in (CORE_PREPARED, OLD_CACHE, NEW))
        for before, after in (
            ("self._config = config = construct_owned_config(config, graph, bound_type, delay_tuple)",
             "self._config = config = config"),
            ("self._compiled_projection = None", "self._compiled_projection = False"),
            ("or self._config.connectivity is graph", "or False"),
            ("class SingleOwnedDelayCacheLearningCPU(DelayMaxCacheLearningCPU):",
             "class SingleOwnedDelayCacheLearningCPU(DelayMaxCacheLearningCPU):\n    changed = True"),
        ):
            self.assertIn(before, c)
            with self.subTest(before=before), self.assertRaises(ValueError):
                verify_ast_witness(a, b, c.replace(before, after, 1))


if __name__ == "__main__":
    unittest.main()
