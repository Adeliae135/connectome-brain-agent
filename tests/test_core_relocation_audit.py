"""A layout-only gate cannot classify model or alias modifications as moves."""
from copy import deepcopy
import hashlib
import unittest

from evaluation.core_relocation_audit import exact_relocation


def identity(content):
    return ("100644", hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest())


class CoreRelocationTest(unittest.TestCase):
    def setUp(self):
        self.old = "core/adaptive_dynamics.py"
        self.new = "core/dynamics/adaptive_dynamics.py"
        self.alias = "core/_legacy/adaptive_dynamics.py"
        self.init = "core/dynamics/__init__.py"
        self.code = b"def step():\n    return 1\n"
        self.content = {
            self.new: self.code,
            self.alias: b'"""Compatibility alias for the historical core.adaptive_dynamics import."""\nfrom importlib import import_module as _import_module\nimport sys as _sys\n\n_sys.modules[__name__] = _import_module("core.dynamics.adaptive_dynamics")\n',
            self.init: b'"""Dynamics."""\n',
        }
        self.baseline = {self.old: identity(self.code), "core/runtime.py": identity(b"pass")}
        self.candidate = {"core/runtime.py": self.baseline["core/runtime.py"],
                          **{path: identity(data) for path, data in self.content.items()}}

    def result(self):
        return exact_relocation(self.baseline, self.candidate, self.content.__getitem__)

    def replace(self, path, data):
        self.content[path] = data
        self.candidate[path] = identity(data)

    def test_exact_move_and_metadata(self):
        self.candidate["docs/CORE_PACKAGE_ORGANIZATION.md"] = identity(b"description")
        result = self.result()
        self.assertTrue(result["exact_relocation"], result)
        self.assertEqual(result["moves"], [{"old": self.old, "new": self.new, "sha": self.baseline[self.old][1]}])

    def test_reject_modified_source(self):
        self.replace(self.new, b"def step():\n    return 2\n")
        self.assertFalse(self.result()["exact_relocation"])

    def test_reject_modified_alias(self):
        self.replace(self.alias, self.content[self.alias] + b"print('side effect')\n")
        self.assertFalse(self.result()["exact_relocation"])

    def test_reject_executable_package_initializer(self):
        self.replace(self.init, b"import torch\n")
        self.assertFalse(self.result()["exact_relocation"])

    def test_reject_unrelated_model_or_benchmark_change(self):
        for path in ("core/runtime.py", "evaluation/heterogeneous_realtime_profile.py"):
            with self.subTest(path=path):
                saved = deepcopy(self.candidate)
                self.replace(path, b"changed")
                self.assertFalse(self.result()["exact_relocation"])
                self.candidate = saved

    def test_reject_no_move(self):
        actual = exact_relocation(self.baseline, self.baseline, self.content.__getitem__)
        self.assertFalse(actual["exact_relocation"])

    def test_empty_legacy_init_move(self):
        self.baseline["core/init.py"] = identity(b"")
        self.candidate["core/_legacy/init.py"] = identity(b"")
        self.assertTrue(self.result()["exact_relocation"])


if __name__ == "__main__":
    unittest.main()
