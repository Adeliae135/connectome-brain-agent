"""Non-numerical regression for the runtime CLI's canonical import route.

Read source statically; exercise the same alias mechanism only with
manufactured modules. Never import the actual agent, Torch, or a checkpoint.
"""
from __future__ import annotations

import ast
import importlib
import importlib.abc
import importlib.util
import pickle
from pathlib import Path
import sys
import unittest


_ROOT = Path(__file__).resolve().parents[1]


def _read(relative):
    return (_ROOT / relative).read_text(encoding="utf-8")


def _alias_tree():
    tree = ast.parse(_read("core/_legacy/runtime.py"))
    expected = ast.parse(
        'from importlib import import_module as _import_module\n'
        'import sys as _sys\n'
        '_sys.modules[__name__] = _import_module("core.runtime_support.runtime")\n'
    )
    # The alias must forward the module itself, not copy exported objects.
    nodes = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    if [ast.dump(node) for node in nodes] != [ast.dump(node) for node in expected.body]:
        raise AssertionError("legacy runtime is no longer an exact module alias")
    return tree


class _FabricatedModuleFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, modules):
        self.modules = modules

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.modules:
            return None
        _, package = self.modules[fullname]
        return importlib.util.spec_from_loader(fullname, self, is_package=package)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        code, _ = self.modules[module.__name__]
        exec(compile(code, "<fabricated-import-route>", "exec"), module.__dict__)


class RuntimeCanonicalImportRouteTests(unittest.TestCase):
    def test_cli_select_device_uses_canonical_definition_and_preserves_alias(self):
        cli = ast.parse(_read("runtime/cli.py"))
        device_imports = [
            node for node in ast.walk(cli)
            if isinstance(node, ast.ImportFrom)
            and any(alias.name == "select_device" for alias in node.names)
        ]
        self.assertEqual(len(device_imports), 1)
        self.assertEqual(device_imports[0].module, "core.runtime_support.runtime")
        self.assertEqual(device_imports[0].level, 0)
        self.assertIsNone(device_imports[0].names[0].asname)
        canonical = ast.parse(_read("core/runtime_support/runtime.py"))
        self.assertTrue(any(isinstance(node, ast.FunctionDef) and node.name == "select_device"
                            for node in canonical.body))
        self.assertTrue(any(isinstance(node, ast.ClassDef) and node.name == "RuntimeInfo"
                            for node in canonical.body))
        _alias_tree()

    def test_fabricated_alias_preserves_module_class_and_pickle_global_identity_both_orders(self):
        # The exact current shim AST is used, changing only its target string
        # to an isolated fabricated namespace. Neither the real core package
        # nor real runtime_support nor the agent is imported in this test.
        for legacy_first in (False, True):
            with self.subTest(legacy_first=legacy_first):
                prefix = "_connectome_cli_import_route_fixture_" + str(int(legacy_first))
                alias = prefix + ".runtime"
                support = prefix + ".runtime_support"
                target = support + ".runtime"
                tree = _alias_tree()
                call = tree.body[-1].value
                self.assertEqual(call.args[0].value, "core.runtime_support.runtime")
                call.args[0] = ast.copy_location(ast.Constant(target), call.args[0])
                modules = {
                    prefix: ("", True),
                    support: ("", True),
                    target: ("class RuntimeInfo: pass\n"
                             "def select_device(): return 'fabricated'\n", False),
                    alias: (tree, False),
                }
                self.assertTrue(all(name not in sys.modules for name in modules))
                finder = _FabricatedModuleFinder(modules)
                sys.meta_path.insert(0, finder)
                try:
                    if legacy_first:
                        old_module = importlib.import_module(alias)
                        canonical_module = importlib.import_module(target)
                    else:
                        canonical_module = importlib.import_module(target)
                        self.assertNotIn(alias, sys.modules)
                        old_module = importlib.import_module(alias)
                    self.assertIs(old_module, canonical_module)
                    self.assertIs(sys.modules[alias], sys.modules[target])
                    self.assertIs(old_module.select_device, canonical_module.select_device)
                    self.assertIs(old_module.RuntimeInfo, canonical_module.RuntimeInfo)
                    self.assertEqual(old_module.RuntimeInfo.__module__, target)
                    # Protocol-0 GLOBAL bytes for a manufactured class only.
                    # No user-supplied pickle or real neural checkpoint.
                    historical_global = ("c" + alias + "\nRuntimeInfo\n.").encode("ascii")
                    self.assertIs(pickle.loads(historical_global), canonical_module.RuntimeInfo)
                finally:
                    sys.meta_path.remove(finder)
                    for name in sorted(modules, key=len, reverse=True):
                        sys.modules.pop(name, None)


if __name__ == "__main__":
    unittest.main()
