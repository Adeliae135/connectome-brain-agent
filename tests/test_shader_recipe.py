"""Host-only exact-source parity: no imports of Torch or native backends."""
import unittest

from evaluation.shader_recipe import apply_checked_replacements as apply

import ast
from hashlib import sha1, sha256
from pathlib import Path

PINS = {
    "metal_incoming_circuit": "98a533402a0c7cd3409e84edf4b305d32b3ea078",
    "metal_sell_circuit": "d6e688fb84ed881c04f13e1574b4787485c4eb3e",
    "metal_byte_sell_circuit": "eebd75bc86595e71cb027780dea7157c3274b5b5",
    "metal_skip_inactive_sell_circuit": "ab0ecd7b7ee03b5f3646ab4dac6f971fb1054976",
    "metal_single_pass_sell_circuit": "840e21b837bed2270cdd3c83c355404dc92fad60",
    "metal_activity_flag_sell_circuit": "7455330bc71e66d76d7bdbdcbac2e550fc8b6043",
    "metal_group_end_flag_sell_circuit": "f7e66068c006c435a0aeb3c58386a7e1e042adcb",
    "metal_packed_group_end_flag_sell_circuit": "d9f56e8699ed6e653bb113c3e432063ec711d040",
    "metal_bitset_delay_flag_sell_circuit": "25c5e48b4af17a426b4320e8b6b1ae832c7f4e07"
}

def git_blob(raw):
    return sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()

def frozen_module(name, read, imports, assignments, functions, *, group_loop=False):
    raw = read(name)
    # Exact Git bytes, or their uniform CRLF worktree representation if the
    # platform's Git checkout performed only line-ending conversion.
    expected = PINS[name]
    if git_blob(raw) != expected:
        lf = raw.replace(b"\r\n", b"\n")
        if raw != lf.replace(b"\n", b"\r\n") or git_blob(lf) != expected:
            raise AssertionError("frozen shader source changed: " + name)
        raw = lf
    syntax = ast.parse(raw, filename=name)
    body = []
    found = set()
    loops = 0
    for node in syntax.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in assignments:
                body.append(node)
                found.add(key)
        elif isinstance(node, ast.FunctionDef) and node.name in functions:
            body.append(node)
            found.add(node.name)
        elif group_loop and isinstance(node, ast.For):
            body.append(node)
            loops += 1
    if found != set(assignments) | set(functions) or loops != int(group_loop):
        raise AssertionError("frozen shader dependency extraction changed: " + name)
    scope = dict(imports)
    module = ast.Module(body=body, type_ignores=[])
    exec(compile(module, name, "exec"), scope)
    return {key: scope[key] for key in found}

def frozen_builders(read):
    base = frozen_module("metal_incoming_circuit", read, {}, ("METAL_SOURCE",), ())
    sell = frozen_module("metal_sell_circuit", read, base, ("BEGIN", "END", "SELL_ARRIVAL"),
                         ("sell_shader_source",))
    byte = frozen_module("metal_byte_sell_circuit", read, sell, (), ("byte_shader_source",))
    skip = frozen_module("metal_skip_inactive_sell_circuit", read, byte, ("OLD", "NEW"),
                         ("skip_inactive_shader_source",))
    single = frozen_module("metal_single_pass_sell_circuit", read, sell | skip,
                           ("ORIGINAL", "SINGLE_PASS"), ("single_pass_shader_source",))
    activity = frozen_module("metal_activity_flag_sell_circuit", read, single, ("REPLACEMENTS",),
                             ("activity_flag_shader_source",))
    group = frozen_module("metal_group_end_flag_sell_circuit", read, single | activity,
                          ("FLAG_BODY", "GROUP_END_BODY"), ("group_end_flag_shader_source",),
                          group_loop=True)
    packed = frozen_module("metal_packed_group_end_flag_sell_circuit", read, group, ("OLD", "NEW"),
                           ("packed_group_end_flag_shader_source",))
    bitset = frozen_module("metal_bitset_delay_flag_sell_circuit", read, packed, ("REPLACEMENTS",),
                           ("bitset_delay_flag_shader_source",))
    return (
        (single["single_pass_shader_source"](), activity["REPLACEMENTS"],
         activity["activity_flag_shader_source"](), "verified fixed SELL shader activity anchor changed"),
        (packed["packed_group_end_flag_shader_source"](), bitset["REPLACEMENTS"],
         bitset["bitset_delay_flag_shader_source"](), "verified packed emission flag anchor changed"),
    )


ROOT = Path(__file__).resolve().parents[1] / "evaluation"
ACTIVITY_BASE = "e55a3670997429c610edf351bd335d3bd046948975e751ba88e68389dd25f635"
ACTIVITY_RESULT = "c90cf18ea4b17db3c40edb980be91666c1e2f56a106d279b8110ff9290fd16e5"
BITSET_BASE = "065783626d2f97146aa936ec0feb7db9a8d156700de0b7230cca149511a8bba5"
BITSET_RESULT = "9eda2fe5b61b2f65d18b7fa884e2253b2e4548efdb705357739921352db5e904"


def read_source(name):
    return (ROOT / (name + ".py")).read_bytes()


def digest(source):
    return sha256(source.encode("utf-8")).hexdigest()


class FrozenReferenceParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.builders = frozen_builders(read_source)

    def check_reference(self, index, base_sha, output_sha, counts, length):
        base, recipe, expected, diagnostic = self.builders[index]
        self.assertEqual(digest(base), base_sha)
        self.assertEqual(digest(expected), output_sha)
        self.assertEqual(tuple(rule[2] for rule in recipe), counts)
        actual = apply(base, recipe, anchor_error=diagnostic)
        self.assertEqual(actual.encode("utf-8"), expected.encode("utf-8"))
        self.assertEqual(len(actual.encode("utf-8")), length)
        self.assertEqual(digest(actual), output_sha)
        self.assertEqual(digest(base), base_sha)

    def test_activity_source_exact(self):
        self.check_reference(0, ACTIVITY_BASE, ACTIVITY_RESULT, (1, 1, 1, 2, 1, 1), 4762)

    def test_bitset_source_exact(self):
        self.check_reference(1, BITSET_BASE, BITSET_RESULT, (3, 1, 1, 1), 5326)

    def test_legacy_count_mismatch_diagnostics(self):
        for base, recipe, _, diagnostic in self.builders:
            old, _, count = recipe[0]
            self.assertGreaterEqual(count, 1)
            with self.subTest(diagnostic=diagnostic), self.assertRaises(RuntimeError) as cm:
                apply(base + old, recipe, anchor_error=diagnostic)
            self.assertEqual(str(cm.exception), diagnostic)

    def test_frozen_parent_pin_and_checkout_line_endings(self):
        name = "metal_incoming_circuit"
        orig = read_source(name)
        lf = orig.replace(b"\r\n", b"\n")
        def extract(raw):
            return frozen_module(name, lambda _: raw, {}, ("METAL_SOURCE",), ())
        self.assertEqual(extract(lf), extract(lf.replace(b"\n", b"\r\n")))
        with self.assertRaisesRegex(AssertionError, "frozen shader source changed"):
            extract(lf + b"# unexpected source change\n")
        with self.assertRaisesRegex(AssertionError, "frozen shader source changed"):
            extract(lf.replace(b"\n", b"\r\n", 1))


class RecipeContracts(unittest.TestCase):
    def test_intermediate_order_count_and_exact_line_endings(self):
        original = "A B A\r\n  keep\n\t"
        recipe = (("A", "B", 2), ("B", "C", 3))
        result = apply(original, recipe, anchor_error="recipe mismatch")
        self.assertEqual(result, "C C C\r\n  keep\n\t")
        with self.assertRaisesRegex(RuntimeError, "^recipe mismatch$"):
            apply(original, tuple(reversed(recipe)), anchor_error="recipe mismatch")
        self.assertEqual(original, "A B A\r\n  keep\n\t")
        self.assertEqual(apply(original, (), anchor_error="unused"), original)

    def test_late_missing_and_duplicate_anchors_refuse(self):
        original = "AB"
        for second in (("Z", "C", 1), ("B", "C", 1)):
            with self.subTest(second=second), self.assertRaisesRegex(RuntimeError, "^late failure$"):
                apply(original, (("A", "B", 1), second), anchor_error="late failure")
            self.assertEqual(original, "AB")

    def test_literal_nonoverlap_and_deletion(self):
        self.assertEqual(apply("aaaa", (("aa", "", 2),), anchor_error="unused"), "")
        self.assertEqual(apply("aaaa", (("aa", "b", 2),), anchor_error="unused"), "bb")

    def test_invalid_recipe_shape_and_counts_refuse(self):
        for recipe in (
            [("a", "b", 1)], (("a", "b", True),), (("a", "b", 0),),
            (("a", "b", -1),), (("", "x", 1),), (("a", b"b", 1),),
            (("a", "b"),), ("a",), (["a", "b", 1],),
        ):
            with self.subTest(recipe=recipe), self.assertRaises(ValueError):
                apply("a", recipe, anchor_error="unused")
        for source, reason in ((b"a", "unused"), ("a", ""), ("a", None)):
            with self.subTest(source=source, reason=reason), self.assertRaises(ValueError):
                apply(source, (), anchor_error=reason)


if __name__ == "__main__":
    unittest.main()
