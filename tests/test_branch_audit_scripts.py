import ast
import json
import re
from pathlib import Path


def test_branch_audit_and_cleanup_scripts_parse():
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "scripts/audit_all_branches.py",
        "scripts/cleanup_content_identical_branches.py",
    ):
        source = (root / relative).read_text(encoding="utf-8")
        ast.parse(source, filename=relative)


def test_superseded_branch_manifest_pins_exact_heads_and_reasons():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads(
        (root / "docs/branch-audit/verified-superseded-branches.json").read_text(encoding="utf-8")
    )
    entries = manifest["branches"]
    names = [entry["name"] for entry in entries]

    assert manifest["schema_version"] == 1
    assert names
    assert len(names) == len(set(names))
    for entry in entries:
        assert re.fullmatch(r"[0-9a-f]{40}", entry["expected_head_sha"])
        assert entry["reason"].strip()
        assert isinstance(entry["allowed_branch_only_paths"], list)
        assert isinstance(entry["allowed_main_only_paths"], list)
