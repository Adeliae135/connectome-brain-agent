import ast
from pathlib import Path


def test_branch_audit_and_cleanup_scripts_parse():
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "scripts/audit_all_branches.py",
        "scripts/cleanup_content_identical_branches.py",
    ):
        source = (root / relative).read_text(encoding="utf-8")
        ast.parse(source, filename=relative)
