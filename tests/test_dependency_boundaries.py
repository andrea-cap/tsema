"""Keep runtime imports and expression execution within declared boundaries."""

import ast
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.requirement("PM-032")
ROOT = Path(__file__).resolve().parents[1]


def test_production_ast_uses_only_declared_dependencies_and_no_dynamic_execution():
    permitted = sys.stdlib_module_names | {"tsema", "numpy", "scipy", "pandas"}
    for path in (ROOT / "src" / "tsema").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec", "compile", "__import__"}, (
                    path
                )
            if isinstance(node, ast.Import):
                assert all(
                    alias.name.split(".")[0] in permitted for alias in node.names
                )
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                assert (node.module or "").split(".")[0] in permitted
