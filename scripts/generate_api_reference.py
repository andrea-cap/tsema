"""Generate the public API reference from ASTs without importing the library."""

from __future__ import annotations

import ast
import copy
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/tsema"


# Navigation follows user tasks; implementation headings and object anchors stay stable.
TOPICS = (
    (
        "Time series, dates and data exchange",
        ("time", "series", "dataset", "operations", "pandas", "persistence.csv"),
    ),
    (
        "Model specification and files",
        (
            "application",
            "model",
            "expressions",
            "transforms",
            "analysis",
            "evaluation",
            "expression_parser",
            "equation_text",
            "persistence.specification",
            "persistence.models",
        ),
    ),
    (
        "Parameter estimation",
        ("estimation", "joint_estimation", "nonlinear_estimation"),
    ),
    (
        "Diagnostics, inference and fit summaries",
        ("diagnostics", "iv_diagnostics", "inference", "reporting"),
    ),
    ("Simulation and continuation", ("simulation", "continuation")),
    ("Forecast evaluation and input checks", ("backtesting", "validation")),
    (
        "Scenarios, simulation uncertainty and resampling",
        ("experiments", "sampling", "bootstrap", "tables"),
    ),
    (
        "Sensitivities, targets and policy",
        (
            "sensitivity",
            "parameter_sensitivity",
            "directional",
            "interventions",
            "optimization",
        ),
    ),
    ("Numerical test results and exceptions", ("numerics", "errors")),
)


def topic_index(modules: dict[str, str]) -> list[str]:
    """List every public object once by user task without changing its anchor."""
    assigned = [module for _, group in TOPICS for module in group]
    if len(assigned) != len(set(assigned)) or set(modules.values()) - set(assigned):
        raise ValueError("API topic groups must cover every public module exactly once")
    lines = ["## API by topic", "", "| Topic | Public objects |", "|---|---|"]
    for topic, group in TOPICS:
        names = sorted(name for name, module in modules.items() if module in group)
        if names:
            entries = ", ".join(f"[{name}](#{name.lower()})" for name in names)
            lines.append(f"| {topic} | {entries} |")
    return [*lines, ""]


def literal_assignment(tree: ast.Module, name: str) -> object:
    """Read one static registry value; arbitrary source is never evaluated."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"missing registry: {name}")


def signature(
    node: ast.FunctionDef | ast.AsyncFunctionDef, *, method: bool = False
) -> str:
    """Print source annotations/defaults; omit an instance/class receiver."""
    args = copy.deepcopy(node.args)
    if method and args.args and args.args[0].arg in {"self", "cls"}:
        args.args.pop(0)
    result = f"{node.name}({ast.unparse(args)})"
    if node.returns:
        result += f" -> {ast.unparse(node.returns)}"
    return result


def render_docstring(text: str) -> str:
    """Render NumPy sections as readable Markdown without extra dependencies."""
    parts = re.split(r"(?m)^([A-Za-z][A-Za-z ]+)\n-{3,}\n", text)
    output = [parts[0].strip()]
    for index in range(1, len(parts), 2):
        heading, body = parts[index], parts[index + 1].strip()
        output += ["", f"**{heading}**", ""]
        if heading == "Examples":
            output += ["```pycon", body, "```"]
        elif heading in {
            "Parameters",
            "Other Parameters",
            "Attributes",
            "Returns",
            "Raises",
            "Yields",
            "See Also",
        }:
            for line in body.splitlines():
                if line and not line[0].isspace():
                    name, separator, type_ = line.partition(" : ")
                    entry = f"**`{name}`**" + (f" ({type_})" if separator else "")
                    output += ["", f"- {entry}"]
                elif line.strip():
                    output.append("  " + line.strip())
        else:
            output.append(body)
    return "\n".join(output).strip()


def main() -> None:
    """Write the public reference from supported declarations and docstrings."""
    root = ast.parse((SOURCE / "__init__.py").read_text())
    eager = literal_assignment(root, "_EAGER_EXPORTS")
    groups = literal_assignment(root, "_LAZY_MODULES")
    assert isinstance(eager, tuple) and isinstance(groups, dict)
    modules = {
        alias.asname or alias.name: node.module
        for node in root.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    modules = {name: modules[name] for name in eager}
    modules.update(
        {
            name: module.removeprefix(".")
            for module, names in groups.items()
            for name in names
        }
    )
    symbols = {}
    for path in sorted(SOURCE.rglob("*.py")):
        module = ".".join(path.relative_to(SOURCE).with_suffix("").parts)
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols[module, node.name] = node
            elif isinstance(node, ast.TypeAlias) and isinstance(node.name, ast.Name):
                symbols[module, node.name.id] = node
    lines = [
        "# API Reference",
        "",
        "Signatures, defaults and descriptions of the supported public API.",
        "See [API conventions](conventions.md) and [model files](model-format.md).",
        "",
    ]
    lines += topic_index(modules)
    for module in sorted(set(modules.values())):
        lines += [f"## {module}", ""]
        for name in sorted(n for n, m in modules.items() if m == module):
            node = symbols.get((module, name))
            if node is None:
                raise ValueError(f"export has no declaration: {module}.{name}")
            lines += [
                f"### {name}",
                "",
                f"Source: [{module}](../../src/tsema/{module.replace('.', '/')}.py).",
                "",
            ]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                lines += ["```text", signature(node), "```", ""]
            elif isinstance(node, ast.TypeAlias):
                lines += ["```text", ast.unparse(node), "```", ""]
            if not isinstance(node, ast.TypeAlias):
                lines += [render_docstring(ast.get_docstring(node) or ""), ""]
            if isinstance(node, ast.ClassDef):
                for method in node.body:
                    if not isinstance(
                        method, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ) or (method.name.startswith("_") and method.name != "__init__"):
                        continue
                    property_ = any(
                        isinstance(d, ast.Name) and d.id == "property"
                        for d in method.decorator_list
                    )
                    label = (
                        f"{name}.{method.name}"
                        if method.name != "__init__"
                        else f"{name} constructor"
                    )
                    lines += [
                        f"#### {label}",
                        "",
                        "```text",
                        (method.name + " (property)")
                        if property_
                        else signature(method, method=True),
                        "```",
                        "",
                    ]
                    if ast.get_docstring(method):
                        lines += [render_docstring(ast.get_docstring(method) or ""), ""]
    folder = ROOT / "docs/api-reference"
    folder.mkdir(exist_ok=True)
    (folder / "api.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated {len(modules)} public API entries.")


if __name__ == "__main__":
    main()
