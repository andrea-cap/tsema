"""Validate built metadata/content, reproducibility and an actual wheel installation."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from email.utils import getaddresses
from pathlib import Path

from packaging.metadata import Metadata

ROOT = Path(__file__).resolve().parents[1]
SMOKE = """
import importlib.util
import json
import numpy as np
import tsema
from tsema import Calendar, PeriodIndex, Series, fit_linear
index=PeriodIndex(Calendar.fixed(4),start=(2012,1),length=3)
series=Series([2,4,6],index=index)
assert series[[2012,2]]==4
np.testing.assert_allclose(fit_linear([1,4,5,8],[[1,0],[1,1],[1,2],[1,3]]).coefficients,[1.2,2.2])
assert importlib.util.find_spec('pandas') is None
print(json.dumps({'version':tsema.__version__,'pandas_installed':False,'import_location':tsema.__file__}))
"""


def inspect_artifacts(directory: Path) -> dict:
    """Check both formats against current metadata and explicit content boundaries."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    archives = sorted(directory.glob("*.whl")) + sorted(directory.glob("*.tar.gz"))
    if len(archives) != 2:
        raise ValueError("expected exactly one wheel and one sdist")
    result = {}
    for path in archives:
        if path.suffix == ".whl":
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                metadata = archive.read(
                    next(n for n in names if n.endswith(".dist-info/METADATA"))
                )
                actual = {
                    n: archive.read(n)
                    for n in names
                    if n.startswith("tsema/")
                    and (n.endswith(".py") or n.endswith("/py.typed"))
                }
            expected = {
                str(p.relative_to(ROOT / "src")): p.read_bytes()
                for p in (ROOT / "src/tsema").rglob("*")
                if p.is_file() and (p.suffix == ".py" or p.name == "py.typed")
            }
            if actual != expected:
                raise ValueError(
                    "wheel source modules/type marker differ from current source"
                )
            if any(n.startswith(("tests/", "scripts/", "docs/")) for n in names):
                raise ValueError("wheel contains non-runtime trees")
        else:
            with tarfile.open(path) as archive:
                names = archive.getnames()
                member = archive.extractfile(
                    next(n for n in names if n.endswith("/PKG-INFO"))
                )
                if member is None:
                    raise ValueError("sdist has no package metadata")
                metadata = member.read()
        if any(
            {".venv", ".git", "__pycache__"}.intersection(Path(name).parts)
            for name in names
        ):
            raise ValueError("artifact contains local environment or cache files")
        parsed = Metadata.from_email(metadata, validate=True)
        if parsed.name != project["name"] or str(parsed.version) != project["version"]:
            raise ValueError("built name/version differs from pyproject")
        if str(parsed.license_expression) != project["license"]:
            raise ValueError("built license expression differs from pyproject")
        if set(parsed.license_files or ()) != set(project["license-files"]):
            raise ValueError("built license-file declarations differ from pyproject")
        expected_authors = [
            (a.get("name", ""), a.get("email", "")) for a in project.get("authors", [])
        ]
        if getaddresses([parsed.author_email or ""]) != expected_authors:
            raise ValueError("built author/contact differs from pyproject")
        if str(parsed.requires_python) != project["requires-python"]:
            raise ValueError("built Python requirement differs from pyproject")
        if set(parsed.classifiers) != set(project.get("classifiers", [])):
            raise ValueError("built classifiers differ from pyproject")
        required_notices = {"LICENSE", "COPYRIGHT"}
        if not required_notices <= {Path(name).name for name in names}:
            raise ValueError("artifact omits a license/copyright notice")
        result[path.name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "files": len(names),
        }
    return result


def main() -> None:
    """Smoke-test a clean runtime-only environment; optional hash comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    artifacts = inspect_artifacts(args.directory)
    if args.compare and artifacts != inspect_artifacts(args.compare):
        raise SystemExit("two builds differ: not reproducible under the tested inputs")
    wheel = next(args.directory.glob("*.whl")).resolve()
    with tempfile.TemporaryDirectory(prefix="tsema-wheel-") as temp:
        environment = Path(temp) / "venv"
        subprocess.run(
            ["uv", "venv", str(environment), "--python", sys.executable],
            check=True,
            capture_output=True,
        )
        interpreter = environment / "bin" / "python"
        command = ["uv", "pip", "install", "--python", str(interpreter), str(wheel)]
        if args.offline:
            command.append("--offline")
        subprocess.run(command, check=True, capture_output=True)
        completed = subprocess.run(
            [str(interpreter), "-I", "-c", SMOKE],
            cwd=temp,
            check=True,
            capture_output=True,
            text=True,
        )
        smoke = json.loads(completed.stdout)
        if not Path(smoke.pop("import_location")).is_relative_to(environment):
            raise RuntimeError(
                "smoke imported the source checkout, not the installed wheel"
            )
    report = {
        "artifacts": artifacts,
        "two_builds_identical": bool(args.compare),
        "wheel_smoke": smoke,
        "publication": "not performed by artifact verification",
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
