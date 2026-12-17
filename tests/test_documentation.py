"""Execute independently authored user examples against the installed public API."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import tsema

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ("README.md",)
EXAMPLES = [
    pytest.param(block, id=f"{document}:{number}")
    for document in DOCUMENTS
    for number, block in enumerate(
        re.findall(r"```python\n(.*?)```", (ROOT / document).read_text(), re.DOTALL),
        start=1,
    )
]
pytestmark = pytest.mark.requirement("PM-032")


def _materialize_document_files(document, directory):
    files = re.findall(
        r"\*\*`([^`]+)`\*\*:\n\n```(?:toml|text|csv)\n(.*?)```",
        document.read_text(),
        re.DOTALL,
    )
    for name, contents in files:
        assert Path(name).name == name, "example filenames must be local basenames"
        (directory / name).write_text(contents)
    return files


@pytest.mark.parametrize("block", EXAMPLES)
def test_documented_python_example_runs_in_isolation(block, tmp_path):
    # Materialize the named TOML/equation/CSV files shown alongside the examples.
    files = _materialize_document_files(ROOT / "README.md", tmp_path)
    assert files, "README model examples must include their input files"
    completed = subprocess.run(
        [sys.executable, "-I", "-c", block],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    # README comments immediately after print calls specify expected output.
    expected = re.findall(r"^# (\[.*\]|\d+\.\d+)\s*$", block, re.MULTILINE)
    if expected:
        assert completed.stdout.splitlines() == expected


def test_all_declared_public_exports_resolve():
    assert len(tsema.__all__) == len(set(tsema.__all__))
    for name in tsema.__all__:
        assert name in dir(tsema)
        assert getattr(tsema, name) is not None, name


GUIDE_EXAMPLES = [
    path
    for path in sorted((ROOT / "docs/user-guide").rglob("*.md"))
    if "<!-- executable-example -->" in path.read_text()
]


def _bundled_inputs(document):
    """Use the model bundle linked in the page, as a reader would."""
    bundles = []
    for link in re.findall(r"\]\(([^)#]+)\)", document.read_text()):
        path = (document.parent / link).resolve()
        if path.is_dir() and path.is_relative_to(ROOT / "examples/models"):
            bundles.append(path)
    return bundles


@pytest.mark.parametrize(
    "document",
    GUIDE_EXAMPLES,
    ids=lambda p: str(p.relative_to(ROOT / "docs/user-guide")),
)
def test_user_guide_runs_in_isolation(document, tmp_path):
    for bundle in _bundled_inputs(document):
        shutil.copytree(bundle, tmp_path, dirs_exist_ok=True)
    # The model-file recipe explicitly uses project-relative example paths.
    if document.name == "files.md":
        shutil.copytree(ROOT / "examples/models", tmp_path / "examples/models")
    _materialize_document_files(document, tmp_path)
    blocks = re.findall(r"```python\n(.*?)```", document.read_text(), re.DOTALL)
    assert blocks, "an executable guide must contain Python examples"
    completed = subprocess.run(
        [sys.executable, "-I", "-c", "\n\n".join(blocks)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("document", GUIDE_EXAMPLES, ids=lambda p: p.stem)
def test_documented_inputs_match_bundled_examples(document, tmp_path):
    files = _materialize_document_files(document, tmp_path)
    bundles = _bundled_inputs(document)
    for name, contents in files:
        assert any(
            (bundle / name).is_file() and (bundle / name).read_text() == contents
            for bundle in bundles
        ), f"{document}: {name} differs from the linked example bundle"


def test_user_guide_python_examples_are_executed():
    """New runnable snippets must join the execution tests rather than just parse."""
    for path in (ROOT / "docs/user-guide").rglob("*.md"):
        if "```python\n" in path.read_text():
            assert path in GUIDE_EXAMPLES, path


@pytest.mark.parametrize(
    "script",
    sorted((ROOT / "examples").rglob("*.py")),
    ids=lambda p: str(p.relative_to(ROOT / "examples")),
)
def test_runnable_example_works_outside_the_project_directory(script, tmp_path):
    completed = subprocess.run(
        [sys.executable, "-I", str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr


def _numpy_sections(doc):
    """Read section boundaries without requiring a documentation build system."""
    parts = re.split(r"(?m)^([A-Za-z][A-Za-z ]+)\n-{3,}\n", doc)
    names = parts[1::2]
    assert len(names) == len(set(names)), f"duplicate NumPy sections: {names}"
    return dict(zip(names, parts[2::2], strict=True))


def test_public_docstrings_describe_parameters_and_results():
    """Keep the documented contract aligned with inspectable public signatures."""
    import inspect

    def check(obj, *, class_=False):
        doc = inspect.getdoc(obj)
        assert doc, obj
        sections = _numpy_sections(doc)
        parameters = {
            name
            for name in inspect.signature(obj).parameters
            if name not in {"self", "cls"} and not name.startswith("_")
        }
        text = sections.get("Parameters", "")
        if class_:
            text += "\n" + sections.get("Attributes", "")
        documented = set(re.findall(r"(?m)^(\w+) : ", text))
        assert parameters <= documented, (obj, parameters - documented)
        if not class_:
            assert documented == parameters, (obj, documented - parameters)
            returned = inspect.signature(obj).return_annotation
            if returned not in (inspect.Signature.empty, None, "None"):
                assert "Returns" in sections or "Yields" in sections, obj

    for name in tsema.__all__:
        obj = getattr(tsema, name)
        if inspect.isfunction(obj):
            check(obj)
        elif inspect.isclass(obj) and obj.__module__ != "tsema.errors":
            check(obj, class_=True)
            for method_name, member in vars(obj).items():
                if method_name.startswith("_"):
                    continue
                if isinstance(member, (staticmethod, classmethod)):
                    member = member.__func__
                if inspect.isfunction(member):
                    check(member)


def test_numpy_docstrings_render_as_markdown():
    from scripts.generate_api_reference import render_docstring

    rendered = render_docstring(
        "Compute a response.\n\nParameters\n----------\nx : float\n"
        "    Input in index units.\n\nReturns\n-------\nfloat\n"
        "    Response in output units.\n\nExamples\n--------\n>>> 2 * 3\n6"
    )
    assert "**Parameters**" in rendered
    assert "**`x`** (float)" in rendered
    assert "Input in index units." in rendered
    assert "**Returns**" in rendered and "**`float`**" in rendered
    assert "```pycon\n>>> 2 * 3\n6\n```" in rendered


def test_api_topic_index_covers_public_objects_without_changing_anchors():
    import inspect

    from scripts.generate_api_reference import topic_index

    modules = {
        name: inspect.getmodule(getattr(tsema, name)).__name__.removeprefix("tsema.")
        for name in tsema.__all__
    }
    index = "\n".join(topic_index(modules))
    for name in tsema.__all__:
        assert index.count(f"[{name}](#{name.lower()})") == 1
    with pytest.raises(ValueError, match="cover every public module"):
        topic_index({"Unlisted": "unlisted"})


def test_documentation_heading_anchors_ignore_code_and_number_duplicates():
    from scripts.check_documentation import heading_anchors

    assert heading_anchors(
        "# Title\n## `Model.fit()`\n## Same title\n## Same title\n"
        "```python\n# A code comment\n```\n"
        "## [Linked heading](other.md)\n"
    ) == {"title", "modelfit", "same-title", "same-title-1", "linked-heading"}


def _documentation_project(tmp_path, text):
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text(text)
    (tmp_path / "CONTRIBUTING.md").write_text("# Contributing\n")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "example"\n')
    return tmp_path


@pytest.mark.parametrize("link", ["missing.md", "#missing-heading"])
def test_documentation_checker_rejects_broken_files_and_fragments(tmp_path, link):
    from scripts.check_documentation import check_documents

    root = _documentation_project(tmp_path, f"# Home\n[Link]({link})\n")
    with pytest.raises(ValueError, match="Broken local link|Unknown heading"):
        check_documents(root)


def test_documentation_checker_accepts_fragments_and_ignores_links_in_code(tmp_path):
    from scripts.check_documentation import check_documents

    root = _documentation_project(
        tmp_path,
        "# Home\n[Heading](docs/page.md#details)\n[Self](#home)\n"
        '```python\ntext = "[not a link](missing.md)"\n```\n',
    )
    (root / "docs/page.md").write_text("# Page\n## Details\n")
    assert check_documents(root) == (3, 1)
