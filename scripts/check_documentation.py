"""Check Markdown links, heading fragments and executable snippet syntax."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
FENCES = re.compile(r"^```[^\n]*\n.*?^```[^\n]*$", re.MULTILINE | re.DOTALL)


def heading_anchors(text: str) -> set[str]:
    """Return GitHub-style heading fragments, including duplicate suffixes."""
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    for title in re.findall(r"^#{1,6}\s+(.+?)\s*#*\s*$", FENCES.sub("", text), re.M):
        title = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", title)
        slug = re.sub(r"[^\w\s-]", "", title.lower()).replace(" ", "-")
        number = counts.get(slug, 0)
        counts[slug] = number + 1
        anchors.add(f"{slug}-{number}" if number else slug)
    anchors.update(re.findall(r'<a\s+(?:id|name)="([^"]+)"', text))
    return anchors


def check_documents(root: Path = ROOT) -> tuple[int, int]:
    """Validate local files and fragments, fenced code and project TOML."""
    documents = [
        root / "README.md",
        root / "CONTRIBUTING.md",
        *sorted((root / "docs").rglob("*.md")),
        *(root / "src").rglob("README.md"),
        *(root / "tests").rglob("README.md"),
        *(root / "scripts").rglob("README.md"),
        *(root / "examples").rglob("README.md"),
    ]
    checked_blocks = 0
    errors = []
    anchors = {}
    for document in documents:
        text = document.read_text()
        if len(re.findall(r"^```", text, re.M)) % 2:
            errors.append(f"Unbalanced code fence: {document}")
        # Code examples can contain strings that resemble Markdown links.
        for target in re.findall(r"\]\(([^)]+)\)", FENCES.sub("", text)):
            url = urlsplit(target)
            if url.scheme or url.netloc:
                continue
            path = (
                (document.parent / unquote(url.path)).resolve()
                if url.path
                else document.resolve()
            )
            if not path.exists():
                errors.append(f"Broken local link in {document}: {target}")
            elif url.fragment and path.suffix == ".md":
                if path not in anchors:
                    anchors[path] = heading_anchors(path.read_text())
                if unquote(url.fragment) not in anchors[path]:
                    errors.append(f"Unknown heading in {document}: {target}")
        for language, block in re.findall(r"^```(\w+)\n(.*?)^```", text, re.M | re.S):
            try:
                if language == "python":
                    ast.parse(block)
                    checked_blocks += 1
                elif language == "toml":
                    tomllib.loads(block)
                    checked_blocks += 1
            except (SyntaxError, ValueError) as error:
                errors.append(f"Invalid {language} block in {document}: {error}")
    tomllib.loads((root / "pyproject.toml").read_text())
    if errors:
        raise ValueError("\n".join(errors))
    return len(documents), checked_blocks


def main() -> None:
    """Check all repository documentation without importing the library."""
    documents, blocks = check_documents()
    print(
        f"PASS: {documents} documents, local links/anchors and {blocks} syntax blocks"
    )


if __name__ == "__main__":
    main()
