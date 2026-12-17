"""Generate, validate and assemble the complete Markdown documentation bundle."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from urllib.parse import unquote, urlsplit

from check_documentation import FENCES, ROOT, check_documents
from generate_api_reference import main as generate_api


def main() -> None:
    """Build Markdown and linked local assets without a site-generator dependency."""
    generate_api()
    documents, blocks = check_documents()
    destination = ROOT / "build/documentation"
    shutil.rmtree(destination, ignore_errors=True)
    destination.mkdir(parents=True)
    pending = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", ROOT / "pyproject.toml"]
    pending.extend((ROOT / "docs").rglob("*.md"))
    for folder in ("src", "tests", "scripts", "examples"):
        pending.extend((ROOT / folder).rglob("README.md"))
    copied: set[Path] = set()
    while pending:
        source = pending.pop().resolve()
        if source in copied:
            continue
        if not source.is_relative_to(ROOT):
            raise ValueError(f"Documentation asset is outside the project: {source}")
        copied.add(source)
        target = destination / source.relative_to(ROOT)
        if source.is_dir():
            pending.extend(p for p in source.rglob("*") if p.is_file())
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if source.suffix == ".md":
            for link in re.findall(
                r"\]\(([^)]+)\)", FENCES.sub("", source.read_text())
            ):
                url = urlsplit(link)
                if not url.scheme and not url.netloc and url.path:
                    pending.append(source.parent / unquote(url.path))
    check_documents(destination)
    print(
        f"Built {documents} Markdown documents with {blocks} validated syntax blocks "
        f"and linked assets in {destination.relative_to(ROOT)}/"
    )


if __name__ == "__main__":
    main()
