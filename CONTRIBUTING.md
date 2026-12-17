# Contributing to TSEMA

## Setup

Use Python 3.12 or newer and `uv`. Run these commands from the project directory.

```bash
uv sync --locked --extra pandas --group dev
uv pip install --python .venv/bin/python -r examples/requirements.txt
```

`uv sync` creates or updates `.venv` from `uv.lock`, including the development
tools and optional pandas adapter. The second command adds statsmodels and the
other tools pinned in `examples/requirements.txt` for the empirical diagnostics.
TSEMA's runtime requirements are declared in `pyproject.toml`.

## Changes

- Keep model declarations and numerical services independent of file formats.
  Application methods delegate to the same services as the explicit API.
- Preserve immutable inputs/results and explicit samples, boundaries, numerical
  tolerances and random generators. Reuse shared parsing and numerical code.
- Test analytical answers, synthetic data and edge cases. Compare labels and
  missing-value masks as well as values.
- Use [NumPy docstrings](https://numpydoc.readthedocs.io/en/latest/format.html) for
  public APIs. Update the User Guide, API Reference and Concepts and Methods
  when their behavior changes.
- Preserve applicable copyright and license notices on reused materials.

## Checks

```bash
.venv/bin/python scripts/build_documentation.py
.venv/bin/ruff check src tests scripts examples
.venv/bin/ruff format --check src tests scripts examples
.venv/bin/mypy src/tsema
.venv/bin/python -m pytest tests --doctest-modules src/tsema --cov=tsema --cov-fail-under=90
```

The documentation build regenerates the API reference, validates local links
and heading anchors, and assembles `build/documentation/`. The test suite runs
the executable User Guide workflows in fresh Python processes with their model
and CSV files. Give each concept one main page and link to it from related
chapters.

Commit the generated API reference when public docstrings or signatures change.
[CI](.github/workflows/ci.yml) repeats these checks on its Python matrix, audits
dependencies and verifies reproducible builds and an isolated wheel installation.

## Versioning and builds

For the initial release, keep the declared version at `1.0.0`. After the
release commit is on `master`, create its annotated tag with
`git tag -a v1.0.0 -m "TSEMA 1.0.0"` while checked out at that commit.

For subsequent releases, commit pending work after the checks pass and preview
the version change.

```bash
.venv/bin/bump-my-version bump patch --dry-run
```

Use `patch`, `minor` or `major` for the intended increment. Applying the bump
requires a clean worktree. Run the command without `--dry-run` to update
`pyproject.toml`, refresh and stage `uv.lock`, and create the local commit
`Release <version>` and annotated tag `v<version>`.

Use a clean output directory. The artifact checker expects one wheel and one
source archive.

```bash
uv build --no-sources --build-constraints scripts/build-constraints.txt
.venv/bin/python scripts/check_artifacts.py dist
```

See [script options](scripts/README.md) for offline checks and build comparison.
For an intentional dependency update, run `uv lock --upgrade`, sync the environment
again and rerun the checks. A version bump alone does not upgrade dependencies.

## Publishing

Before pushing the first release tag, create the `pypi` environment in GitHub
and configure a [pending Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
for project `tsema`, repository `andrea-cap/tsema`, workflow `release.yml`
and environment `pypi`. The first successful upload creates the PyPI project.

Push the release commit to `master` before pushing its tag. For the first
release, push the tag with `git push origin refs/tags/v1.0.0`. The
[release workflow](.github/workflows/release.yml) checks the tag against
`pyproject.toml`, runs the CI matrix and publishes the verified wheel and
source archive to PyPI. It then attaches the same files to the GitHub release.
If the GitHub release job fails after PyPI succeeds, rerun the failed job.
