# Project checks

Run these scripts from the project directory with `.venv/bin/python`.

- [`build_documentation.py`](build_documentation.py) regenerates the API reference,
  validates the Markdown and rebuilds `build/documentation/` with the linked
  local assets. Open the bundle in a Markdown viewer.
- [`generate_api_reference.py`](generate_api_reference.py) writes
  `docs/api-reference/api.md` by reading Python declarations and NumPy-style docstrings.
- [`check_documentation.py`](check_documentation.py) checks local links, heading
  anchors, code fences and Python and TOML syntax. The test suite runs the
  executable User Guide workflows and docstring examples.
- [`check_artifacts.py`](check_artifacts.py) takes a distribution directory
  containing one wheel and one source archive. It checks metadata and contents,
  then installs the wheel in an isolated runtime environment without pandas.
  Add `--compare <second-dir>` to compare artifact hashes and `--offline` to
  install using locally available dependencies. `--output <report.json>` also
  writes the verification report to a file.

Supply [`build-constraints.txt`](build-constraints.txt) to `uv build` with
`--build-constraints` to use the pinned build backend and dependencies. Use the
root `uv.lock` for the development environment. The
[contribution guide](../CONTRIBUTING.md) gives complete build and test commands.
