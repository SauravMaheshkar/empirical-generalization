# AGENTS.md: extras

An extra is a small, self-contained study that sits beside the main project in `src/`, such as reproducing one result from one paper. It adds to the rules in the root AGENTS.md.

## Layout

```
extras/<name>/
  pyproject.toml   the extra's own dependencies
  README.md        what it reproduces, and its results as tables
  <script>.py      the code, ideally a single script
  artifacts/       run outputs, never committed
tests/extras/<name>/
  test_<script>.py
```

- Each extra is a uv workspace member: it declares its own dependencies and shares the root `uv.lock` and `.venv`. Dev tools (ruff, ty, pytest) are declared only at the root.
- Its `pyproject.toml` installs the folder as an editable package, so tests import the script by name (`from large_batch import train`). Every extra shares one import path, so script names must be unique across extras.
- Never import from `src/` or from another extra.
- Plots and weights don't live in this repository. Publish them, with the script that draws the plots, and link to them from the README.
- Rules that apply to one extra are comments in its script, not another AGENTS.md.

## Commands

From the repository root:

```sh
uv run --all-packages pytest tests/extras/<name>
uv run ruff check . && uv run ruff format .
```

From the extra's folder:

```sh
uv run <script>.py
```

Run experiments locally one at a time, never in parallel.
