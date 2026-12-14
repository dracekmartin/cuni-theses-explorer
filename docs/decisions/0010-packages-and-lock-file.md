# 0010: Packages, layout and the lock file

Date: 2026-11-03, plugins dropped and the map moved into the batch tools on 2026-11-16,
torch in the extras of `explorer-models-local` on 2026-11-29, the extra `cu126` of the
batch tools on 2026-12-01, the `experiments` group on the CPU on Windows too on 2026-12-14.
Status: accepted.

## Context

The application has a core library, three programs (API, batch tools, evaluation) and
a library of in-process models with torch, which also runs the model server. Some parts
need torch and CUDA. Others must install without them, for example the API on a serving
node without a GPU, or the tests of the core in CI. The code runs on Windows (the computer
of the maintainer) and on Linux (CI, the faculty cluster). The architecture decides which
components get a package of their own
([architecture, Code packages](../architecture.md#code-packages)).

## Decision

- The Python code of the application is a uv workspace. Every folder in `libs/`
  (libraries) and `apps/` (programs) is a package with its own
  `pyproject.toml` and its own dependencies. One `uv.lock` in the root pins the versions
  for Windows and Linux together. `experiments/` and `eval/` stay outside the workspace.
- A component gets a package only when it has heavy dependencies or runs as a program of
  its own. Everything else is a subpackage, a folder of modules inside a package.
- A package names another package of the workspace in its dependencies and marks it with
  `{ workspace = true }` in `[tool.uv.sources]`. uv then installs it from the repository
  in editable mode, so changes take effect without reinstalling.
- Each package uses the src layout: code in `src/<import name>/`, tests in `tests/` next
  to `src/`. The tests then import the installed package.
- The import name is the package name with `_` instead of `-`: `explorer-models-local` is
  imported as `explorer_models_local`.
- Python is pinned to 3.13 (`requires-python = "==3.13.*"`).
- Each package has a `py.typed` file, so the type checker in strict mode uses its types
  when another package imports it.
- The development tools and the dependencies of `experiments/` and `eval/` are two
  dependency groups (PEP 735) in the root `pyproject.toml`, `dev` and `experiments`.
  `uv sync` installs both by default. The groups pin exact versions, so an upgrade is
  a deliberate change. The `experiments` group holds the versions that produced the
  reported results.
- torch comes only from the package with the in-process model adapters,
  `explorer-models-local`, in two extras that exclude each other: `cpu` from the CPU index
  of PyTorch and `cu126` from its CUDA 12.6 index. The driver of the notebook that the
  maintainer used until 2026-12-13 (560.94) supported at most CUDA 12.6, and torch for
  CUDA 12.6 runs on the L40S of the cluster too. sentence-transformers needs torch, so it is
  in the same extras. The lock holds both builds of torch. The `experiments` group takes
  `cpu`, because neither the computer of the maintainer nor CI has an NVIDIA GPU. Until
  2026-12-14 it took `cu126` on Windows, for the GPU of the notebook. The extra
  `local-models` of a program takes `cpu`, because the images have no GPU. Checked with
  `uv sync --dry-run` for both platforms:
  - `uv sync` on the computer of the maintainer installs torch for the CPU for the
    experiments and the adapters,
  - `uv sync --all-packages` in the CI jobs `quality` and `models` installs torch for the
    CPU,
  - `uv sync --package explorer-api --extra local-models --no-default-groups` in an image
    installs torch for the CPU,
  - `uv sync --package explorer --no-default-groups --group dev` in the job
    `core-without-torch` installs no torch,
  - `uv sync --package explorer-models-local --extra cu126 --no-default-groups` gives
    torch with CUDA on Linux, for a GPU of the cluster. Nobody has run it on such
    a machine yet,
  - `--extra cu126` together with the `experiments` group stops with an error of uv about
    the two extras.
- uv cannot declare a conflict with a group of a virtual workspace root: an entry of
  `conflicts` needs a package, and the root has none. The group therefore takes the extras
  instead of naming torch, and `conflicts` names only the two extras.
  A requirement of torch or sentence-transformers outside the extras would add a third
  torch from PyPI to the lock, and `uv sync` would then stop on two matching builds.
- The extras pin torch and sentence-transformers exactly, like a group, because the
  `experiments` group gets them from there. Experiments 01 to 05 ran with torch 2.6.0.
  Once an image installs the extras, `uv audit` checks them, and 2.6.0 had 19 known
  vulnerabilities fixed in later versions, so torch moved to 2.14.1, the newest version
  with a build for CUDA 12.6. On the CPU, BGE-M3 gives the same vectors with both versions,
  within 1e-6 in a component.
- The lock covers Windows and Linux only.
- The uv version is pinned by `required-version` in the root `pyproject.toml`. CI installs
  the same version.
- The batch tools on a GPU of the cluster: `explorer-batch` has the extra `cu126`, which
  takes `explorer-models-local[cu126]`.
  `uv sync --frozen --package explorer-batch --extra cu126` then installs only the batch
  tools, with torch for CUDA 12.6 on Linux. `--package` installs no group of the root, so
  the command needs no `--no-default-groups`, and the `experiments` group, which takes the
  extra `cpu`, stays out. `conflicts`
  needs no new entry: uv carries the conflict of the two extras over to an extra that takes
  one of them, and `uv sync --package explorer-batch --extra cu126 --extra local-models`
  stops with an error about the two extras. Checked with
  `uv sync --dry-run --python-platform x86_64-unknown-linux-gnu`, and installed on the
  cluster on 2026-12-01, where BGE-M3 gave its reference outputs on an L40S
  ([cluster.md](../cluster.md)).

## Consequences

- One `uv sync` gives one environment with every package. `uv sync --package explorer-api`
  installs one program with only its own dependencies, for a deployment image or the CI
  job without torch.
- All packages share one environment, so a package can import a package it does not
  declare and still work locally. Decision 0011 closes this gap.
- The type checker checks `libs/` and `apps/` strictly through its `strict` setting
  (decisions 0003 and 0013). Pytest imports test files in importlib mode, so two packages can both have
  a `tests/test_config.py`. In this mode pytest does not put the folder of a test on
  `sys.path`, so the conftests of the experiments do it.
- The lock holds one version of each library for the whole repository (torch has one
  build per extra). The pinned versions of the experiments therefore also bind the
  packages of the application, until someone upgrades them.
- OpenAI announced in March 2026 that it is buying Astral, the company behind uv. The lock
  can be exported to the standard `pylock.toml` (PEP 751), so moving away from uv stays
  possible.

## Alternatives considered

- **One package with optional extras for the heavy parts.** Simpler to set up, but nothing
  would stop the core from importing torch.
- **A lock per package.** Versions would drift apart between the API and the batch tools,
  and one developer would keep five locks up to date.
- **Flat layout without `src/`.** Tests would import the source folder even when the
  package is installed wrong, and the error would show only in deployment.
- **Subpackages of one name (`explorer.models_local` instead of `explorer_models_local`).**
  `explorer` is a regular package with an `__init__.py`, so another package cannot add
  modules under it.
