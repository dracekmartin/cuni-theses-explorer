# 0011: Direction of dependencies

Date: 2026-11-03, plugins dropped on 2026-11-16. Status: accepted. Since decision 0023,
deptry and import-linter run in `tools/check.py` and CI, not at commit time, and deptry
ignores an unused dependency only in a package without modules.

## Context

The thesis has to show that components can be replaced, so the code has to keep to the
dependencies that the architecture allows. Python does not stop any import, and
in a uv workspace every package sees every other one (decision 0010). The rules come from
the architecture ([Code packages](../architecture.md#code-packages)): the core depends on
no other package and never imports torch, programs reach the in-process adapters only
through the registry, and the subpackages of the core form layers.

## Decision

Every rule is checked against data that exists anyway, so a new package or subpackage
cannot slip past the checks.

- deptry checks the dependencies between packages. It runs as `deptry src` in every
  folder of `libs/` and `apps/` and reports each import that the package does not declare
  in its `pyproject.toml`. Run from the package folder itself, deptry would not recognize
  the package's own modules and would report them too. The dependencies of a package are
  therefore the complete list of what it may import, other packages of the workspace and
  torch included. The core declares neither.
- When a program has an extra only so that the registry finds the in-process adapters,
  the extra is listed in `[tool.deptry] optional_dependencies_dev_groups`, and deptry
  reports a direct import of that package as an error (DEP004). `explorer-api`,
  `explorer-batch` and `explorer-eval` list `local-models` there. `explorer-batch` also
  lists `cu126`, its extra with torch for CUDA.
- import-linter checks the layers inside the core. A layers contract in the root
  `pyproject.toml` orders the subpackages of `explorer`. With `exhaustive = true`, a new
  subpackage fails the check until it is placed in a layer. One more contract forbids the
  search core to import the harvest, which sits below it.
- An exception in a contract (`ignore_imports`) needs a comment with the reason.
- CI installs `explorer` alone, without torch, imports each of its modules and runs its
  tests.
- The checks run at both gates of decision 0003, at commit time and in CI.

## Consequences

- No list of packages has to be kept up to date. A package is checked as soon as its
  folder exists.
- The rules are only as strict as the declared dependencies: torch added to the core's
  `pyproject.toml` passes deptry. The CI job without torch and the review of every change
  to a `pyproject.toml` catch that.
- Layers express only an order. The adapters sit above the rest of the core because only
  `explorer.registrations` and `explorer.testing` import them, so they could import the
  search core and the check would not notice. Since 2026-11-17 those two layers sit above
  the adapters, and the registry and the base of the configuration models sit just above
  the domain types.
- deptry finds the import name of a package of the workspace by the naming rule of
  decision 0010.
- The terminal client `explorer-search` declares only httpx2 and typer, so deptry rejects
  its import of any package of the workspace and `uv tool install` installs it alone.
  A contract of import-linter for it would repeat its `pyproject.toml`, as the first
  alternative below does.
- deptry joins CI once the packages of the skeleton contain code. Until then it reports
  them as not using `explorer` (DEP002). deptry and import-linter are not yet in
  `.pre-commit-config.yaml`, so at commit time neither of them runs.

## Alternatives considered

- **import-linter for everything,** with forbidden and independence contracts that name
  every package. It repeats `pyproject.toml`, and a forgotten name goes unchecked. In
  a trial with this setup, two subpackages of the core were in no layer and nothing
  reported it.
- **tach.** It checks module boundaries and public interfaces in one tool, but version
  0.35 is still a beta.
- **Review only.** One developer without a reviewer would miss violations (decision 0003).
