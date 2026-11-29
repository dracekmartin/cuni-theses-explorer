# 0027: The rules after step 2 of the critical path

Date: 2026-11-29. Status: accepted.

## Context

Steps 1 and 2 of the critical path built the domain errors, the base of the configuration,
the registry, the fake encoder, the connections to the database, the migrations and the
command `db migrate`. A log outside the repository records for each rule what it caught
and what it cost. After step 2 there were three `noqa`, no other exception from a check,
and `uv run tools/check.py` took 89 s.

The supervisor found the amount of rules adequate. The thesis gets a short chapter on
quality, about the rules of this system (exit codes, secrets, golden runs, the regression
against experiment 05) rather than the tools that check Python.

## Decision

Two rules change, none goes, the others stay:

| Rule | Verdict | Why |
| --- | --- | --- |
| ruff N818, the suffix `Error` for exceptions (decision 0012) | changes: off | The exceptions of decision 0014 are named for what happened (`NotFound`, `Unavailable`), the name a caller reads in an `except` clause. The rule gave three `noqa` and caught nothing. |
| a real SIGTERM for every program (decision 0019) | changes | The test comes with the first command of a program that works in units of work. A short command such as `db migrate` has nothing to stop. The same holds for the test that stops a command after a few units. |
| basedpyright strict (decision 0013) | stays | It cost a `cast`, a second type in the registry and two small changes for psycopg, no exception. The second type lets it check that the parameters of a recipe fit its constructor. |
| lists as tuples in configuration (decision 0016) | stays | It was a hole while it lived only in text. The base model of the configuration now refuses a list, a dict or a mapping. |
| secrets only from `EXPLORER_*` (decision 0016) | stays | It caught an empty password, with which libpq would take a password from `~/.pgpass`. It cost an optional password of the service `db` in Compose. |
| exit codes 75 and 78 (decision 0016) | stays | It caught twice that an error which repeats on every run ended with 75, so a script around the command would retry it forever. Code 78 for a refused login depends on the English text of the server, and the image of the database writes English. |
| variables of libraries must not redirect a connection (decision 0016) | stays | It caught that `PGHOSTADDR` sent the connection elsewhere than the configuration said. |
| no secrets in logs (decision 0017) | stays | It caught that typer prints the local variables of an exception, the password of the database among them. |
| fake encoder hashed by `hashlib` (decision 0018) | stays | The hole was in its test, which compared two encoders in one process and so could not catch `hash()`. A test with a fixed dimension was added. |
| contract suites (decision 0019) | stays | The hole was in one suite, which did not check the float32 that the interface promises. |
| a copy of the template database for each test (decision 0020) | stays | A copy takes about 0.4 s, nine tests need one. |
| `tools/check.py` (decision 0023) | stays | It caught the hooks that git kept without the executable bit. |
| no references to records of decisions in code | stays | It comes from the global writing rules, and the check of prose stops it in Python, TOML and YAML. |

## Consequences

- The three `noqa` in `explorer.domain.errors` go.
- Decisions 0012 and 0019 get notes on their status, and the rules of the application
  code say that only a command which works in units has an interruption test.
- When the tests with a database take more than a minute in CI, a test empties the tables
  instead of copying the template.
- The next check of the rules comes after step 9.

## Alternatives considered

- **Renaming the exceptions to `NotFoundError` and so on.** The names would repeat what the
  base class `ExplorerError` already says.
- **Dropping basedpyright strict, which caught nothing yet.** Its cost was small, and it
  checks the recipes of the registry, on which every later step builds.
