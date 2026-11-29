---
paths:
  - "libs/**"
  - "apps/**"
  - "web/**"
---

# Rules for the application code

They hold for the code in `libs/`, `apps/` and `web/`, next to the rules of CLAUDE.md.
Claude Code loads this file when it works on a file there (decision 0026).

- **Packages:** `libs/` and `apps/` form a uv workspace (decision 0010). Create a new
  package only for heavy dependencies or a program of its own. Anything else goes into
  a subpackage (decision 0011).
- **Untyped libraries:** import them only in `explorer-models-local` or
  `explorer_batch.map_builder`. In this order: install their official stubs, or write
  a stub in `typings/` when several modules use the library, or as the last resort keep
  the calls in one module that turns off the unknown-type reports at its top with
  a reason. Its public functions take and return typed values (decision 0013).
- **Docstrings and comments:** a docstring starts with one sentence, on a single line, on
  what the function returns or does. Then what the code does not show quickly: why the
  thing exists, exactly what comes out, and an example where the form of the output is
  not clear. `Args`, `Returns` and `Raises` only where the name and the type do not say
  enough. A public method has a docstring only where it says more than its name and
  types. A method of a `Protocol` and an abstract method always have one, ruff does not
  check that, and their implementations do not repeat it. A comment stands right above
  the line or block that it explains and gives the reason, in as many sentences as the
  reason needs. A reason without a source (the code, the documentation, a decision record
  or a measurement) is not written. `uv run python tools/docs.py <files>` lists the
  docstrings and comments without the code. A leading underscore marks what is internal
  to its package, and other packages do not import it (decisions 0012 and 0028).
- **Names:** a function or method is named after what it does, such as `current_build`
  or `find_…` for an existing thing, `build_…` for a new one, and `mark_…` or `delete_…`
  for a change of state. A bare noun names only a property or an attribute (decision
  0028).
- **Modules:** a module groups code by purpose. One piece of knowledge lives in one place
  and the rest use it: a rule, a list of fields, a condition in SQL, the format of a
  stored file or column, the numbers of advisory locks. When the docstring of a module
  needs a list of unrelated things, the split is wrong (decision 0028).
- **Synchronous code:** no `async def`, except the lifespan and middleware of the API.
  Parallel work runs only in thread pools that one object owns, such as the searcher.
  Only boundary modules (database, HTTP, files) do input and output, and every timeout
  lives there (decision 0015).
- **Errors:** for a failure that a caller reacts to, raise a subclass of `ExplorerError`
  from `explorer.domain`. Programming errors stay `TypeError` or `ValueError`. A boundary
  module converts the exceptions of its library with `raise ... from err`, and only
  boundary modules retry (decision 0014).
- **Configuration:** every TOML file has a pydantic model, all from one base class with
  `extra="forbid"` and `frozen=True`. Secrets come only from `EXPLORER_*` environment
  variables as `SecretStr`, and an unknown `EXPLORER_*` variable is an error (decision
  0016).
- **Commands:** one typer command per program. Exit codes 0, 1, 2, 75 (run again later)
  and 78 (configuration). A batch command saves and records each unit of work whole, and
  after SIGTERM or Ctrl+C it finishes the units in progress and exits with 75 (decision
  0016). Every typer app sets `pretty_exceptions_enable=False`: a pretty traceback prints
  local variables, secrets included. A command loads the deployment itself, not the main
  callback, so `--help` of a command works without a configuration.
- **Database:** reach PostgreSQL through `explorer.db.connection`. Its connections run in
  autocommit mode, so one unit of work is one `with connection.transaction()`. A change of
  a fixed schema is a new numbered file in `explorer/db/sql/`, never an edit of an applied
  one. A test takes the fixture `database` (with the schema) or `empty_database` and is
  marked `db`. A module that queries the database wraps the queries in
  `passing_failures`, which turns a lost connection or a lock conflict into `Unavailable`
  and leaves an error that every run would repeat as it is. A program other than
  `db migrate` calls `check_schema` when it starts.
- **Logging:** code in `libs/` writes to `logging.getLogger(__name__)`, and only
  a program in `apps/` configures logging. A log names a thesis by its id and version,
  never by its text, title, abstract or the names of its people. No IP addresses or
  secrets, and the text of a query only through the logger `explorer.queries` in the
  API. Validation errors without input values, and a library exception whose message can
  carry content is raised again `from None` (decision 0017).
- **Test data:** only synthetic: ids `fake-…`, made-up names, sentences written by hand,
  never a real thesis. The fake encoder and the builders of test data live in
  `explorer.testing`, as plain code without pytest. A test that needs PostgreSQL is marked
  `db`, one that loads a real model `model`, and no test needs a GPU. The name of a test
  describes the behavior it checks (decision 0018).
- **Kinds of tests:** a pure function with a rule that holds for every input (fusion,
  fingerprint, chunking, metrics) also gets a property test with Hypothesis. The contract
  suite of each interface checks what every searcher, step, index builder or model adapter
  promises. It finds the classes in the registry, so a new class changes no existing
  test. Every command that works in units of work has a test that stops it, runs it again
  and compares the result with a run that was not stopped, and the first such command of
  a program also gets a test with a real SIGTERM (decisions 0019 and 0027). That test is
  marked `linux` and skips on other systems, because Windows cannot deliver the signal.
  `skipif` does not do: the root `conftest.py` turns a skipped test marked `db` into
  a failure.
- **External services in tests:** an HTTP adapter creates its client itself, with its
  timeouts, and takes only a transport from its caller. Its tests pass `MockTransport`
  with responses written by hand, never copied from DSpace or e-INFRA. A test that calls
  a real service is marked `network` (decision 0020).
- **Models and rankings:** a program that uses a model checks the reference outputs of
  `explorer_models_local` when it starts and exits with 78 when they differ. A change of
  a ranking needs a new version of the step that causes it. A setup rewritten from
  experiment 05 carries a passed regression with its fingerprint (decision 0021).
- **API and web UI:** `apps/explorer-api/openapi.json` is generated from the code, never
  edited by hand. A breaking change of a released API needs a new path version (`/v2`).
  The web UI lives in `web/`, outside the workspace (decision 0022).
