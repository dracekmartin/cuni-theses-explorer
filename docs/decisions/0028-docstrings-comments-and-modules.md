# 0028: Docstrings, comments and modules

Date: 2026-11-29. Status: accepted. Replaces the rules of decision 0012 on docstrings and
comments. The rest of decision 0012 stays.

## Context

Decision 0012 asked for a docstring on every public module, class, function and method,
and for comments of one line. Ruff checks that a docstring exists and has the right form,
not what it says. On 2026-11-29, 38 of the 162 docstrings of functions in `main` only
repeated the name of the function. Several comments did not explain the line below them,
and one only translated the condition below it into English.

A review of the code found knowledge kept in several places at once. Two modules knew
which fields of a record decide access, the JSON with the files of a version was written
in one module and read in another, three queries repeated the rule of a public thesis,
and two modules and two tests numbered the advisory locks. Two copies of such knowledge
drift apart without anyone noticing.

## Decision

The rules hold for the code that ruff checks for docstrings: `libs/`, `apps/`, `tools/`
and any new folder, outside `experiments/`, `eval/` and the tests. The reader of the
documentation knows Python and the domain of the project, sees the file for the first time
and does not have the conversation in which the code was written. The documentation tells
what the code does not show quickly: why a thing exists, what exactly it returns and why
it behaves as it does.

- **Where:** every module, package, public class and public function has a docstring.
  A public method has one only where it says more than its name and types, so ruff `D102`
  is off. A method of a `Protocol` and an abstract method always have one, and their
  implementations do not repeat it. Ruff cannot tell these methods apart, so the review
  checks them. A public method whose name and types say everything counts as documented
  in the sense of `CLAUDE.md`. `__init__`, which the docstring of its class describes,
  magic methods and names with a leading underscore need none.
- **Form:** the Google convention. The first line is one sentence that says what the
  function returns or does, and it fits on that line. A longer docstring continues after
  a blank line. `Args`, `Returns` and `Raises` appear only where the name and the type do
  not say enough, an `Args` section lists every argument, and types stay in the
  annotations.
- **Module:** the docstring says what the module is responsible for, and why it is a unit
  of its own when the code around it does not make that clear. Then it gives the fact that
  a reader needs before the code, such as how the data are stored, which code alone writes
  them or what never happens.
- **Class:** the docstring says why the class exists and what one instance stands for.
  A class of configuration says which part of which file it reads. What holds for a group
  of classes is said once, in the module, in the class that holds them or in their common
  base.
- **Function:** the docstring says what exactly the function returns or changes: what is
  in it, in which order and what is left out. Then it names edge cases and the reason for
  behavior that surprises. It gives an example of input and output where the form of the
  output is not clear without one, which is common for a function that turns data from
  one form into another.
- **Terms:** a term of the project is explained in one sentence only where the design of
  the module or class rests on its meaning. The glossary of `docs/architecture.md` holds
  the rest. General terms and known technologies are not explained.
- **Comment:** it stands right above the line that it explains, or above the first line of
  a block, and then it speaks of the whole block. It gives the reason that the code does
  not show, with its consequence. A comment that only says in words what the line below
  does is deleted or replaced by the reason. It has as many sentences as the reason needs,
  usually one. A comment on a field or a constant says what the value means when the name
  does not: the unit, the source, or what an empty value or zero means.
- **Source of a reason:** the code, the documentation, a decision record or a measurement.
  A reason without a source is not written into the code. It stays an open question for
  the review of the change until someone confirms it.
- **Writing:** whole sentences with a verb that names what the code does, such as a call,
  a write or a returned value. Verbs such as derive, serve or handle name nothing. A type,
  function or parameter appears under its name in code notation. No expressions that the
  code or a conversation coined and a reader does not know, and none in log messages
  either. A caller is named only where it explains why the thing exists.
- **Names:** a name says what a thing does or is, and clarity wins over brevity. A function
  or method is named after what it does, such as `current_build` or `find_…` for one that
  returns an existing thing, `build_…` for one that builds a new thing, and `mark_…` or
  `delete_…` for one that changes state. A bare noun names only a property or an
  attribute. A word that reads as a verb, such as `build`, `run` or `check`, does not name
  a thing that does not do it.
- **Modules by purpose:** a module groups code by its purpose, not by the type of its
  input and not as a collection of helpers. One piece of knowledge lives in one place and
  the rest use it: a rule, a list of fields, a constant, a condition in SQL, the format of
  a stored file or column, the numbers of locks. A function that only another module calls
  and that shares nothing with its neighbors goes to its caller or to the module of its
  purpose. When the docstring of a module cannot be written without a list of unrelated
  things, the split is wrong, and the docstring must not hide it.

Three checks read the content, which ruff cannot:

- `tools/docs.py` lists the docstrings under their declarations and each comment with the
  line of code that it explains, without the rest of the code. The author reads this
  listing in place of the diff when a change rewrites documentation.
- The review that Claude runs before each commit (the skill `/rw`) gives the diff to
  a skeptic agent. It reads every added or changed comment before the code around it,
  writes down what it understood, and then compares it with the code. For each verb it
  points to the code that does it.
- An audit (the skill `/audit-comment`) gives the listing to a reader who does not open the
  code. A wrong guess or a "don't know" means the text is rewritten.

Both skills belong to the Claude Code setup of the author and live outside the repository.
A person does the same check by reading the listing of `tools/docs.py` before the code.

## Consequences

- Docstrings of public methods that only repeat the name are deleted, and names that break
  the rule are changed, in the next pass over each folder.
- The knowledge that the review found in several places moves to one module, each move in
  a commit of its own, with no change of behavior.
- Ruff checks the presence and the form of the docstrings of modules, packages, public
  classes and public functions, and no longer of methods. Whether a docstring is true, and
  whether a method of a `Protocol` has one, rests on the review and the listing.
- `.claude/rules/application.md` carries the short form of these rules.

## Alternatives considered

- **A docstring on every public member, as before.** It brought filler: 38 of 162
  docstrings of functions only repeated the name.
- **A reader without the code in every review.** It would need one more agent in each
  review only for the comments, and the author turned it down. The skeptic reads the
  comments before the code instead, and the blind reader stays in the audit.
- **Comments of one line.** A reason squeezed into one line was harder to understand than
  two clear sentences.
