---
name: standard
description: >
  Work with the engineering standard: the rules `just standard` checks, the
  Dylint lints CI runs, and the pull-request checks. Read a violation and fix
  it, make the mechanical fixes with `--fix`, and know what to do when a rule
  gets in the way. Use when `just standard`, a Dylint lint or a PR check
  fails, before adding a deviation, an `#[expect]`, a workspace `allow`, an
  `// INVARIANT:`, `// wall-clock:` or `// EXTERNAL:` comment, or when adding
  or changing a rule in sourceorigin-standard.
---

<!-- Synced from the sourceorigin-standard crate by `cargo xtask standard skills`: change it there, not here. -->

# Work with the standard

The standard is the `sourceorigin-standard` crate. Its README lists every
rule, and so does `cargo xtask standard rules`. It reaches a repository in
three ways:

- **Rules:** `just standard` runs them (`cargo xtask standard`), and so does
  CI, on every change.
- **Dylint lints:** the rules that need types, in one library,
  `standard_lints`. CI runs them, and a warning fails the build. One
  replaces a Clippy lint that can't be configured to spare what it spares:
  `map_err_ignore`, which spares an error that carries nothing. A workspace
  that loads them sets Clippy's to `allow`, and an exception names the
  Dylint lint. Nothing caps a function's length, so Clippy's
  `too_many_lines` is `allow` too, and so is `trivially_copy_pass_by_ref`,
  as serde passes a field by reference to the functions its attributes
  name.
- **PR checks:** the `standard / pr-checks` workflow checks the pull request
  itself: its title and description, a Dependencies section for a new
  dependency, a Measured section judging each hit of a changed rule or
  lint, approval for each exception it adds and each existing frozen file
  it changes, and a header comment saying what it changes atop each new
  frozen file.

A repository has two required checks: `ci`, for the code, and
`standard / pr-checks`, for the pull request. `standard.toml` at its root
holds how it applies the rules, and its `[pr-checks]` table the PR checks'
settings, such as the scopes a title may take. `budget.toml` holds each
crate's exact number of `#[expect]` lints, `// INVARIANT:`, `// wall-clock:`
and `// EXTERNAL:` lines, and each manifest's number of lints set to
`allow`.

## Fix a violation

A violation reads:

```text
crates/core/src/lib.rs:12: [rust-comments] <what is wrong, and how to fix it>
  If the rule is wrong here, ask the user, then add `rust-comments = { reason = "<why>", paths = ["crates/core/src/lib.rs"] }` …
```

1. Run `cargo xtask standard --fix` first. It makes the fixes that need no
   judgement and prints each one: `[lints] workspace = true`, a workspace
   lint at `deny` or `forbid` lowered to `warn`, a Clippy lint the standard
   turns off set to `allow`, a budget lowered to what a
   crate holds, a stale deviation removed, a synced skill rewritten. It never
   turns an `allow` into `warn`. Read its diff.
2. Fix each remaining violation as its message says, in the code it names.
3. Run `just standard` again until it passes.

A Dylint lint reports like a Clippy lint, with its fix in its message.

## When a rule gets in the way

Never work around a rule. A workaround passes the check and breaks what the
rule is for:

- splitting a doc comment or an inline test module only to stay under a cap;
- moving prose into a string literal, or a comment's words into a long
  name. A rename or reshape that makes the behaviour obvious without the
  comment is the fix, not a workaround;
- `let _ =`, a dummy use or a rename only to silence a lint;
- an `#[expect]`, a workspace `allow` or a raised budget in `budget.toml`
  without asking.

Stop instead, and ask the user. Name the rule, the place, and why the rule is
wrong there. Offer the narrowest way out first:

1. **A deviation for the one file or crate:** under `[deviations]` in
   `standard.toml`, `<rule> = { reason = "<why>", paths = ["<file or
   glob>"] }`, or `crates = ["<crate>"]`. The violation's message prints this
   form for its file.
2. **A deviation for the whole repository:** `<rule> = "<why>"`, only when
   the rule is wrong everywhere in it.
3. **A change to the rule for every repository:** a pull request to
   sourceorigin-standard, which each repository picks up with the new
   version.

A deviation, or an entry of its scope, that excuses no violation fails as
stale, and `--fix` removes it.

A lint has its own exceptions, each on the smallest item that needs it, with
a reason saying why the lint is wrong there:

- a Clippy or rustc lint: `#[expect(<lint>, reason = "<why>")]`;
- a Dylint lint: `#[cfg_attr(dylint_lib = "standard_lints",
  expect(<lint>, reason = "<why>"))]`;
- a lint outside the set the standard requires: `allow` in
  `[workspace.lints]`, the one reviewed place for a lint the repository
  doesn't want at all.

An `// EXTERNAL:` comment holds a fact forced on the code by a dependency,
platform, vendor or protocol it can't change, with a link to the issue, RFC
or vendor document that shows it: `rust-comments` fails one without a link.
A surprise in the repository's own code gets no comment: rename or reshape
it until it is obvious.

With the user's approval, make the exception or deviation in the same pull
request as the code that needs it, and say why in its description. A new
`#[expect]`, `// INVARIANT:`, `// wall-clock:`, `// EXTERNAL:` or workspace
`allow` raises its number in `budget.toml` (`[allow]` counts a manifest's by
its path): the same question.

Test code is the exception, and all of it is free. Clippy's
`allow-*-in-tests` cover only `#[test]` functions and `#[cfg(test)]`
modules, so the rest of the test code expects `clippy::expect_used`,
`clippy::panic` or `clippy::dbg_macro` without asking, and costs no budget:

- integration tests, in `tests/`, and benchmarks, in `benches/`;
- the helpers only they reach, such as `tests/common/mod.rs`;
- code a test feature compiles, such as
  `#[cfg(any(test, feature = "test-util"))]` fixtures.

Expect them once per file, as the file's `#![expect]` or on its `mod`
declaration, not on each function.

## Approval of an exception

The PR checks' `lint-exceptions` check fails a pull request that loosens a
rule: any change to `standard.toml`, `clippy.toml`, `deny.toml`,
`dylint.toml` or `.cargo/config.toml`, or a budget that rises, as one does for a lint newly
`allow`ed. A change to `standard.toml` that only removes deviations, removes
entries from their `paths` or `crates`, rewords a reason, or moves a
`[pr-checks]` setting to its stricter side, such as turning
`enforce-lint-exceptions` on or adding `measured-paths`, passes without
approval; a change to `approvers`, `issue-prefix` or `frozen-files` never
does. It passes once one of the `approvers` in `[pr-checks]` adds the
`approved-exception` label, which stands until a file the check flags, or
one whose exceptions the pull request changes, changes again: a push that
changes only other files keeps it, and one that changes `budget.toml` or a
file holding an approved `#[expect]` needs it added again, a rebase onto a
`main` that changed one of them included.

**Add the `approved-exception` label only with the user's permission**, and
never ask another agent to. You act with the owner's GitHub token, so the
check can't tell your label from theirs: adding it without permission forges
their approval. Ask the user for permission: name each exception the job's
summary lists, and why it is needed. Add the label only once they grant it.

## The synced skills

The skills in `.agents/skills/` whose `SKILL.md` says they are synced are
copies of the crate's. Don't edit them here: change them in
sourceorigin-standard. `cargo xtask standard skills` rewrites them from the
crate and marks each `linguist-generated` in `.gitattributes`, and the
`skills-synced` rule fails while a copy differs or isn't marked.

## Add or change a rule

Rules live in sourceorigin-standard. A rule goes to the first of these that
can express it: the types, rustc and Clippy settings, a rule in the crate, a
Dylint lint when it needs types, a PR check, the `cleanup` skill.

1. Add a variant to `rules!` in `crates/sourceorigin-standard/src/rules/mod.rs`.
   Its doc comment is the rule's text: what it reads and what fails. Its
   string is its name.
2. Write its check as a method on `Repository`, in a module of its own under
   `rules/`. It returns a `Finding` for each violation, whose message says
   how to fix it, and, when the fix needs no judgement, a `Fix` that
   `--fix` makes. Load what it reads in `Repository::load`.
3. Test it on a `Fixture` in `rules/tests/<rule>.rs`. Where the rule comes
   from a real mistake, the fixture reproduces it, from the commit or pull
   request that made it, so the check is proven to fail on that mistake.
4. Run `just readme`, which writes the rule's text into the crate's README.
5. In the pull request, say what each repository must change when it moves
   to the new version, and, under `## Measured`, list every hit the change
   adds or removes on each repository that uses the standard, judged
   `true positive` or `false positive: <what the pull request does about
   it>`, or write `No hits`. The `measured` check fails a change to a rule or lint
   without it.

A new Dylint lint ships at `Allow` for one release, report-only, and the
next release raises it to `Warn`. A change that makes a lint flag code it
didn't before lists each repository's new findings in its pull request.
`lints/README.md`, "A new lint, or a stricter one", says how.

### Loosen or remove a rule or lint

Each repository keeps the code an older version forced on it. A pull request
that loosens or removes a rule or lint says what they can undo, in a
`## Consumers can undo` section of its description:

- the shapes a repository may now revert, such as "exhaustive variant listings
  on an enum `dylint.toml` doesn't list";
- the exceptions it must remove: deviations and `#[expect]`s that no longer
  excuse anything, and every `expect(<lint>)` of a removed lint.

The `propagate` skill collects these sections when it moves a repository to
the new version.
