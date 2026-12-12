---
name: review-pass
description: >
  Review the whole repository, or the paths the owner names, for code that
  shouldn't be there: dead code, redundant checks and logic, abstractions
  and options nothing needs, handling for cases that can't happen, and
  designs that could be simpler. Reviewers read every file, a second model
  tries to refute each finding, and the owner gets one ranked list of
  suggestions, then picks the ones to ship as pull requests. Use when asked
  for a review pass, a code review of the repository or an area, or what
  could be removed or simplified. Not for a single pull request's diff, nor
  for the monthly cleanup, which refactors without asking whether the
  behaviour should exist.
---

<!-- Synced from the sourceorigin-standard crate by `cargo xtask standard skills`: change it there, not here. -->

# Review pass

You orchestrate a read-only review of the repository, then ship what the
owner picks. The cleanup pass keeps behaviour and makes the code simpler;
this pass asks whether the code, and the behaviour, should exist at all. Its
value is in suggestions the owner can trust, so every finding carries its
evidence and survives a second model's attempt to refute it before the owner
sees it.

The repository's own facts come from its files, as in the `cleanup` skill:
`AGENTS.md` for the issue tracker, the surfaces, the hazards and the files
nobody edits, and `cargo metadata` for its crates.

Delegates run on the cleanup pass's two models, which the `cleanup` skill
names. The review model reviews the areas. The implementation model verifies
the findings and writes the fixes, so each finding is checked by a model
that didn't make it. Call `orchestrator_capabilities` once, at the start,
for their current names.

Work from a checkout of `origin/main` that contains this skill. Keep a
ledger in your scratchpad, and recover lost delegates, as the `cleanup`
skill's opening section says. Every task you start repeats the cleanup agent
brief's rule on subagents and pending work, and gets `CARGO_BUILD_JOBS`. Run
at most 8 delegates at a time, across Review and Verify.

## Review

1. Split the scope into areas: the whole repository unless the owner names
   paths, one area per crate or top-level directory, those over about 30,000
   lines split along a module boundary, and a tooling area for the rest,
   docs and Markdown included. Leave out the files nobody edits, which the
   cleanup pass's Split section lists. Every other file has exactly one
   reviewer. Pick `CARGO_BUILD_JOBS` as that section does.
2. For each area, start a `delegate_task` on the review model with the
   `role` and `target.options` the cleanup pass's Review section gives its
   reviews, without a worktree: it only reads your checkout of
   `origin/main`, so keep that checkout on it until the reviews and
   verifications end. The task says to follow
   `.agents/skills/review-pass/references/reviewer.md`, and names the area
   and its paths and what the other areas hold.
3. Merge each report into the ledger as it arrives. Number each finding
   `REVIEW-1`, `REVIEW-2` and so on, never `#1`, which GitHub links to an
   issue or PR. Merge duplicates, and findings from several areas that are
   one change. Add each cross-area note to the findings of the area it
   names.

## Verify

For each area with findings or bugs, start one `delegate_task` on the
implementation model with `role: "research"`, without a worktree. Its task
gives the findings and bugs with their evidence. It says to edit nothing,
push nothing and comment nowhere, to read the "What is not a finding" and
"Evidence" sections of `.agents/skills/review-pass/references/reviewer.md`,
to reproduce each bug with a command that writes nothing, and to refute each
finding by breaking its evidence: a use the searches missed (a test of the
item alone is not a use), an input that reaches the case, a case where the
two places disagree or which error wins changes, or a reason for the code
that still holds.

It reports each finding as holds, refuted (with the evidence) or the owner's
call (with the question), and corrects the proposed change where it is
wrong. A simpler design that crosses a crate boundary, and any change to a
wire format or a published crate's public API, is the owner's call. It
reports each bug as reproduced (with the command), not reproduced (with what
it tried), or needing a test (and why), which its fix PR writes.

## Report

Send the owner one report, in this order:

1. The findings that hold, ranked by what they remove or simplify against
   the risk of the change. Each gives its number, `file:line`, its kind,
   what is wrong, the evidence, the proposed change, the lines it removes,
   and whether it changes behaviour, and for whom.
2. The owner's calls, each with its question and your recommendation.
3. Bugs found along the way: `file:line`, what goes wrong, and the
   verifier's reproduction or why it needs a test. A vulnerability goes to
   the owner only, never into an issue, PR or commit (`SECURITY.md`).
4. Patterns: a kind of finding that recurs across areas is a missing rule.
   Name it, with the places, as a candidate issue in
   sourceorigin-dev/standard.
5. The refuted findings and the bugs that didn't reproduce, one line each,
   so the owner sees what was checked.

Open nothing yet. The owner picks.

## Ship

For the findings the owner picks:

1. Open one issue for the pass where `AGENTS.md` says issues live, and note
   its id `<n>`.
2. Group them into focused PRs: one kind of change in one part of the code
   each, no two sharing a file unless one is stacked on the other. Start no
   task on files another task holds.
3. For each group, start a `delegate_task` on the implementation model with
   `isolation: "worktree"` and `role: "implementation"`, at most 8 at a
   time, on `<type>/review-<YYYY-MM>-<topic>`, the title's type without `!`,
   from a freshly fetched `origin/main`. Its task gives the findings, their
   evidence, the verifier's notes and the pass's issue, and follows the
   cleanup agent brief's Rules, Checks and Delivery, with these differences:
   the findings are its area and its PR; it changes only the behaviour the
   owner approved, and updates the docs, doc comments, help and generated
   references of what it removes; its checklist answers are for that change;
   and its title takes the type of what it changes: `refactor` when no
   behaviour changes, otherwise the type of the change, such as `feat!` when
   it removes something a user or a published crate's caller could reach.
   Its description says `Part of <n>` and, for each finding, what it removed
   and the evidence that nothing needed it.
4. Review and ship each PR as the cleanup pass's Review section says. A PR
   that changes no behaviour is reviewed with the cleanup review brief, and
   its focus list names each test removed with its dead item as expected.
   The reviewer of any other gets the approved findings and the verifier's
   notes, works at the head SHA without pushing or commenting, checks that
   each change is the one the owner approved and nothing else changed, and
   reports findings with severity and `file:line`.
5. Each bug the owner wants fixed gets an issue and a fix PR, as the cleanup
   pass's Bugs section says.

When every PR is reviewed and green, report the PRs with their links, lines
added and removed, merge order and stacks. The owner merges.
