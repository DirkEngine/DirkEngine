---
name: cleanup
description: >
  Run the monthly cleanup of the whole repository: an audit that measures the
  code, checks the standard's judgement rules, and finds the rules that cause
  the most friction and the ones that are missing, then a pass where one agent per area opens focused,
  reviewed refactor PRs, a boundary lane cleans up between the areas, and
  every bug found gets an issue and a fix PR. Use when asked for a cleanup or
  refactor pass, an audit, a conformance check or codebase stats, or to
  deduplicate or simplify the repository as a whole. Not for cleaning up a
  single PR or file, nor for asking whether code should exist: that is the
  `review-pass` skill.
---

<!-- Synced from the sourceorigin-standard crate by `cargo xtask standard skills`: change it there, not here. -->

# Cleanup

You orchestrate a cleanup of the whole repository in two parts: an audit,
then a cleanup pass. Run both unless the owner asks for one. Delegates write
the code, because each area, theme and fix is a separate piece in its own
worktree, and your context has to hold the ledger and every review for the
whole pass. You split the work, brief them, route reviews and report.

The repository's own facts come from its files: `AGENTS.md` names the issue
tracker, the surfaces, the hazards, the files nobody edits and how to
validate a change; `standard.toml` and `budget.toml` how it applies the
standard; `cargo metadata` its crates.

Delegates run on two models. The implementation model, the latest Claude
Opus, runs implementation, research and audit threads. The review model,
the latest Gemini Neon, runs reviews and checks reported bugs. Call
`orchestrator_capabilities` once, at the start, for their current names.

Work from a checkout of `origin/main` that contains this skill, since the
delegates read their briefs from it. Keep a ledger in your scratchpad: each
agent, branch, PR, review state and finding, and the files each task holds.
Files are free once the task holding them has reported and its PRs touching
them have merged. Start no task on files that aren't free. A forced edit
outside an area (a renamed item's callers, a docs reference) is the
exception: the agent holding those files rebases over it.

A T3 restart can end a delegate's run without a report, and then no
completion wakes you. So each time you wake, and after compaction or a usage
limit, list your delegates' threads (`t3_thread_list` with
`includeSubagents`) and compare them with the ledger. A delegate is lost when
its latest run ended cancelled, interrupted or failed without a final report,
and no newer run follows: T3 resumes some on its own, so read the thread
first. Resume a lost delegate with `t3_thread_send` to its thread, which
keeps its context and worktree, telling it to check its worktree and
continue. If it can't resume, start a replacement with the same brief plus
what its thread shows it had done: its branch, commits and PRs, which it
continues from. Restart only what didn't finish.

## Audit

1. Measure: `python3 -I .agents/skills/cleanup/scripts/stats.py .
   --since <commit> --json <scratchpad>/stats.json`, where `<commit>` is
   where the last cleanup pass ended: the merge of its last PR, which its
   issue links. Without one, take `origin/main` a month back: `git rev-list
   -1 --first-parent --before=<date> origin/main`. Not where the last pass
   started, which still holds what that pass removed. It needs `cloc`. It
   prints the duplicated lines then and now, and the files where they grew
   most, and the longest functions outside tests: a pointer for reading, not
   a cap, since the standard sets none. Chart the result with `html_preview` and `html_render`, including
   growth over time from the JSON.
2. Measure the standard's friction: `cargo xtask standard report >
   <scratchpad>/report.json`. Rank the rules by their deviations (a
   whole-repository one above one scoped to `paths` or `crates`) and
   violations, and the lints by how many `#[expect]` attributes name them and
   whether `[workspace.lints]` allows them. Read the deviations' reasons,
   and each lint's `#[expect]` reasons, which the report counts by reason
   under `expects`. A lint whose exceptions repeat one
   reason is wrong in a case it should spare, so it is a candidate to change
   in the standard, not to keep excepting: "A lint that is wrong more than
   once is changed here instead", as sourceorigin-standard's
   `lints/README.md` says. Each rule or lint near the top is a candidate:
   change it, delete it, narrow its deviation, or keep it and fix the code.
3. Find the missing rules: run the `correct` skill over the history since
   the last cleanup pass (its issue's date, or a month without one), and
   have it report, not fix. Each mistake class it reports is a candidate.
   The friction ranking finds the rules that cost too much; this finds the
   rules that are missing.
4. Read the output, then check what the scripts can't count:
   - coverage, as `AGENTS.md` says to measure it
   - unused code and dependencies, with `just unused`
   - generated files missing from `.gitattributes`
   - which `expect` calls can really panic
   - the code repeated in the files whose duplication grew most, and
     whether one helper or type should own it. A renamed file shows its
     whole duplication as growth.
   - the judgement checks in `references/checks.md`, sampled across the
     repository, to rank where the pass should look first
5. Send the owner the charts, the friction ranking with the mistake classes
   beside it, and a ranked list of suggestions, each with the numbers and
   paths behind it. Open nothing yet.
6. For each suggestion the owner picks, start a thread with
   `t3_thread_launch`. Use the implementation model in a worktree off
   `origin/main`. Its message stands alone: the goal, the numbers, the scope
   and what to report. A thread that checks many sites reports a table of
   each site, its verdict and why. Every audit thread holds its files in the
   ledger like any task: one that edits an area's files, such as adding that
   area's tests, starts once the area agent's PRs merge, or goes into the
   area agent's task. A rule the owner wants changed or deleted, and a
   mistake class that belongs in every repository, get an issue in
   sourceorigin-dev/standard instead, since the rules live there.

Changes that move code in many areas, such as file splits, merge before the
cleanup pass starts or go into the area agents' tasks.

## Cleanup pass

### Split

Split the repository into areas: one per workspace member (`cargo metadata`)
or top-level directory, as `stats.py` groups them. Split an area over about
30,000 lines of source and tests along a module boundary (`stats.py` lists
the modules of large areas), and merge small areas. A last area, tooling,
holds every other hand-written file: CI, root files, scripts. Every file has
exactly one owner. Each area takes the Conventional Commit scope its crate
uses, or none (`refactor: …`). An area merged from several crates titles
each PR with the scope of the crate it changes.

Nobody edits generated files (`.gitattributes` marks them), the skills
synced from the standard (each one's `SKILL.md` says so below its front
matter, as this one's does), migrations or the other files `AGENTS.md` says
never to change. `docs/` and Markdown belong to the docs lane, a
repository's own skills included, and those skills' scripts belong to
tooling.

Before you start the agents, run `just validate` on `origin/main`. If it
fails, as it can under a new stable Clippy, have one implementation
delegate fix it in a PR, review and ship it as in Review, and ask the owner
to merge it first.

Open one issue for the pass, where `AGENTS.md` says issues live, and note its
id `<n>`. Each PR says `Part of <n>`. Each area agent opens several focused
PRs, on branches named `refactor/cleanup-<YYYY-MM>-<area>-<topic>`. Tell the
owner the split in one message and start without waiting.

Every worktree compiles the workspace in its own target directory, on a
machine with no swap. Pick one `CARGO_BUILD_JOBS` value for every agent that
compiles, and pass it to each. 4 suits 8 implementers and their reviewers on
16 cores and 58 GB. Run at most 8 reviews at a time.

### Start the agents

For each area, start a `delegate_task` on the implementation model with
`isolation: "worktree"` and `role: "implementation"`.
The task says to follow `.agents/skills/cleanup/references/agent-brief.md`.
It names the area, paths, packages, branch prefix, title scope, the pass's
issue, what the other areas own, and `CARGO_BUILD_JOBS`. Every other task,
reviews, audit threads, the docs lane and the fixes included, repeats the
agent brief's rule on subagents and pending work. Every task that opens a
PR says its description fills every heading of the repository's
`.github/pull_request_template.md`, with the lines its brief asks for under
them: the `pr-body` check fails a description that leaves one out.

Start a docs lane the same way, on `docs/cleanup-<YYYY-MM>`. It follows the
`docs` skill, answers the docs and skills checks of `references/checks.md`,
fixes drift between the docs and the code, runs the repository's docs check
and opens a draft PR. It reports stale `///` comments and CLI help instead of
editing them: those sit in the area agents' files and may feed generated
references.

### Review

Review each focused PR on its own as its agent reports it. Call
`link_pull_request` and start a review: a `delegate_task` on the review
model with `role: "review"`, `isolation: "worktree"` and
`target.options: { thought_level: "high" }`. It follows
`.agents/skills/cleanup/references/review-brief.md`. Give it the PR number,
the head SHA, the base branch (the parent PR's branch for a stacked PR),
`CARGO_BUILD_JOBS`, and a focus list: every "unchanged" claim in the PR
description, and every merged helper or test that could have changed
behaviour.

You watch CI, not the delegates: they push and report without waiting on
it. `watch_pull_request` each PR once you link it, and when a check fails,
read its log with `ci_logs` and send the failure to the thread of the
delegate that owns the PR. A delegate that waits on CI holds its memory and
a slot for nothing, and a T3 restart loses the wait.

- Check each finding against the code before acting on it.
- Send real findings to the implementer's thread with `t3_thread_send`.
- After a fix that rewrites code, run a new, narrower review.
- A review is clean when its latest round has no blocker or should-fix.
  Nits don't start another round, and a score doesn't gate it. A PR that
  still has should-fix findings after three rounds, or a docs PR that spans
  many crates, splits by crate.
- Judgement calls go to the owner, with your recommendation.
- If the review model is over its limit and the limit resets within about an
  hour, wait: T3 resumes the delegate then. Otherwise stop the delegate with
  `task_cancel`, so it can't report after its replacement. Then review on the
  implementation model, and say so.

The docs lane's PR changes wording on purpose, so its reviewer works
without the review brief. Its task says to work at the head SHA without
pushing or commenting, check each changed claim against the code, check the
wording against the `docs` skill, and run the repository's docs check. It
reports findings with severity and `file:line`.

Every PR of the pass stays a draft: the owner marks it ready, or asks you
to. Repositories that run slow jobs only on ready PRs say so in `AGENTS.md`,
and the delegates run those jobs' commands themselves (the agent brief says
so). When a PR's review is clean, it is rebased and its two required checks,
`ci` and `standard / pr-checks`, pass, update its `[!NOTE]` line to name who
reviewed it and list it in the report as ready. A PR that adds an exception
waits for the `approved-exception` label: ask the owner for permission to
add it, add it only once they grant it, and never have a delegate add it.
The owner merges.

When the owner asks you to mark PRs ready, mark a few at a time, and the
next once their slow jobs have started: the slow jobs share a small pool of
runners, and a job that waits too long, such as a macOS one, is cancelled
before it starts.

When something lands on `main`, have each agent rebase and apply its cleanup
to the new code, and start the boundary themes and fixes whose files are now
free. Check that each open PR still applies: one `main` has superseded, such
as a dependency bump or a fix that landed another way, goes to the owner to
close. Review any logic the rebase merged. Suggest merging the crates others
depend on first.

### Boundary lane

The area agents each see one area. Alongside them, start one more delegate
on the implementation model, `role: "research"`, to look at how the areas
fit together, against the architecture pages of the developer guide:

- the dependency direction between the crates, and logic in the wrong crate
- public items no other crate needs, and the published crates' public API
- types, conversions and helpers duplicated across crates or languages
- what each surface in `AGENTS.md` reimplements instead of sharing
- errors that lose their context at a crate boundary
- the surfaces and duplication checks of `references/checks.md`, across areas

It edits nothing. It reports themes, each with the files involved and the
change it proposes. Add the cross-area issues the area agents report to that
list. Themes that need a design decision, or change a published crate's API,
go to the owner first.

Once a theme's files are free, start one implementation delegate per
theme. Merge themes that share files, or run them one after another. Each
follows the agent brief, with the theme's files as its area, and opens
focused PRs on `refactor/cleanup-<YYYY-MM>-boundary-<topic>`. Review them
like the others.

### Bugs

Every bug an agent or reviewer reports gets an issue and a fix PR:

1. Check it against current `main`, with a review-model delegate when there
   are many.
   Merge duplicate reports, and ask the owner about anything that might be
   intended. A vulnerability, anything an attacker could exploit, stops
   here: tell the owner only, and open no issue or PR (`SECURITY.md`).
2. Open an issue of type bug where `AGENTS.md` says issues live, or reuse
   the one that exists. Include the `file:line`, what goes wrong and how to
   reproduce it. If the existing issue is assigned or has a linked PR, note
   it in the ledger and start no fix.
3. Once its files are free, start an implementation delegate in a
   worktree, on `fix/<topic>` from a freshly fetched `origin/main`, with the
   issue and `CARGO_BUILD_JOBS`. It proves the fix: a test that fails
   without it, or, where a permanent test would guard no realistic
   regression, a throwaway test or a reproduction whose output before and
   after the fix the PR shows. It commits a test only when it guards a
   regression that types, lints and existing tests miss. It makes the
   smallest fix,
   updates the docs it affects, runs the agent brief's checks, and opens a
   draft PR with `file-pr` that says `Fixes <issue>`.
4. Review and ship it as in Review, but without the review brief, which
   treats any behaviour change as a finding. The reviewer's task says to
   work at the head SHA without pushing or commenting, revert the fix
   locally to check the test then fails, or that the output matches the
   PR's before output, and check the fix is correct and minimal and nothing
   else changed. It reports findings with severity and `file:line`.

Run at most 3 fixes at a time.

### Report

When every area and docs PR is reviewed and green, send the owner one
report:

1. The PRs by area: link, lines added and removed, merge order, and the PRs
   that are stacked.
2. Decisions only the owner can make, with your recommendation.
3. The bugs: each one's issue, fix PR and state.
4. The boundary themes, and which ones wait for the area PRs.
5. The standard's friction and gaps: the rules and lints to change or
   delete, the workarounds the agents found, the mistake classes the audit
   found, and the issues opened in sourceorigin-standard.
6. Other design issues, and judgement checks the pass left open.
7. Features missing from a surface in `AGENTS.md`, checked against current
   `main`.

Number the items `NEW-1`, `NEW-2` and so on, never `#1`, which GitHub links
to an issue or PR.

### After the merge

Rerun the stats and the report, and compare them with the audit. Report
again when the boundary and fix PRs are reviewed and green. Then offer these
follow-ups, and start each one only when the owner asks:

1. A doc-comment PR for what the docs lane reported. It changes generated
   references on purpose.
2. Issues for the surface gaps.
