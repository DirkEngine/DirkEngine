# DirkEngine's development tasks. `just` alone runs `validate`, the checks every
# change passes before review. CI runs the same recipes (.github/workflows/ci.yml).

default: validate

# Formats the sources, then runs every check CI runs.
validate: fmt lint standard test test-minimal doc doc-test audit unused

# Runs the engine from the workspace root, where it finds `assets/` and writes
# `saved/`; arguments go on to its CLI.
[positional-arguments]
run *ARGS:
    @cargo run --locked -p dirkengine -- "$@"

build:
    @cargo build --locked --workspace

# Type-checks every target with every feature, without linting or building.
check:
    @cargo check --locked --workspace --all-targets --all-features

# T3 Code runs this when it creates a worktree (t3.json), often for several at
# once, so the build runs at low priority on half the cores unless
# CARGO_BUILD_JOBS is already set.
# Builds a new worktree's workspace at low priority.
setup-worktree:
    @CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-$(( ($(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1) + 1) / 2 ))}" nice -n 10 just build

fmt:
    @cargo fmt --all

# CI checks formatting without modifying sources; `validate` uses `fmt`.
fmt-check:
    @cargo fmt --all -- --check

# The no-default-features pass leaves out dirk_editor, which always enables the
# engine's editor support. The workspace passes unify features across crates,
# so a crate can compile there only because another crate enables a feature it
# needs: linting each crate alone catches that.
# The standard's Dylint lints run last, on the nightly their library pins, with
# every feature, with warnings denied.
# Clippy with warnings denied: every target, both feature sets, each crate alone; then Dylint.
lint:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
    cargo clippy --locked --workspace --exclude dirk_editor --all-targets --no-default-features -- -D warnings
    for manifest in apps/*/Cargo.toml crates/*/Cargo.toml tools/*/Cargo.toml; do
        cargo clippy --locked --manifest-path "$manifest" --all-targets -- -D warnings
    done
    CARGO_NET_GIT_FETCH_WITH_CLI=true DYLINT_RUSTFLAGS='-D warnings' cargo dylint --all -- --locked --workspace --all-targets --all-features

# Arguments replace `--workspace`, such as `just test -p dirk_events -E 'test(flush)'`.
# The tests with every feature; arguments go on to nextest.
[positional-arguments]
test *ARGS='--workspace':
    @cargo nextest run --locked --all-features "$@"

# The tests again with no default features.
test-minimal:
    @cargo nextest run --locked --workspace --exclude dirk_editor --no-default-features

# Rustdoc warnings, such as broken intra-doc links, fail the build.
doc:
    @RUSTDOCFLAGS='-D warnings' cargo doc --locked --workspace --no-deps --all-features

doc-test:
    @cargo test --locked --workspace --doc --all-features

# Advisories, licenses, bans and sources, as deny.toml configures them, for
# every workspace member, including crates the binary doesn't depend on.
audit:
    @cargo deny --workspace check -D warnings

# Dependencies a crate declares but never names.
unused:
    @cargo machete

# The standard's rules and DirkEngine's; `cargo xtask standard rules` lists them,
# and `cargo xtask standard --fix` makes the fixes that need no judgement.
standard:
    @cargo xtask standard

# CI's quick checks, for only what changed since the merge base with a branch
# (origin/main unless named).
[positional-arguments]
check-changed *ARGS:
    @cargo xtask check-changed "$@"
