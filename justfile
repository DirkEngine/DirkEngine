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
# Clippy with warnings denied: every target, both feature sets, each crate alone.
lint:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
    cargo clippy --locked --workspace --exclude dirk_editor --all-targets --no-default-features -- -D warnings
    for manifest in apps/*/Cargo.toml crates/*/Cargo.toml tools/*/Cargo.toml; do
        cargo clippy --locked --manifest-path "$manifest" --all-targets -- -D warnings
    done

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

# Advisories, licenses, bans and sources, as deny.toml configures them.
audit:
    @cargo deny check -D warnings

# Dependencies a crate declares but never names.
unused:
    @cargo machete

# The engineering standard's rules; `cargo xtask standard rules` lists them,
# and `cargo xtask standard --fix` makes the fixes that need no judgement.
standard:
    @cargo xtask standard

# CI's quick checks, for only what changed since the merge base with a branch
# (origin/main unless named).
[positional-arguments]
check-changed *ARGS:
    @cargo xtask check-changed "$@"

# Clean only a linked worktree's local Cargo output when T3 Code settles it.
settle-worktree:
    #!/usr/bin/env bash
    set -euo pipefail
    [[ -f .git ]] || exit 0
    git_dir=$(git rev-parse --absolute-git-dir)
    common=$(git rev-parse --path-format=absolute --git-common-dir)
    [[ "$git_dir" != "$common" ]] || exit 0
    command -v flock >/dev/null || exit 0
    dir=target
    tag="$dir/CACHEDIR.TAG"
    [[ ! -L "$dir" && -f "$tag" && ! -L "$tag" ]] || exit 0
    grep -q '^Signature: 8a477f597d28d172789f06886806bc55' "$tag" || exit 0
    tracked=$(git ls-files -- "$dir")
    [[ -z "$tracked" ]] || exit 0
    for lock in "$dir"/*/.cargo-lock "$dir"/*/*/.cargo-lock; do
        profile=${lock%/*}
        [[ -f "$lock" && ! -L "$lock" && ! -L "$profile" && ! -L "${profile%/*}" ]] || continue
        (
            flock -n 9 || exit 0
            if [[ -e "$profile/.cargo-build-lock" ]]; then
                [[ -f "$profile/.cargo-build-lock" && ! -L "$profile/.cargo-build-lock" ]] || exit 0
                exec 8<"$profile/.cargo-build-lock"
                flock -n 8 || exit 0
            fi
            rm -rf -- "$profile"/{.fingerprint,build,deps,examples,incremental}
        ) 9<"$lock"
    done
