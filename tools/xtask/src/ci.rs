//! The recipes of .github/workflows/ci.yml that `just check-changed` doesn't
//! run as `just <recipe>` on the whole workspace. The
//! `ci_matches_the_workflow` test fails while `check-changed` can't follow
//! ci.yml and .github/filters.yml with this table.

use sourceorigin_standard::check_changed::{Ci, Recipe, Run};

/// CI's recipes that run on the crates a change reaches, or only in CI.
pub(crate) const CI: Ci = Ci {
    recipes: &[
        Recipe {
            command: &["just", "test"],
            run: Run::Crates {
                libraries_only: false,
            },
        },
        Recipe {
            command: &["just", "build"],
            run: Run::InCi("bundles the debug build and its assets as an artifact"),
        },
    ],
};

#[cfg(test)]
mod tests {
    use sourceorigin_standard::workspace;

    /// Fails while `check-changed` can't follow ci.yml and filters.yml.
    #[test]
    fn ci_matches_the_workflow() {
        super::CI
            .check_workflow(workspace!().root())
            .expect("check-changed follows ci.yml and filters.yml");
    }
}
