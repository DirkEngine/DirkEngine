use std::path::PathBuf;

use super::{Source, Workspace};

/// A workspace of `files`, each a path and its source.
fn workspace(files: &[(&str, &str)]) -> Workspace {
    Workspace {
        sources: files
            .iter()
            .map(|(path, text)| Source {
                path: PathBuf::from(path),
                file: syn::parse_file(text).expect("the fixture parses"),
            })
            .collect(),
    }
}

/// The sources of a workspace, and the start of each violation it holds.
type Case<'a> = (&'a [(&'a str, &'a str)], &'a [&'a str]);

const ERRORS: &str = "
    #[derive(Debug, thiserror::Error)]
    pub enum Error {}
    pub type Result<T> = std::result::Result<T, Error>;
";

#[test]
fn errors_module_flags_each_way_to_break_it() {
    let cases: &[Case] = &[
        (
            &[
                ("crates/lib/src/errors.rs", ERRORS),
                (
                    "crates/lib/src/version.rs",
                    "#[derive(Error)] pub struct ParseVersionError;",
                ),
                (
                    "crates/other/src/schedule.rs",
                    "#[derive(Error)] pub enum ScheduleError {}",
                ),
            ],
            &[],
        ),
        (
            &[(
                "crates/lib/src/errors.rs",
                "#[derive(thiserror::Error)] pub enum Error {}
                #[derive(thiserror::Error)] pub struct NativeError;
                pub type Result<T, E = Error> = std::result::Result<T, E>;",
            )],
            &[],
        ),
        (
            &[(
                "crates/lib/src/lib.rs",
                "mod inner { #[derive(Error)] pub enum Error {} }",
            )],
            &[
                "crates/lib/src/lib.rs:1: [errors-module] a crate's `Error` lives in `src/errors.rs`: move it to `crates/lib/src/errors.rs`",
            ],
        ),
        (
            &[(
                "crates/lib/src/errors.rs",
                "#[derive(thiserror::Error)] enum Error {}
                pub type Result<T> = std::result::Result<T, String>;",
            )],
            &[
                "crates/lib/src/errors.rs:1: [errors-module] make `Error` `pub`",
                "crates/lib/src/errors.rs:1: [errors-module] declares no generic `pub type Result` naming `Error`",
            ],
        ),
    ];
    for (files, expected) in cases {
        let violations: Vec<String> = workspace(files)
            .check()
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            violations.len(),
            expected.len(),
            "{files:?}: {violations:#?}"
        );
        for (violation, expected) in violations.iter().zip(*expected) {
            assert!(
                violation.starts_with(expected),
                "{violation} starts with {expected}"
            );
        }
    }
}

#[test]
fn safety_section_flags_unsafe_fns_without_one() {
    let source = "
        /// # Safety
        ///
        /// The caller holds the lock.
        unsafe fn documented() {}
        /// ## Safety
        unsafe fn subheading() {}
        /** Reads.

        # Safety

        The pointer is valid. */
        unsafe fn block() {}
        /// Writes.
        unsafe fn bare() {}
        /// #Safety
        unsafe fn unspaced() {}
        fn safe() { unsafe fn nested() {} }
        mod inner { impl Buffer { unsafe fn method() {} } }
        trait Device { unsafe fn create(&self); }
        impl Device for Gpu { unsafe fn create(&self) {} }
        trait Queue {
            /// # Safety
            unsafe fn submit(&self);
        }
        impl Queue for Gpu { unsafe fn submit(&self) {} }
    ";
    let violations: Vec<String> = workspace(&[("crates/lib/src/lib.rs", source)])
        .check()
        .iter()
        .map(ToString::to_string)
        .collect();
    let mut flagged: Vec<&str> = violations
        .iter()
        .filter_map(|violation| violation.split('`').nth(1))
        .collect();
    flagged.sort_unstable();
    assert_eq!(
        flagged,
        ["bare", "create", "method", "nested", "unspaced"],
        "{violations:#?}"
    );
}
