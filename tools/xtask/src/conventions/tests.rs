use std::path::PathBuf;

use super::{ErrorLibrary, Source, Workspace};

/// A workspace of one library, `lib`, that depends on `thiserror`, with
/// `files` as its sources.
fn workspace(files: &[(&str, &str)]) -> Workspace {
    Workspace {
        error_libraries: vec![ErrorLibrary {
            name: "lib".to_owned(),
            src: PathBuf::from("crates/lib/src"),
        }],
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
        (&[("crates/lib/src/errors.rs", ERRORS)], &[]),
        (
            &[("crates/lib/src/lib.rs", "")],
            &[
                "crates/lib/src/errors.rs:1: [errors-module] `lib` depends on `thiserror` but has no",
            ],
        ),
        (
            &[(
                "crates/lib/src/errors.rs",
                "#[derive(thiserror::Error)] enum Error {} pub type Result = u8;",
            )],
            &[
                "crates/lib/src/errors.rs:1: [errors-module] declares no `pub enum Error`",
                "crates/lib/src/errors.rs:1: [errors-module] declares no `pub type Result<T>`",
            ],
        ),
        (
            &[
                (
                    "crates/lib/src/errors.rs",
                    "#[derive(thiserror::Error)] pub enum Error {}
                    #[derive(thiserror::Error)] pub struct NativeError;
                    pub type Result<T, E = Error> = std::result::Result<T, E>;",
                ),
                (
                    "crates/lib/src/parse.rs",
                    "#[derive(Error)] struct ParseError;",
                ),
            ],
            &[],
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
        fn safe() {}
        mod inner { impl Buffer { unsafe fn method() {} } }
        trait Device { unsafe fn create(&self); }
        impl Device for Gpu { unsafe fn create(&self) {} }
    ";
    let violations: Vec<String> = workspace(&[
        ("crates/lib/src/errors.rs", ERRORS),
        ("crates/other/src/lib.rs", source),
    ])
    .check()
    .iter()
    .map(ToString::to_string)
    .collect();
    let mut flagged: Vec<&str> = violations
        .iter()
        .filter_map(|violation| violation.split('`').nth(1))
        .collect();
    flagged.sort_unstable();
    assert_eq!(flagged, ["bare", "create", "method"], "{violations:#?}");
}
