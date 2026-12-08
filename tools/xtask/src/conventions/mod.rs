//! `DirkEngine`'s own rules, which `cargo xtask standard` checks after the
//! standard's: the conventions particular to this repository that a type,
//! Clippy or the standard can't hold.

#![cfg_attr(
    dylint_lib = "standard_lints",
    expect(
        string_literal_logic,
        reason = "a linter compares source text with names"
    )
)]

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};
use cargo_metadata::{DependencyKind, MetadataCommand, TargetKind};
use syn::punctuated::Punctuated;
use syn::{Attribute, ImplItem, Item, Signature, Token, TraitItem, Visibility};

/// Declares [`Rule`]: each variant's doc comment is the rule's text, and its
/// string its name.
macro_rules! rules {
    ($($(#[doc = $doc:literal])+ $variant:ident = $name:literal,)+) => {
        /// A rule of `DirkEngine`'s own.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum Rule {
            $($(#[doc = $doc])+ $variant,)+
        }

        impl Rule {
            /// Every rule, in the order `cargo xtask standard rules` lists them.
            pub(crate) const ALL: &[Self] = &[$(Self::$variant),+];

            /// The rule's name, which its violations print.
            const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)+
                }
            }

            /// What the rule reads and what fails.
            const fn text(self) -> &'static str {
                match self {
                    $(Self::$variant => concat!($($doc),+),)+
                }
            }
        }
    };
}

rules! {
    /// A library that depends on `thiserror` declares its crate's error in
    /// `src/errors.rs`: a `pub enum Error` deriving `thiserror::Error`, and
    /// its alias `pub type Result<T>`. Other error types, such as a source
    /// the `Error` wraps, may live beside the code that raises them.
    ErrorsModule = "errors-module",
    /// Every `unsafe fn`, private ones included, has a `# Safety` section in
    /// its doc comment, saying what a caller must uphold. Clippy's
    /// `missing_safety_doc` checks only the public API. A trait impl's methods
    /// take their trait's.
    SafetySection = "safety-section",
}

impl fmt::Display for Rule {
    /// Writes the rule as `cargo xtask standard rules` lists it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "- `{}`: {}", self.name(), self.text().trim_start())
    }
}

/// A place that breaks a [`Rule`], and how to fix it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Violation {
    rule: Rule,
    path: PathBuf,
    line: usize,
    message: String,
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}: [{}] {}",
            self.path.display(),
            self.line,
            self.rule.name(),
            self.message
        )
    }
}

/// A Rust file of the repository, parsed.
struct Source {
    /// Its path from the repository's root.
    path: PathBuf,
    file: syn::File,
}

impl Source {
    /// Every item of the file, those of its inline modules included, in
    /// source order.
    fn items(&self) -> Vec<&Item> {
        let mut items = Vec::new();
        let mut pending: Vec<&Item> = self.file.items.iter().rev().collect();
        while let Some(item) = pending.pop() {
            if let Item::Mod(module) = item
                && let Some((_, content)) = &module.content
            {
                pending.extend(content.iter().rev());
            }
            items.push(item);
        }
        items
    }

    /// The line `span` starts on, counting from 1.
    fn line(span: proc_macro2::Span) -> usize {
        span.start().line
    }

    /// The names of the file's `unsafe fn`s without a `# Safety` section,
    /// outside trait impls, with their lines.
    fn unsafe_fns_without_safety(&self) -> Vec<(String, usize)> {
        let mut fns: Vec<(&[Attribute], &Signature)> = Vec::new();
        for item in self.items() {
            match item {
                Item::Fn(item) => fns.push((&item.attrs, &item.sig)),
                Item::Impl(item) if item.trait_.is_none() => {
                    fns.extend(item.items.iter().filter_map(|item| match item {
                        ImplItem::Fn(item) => Some((item.attrs.as_slice(), &item.sig)),
                        _ => None,
                    }));
                }
                Item::Trait(item) => {
                    fns.extend(item.items.iter().filter_map(|item| match item {
                        TraitItem::Fn(item) => Some((item.attrs.as_slice(), &item.sig)),
                        _ => None,
                    }));
                }
                _ => {}
            }
        }
        fns.into_iter()
            .filter(|(attrs, sig)| sig.unsafety.is_some() && !has_safety_section(attrs))
            .map(|(_, sig)| (sig.ident.to_string(), Self::line(sig.ident.span())))
            .collect()
    }
}

/// Whether `attrs` derive a trait named `Error`, such as `thiserror::Error`.
fn derives_error(attrs: &[Attribute]) -> bool {
    attrs
        .iter()
        .filter(|attr| attr.path().is_ident("derive"))
        .filter_map(|attr| {
            attr.parse_args_with(Punctuated::<syn::Path, Token![,]>::parse_terminated)
                .ok()
        })
        .flatten()
        .any(|path| {
            path.segments
                .last()
                .is_some_and(|segment| segment.ident == "Error")
        })
}

/// Whether the doc comment in `attrs` has a `Safety` heading, at any level.
fn has_safety_section(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| match &attr.meta {
        syn::Meta::NameValue(doc) if doc.path.is_ident("doc") => matches!(
            &doc.value,
            syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Str(text), .. })
                if text.value().lines().any(|line| {
                    let line = line.trim();
                    line.starts_with('#') && line.trim_start_matches('#').trim() == "Safety"
                })
        ),
        _ => false,
    })
}

/// The libraries [`Rule::ErrorsModule`] leaves out. `dirk_universe`'s one
/// error, `schedule::ScheduleError`, is its schedule's: the universe has no
/// crate-wide `Error`.
const ERRORS_MODULE_EXEMPT: &[&str] = &["dirk_universe"];

/// A library of the workspace that depends on `thiserror`.
struct ErrorLibrary {
    name: String,
    /// Its `src` directory, from the repository's root.
    src: PathBuf,
}

/// What the rules read of the workspace.
pub(crate) struct Workspace {
    error_libraries: Vec<ErrorLibrary>,
    sources: Vec<Source>,
}

impl Workspace {
    /// Reads the workspace at `root` with `cargo metadata`, and parses each
    /// Rust file git tracks or would track. A file that doesn't parse is
    /// left out: the standard's `rust-syntax` rule reports it.
    ///
    /// # Errors
    ///
    /// Fails when `cargo metadata` or `git ls-files` fails, or a file can't
    /// be read.
    pub(crate) fn load(root: &Path) -> Result<Self> {
        let metadata = MetadataCommand::new()
            .current_dir(root)
            .no_deps()
            .other_options(["--locked".to_owned()])
            .exec()
            .context("run cargo metadata")?;
        let root = metadata.workspace_root.into_std_path_buf();
        let output = Command::new("git")
            .args([
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
                "*.rs",
            ])
            .current_dir(&root)
            .output()
            .context("run git ls-files")?;
        ensure!(
            output.status.success(),
            "git ls-files failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut sources = Vec::new();
        for path in output
            .stdout
            .split(|&byte| byte == 0)
            .filter(|path| !path.is_empty())
        {
            let path = PathBuf::from(String::from_utf8_lossy(path).into_owned());
            let full = root.join(&path);
            if !full.exists() {
                continue;
            }
            let text = std::fs::read_to_string(&full)
                .with_context(|| format!("read {}", path.display()))?;
            if let Ok(file) = syn::parse_file(&text) {
                sources.push(Source { path, file });
            }
        }
        let error_libraries = metadata
            .packages
            .iter()
            .filter(|package| {
                package
                    .targets
                    .iter()
                    .any(|target| target.is_kind(TargetKind::Lib))
                    && package.dependencies.iter().any(|dependency| {
                        dependency.name == "thiserror" && dependency.kind == DependencyKind::Normal
                    })
                    && !ERRORS_MODULE_EXEMPT.contains(&package.name.as_str())
            })
            .map(|package| {
                let manifest = package.manifest_path.as_std_path();
                let dir = manifest.parent().unwrap_or(manifest);
                ErrorLibrary {
                    name: package.name.to_string(),
                    src: dir.strip_prefix(&root).unwrap_or(dir).join("src"),
                }
            })
            .collect();
        Ok(Self {
            error_libraries,
            sources,
        })
    }

    /// Checks every rule, returning each violation.
    pub(crate) fn check(&self) -> Vec<Violation> {
        Rule::ALL
            .iter()
            .flat_map(|&rule| match rule {
                Rule::ErrorsModule => self.errors_modules(),
                Rule::SafetySection => self.safety_sections(),
            })
            .collect()
    }

    /// [`Rule::SafetySection`]'s violations.
    fn safety_sections(&self) -> Vec<Violation> {
        self.sources
            .iter()
            .flat_map(|source| {
                source
                    .unsafe_fns_without_safety()
                    .into_iter()
                    .map(|(name, line)| Violation {
                        rule: Rule::SafetySection,
                        path: source.path.clone(),
                        line,
                        message: format!("`{name}` is an `unsafe fn` without a `# Safety` section: say in its doc comment what a caller must uphold"),
                    })
            })
            .collect()
    }

    /// [`Rule::ErrorsModule`]'s violations.
    fn errors_modules(&self) -> Vec<Violation> {
        let mut violations = Vec::new();
        for library in &self.error_libraries {
            let src = &library.src;
            let errors_path = src.join("errors.rs");
            let violation = |path: &Path, line: usize, message: String| Violation {
                rule: Rule::ErrorsModule,
                path: path.to_path_buf(),
                line,
                message,
            };
            let Some(errors) = self
                .sources
                .iter()
                .find(|source| source.path == errors_path)
            else {
                violations.push(violation(
                    &errors_path,
                    1,
                    format!(
                        "`{}` depends on `thiserror` but has no `src/errors.rs`: declare its `pub enum Error` and `pub type Result<T> = std::result::Result<T, Error>;` there",
                        library.name
                    ),
                ));
                continue;
            };
            let items = &errors.file.items;
            let has_error = items.iter().any(|item| {
                matches!(item, Item::Enum(item) if item.ident == "Error"
                    && matches!(item.vis, Visibility::Public(_))
                    && derives_error(&item.attrs))
            });
            if !has_error {
                violations.push(violation(
                    &errors_path,
                    1,
                    "declares no `pub enum Error` deriving `thiserror::Error`: the crate's errors are its variants".to_owned(),
                ));
            }
            let has_result = items.iter().any(|item| {
                matches!(item, Item::Type(item) if item.ident == "Result"
                    && matches!(item.vis, Visibility::Public(_))
                    && !item.generics.params.is_empty())
            });
            if !has_result {
                violations.push(violation(
                    &errors_path,
                    1,
                    "declares no `pub type Result<T>` alias: add `pub type Result<T> = std::result::Result<T, Error>;`".to_owned(),
                ));
            }
        }
        violations
    }
}

#[cfg(test)]
mod tests;
