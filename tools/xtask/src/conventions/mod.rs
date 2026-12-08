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

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};
use syn::punctuated::Punctuated;
use syn::visit::{self, Visit};
use syn::{
    Attribute, GenericArgument, GenericParam, ImplItemFn, Item, ItemEnum, ItemFn, ItemImpl,
    PathArguments, Signature, Token, TraitItemFn, Type, Visibility,
};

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
    /// A crate's `Error`, an `enum Error` deriving `thiserror::Error`, is
    /// `pub` and lives in `src/errors.rs`, beside a generic `pub type Result`
    /// alias that names it. An error of one module, such as `dirk_universe`'s
    /// `ScheduleError`, may live in that module.
    ErrorsModule = "errors-module",
    /// Every `unsafe fn`, private ones and those inside function bodies
    /// included, has a `Safety` heading in its doc comment, saying what a
    /// caller must uphold. Clippy's `missing_safety_doc` checks only the
    /// public API. A trait impl's methods take their trait's.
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

/// What a file declares that the rules read, gathered by walking its whole
/// syntax tree.
#[derive(Default)]
struct Declarations {
    /// Each `enum Error` deriving `Error`: whether it is `pub`, and its line.
    errors: Vec<(bool, usize)>,
    /// Each `unsafe fn` without a `Safety` heading, outside trait impls: its
    /// name and line.
    unsafe_fns: Vec<(String, usize)>,
}

impl Declarations {
    /// The line `span` starts on, counting from 1.
    fn line(span: proc_macro2::Span) -> usize {
        span.start().line
    }

    /// Records the function `signature` documented by `attrs` when it is
    /// unsafe and has no `Safety` heading.
    fn function(&mut self, attrs: &[Attribute], signature: &Signature) {
        if signature.unsafety.is_some() && !has_safety_section(attrs) {
            self.unsafe_fns.push((
                signature.ident.to_string(),
                Self::line(signature.ident.span()),
            ));
        }
    }
}

impl<'ast> Visit<'ast> for Declarations {
    fn visit_item_enum(&mut self, item: &'ast ItemEnum) {
        if item.ident == "Error" && derives_error(&item.attrs) {
            self.errors.push((
                matches!(item.vis, Visibility::Public(_)),
                Self::line(item.ident.span()),
            ));
        }
        visit::visit_item_enum(self, item);
    }

    fn visit_item_fn(&mut self, item: &'ast ItemFn) {
        self.function(&item.attrs, &item.sig);
        visit::visit_item_fn(self, item);
    }

    fn visit_item_impl(&mut self, item: &'ast ItemImpl) {
        if item.trait_.is_none() {
            visit::visit_item_impl(self, item);
        }
    }

    fn visit_impl_item_fn(&mut self, item: &'ast ImplItemFn) {
        self.function(&item.attrs, &item.sig);
        visit::visit_impl_item_fn(self, item);
    }

    fn visit_trait_item_fn(&mut self, item: &'ast TraitItemFn) {
        self.function(&item.attrs, &item.sig);
        visit::visit_trait_item_fn(self, item);
    }
}

/// A Rust file of the repository, parsed.
struct Source {
    /// Its path from the repository's root.
    path: PathBuf,
    file: syn::File,
}

impl Source {
    /// What the file declares.
    fn declarations(&self) -> Declarations {
        let mut declarations = Declarations::default();
        declarations.visit_file(&self.file);
        declarations
    }

    /// The `errors.rs` of the crate the file belongs to, in the `src`
    /// directory the file sits under, or `None` outside one.
    fn errors_path(&self) -> Option<PathBuf> {
        let mut src = PathBuf::new();
        for component in self.path.components() {
            src.push(component);
            if component.as_os_str() == "src" {
                return Some(src.join("errors.rs"));
            }
        }
        None
    }

    /// Whether the file declares a generic `pub type Result` whose error is
    /// `Error`, directly or as its default.
    fn has_result_alias(&self) -> bool {
        self.file.items.iter().any(|item| {
            let Item::Type(alias) = item else {
                return false;
            };
            let names_error = |ty: &Type| {
                matches!(ty, Type::Path(path)
                    if path.path.segments.last().is_some_and(|segment| segment.ident == "Error"))
            };
            let default_error = alias.generics.params.iter().any(|param| {
                matches!(param, GenericParam::Type(param)
                    if param.default.as_ref().is_some_and(names_error))
            });
            let aliased_error = matches!(&*alias.ty, Type::Path(path)
            if path.path.segments.last().is_some_and(|segment| matches!(
                &segment.arguments,
                PathArguments::AngleBracketed(arguments) if arguments.args.iter().any(
                    |argument| matches!(argument, GenericArgument::Type(ty) if names_error(ty))
                )
            )));
            alias.ident == "Result"
                && matches!(alias.vis, Visibility::Public(_))
                && !alias.generics.params.is_empty()
                && (default_error || aliased_error)
        })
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

/// Whether the doc comment in `attrs` has a Markdown `Safety` heading, at
/// any level, such as `# Safety`.
fn has_safety_section(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| match &attr.meta {
        syn::Meta::NameValue(doc) if doc.path.is_ident("doc") => matches!(
            &doc.value,
            syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Str(text), .. })
                if text.value().lines().any(|line| {
                    let line = line.trim();
                    line.starts_with('#')
                        && line.trim_start_matches('#').strip_prefix(' ').map(str::trim) == Some("Safety")
                })
        ),
        _ => false,
    })
}

/// What the rules read of the workspace: its Rust files.
pub(crate) struct Workspace {
    sources: Vec<Source>,
}

impl Workspace {
    /// Parses each Rust file git tracks or would track in the repository at
    /// `root`, once however many index stages list it. A file that isn't UTF-8 or doesn't parse is left out: the
    /// standard's `rust-syntax` rule reports it.
    ///
    /// # Errors
    ///
    /// Fails when `git ls-files` fails, or a file can't be read.
    pub(crate) fn load(root: &Path) -> Result<Self> {
        let output = Command::new("git")
            .args([
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
                "*.rs",
            ])
            .current_dir(root)
            .output()
            .context("run git ls-files")?;
        ensure!(
            output.status.success(),
            "git ls-files failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let paths: BTreeSet<PathBuf> = output
            .stdout
            .split(|&byte| byte == 0)
            .filter(|path| !path.is_empty())
            .map(|path| PathBuf::from(String::from_utf8_lossy(path).into_owned()))
            .collect();
        let mut sources = Vec::new();
        for path in paths {
            let full = root.join(&path);
            if !full.exists() {
                continue;
            }
            let bytes = std::fs::read(&full).with_context(|| format!("read {}", path.display()))?;
            if let Some(file) = std::str::from_utf8(&bytes)
                .ok()
                .and_then(|text| syn::parse_file(text).ok())
            {
                sources.push(Source { path, file });
            }
        }
        Ok(Self { sources })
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
                    .declarations()
                    .unsafe_fns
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
        for source in &self.sources {
            let Some(errors_path) = source.errors_path() else {
                continue;
            };
            for (public, line) in source.declarations().errors {
                let mut violation = |message: String| {
                    violations.push(Violation {
                        rule: Rule::ErrorsModule,
                        path: source.path.clone(),
                        line,
                        message,
                    });
                };
                if source.path != errors_path {
                    violation(format!(
                        "a crate's `Error` lives in `src/errors.rs`: move it to `{}`, beside `pub type Result<T> = std::result::Result<T, Error>;`",
                        errors_path.display()
                    ));
                    continue;
                }
                if !public {
                    violation("make `Error` `pub`: it is the crate's error".to_owned());
                }
                if !source.has_result_alias() {
                    violation("declares no generic `pub type Result` naming `Error`: add `pub type Result<T> = std::result::Result<T, Error>;`".to_owned());
                }
            }
        }
        violations
    }
}

#[cfg(test)]
mod tests;
