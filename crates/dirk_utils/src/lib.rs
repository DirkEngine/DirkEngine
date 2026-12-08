#![doc = include_str!("../README.md")]

use std::path::{Path, PathBuf};

mod errors;
mod version;
pub use errors::{Error, Result};
pub use version::*;

/// The up direction used for all world and
/// renderer coordinate calcualtions.
///
/// Y-up
pub const UP_DIRECTION: glam::Vec3 = glam::Vec3::Y;
/// The forward direction used for all world and
/// renderer coordinate calcualtions.
/// We use Z-forward because that is how Vulkan does it.
pub const FORWARD_DIRECTION: glam::Vec3 = glam::Vec3::Z;

/// Returns a canonicalized path relative to `base`.
///
/// # Errors
///
/// Returns an error if either path cannot be canonicalized or `path` is outside `base`.
pub fn format_path(base: &Path, path: &Path) -> std::io::Result<PathBuf> {
    let root = base.canonicalize()?;
    Ok(path
        .canonicalize()?
        .strip_prefix(&root)
        .map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "Path '{}' is not relative to base '{}'",
                    path.display(),
                    root.display()
                ),
            )
        })?
        .to_path_buf())
}

/// Displays an error followed by each cause in its
/// [`source`](std::error::Error::source) chain, separated by `: `, such as
/// `Asset load error: loading glTF model: expected ident at line 1 column 2`.
/// A cause the text before it already equals or ends with after `: `, as an
/// error that displays its source does, is written once.
///
/// Log errors through it, as `Display` alone drops their causes:
/// `error!(error = %ErrorChain(&error), "...")`.
pub struct ErrorChain<'a>(pub &'a (dyn std::error::Error + 'a));

impl std::fmt::Display for ErrorChain<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut written = self.0.to_string();
        let mut source = self.0.source();
        while let Some(cause) = source {
            let cause_text = cause.to_string();
            let shown = written == cause_text
                || written
                    .strip_suffix(&cause_text)
                    .is_some_and(|before| before.ends_with(": "));
            if !shown {
                written.push_str(": ");
                written.push_str(&cause_text);
            }
            source = cause.source();
        }
        f.write_str(&written)
    }
}

#[cfg(test)]
mod tests;
