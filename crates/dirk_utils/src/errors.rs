//! The errors of `dirk_utils`.

use thiserror::Error;

/// The result of a fallible `dirk_utils` operation.
pub type Result<T> = std::result::Result<T, Error>;

/// An error of `dirk_utils`.
#[derive(Debug, PartialEq, Eq, Error)]
pub enum Error {
    /// A string didn't parse as a [`Version`](crate::Version). It holds the
    /// string.
    #[error("invalid version string: '{0}'")]
    ParseVersion(String),
}
