use thiserror::Error;

/// Wraps a dependency error whose `Display` already prints its source, such
/// as winit's `OsError`. It prints the wrapped error's message and reports no
/// source, so `anyhow`'s `{:#}` prints each cause once. Hold it in a variant's
/// `#[source]` field and reach the typed error through `.0`.
#[derive(Debug, Error)]
#[error("{0}")]
pub struct LeafError<E>(pub E);
