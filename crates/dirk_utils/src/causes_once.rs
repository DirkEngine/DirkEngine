use std::{error::Error, fmt};

/// Wraps a dependency error whose `Display` ends with its source's message,
/// such as winit's `OsError`. It prints the wrapped error's message, and its
/// source is the first cause in the wrapped error's chain that the message
/// doesn't already end with, so `anyhow`'s `{:#}` doesn't repeat those
/// causes. Hold it in a variant's `#[source]` field and reach the typed error
/// through `.0`.
#[derive(Debug)]
pub struct CausesOnce<E>(pub E);

impl<E: fmt::Display> fmt::Display for CausesOnce<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl<E: Error> Error for CausesOnce<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        let message = self.0.to_string();
        std::iter::successors(self.0.source(), |&cause| cause.source())
            .find(|cause| !message.ends_with(&cause.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, thiserror::Error)]
    #[error("disk unplugged")]
    struct Unplugged;

    #[derive(Debug, thiserror::Error)]
    #[error("open failed")]
    struct OpenFailed(#[source] Unplugged);

    #[derive(Debug, thiserror::Error)]
    #[error("load failed: {0}")]
    struct LoadFailed(#[source] OpenFailed);

    #[test]
    fn each_cause_prints_once_and_none_is_lost() {
        let error = CausesOnce(LoadFailed(OpenFailed(Unplugged)));
        let chain = std::iter::successors(Some(&error as &dyn Error), |&cause| cause.source())
            .map(ToString::to_string)
            .collect::<Vec<_>>();

        assert_eq!(chain, ["load failed: open failed", "disk unplugged"]);
    }
}
