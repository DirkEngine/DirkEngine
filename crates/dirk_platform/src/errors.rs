use dirk_utils::CausesOnce;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, Error>;

/// Errors returned by out platform API
#[derive(Debug, Error)]
pub enum Error {
    /// The main native window could not be created.
    #[error("Failed to create main window")]
    WindowCreation(#[source] anyhow::Error),
    /// Wrapper type for event loop errors. These are essentially
    /// platform errors.
    #[error("Error in winit event loop")]
    EventLoopError(#[source] CausesOnce<winit::error::EventLoopError>),
    /// Any errors to do with the window handle.
    #[error("Error fetching handle")]
    HandleError(#[from] winit::raw_window_handle::HandleError),
    /// Error returned if App exit is requested during initialisation.
    #[error("Application exited with code {0}")]
    AppExited(i32),
}

impl From<winit::error::EventLoopError> for Error {
    fn from(value: winit::error::EventLoopError) -> Self {
        Error::EventLoopError(CausesOnce(value))
    }
}

#[cfg(test)]
mod tests {
    use winit::error::{EventLoopError, OsError};

    use super::*;

    #[test]
    fn event_loop_os_error_prints_its_cause_once() {
        let os_error = OsError::new(1, "review.rs", "window server unavailable");
        let report = format!(
            "{:#}",
            anyhow::Error::from(Error::from(EventLoopError::Os(os_error)))
        );

        assert_eq!(
            report.matches("window server unavailable").count(),
            1,
            "{report}"
        );
    }
}
