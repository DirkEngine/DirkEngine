use std::time::Duration;

use crate::{Completion, native};

/// Result of a fallible RHI operation.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Errors reported by the RHI. Every variant carries the detail needed to act
/// on it.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// No device met the RHI's requirements. Lists each rejected device and
    /// why it was rejected.
    #[error("no suitable graphics device: {0}")]
    NoSuitableDevice(String),
    /// A native graphics API call failed.
    #[error("{operation} failed")]
    Native {
        /// What the RHI was doing, e.g. `vkCreateBuffer`.
        operation: &'static str,
        /// The native error.
        #[source]
        source: NativeError,
    },
    /// The device was lost. Every object created from it is unusable.
    #[error("the graphics device was lost")]
    DeviceLost,
    /// A wait ended before its submission completed.
    #[error("timed out after {timeout:?} waiting for {completion}")]
    Timeout {
        /// The completion waited for.
        completion: Completion,
        /// How long the wait lasted.
        timeout: Duration,
    },
    /// The swapchain cannot present right now, such as to a minimized
    /// window. Skip presenting and acquire again next frame.
    #[error("the swapchain is out of date and cannot be recreated yet")]
    SwapchainOutOfDate,
    /// A request was rejected before reaching the native API.
    #[error("invalid {object} `{label}`: {reason}")]
    Invalid {
        /// Kind of object or request, e.g. `buffer`.
        object: &'static str,
        /// The object's debug label.
        label: String,
        /// Why the request was rejected.
        reason: String,
    },
}

/// The native graphics API's error behind [`Error::Native`]. It displays the
/// library that reported it, such as `Vulkan`, and its source, where the
/// backend reports one, is the error as the backend reports it, such as a
/// `vk::Result` on Vulkan or a `Retained<NSError>` (objc2) on Metal, for
/// callers to downcast.
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub struct NativeError(native::Cause);

/// A window's handles that could not be read, as when creating a surface.
impl From<raw_window_handle::HandleError> for NativeError {
    fn from(error: raw_window_handle::HandleError) -> Self {
        Self(error.into())
    }
}

impl Error {
    /// Whether the machine has no device the RHI can use: none is suitable,
    /// the native graphics library is not installed, or it is installed but
    /// has no driver.
    #[must_use]
    pub const fn is_no_device(&self) -> bool {
        match self {
            Self::NoSuitableDevice(_) => true,
            Self::Native { source, .. } => source.0.is_unavailable(),
            Self::DeviceLost
            | Self::Timeout { .. }
            | Self::SwapchainOutOfDate
            | Self::Invalid { .. } => false,
        }
    }

    /// Wraps a native error with the operation that produced it.
    pub(crate) fn native(operation: &'static str, source: impl Into<native::Cause>) -> Self {
        Self::Native {
            operation,
            source: NativeError(source.into()),
        }
    }

    /// Rejects a request for `object` labelled `label`.
    pub(crate) fn invalid(object: &'static str, label: &str, reason: impl Into<String>) -> Self {
        Self::Invalid {
            object,
            label: label.to_owned(),
            reason: reason.into(),
        }
    }
}
