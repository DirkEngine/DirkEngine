//! Vulkan 1.3 backend.

mod adapter;
mod convert;
mod device;
mod instance;

pub(crate) use device::Device;

use crate::{Error, Result};
use ash::vk;

/// The Vulkan errors behind [`Error::Native`].
#[derive(Debug, thiserror::Error)]
pub(crate) enum Cause {
    /// A Vulkan call returned an error code.
    #[error("Vulkan")]
    Result(#[from] vk::Result),
    /// The Vulkan library could not be loaded.
    #[error("Vulkan loader")]
    Loading(#[from] ash::LoadingError),
}

impl Cause {
    /// Whether Vulkan is unavailable on this machine: its library could not
    /// be loaded, or it has no driver.
    pub(crate) const fn is_unavailable(&self) -> bool {
        match self {
            Self::Loading(_) | Self::Result(vk::Result::ERROR_INCOMPATIBLE_DRIVER) => true,
            Self::Result(_) => false,
        }
    }
}

/// Converts native results into RHI results that name the failed operation.
trait Check<T> {
    /// Maps a native error from `operation`, keeping device loss distinct.
    fn check(self, operation: &'static str) -> Result<T>;
}

impl<T> Check<T> for ash::prelude::VkResult<T> {
    fn check(self, operation: &'static str) -> Result<T> {
        self.map_err(|result| match result {
            vk::Result::ERROR_DEVICE_LOST => Error::DeviceLost,
            result => Error::native(operation, result),
        })
    }
}
