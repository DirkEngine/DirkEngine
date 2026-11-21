//! Vulkan 1.3 backend.

mod adapter;
mod buffer;
mod command;
mod compute;
mod convert;
mod device;
mod heap;
mod image;
mod instance;
mod pass;
mod pipeline;
mod presentation;
mod queue;
mod sampler;
mod timestamp;

pub(crate) use buffer::{Buffer, BufferId};
pub(crate) use command::{CommandBuffer, CommandPool};
pub(crate) use compute::ComputePipeline;
pub(crate) use device::Device;
pub(crate) use image::{Image, ImageId};
pub(crate) use pipeline::{GraphicsPipeline, PipelineId, ShaderModule};
pub(crate) use presentation::{Presentation, Semaphore, Surface, Swapchain};
pub(crate) use sampler::Sampler;
pub(crate) use timestamp::Timestamps;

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
    /// The memory allocator failed.
    #[error("allocator")]
    Allocation(#[from] gpu_allocator::AllocationError),
    /// SPIR-V could not be read.
    #[error("SPIR-V")]
    Spirv(#[from] std::io::Error),
    /// A window's native handles could not be read.
    #[error("window handle")]
    Window(#[from] raw_window_handle::HandleError),
    /// A name passed to Vulkan held a NUL byte.
    #[error("object name")]
    Nul(#[from] std::ffi::NulError),
}

impl Cause {
    /// Whether Vulkan is unavailable on this machine: its library could not
    /// be loaded, or it has no driver.
    pub(crate) const fn is_unavailable(&self) -> bool {
        match self {
            Self::Loading(_) | Self::Result(vk::Result::ERROR_INCOMPATIBLE_DRIVER) => true,
            Self::Result(_)
            | Self::Allocation(_)
            | Self::Spirv(_)
            | Self::Window(_)
            | Self::Nul(_) => false,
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

device_children!(
    Buffer,
    Image,
    ShaderModule,
    GraphicsPipeline,
    ComputePipeline,
    Swapchain
);
