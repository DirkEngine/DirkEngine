#![doc = include_str!("../README.md")]

mod access;
mod buffer;
mod command;
mod device;
mod error;
mod format;
mod frame;
mod graveyard;
mod heap;
mod image;
mod pass;
mod pipeline;
mod presentation;
mod queue;
mod sampler;
mod shader;

// Every target uses Vulkan, Apple targets through MoltenVK, until the Metal
// backend selects `metal/mod.rs` on Apple targets.
#[expect(
    unsafe_code,
    reason = "The backend calls the native graphics API, and every unsafe block says why its call is sound."
)]
#[path = "vulkan/mod.rs"]
mod native;

pub use access::{BufferAccess, ImageAccess, ShaderStages};
pub use buffer::{Buffer, BufferDesc, BufferInfo, BufferUsage, Memory};
pub use command::{
    BufferBarrier, BufferCopy, BufferImageCopy, CommandEncoder, ImageBarrier, ImageCopy,
};
pub use device::{Capabilities, Features, Limits, Rhi, RhiCreateInfo};
pub use dirk_shaders::bindless::{
    BufferIndex, BufferSlice, HeapIndex, HeapIndices, SamplerIndex, StorageImageIndex, TextureIndex,
};
pub use error::{Error, NativeError, Result};
pub use format::{Format, FormatCapabilities, FormatFeatures, ImageUsage, SampleCounts};
pub use frame::{FRAMES_IN_FLIGHT, Frame, FrameSlice, PerFrame};
pub use image::{
    Extent3d, Image, ImageDesc, ImageDimension, ImageInfo, ImageRange, ImageRegion, ImageView,
    Origin3d, SampleCount, ViewType,
};
pub use pass::{
    ColorAttachment, DepthAttachment, IndexFormat, Indices, LoadOp, Rect, RenderPass,
    RenderPassDesc, StoreOp, Viewport,
};
pub use pipeline::{
    BlendComponent, BlendFactor, BlendOp, BlendState, ColorTarget, ColorWrites, CompareOp,
    CullMode, DepthBias, DepthState, FrontFace, GraphicsPipeline, GraphicsPipelineDesc,
    MAX_COLOR_TARGETS, Topology,
};
pub use presentation::{
    AcquiredImage, PresentMode, Surface, SurfaceTarget, Swapchain, SwapchainDesc,
};
pub use queue::{Completion, CopyQueue, Graphics, QueueKind, QueueTransfer, QueueType};
pub use sampler::{AddressMode, Filter, Sampler, SamplerDesc, SamplerInfo};
pub use shader::{MAX_PUSH_DATA_SIZE, PushData, Shader, ShaderModule, ShaderStage};
