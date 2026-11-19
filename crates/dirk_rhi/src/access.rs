//! How resources are accessed, which barriers translate into precise native
//! synchronization.

use bitflags::bitflags;

use crate::{BufferUsage, ImageUsage};

bitflags! {
    /// Shader stages that access a resource.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct ShaderStages: u8 {
        /// Vertex shaders.
        const VERTEX = 1 << 0;
        /// Fragment shaders.
        const FRAGMENT = 1 << 1;
        /// Compute shaders.
        const COMPUTE = 1 << 2;
    }
}

/// How a buffer is accessed before or after a barrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BufferAccess {
    /// Not accessed: before the first access, or contents to be discarded.
    #[default]
    None,
    /// Read by copies.
    CopySource,
    /// Written by copies.
    CopyDestination,
    /// Read as an index buffer.
    Index,
    /// Read as the arguments of indirect draws.
    Indirect,
    /// Read as a storage buffer by the given stages.
    ShaderRead(ShaderStages),
    /// Read and written as a storage buffer by the given stages.
    ShaderWrite(ShaderStages),
    /// Read by the host after the work completes.
    HostRead,
}

/// How an image is accessed before or after a barrier. Each access implies
/// the image layout it needs.
///
/// Between submissions, every image is in its resting access,
/// [`ImageInfo::rest`](crate::ImageInfo::rest): safe operations move the
/// images they touch out of it and back, and submitting an encoder returns
/// those its raw barriers left elsewhere, unless released to another queue
/// (see [`Frame::submit`](crate::Frame::submit)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImageAccess {
    /// Contents to be discarded. Only valid before a barrier, which then
    /// orders its image's resting access before what follows, except on
    /// the copy queue, which orders nothing before it.
    #[default]
    Undefined,
    /// Read by copies and blits.
    CopySource,
    /// Written by copies and blits.
    CopyDestination,
    /// Sampled by the given stages.
    Sampled(ShaderStages),
    /// Read as a storage image by the given stages, which may also sample
    /// it if it has sampled usage.
    StorageRead(ShaderStages),
    /// Read and written as a storage image by the given stages, which may
    /// also sample it if it has sampled usage.
    StorageWrite(ShaderStages),
    /// Read and written as a color attachment.
    ColorAttachment,
    /// Read and written as a depth/stencil attachment.
    DepthStencilAttachment,
    /// Owned by presentation: the resting access of swapchain images, which
    /// presentation reads and each acquisition hands back with undefined
    /// contents. Work using an acquired image waits for its acquisition at
    /// attachment writes and copies, so its first access must be one.
    Present,
}

impl BufferAccess {
    /// Whether the copy queue can perform the access.
    pub(crate) const fn on_copy_queue(self) -> bool {
        matches!(
            self,
            Self::None | Self::CopySource | Self::CopyDestination | Self::HostRead
        )
    }

    /// Whether the access writes the buffer.
    #[must_use]
    pub const fn writes(self) -> bool {
        matches!(self, Self::CopyDestination | Self::ShaderWrite(_))
    }

    /// The stages of a shader access, which must name at least one.
    #[must_use]
    pub const fn shader_stages(self) -> Option<ShaderStages> {
        match self {
            Self::ShaderRead(stages) | Self::ShaderWrite(stages) => Some(stages),
            Self::None
            | Self::CopySource
            | Self::CopyDestination
            | Self::Index
            | Self::Indirect
            | Self::HostRead => None,
        }
    }

    /// The usage the buffer needs for this access.
    #[must_use]
    pub const fn usage(self) -> BufferUsage {
        match self {
            Self::None | Self::HostRead => BufferUsage::empty(),
            Self::CopySource => BufferUsage::COPY_SRC,
            Self::CopyDestination => BufferUsage::COPY_DST,
            Self::Index => BufferUsage::INDEX,
            Self::Indirect => BufferUsage::INDIRECT,
            Self::ShaderRead(_) | Self::ShaderWrite(_) => BufferUsage::STORAGE,
        }
    }
}

impl ImageAccess {
    /// The access images with `usage` rest in unless their description
    /// chooses another: read and written as storage by every stage, sampled
    /// by every stage, rendered to as an attachment, or copied from or,
    /// without [`ImageUsage::COPY_SRC`], copied into, the first of these
    /// their usage allows. Storage comes first so that shaders write
    /// storage images in place; images with storage usage are sampled in
    /// the same layout, so they need no barrier to be sampled either.
    #[must_use]
    pub const fn resting(usage: ImageUsage) -> Self {
        if usage.contains(ImageUsage::STORAGE) {
            Self::StorageWrite(ShaderStages::all())
        } else if usage.contains(ImageUsage::SAMPLED) {
            Self::Sampled(ShaderStages::all())
        } else if usage.contains(ImageUsage::COLOR_ATTACHMENT) {
            Self::ColorAttachment
        } else if usage.contains(ImageUsage::DEPTH_STENCIL_ATTACHMENT) {
            Self::DepthStencilAttachment
        } else if usage.contains(ImageUsage::COPY_SRC) {
            Self::CopySource
        } else {
            Self::CopyDestination
        }
    }

    /// Whether the copy queue can perform the access.
    pub(crate) const fn on_copy_queue(self) -> bool {
        matches!(
            self,
            Self::Undefined | Self::CopySource | Self::CopyDestination
        )
    }

    /// Whether the access writes the image.
    #[must_use]
    pub const fn writes(self) -> bool {
        matches!(
            self,
            Self::CopyDestination
                | Self::StorageWrite(_)
                | Self::ColorAttachment
                | Self::DepthStencilAttachment
        )
    }

    /// The stages of a shader access, which must name at least one.
    #[must_use]
    pub const fn shader_stages(self) -> Option<ShaderStages> {
        match self {
            Self::Sampled(stages) | Self::StorageRead(stages) | Self::StorageWrite(stages) => {
                Some(stages)
            }
            Self::Undefined
            | Self::CopySource
            | Self::CopyDestination
            | Self::ColorAttachment
            | Self::DepthStencilAttachment
            | Self::Present => None,
        }
    }

    /// The usage the image needs for this access.
    #[must_use]
    pub const fn usage(self) -> ImageUsage {
        match self {
            Self::Undefined | Self::Present => ImageUsage::empty(),
            Self::CopySource => ImageUsage::COPY_SRC,
            Self::CopyDestination => ImageUsage::COPY_DST,
            Self::Sampled(_) => ImageUsage::SAMPLED,
            Self::StorageRead(_) | Self::StorageWrite(_) => ImageUsage::STORAGE,
            Self::ColorAttachment => ImageUsage::COLOR_ATTACHMENT,
            Self::DepthStencilAttachment => ImageUsage::DEPTH_STENCIL_ATTACHMENT,
        }
    }
}
