#![doc = include_str!("../README.md")]

mod version;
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
