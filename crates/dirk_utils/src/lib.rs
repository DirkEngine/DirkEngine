#![doc = include_str!("../README.md")]

mod causes_once;
mod version;
pub use causes_once::CausesOnce;
pub use version::*;

/// The up direction used for all world and
/// renderer coordinate calculations.
///
/// Y-up
pub const UP_DIRECTION: glam::Vec3 = glam::Vec3::Y;
/// The forward direction used for all world and
/// renderer coordinate calculations.
/// We use Z-forward because that is how Vulkan does it.
///
/// With [`UP_DIRECTION`] it makes a right-handed frame, so X points to the
/// left of forward. A camera renders what lies along its forward direction.
pub const FORWARD_DIRECTION: glam::Vec3 = glam::Vec3::Z;
