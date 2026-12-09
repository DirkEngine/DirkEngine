//! The perspective projection the renderer draws a camera's view with.

use glam::Mat4;

/// A camera's perspective projection: its vertical field of view and its
/// near and far planes.
///
/// [`Projection::default`] is the projection the renderer gives every
/// viewport. Combine [`Projection::matrix`] with
/// [`Transform::view`](crate::components::Transform::view) to project a
/// world-space point to clip space.
///
/// # Examples
/// ```
/// # use dirk_world::{components::Transform, projection::Projection};
/// let camera = Transform::default();
/// let ahead = camera.forward() * 10.0;
/// let clip = Projection::default().matrix(16.0 / 9.0) * camera.view() * ahead.extend(1.0);
/// assert!(clip.w > 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Projection {
    /// Vertical field of view, in radians.
    pub fov_y_radians: f32,
    /// Distance from the camera to the near plane.
    pub near: f32,
    /// Distance from the camera to the far plane.
    pub far: f32,
}

impl Default for Projection {
    /// Returns a 45° vertical field of view, with planes at 0.1 and 100 000.
    fn default() -> Self {
        Self {
            fov_y_radians: 45_f32.to_radians(),
            near: 0.1,
            far: 100_000.0,
        }
    }
}

impl Projection {
    /// Builds the right-handed Vulkan projection matrix for a viewport whose
    /// width is `aspect` times its height.
    #[must_use]
    pub fn matrix(&self, aspect: f32) -> Mat4 {
        glam::camera::rh::proj::vulkan::perspective(self.fov_y_radians, aspect, self.near, self.far)
    }
}
