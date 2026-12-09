//! This module has a bunch of frequently used and central [`Component`]s
//!
//! [`Component`]: dirk_universe::components::Component

use std::sync::Arc;

use dirk_assets::{AssetLoad, AssetRegistry, Model};
use dirk_universe::{
    CommandBuffer, Entity,
    components::Component,
    systems::{ComponentSystem, System},
};
use glam::{Mat4, Quat, Vec3};

/// Marks an entity as having a renderable mesh.
///
/// The `model` field is resolved at render time against the engine's asset
/// registry. If no matching asset is found the entity is silently skipped.
///
/// # Examples
/// ```
/// # use dirk_world::components::Renderable;
/// use dirk_assets::{AssetHandle, AssetType};
/// let r = Renderable::new(AssetHandle::from_raw("meshes/cube.glb", AssetType::Model));
/// assert_eq!(r.model.raw(), "meshes/cube.glb");
/// ```
#[derive(Debug, Clone, Component)]
pub struct Renderable {
    /// Asset-registry key for the mesh to render (e.g. `"meshes/cube.glb"`).
    pub model: dirk_assets::AssetHandle,
    /// This is a tokio `JoinHandle` under the hood. This keeps the `Handle<T>`
    /// alive while the `JoinHandle` is alive. This means that this field
    /// is stopping the asset form being unloaded by the renderer.
    ///
    /// Please do not try to await/poll this future, this would drop the handle
    /// and lead the asset to disapear on the renderer
    ///
    /// It is paired with the model it loads, so that [`ModelUploadSystem`]
    /// starts a new load when `model` changes.
    handle: Option<Arc<(dirk_assets::AssetHandle, AssetLoad<Model>)>>,
}

impl Renderable {
    /// Creates a new [`Renderable`] component from an [`AssetHandle`].
    ///
    /// [`AssetHandle`]: dirk_assets::AssetHandle
    #[must_use]
    pub fn new(model: dirk_assets::AssetHandle) -> Self {
        Self {
            model,
            handle: None,
        }
    }
}

/// A [`dirk_universe`] system that will automatically load a model
/// when a [`Renderable`] is added to an [`dirk_universe::Entity`], or when
/// its `model` changes. The new load replaces the old one.
#[derive(System)]
pub struct ModelUploadSystem {
    assets: AssetRegistry,
}

impl ModelUploadSystem {
    /// Creates a new [`ModelUploadSystem`] using the provided [`AssetRegistry`].
    #[must_use]
    pub fn new(assets: AssetRegistry) -> Self {
        Self { assets }
    }
}

impl ComponentSystem for ModelUploadSystem {
    type Component = Renderable;
    fn added(&self, cmd: &mut CommandBuffer, entity: Entity, component: &Self::Component) {
        if component
            .handle
            .as_ref()
            .is_some_and(|handle| handle.0 == component.model)
        {
            return;
        }

        let handle = self.assets.load_asset::<Model>(&component.model);
        cmd.set_component(
            entity,
            Renderable {
                handle: Some(Arc::new((component.model.clone(), handle))),
                ..component.clone()
            },
        );
    }
    fn updated(
        &self,
        cmd: &mut CommandBuffer,
        entity: Entity,
        _: &Self::Component,
        new: &Self::Component,
    ) {
        self.added(cmd, entity, new);
    }
    /// Nothing happens when this component is removed. The asset will be unloaded
    /// automatically when it is no longer used.
    fn removed(&self, _: &mut CommandBuffer, _: Entity, _: &Self::Component) {}
}

/// Spatial transform for an entity: position, orientation, and scale.
///
/// Rotation is stored as a unit quaternion.
///
/// # Examples
/// ```
/// # use dirk_world::components::Transform;
/// # use glam::{Quat, Vec3};
/// let t = Transform {
///     location: Vec3::new(1.0, 0.0, 0.0),
///     rotation: Quat::IDENTITY,
///     scale:    Vec3::ONE,
/// };
/// // The forward vector of an un-rotated transform points along the engine's
/// // canonical forward axis.
/// let fwd = t.forward();
/// assert!((fwd.length() - 1.0).abs() < 1e-5);
/// ```
#[derive(Debug, Clone, Component)]
pub struct Transform {
    /// World-space position.
    pub location: Vec3,
    /// World-space orientation.
    pub rotation: Quat,
    /// Per-axis scale factor. `Vec3::ONE` is the identity scale.
    pub scale: Vec3,
}

impl Default for Transform {
    /// Returns the identity transform: origin, no rotation, unit scale.
    fn default() -> Self {
        Self {
            location: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    /// Builds the full model matrix (`T × R × S`) for this transform.
    #[must_use]
    pub fn matrix(&self) -> Mat4 {
        let translation = Mat4::from_translation(self.location);
        let rotation = Mat4::from_quat(self.rotation);
        let scale = Mat4::from_scale(self.scale);

        translation * rotation * scale
    }

    /// Returns the orientation as a unit quaternion.
    #[must_use]
    pub fn rotation_quat(&self) -> glam::Quat {
        self.rotation
    }

    /// Returns the unit vector pointing "forward" from this transform.
    ///
    /// The result is obtained by rotating the engine's canonical forward
    /// direction ([`FORWARD_DIRECTION`](dirk_utils::FORWARD_DIRECTION)) by the current orientation.
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        self.rotation_quat() * dirk_utils::FORWARD_DIRECTION
    }

    /// Returns the horizontal forward direction of the transform.
    #[must_use]
    pub fn horizontal_forward(&self) -> Vec3 {
        let mut forward = self.forward();
        forward.y = 0.0;
        if forward.length_squared() < f32::EPSILON {
            return dirk_utils::FORWARD_DIRECTION;
        }
        forward.normalize()
    }

    /// Returns the movement direction when an `input` is applied to `self`.
    /// `input.x` moves to the view's right, `input.y` along
    /// [`dirk_utils::UP_DIRECTION`] and `input.z` along [`Self::forward`].
    #[must_use]
    pub fn movement_direction(&self, input: glam::Vec3) -> glam::Vec3 {
        let forward = self.forward();
        let right = forward.cross(dirk_utils::UP_DIRECTION).normalize_or_zero();
        ((right * input.x) + (dirk_utils::UP_DIRECTION * input.y) + (forward * input.z))
            .normalize_or_zero()
    }

    /// Rotates this transform by pointer movement in physical pixels.
    pub fn rotate_by_pointer_delta(&mut self, delta: glam::DVec2, sensitivity: f32) {
        if delta == glam::DVec2::ZERO {
            return;
        }

        let delta = delta.as_vec2();
        let yaw = Quat::from_axis_angle(dirk_utils::UP_DIRECTION, -delta.x * sensitivity);
        let yawed = yaw * self.rotation;
        let right = (yawed * dirk_utils::FORWARD_DIRECTION.cross(dirk_utils::UP_DIRECTION))
            .normalize_or_zero();
        if right == Vec3::ZERO {
            return;
        }

        let pitch = Quat::from_axis_angle(right, -delta.y * sensitivity);
        self.rotation = (pitch * yawed).normalize();
    }

    /// Builds a **right-handed** view matrix for a camera placed at this
    /// transform, looking in the [`forward`](Self::forward) direction.
    ///
    /// The view keeps [`UP_DIRECTION`](dirk_utils::UP_DIRECTION) up. A camera
    /// looking straight up or down, where that is undefined, uses its own
    /// rotated up instead.
    #[must_use]
    pub fn view(&self) -> Mat4 {
        let forward = self.forward().normalize();
        let up = if forward.cross(dirk_utils::UP_DIRECTION).length_squared() < 1e-8 {
            self.rotation_quat() * dirk_utils::UP_DIRECTION
        } else {
            dirk_utils::UP_DIRECTION
        };
        glam::camera::rh::view::look_to_mat4(self.location, forward, up)
    }
}

impl From<Transform> for Mat4 {
    /// Converts the transform to its model matrix via [`Transform::matrix`].
    fn from(transform: Transform) -> Self {
        transform.matrix()
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_4;

    use super::*;

    /// Projects `point` to clip space through `camera`, as the renderer does.
    fn clip(camera: &Transform, point: Vec3) -> glam::Vec4 {
        glam::camera::rh::proj::vulkan::perspective(FRAC_PI_4, 16.0 / 9.0, 0.1, 100_000.0)
            * camera.view()
            * point.extend(1.0)
    }

    #[test]
    fn the_camera_renders_what_lies_along_forward() {
        let camera = Transform::default();

        assert!(clip(&camera, camera.forward() * 10.0).w > 0.0);
    }

    #[test]
    fn movement_input_follows_the_view() {
        let camera = Transform::default();

        assert!(clip(&camera, camera.movement_direction(Vec3::Z)).w > 0.0);
        assert!(clip(&camera, camera.movement_direction(Vec3::Z + Vec3::X)).x > 0.0);
        assert!(clip(&camera, camera.movement_direction(Vec3::Z + Vec3::Y)).y < 0.0);
    }

    #[test]
    fn moving_the_pointer_up_tilts_the_view_up() {
        let before = Transform::default();
        let ahead = before.forward() * 10.0;
        let mut after = before.clone();
        after.rotate_by_pointer_delta(glam::dvec2(0.0, -1.0), 0.1);

        assert!(clip(&after, ahead).y > 0.0);
    }

    #[test]
    fn a_camera_looking_straight_down_renders_what_lies_below() {
        let camera = Transform {
            rotation: Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
            ..Transform::default()
        };
        let below = clip(&camera, camera.forward() * 10.0);

        assert!(camera.view().is_finite());
        assert!(below.w > 0.0 && below.x.abs() < below.w && below.y.abs() < below.w);
    }

    #[test]
    fn changing_the_model_replaces_the_load() {
        let root = tempfile::TempDir::new().expect("a temporary directory should be created");
        let workers = dirk_threads::WorkerPool::new("world-test");
        let events = dirk_events::EventManager::new(workers.clone());
        let assets = AssetRegistry::init_at(&events, workers, root.path())
            .expect("the registry should open its asset root");
        let mut universe = dirk_universe::Universe::builder()
            .with_world(dirk_universe::World::builder("world"))
            .with_component_system(ModelUploadSystem::new(assets))
            .build();
        let model = |name| dirk_assets::AssetHandle::from_raw(name, dirk_assets::AssetType::Model);
        let load = |universe: &dirk_universe::Universe, entity| {
            universe
                .component::<Renderable>(entity)
                .and_then(|renderable| renderable.handle.clone())
                .expect("the renderable should hold a load")
        };

        let mut cmd = universe.handle().command_buffer();
        let entity = cmd.spawn(
            dirk_universe::WorldId::default(),
            Entity::builder().with_component(Renderable::new(model("a.dirkasset"))),
        );
        cmd.submit();
        universe.tick(0.0);
        universe.tick(0.0);
        let first = load(&universe, entity);

        let mut cmd = universe.handle().command_buffer();
        let mut renderable = universe
            .component::<Renderable>(entity)
            .expect("the entity should have a renderable")
            .clone();
        renderable.model = model("b.dirkasset");
        cmd.set_component(entity, renderable);
        cmd.submit();
        universe.tick(0.0);
        universe.tick(0.0);

        let second = load(&universe, entity);
        assert_eq!(second.0, model("b.dirkasset"));
        assert_eq!(Arc::strong_count(&first), 1);
        universe.tick(0.0);
        assert!(Arc::ptr_eq(&second, &load(&universe, entity)));
    }
}
