use super::*;
use crate::projection::Projection;

/// Projects `point` to clip space through `camera`, as the renderer does.
fn clip(camera: &Transform, point: Vec3) -> glam::Vec4 {
    Projection::default().matrix(16.0 / 9.0) * camera.view() * point.extend(1.0)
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
fn pointer_pitch_stops_short_of_straight_up_and_down() {
    for step in [-0.2, 0.2, -100.0, 100.0] {
        let mut camera = Transform::default();
        for _ in 0..20 {
            camera.rotate_by_pointer_delta(glam::dvec2(0.0, step), 1.0);
            let forward = camera.forward();

            assert!(forward.dot(dirk_utils::FORWARD_DIRECTION) > 0.0);
            assert!(forward.dot(dirk_utils::UP_DIRECTION).abs() < 1.0);
        }
        assert!(camera.forward().dot(dirk_utils::UP_DIRECTION).abs() > 0.99);

        let before = camera.horizontal_forward();
        camera.rotate_by_pointer_delta(glam::dvec2(1.0, 0.0), 1.0);

        assert!(camera.horizontal_forward().dot(before) < 0.9);
    }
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
