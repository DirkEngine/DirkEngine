//! Comprehensive tests for the `assets` crate.
//!
//! # Test organisation
//!
//! | Module | What is covered |
//! |--------|-----------------|
//! | `asset_handle` | Construction, accessors, Display, Hash, serde |
//! | `asset_type` | Default, Copy, serde, unknown rejection |
//! | `model_config` | Serde round-trip, validation (file present / absent) |
//! | `errors` | Display messages, `From` impls |
//! | `handle` | `get`/`take` semantics, clone sharing, drop event |
//! | `dirk_asset_validation` | All failure branches + success branch |
//! | `registry` | Isolated root, cache, concurrency and generation lifecycles |
//! | `shipped_assets` | Every asset under the repository's `assets/` loads |
//!
//! # Placement
//!
//! Drop this file into `Engine/Source/assets/src/tests.rs` and add the
//! following line to `src/lib.rs`:
//!
//! ```rust
//! #[cfg(test)]
//! mod tests;
//! ```
//!
//! # Dev-dependencies required (add to `Cargo.toml`)
//!
//! ```toml
//! [dev-dependencies]
//! tempfile = "3"
//! ```
//!
//! # Registry integration tests
//!
//! Registry tests use their own temporary asset roots and always run in CI.

// ── bring the entire crate into scope ────────────────────────────────────────
use super::{
    // public
    Asset,
    AssetConfig,
    AssetHandle,
    AssetLoad,
    AssetLoaded,
    AssetRegistry,
    AssetType,
    AssetUnloaded,
    DirkAsset,
    Error,
    Handle,
    Metadata,
    Model,
    ModelConfig,
    Result,
    // pub(crate)
    events::InternalAssetUnloaded,
    handle::AssetRef,
};

use dirk_events::{Consumer, Event, EventManager};
use dirk_threads::WorkerPool;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};
use tempfile::TempDir;

// ─────────────────────────────────────────────────────────────────────────────
// Shared test helpers
// ─────────────────────────────────────────────────────────────────────────────

/// A minimal valid glTF 2.0 document accepted by the `gltf` crate.
fn minimal_gltf_json() -> &'static str {
    r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[]}],"nodes":[]}"#
}

/// Writes a `<name>.gltf` + `<name>.dirkasset` fixture pair into `dir`.
/// Returns the path of the `.dirkasset` file.
fn write_model_fixture(dir: &Path, name: &str) -> PathBuf {
    let gltf_name = format!("{name}.gltf");
    fs::write(dir.join(&gltf_name), minimal_gltf_json())
        .expect("the temporary asset file should be writable");

    let descriptor = serde_json::json!({
        "meta": { "asset_type": "Model" },
        "model": { "gltf": gltf_name }
    });
    let dirkasset = dir.join(format!("{name}.dirkasset"));
    fs::write(&dirkasset, descriptor.to_string())
        .expect("the temporary asset file should be writable");
    dirkasset
}

/// Blocks on `future` for at most five seconds, a guard against hanging.
fn wait<F: Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("a Tokio runtime should start")
        .block_on(async { tokio::time::timeout(Duration::from_secs(5), future).await })
        .expect("the awaited load or event should finish within five seconds")
}

fn wait_for_load<T: Asset>(load: AssetLoad<T>) -> Result<Handle<T>> {
    wait(load)
}

/// Waits for the next event on `consumer`.
fn next_event<E: Event>(consumer: &mut Consumer<E>) -> E {
    wait(consumer.consume()).expect("event bus should remain open")
}

/// Returns the unload events dispatched before this call.
///
/// Unload dispatchers share one ordered routing queue, so the unload of a
/// throwaway sentinel asset arrives after every earlier unload.
fn unloads_before_sentinel(
    events: &EventManager,
    consumer: &mut Consumer<InternalAssetUnloaded>,
) -> Vec<InternalAssetUnloaded> {
    let sentinel = AssetHandle::from_raw("sentinel.dirkasset", AssetType::Unknown);
    drop(AssetRef::new(
        sentinel.clone(),
        FakeAsset { value: 0 },
        events.register(),
    ));
    std::iter::from_fn(|| Some(next_event(consumer)))
        .take_while(|event| event.handle != sentinel)
        .collect()
}

/// A minimal `Asset` implementation used only in tests that need a typed
/// `Handle<T>` without going through the full registry/filesystem machinery.
#[derive(Clone, Debug, PartialEq)]
struct FakeAsset {
    value: u32,
}

#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct FakeConfig;

impl AssetConfig for FakeConfig {
    fn validate(&self, _meta: &Metadata) -> bool {
        true
    }
}

impl Asset for FakeAsset {
    type Config = FakeConfig;

    fn load(_config: &FakeConfig, _handle: &AssetHandle) -> Result<Self> {
        Ok(FakeAsset { value: 0 })
    }

    fn asset_type() -> AssetType {
        // Use Unknown so this fake type never conflicts with real registry entries.
        AssetType::Unknown
    }
}

/// Builds a `Handle<FakeAsset>` containing `value`, bypassing the registry.
fn fake_handle(value: u32, raw_path: &str) -> Handle<FakeAsset> {
    let workers = WorkerPool::new("test");
    let events = EventManager::new(workers.clone());
    let dispatcher = events.register::<InternalAssetUnloaded>();
    let asset_ref = AssetRef::new(
        AssetHandle::from_raw(raw_path, AssetType::Unknown),
        FakeAsset { value },
        dispatcher,
    );
    Handle::new(asset_ref)
}

// ─────────────────────────────────────────────────────────────────────────────
// AssetHandle
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod asset_handle {
    use super::*;

    #[test]
    fn raw_returns_construction_path() {
        let h = AssetHandle::from_raw("models/hero.dirkasset", AssetType::Model);
        assert_eq!(h.raw(), "models/hero.dirkasset");
    }

    #[test]
    fn asset_type_accessor_matches_constructor_arg() {
        let h = AssetHandle::from_raw("x.dirkasset", AssetType::Model);
        assert_eq!(h.asset_type(), AssetType::Model);
    }

    #[test]
    fn display_prints_raw_path() {
        let h = AssetHandle::from_raw("foo/bar.dirkasset", AssetType::Model);
        assert_eq!(h.to_string(), "foo/bar.dirkasset");
    }

    #[test]
    fn name_returns_filename_with_extension() {
        let h = AssetHandle::from_raw("models/hero.dirkasset", AssetType::Model);
        assert_eq!(h.name(), "hero.dirkasset");
    }

    #[test]
    fn name_returns_filename_for_nested_path() {
        let h = AssetHandle::from_raw("a/b/c/mesh.dirkasset", AssetType::Model);
        assert_eq!(h.name(), "mesh.dirkasset");
    }

    #[test]
    fn dir_ends_with_parent_directory() {
        let h = AssetHandle::from_raw("models/hero.dirkasset", AssetType::Model);
        // dir() = ASSETS_PATH / models
        assert!(h.dir().ends_with("models"));
    }

    #[test]
    fn path_ends_with_relative_handle() {
        let h = AssetHandle::from_raw("models/hero.dirkasset", AssetType::Model);
        assert!(h.path().ends_with("models/hero.dirkasset"));
    }

    #[test]
    fn path_dir_relationship_is_consistent() {
        let h = AssetHandle::from_raw("a/b.dirkasset", AssetType::Model);
        // dir() must be the parent of path()
        assert_eq!(
            h.dir(),
            h.path()
                .parent()
                .expect("an asset path should have a parent directory")
        );
    }

    #[test]
    fn default_has_empty_path_and_unknown_type() {
        let h = AssetHandle::default();
        assert_eq!(h.raw(), "");
        assert_eq!(h.asset_type(), AssetType::Unknown);
    }

    #[test]
    fn equality_same_path_same_type() {
        let a = AssetHandle::from_raw("x.dirkasset", AssetType::Model);
        let b = AssetHandle::from_raw("x.dirkasset", AssetType::Model);
        assert_eq!(a, b);
    }

    #[test]
    fn inequality_different_path() {
        let a = AssetHandle::from_raw("a.dirkasset", AssetType::Model);
        let b = AssetHandle::from_raw("b.dirkasset", AssetType::Model);
        assert_ne!(a, b);
    }

    #[test]
    fn inequality_different_type() {
        let a = AssetHandle::from_raw("x.dirkasset", AssetType::Model);
        let b = AssetHandle::from_raw("x.dirkasset", AssetType::Unknown);
        assert_ne!(a, b);
    }

    #[test]
    fn clone_is_equal_to_original() {
        let a = AssetHandle::from_raw("x.dirkasset", AssetType::Model);
        let b = a.clone();
        assert_eq!(a, b);
    }

    #[test]
    fn can_be_used_as_hash_map_key() {
        use std::collections::HashMap;
        let h = AssetHandle::from_raw("x.dirkasset", AssetType::Model);
        let mut map = HashMap::new();
        map.insert(h.clone(), 42u32);
        assert_eq!(map[&h], 42);
    }

    #[test]
    fn serde_round_trip_preserves_path_and_type() {
        let original = AssetHandle::from_raw("textures/dirt.dirkasset", AssetType::Model);
        let json = serde_json::to_string(&original).expect("the value should serialize to JSON");
        let restored: AssetHandle =
            serde_json::from_str(&json).expect("the JSON should deserialize");
        assert_eq!(original.raw(), restored.raw());
        assert_eq!(original.asset_type(), restored.asset_type());
    }

    #[test]
    fn serde_round_trip_unknown_type() {
        let original = AssetHandle::from_raw("x.dirkasset", AssetType::Unknown);
        let json = serde_json::to_string(&original).expect("the value should serialize to JSON");
        let restored: AssetHandle =
            serde_json::from_str(&json).expect("the JSON should deserialize");
        assert_eq!(restored.asset_type(), AssetType::Unknown);
    }

    #[test]
    fn debug_output_is_non_empty() {
        let h = AssetHandle::from_raw("a/b.dirkasset", AssetType::Model);
        assert_ne!(format!("{h:?}"), "");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// AssetType
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod asset_type {
    use super::*;

    #[test]
    fn default_is_unknown() {
        assert_eq!(AssetType::default(), AssetType::Unknown);
    }

    #[test]
    fn copy_semantics() {
        let a = AssetType::Model;
        let b = a; // Copy, not move
        assert_eq!(a, b);
    }

    #[test]
    fn model_serialises_as_string_model() {
        assert_eq!(
            serde_json::to_string(&AssetType::Model).expect("the value should serialize to JSON"),
            r#""Model""#
        );
    }

    #[test]
    fn unknown_serialises_as_string_unknown() {
        assert_eq!(
            serde_json::to_string(&AssetType::Unknown).expect("the value should serialize to JSON"),
            r#""Unknown""#
        );
    }

    #[test]
    fn deserialise_model() {
        let v: AssetType = serde_json::from_str(r#""Model""#).expect("the JSON should deserialize");
        assert_eq!(v, AssetType::Model);
    }

    #[test]
    fn deserialise_unknown() {
        let v: AssetType =
            serde_json::from_str(r#""Unknown""#).expect("the JSON should deserialize");
        assert_eq!(v, AssetType::Unknown);
    }

    #[test]
    fn deserialise_unrecognised_variant_fails() {
        let result: std::result::Result<AssetType, _> = serde_json::from_str(r#""Texture""#);
        assert!(
            result.is_err(),
            "Unrecognised variant should fail deserialisation"
        );
    }

    #[test]
    fn serde_round_trip_model() {
        let json =
            serde_json::to_string(&AssetType::Model).expect("the value should serialize to JSON");
        let back: AssetType = serde_json::from_str(&json).expect("the JSON should deserialize");
        assert_eq!(back, AssetType::Model);
    }

    #[test]
    fn inequality() {
        assert_ne!(AssetType::Model, AssetType::Unknown);
    }

    #[test]
    fn usable_as_hash_map_key() {
        use std::collections::HashMap;
        let mut m: HashMap<AssetType, &str> = HashMap::new();
        m.insert(AssetType::Model, "model");
        m.insert(AssetType::Unknown, "unknown");
        assert_eq!(m[&AssetType::Model], "model");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ModelConfig
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod model_config {
    use super::*;

    fn make_meta(handle_path: &str) -> Metadata {
        Metadata {
            asset_type: AssetType::Model,
            handle: AssetHandle::from_raw(handle_path, AssetType::Model),
        }
    }

    #[test]
    fn serde_round_trip() {
        let json = r#"{"gltf":"meshes/hero.gltf"}"#;
        let config: ModelConfig = serde_json::from_str(json).expect("the JSON should deserialize");
        assert_eq!(config.gltf, "meshes/hero.gltf");
        assert_eq!(
            serde_json::to_string(&config).expect("the value should serialize to JSON"),
            json
        );
    }

    #[test]
    fn validate_returns_false_when_gltf_file_missing() {
        let config = ModelConfig {
            gltf: "definitely_does_not_exist.gltf".to_string(),
        };
        assert!(!config.validate(&make_meta("models/x.dirkasset")));
    }

    #[test]
    fn validate_returns_true_when_gltf_file_exists() {
        // When the gltf path is absolute, handle.dir().join(abs) == abs path,
        // so we can test the success branch by writing a real temp file.
        let dir = TempDir::new().expect("a temporary directory should be created");
        let gltf_path = dir.path().join("cube.gltf");
        fs::write(&gltf_path, minimal_gltf_json())
            .expect("the temporary asset file should be writable");

        let config = ModelConfig {
            // Absolute path: join() returns the absolute path unchanged.
            gltf: gltf_path.to_string_lossy().into_owned(),
        };
        // handle.dir() will be ASSETS_PATH; joining an absolute path ignores it.
        assert!(config.validate(&make_meta("")));
    }

    #[test]
    fn validate_emits_warning_for_missing_file() {
        // Regression: validate must not panic even with an empty handle path.
        let config = ModelConfig {
            gltf: "no_such_file.gltf".to_string(),
        };
        // Should return false gracefully (warning is emitted via tracing, not panics).
        let _ = config.validate(&make_meta(""));
    }

    #[test]
    fn clone_is_independent() {
        let a = ModelConfig {
            gltf: "file.gltf".to_string(),
        };
        let mut b = a.clone();
        b.gltf = "other.gltf".to_string();
        assert_eq!(a.gltf, "file.gltf");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Error types
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod errors {
    use super::*;

    #[test]
    fn io_error_display_mentions_io() {
        let io = std::io::Error::new(std::io::ErrorKind::NotFound, "test");
        assert!(Error::IoError(io).to_string().contains("IO error"));
    }

    #[test]
    fn serialisation_error_display_mentions_serialisation() {
        let se: serde_json::Error =
            serde_json::from_str::<i32>("bad").expect_err("\"bad\" is not an i32");
        assert!(
            Error::SerialisationError(se)
                .to_string()
                .to_lowercase()
                .contains("serialis")
        );
    }

    #[test]
    fn already_taken_display_mentions_consumed() {
        assert!(Error::AlreadyTaken.to_string().contains("consumed"));
    }

    #[test]
    fn not_found_display_contains_handle_path() {
        let path = "models/missing.dirkasset";
        let msg = Error::NotFound(path.to_string()).to_string();
        assert!(msg.contains(path), "Expected '{path}' in error: {msg}");
    }

    #[test]
    fn not_found_display_mentions_not_found() {
        let msg = Error::NotFound("x".to_string()).to_string().to_lowercase();
        assert!(msg.contains("not found"), "Expected 'not found' in: {msg}");
    }

    #[test]
    fn type_mismatch_display_contains_handle_path() {
        let path = "models/hero.dirkasset";
        let msg = Error::TypeMismatch(path.to_string()).to_string();
        assert!(msg.contains(path));
    }

    #[test]
    fn type_mismatch_display_mentions_type() {
        let msg = Error::TypeMismatch("x".to_string())
            .to_string()
            .to_lowercase();
        assert!(msg.contains("type"), "Expected 'type' in: {msg}");
    }

    #[test]
    fn asset_load_error_chain_includes_source_once() {
        let source = anyhow::anyhow!("gltf parse failed");
        let err = anyhow::Error::from(Error::AssetLoadError(source));
        assert_eq!(format!("{err:#}"), "Asset load error: gltf parse failed");
    }

    #[test]
    fn from_io_error_produces_io_variant() {
        let io = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied");
        let err: Error = io.into();
        assert!(matches!(err, Error::IoError(_)));
    }

    #[test]
    fn from_serde_error_produces_serialisation_variant() {
        let se: serde_json::Error =
            serde_json::from_str::<i32>("bad").expect_err("\"bad\" is not an i32");
        let err: Error = se.into();
        assert!(matches!(err, Error::SerialisationError(_)));
    }

    #[test]
    fn debug_output_is_non_empty() {
        assert_ne!(format!("{:?}", Error::AlreadyTaken), "");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Handle<T>
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod handle {
    use super::*;

    // ── get ──────────────────────────────────────────────────────────────────

    #[test]
    fn get_returns_correct_value() {
        let h = fake_handle(42, "test.dirkasset");
        assert_eq!(
            h.get().expect("the asset should not be taken yet").value,
            42
        );
    }

    #[test]
    fn get_is_non_destructive_on_first_call() {
        let h = fake_handle(7, "test.dirkasset");
        h.get().expect("the asset should not be taken yet");
        // Second call must still succeed.
        assert_eq!(h.get().expect("the asset should not be taken yet").value, 7);
    }

    #[test]
    fn get_is_callable_many_times() {
        let h = fake_handle(1, "test.dirkasset");
        for _ in 0..10 {
            assert!(h.get().is_ok());
        }
    }

    #[test]
    fn get_after_take_returns_already_taken() {
        let h = fake_handle(1, "test.dirkasset");
        h.take().expect("the asset should not be taken yet");
        assert!(matches!(
            h.get().expect_err("the asset should already be taken"),
            Error::AlreadyTaken
        ));
    }

    // ── take ─────────────────────────────────────────────────────────────────

    #[test]
    fn take_returns_correct_value() {
        let h = fake_handle(99, "test.dirkasset");
        assert_eq!(
            h.take().expect("the asset should not be taken yet").value,
            99
        );
    }

    #[test]
    fn take_second_call_returns_already_taken() {
        let h = fake_handle(1, "test.dirkasset");
        h.take().expect("the asset should not be taken yet");
        assert!(matches!(
            h.take().expect_err("the asset should already be taken"),
            Error::AlreadyTaken
        ));
    }

    #[test]
    fn take_is_destructive_across_clones() {
        // Both handle and its clone share the same inner Arc<Mutex<AssetRef>>.
        // Taking via one should make the data unavailable via the other.
        let h = fake_handle(5, "test.dirkasset");
        let clone = h.clone();
        clone.take().expect("the asset should not be taken yet");
        assert!(
            matches!(
                h.take().expect_err("the asset should already be taken"),
                Error::AlreadyTaken
            ),
            "Original should reflect the take performed via its clone"
        );
    }

    #[test]
    fn get_is_non_destructive_across_clones() {
        let h = fake_handle(3, "test.dirkasset");
        let clone = h.clone();
        h.get().expect("the asset should not be taken yet");
        // Clone can still get the data.
        assert_eq!(
            clone
                .get()
                .expect("the asset should not be taken yet")
                .value,
            3
        );
    }

    // ── clone ────────────────────────────────────────────────────────────────

    #[test]
    fn clone_shares_inner_data() {
        let h = fake_handle(8, "test.dirkasset");
        let c = h.clone();
        assert_eq!(
            h.get().expect("the asset should not be taken yet").value,
            c.get().expect("the asset should not be taken yet").value
        );
    }

    #[test]
    fn multiple_clones_all_share_data() {
        let h = fake_handle(4, "test.dirkasset");
        let c1 = h.clone();
        let c2 = h.clone();
        let c3 = c1.clone();
        for handle in [&h, &c1, &c2, &c3] {
            assert_eq!(
                handle
                    .get()
                    .expect("the asset should not be taken yet")
                    .value,
                4
            );
        }
    }

    // ── drop event ───────────────────────────────────────────────────────────

    #[test]
    fn drop_of_sole_handle_fires_internal_unloaded_event() {
        let workers = WorkerPool::new("test");
        let events = EventManager::new(workers.clone());
        let mut consumer = events.subscribe::<InternalAssetUnloaded>();
        let dispatcher = events.register::<InternalAssetUnloaded>();

        let asset_handle = AssetHandle::from_raw("sole.dirkasset", AssetType::Unknown);
        let asset_ref = AssetRef::new(asset_handle.clone(), FakeAsset { value: 0 }, dispatcher);
        let handle = Handle::new(asset_ref);

        assert!(
            unloads_before_sentinel(&events, &mut consumer).is_empty(),
            "no event yet"
        );

        drop(handle);

        let fired = unloads_before_sentinel(&events, &mut consumer);
        assert_eq!(fired.len(), 1, "exactly one InternalAssetUnloaded event");
        assert_eq!(fired[0].handle, asset_handle);
    }

    #[test]
    fn drop_does_not_fire_while_clones_still_live() {
        let workers = WorkerPool::new("test");
        let events = EventManager::new(workers.clone());
        let mut consumer = events.subscribe::<InternalAssetUnloaded>();
        let dispatcher = events.register::<InternalAssetUnloaded>();

        let asset_ref = AssetRef::new(
            AssetHandle::from_raw("multi.dirkasset", AssetType::Unknown),
            FakeAsset { value: 0 },
            dispatcher,
        );
        let h1 = Handle::new(asset_ref);
        let h2 = h1.clone();
        let h3 = h1.clone();

        drop(h1);
        assert!(
            unloads_before_sentinel(&events, &mut consumer).is_empty(),
            "clones still alive"
        );

        drop(h2);
        assert!(
            unloads_before_sentinel(&events, &mut consumer).is_empty(),
            "one clone still alive"
        );

        drop(h3); // last reference
        assert_eq!(
            unloads_before_sentinel(&events, &mut consumer).len(),
            1,
            "last clone dropped"
        );
    }

    #[test]
    fn drop_event_carries_correct_asset_handle() {
        let workers = WorkerPool::new("test");
        let events = EventManager::new(workers.clone());
        let mut consumer = events.subscribe::<InternalAssetUnloaded>();
        let dispatcher = events.register::<InternalAssetUnloaded>();

        let expected = AssetHandle::from_raw("foo/bar.dirkasset", AssetType::Unknown);
        let asset_ref = AssetRef::new(expected.clone(), FakeAsset { value: 0 }, dispatcher);
        let handle = Handle::new(asset_ref);
        drop(handle);

        let ev = next_event(&mut consumer);
        assert_eq!(ev.handle, expected);
    }

    // ── Debug ─────────────────────────────────────────────────────────────────

    #[test]
    fn debug_output_includes_asset_path() {
        let h = fake_handle(0, "models/debug_test.dirkasset");
        let dbg = format!("{h:?}");
        assert!(
            dbg.contains("debug_test"),
            "Expected asset path in debug output: {dbg}"
        );
    }

    #[test]
    fn debug_does_not_require_mutable_access() {
        let h = fake_handle(0, "test.dirkasset");
        // Should compile and run without locking the inner mutex for a write.
        let _ = format!("{h:?}");
    }

    #[test]
    fn loaded_event_message_says_loaded() {
        let handle = fake_handle(0, "models/cube.dirkasset");
        assert_eq!(
            AssetLoaded { handle }.debug(),
            r#"asset Handle { asset: "models/cube.dirkasset", .. } loaded"#
        );
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// DirkAsset validation
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod dirk_asset_validation {
    use super::*;

    fn model_meta(raw: &str) -> Metadata {
        Metadata {
            asset_type: AssetType::Model,
            handle: AssetHandle::from_raw(raw, AssetType::Model),
        }
    }

    fn unknown_meta() -> Metadata {
        Metadata {
            asset_type: AssetType::Unknown,
            handle: AssetHandle::from_raw("x.dirkasset", AssetType::Unknown),
        }
    }

    // ── Unknown type ──────────────────────────────────────────────────────────

    #[test]
    fn unknown_type_is_rejected() {
        let asset = DirkAsset {
            meta: unknown_meta(),
            model: None,
        };
        assert!(!asset.validate(), "Unknown type must fail validation");
    }

    #[test]
    fn unknown_type_with_model_section_is_still_rejected() {
        // The model section is irrelevant when the type is Unknown.
        let asset = DirkAsset {
            meta: unknown_meta(),
            model: Some(ModelConfig {
                gltf: "ignored.gltf".to_string(),
            }),
        };
        assert!(!asset.validate());
    }

    // ── Model type ────────────────────────────────────────────────────────────

    #[test]
    fn model_without_model_section_is_rejected() {
        let asset = DirkAsset {
            meta: model_meta("models/x.dirkasset"),
            model: None,
        };
        assert!(!asset.validate(), "Model asset must have a [model] section");
    }

    #[test]
    fn model_with_missing_gltf_file_is_rejected() {
        let asset = DirkAsset {
            meta: model_meta("models/x.dirkasset"),
            model: Some(ModelConfig {
                gltf: "absolutely_does_not_exist_xyz.gltf".to_string(),
            }),
        };
        assert!(!asset.validate(), "Missing gltf file must fail validation");
    }

    #[test]
    fn model_with_existing_gltf_file_is_accepted() {
        let dir = TempDir::new().expect("a temporary directory should be created");
        let gltf_path = dir.path().join("cube.gltf");
        fs::write(&gltf_path, minimal_gltf_json())
            .expect("the temporary asset file should be writable");

        // Use the absolute path as the gltf value so that
        // handle.dir().join(abs_path) == abs_path regardless of ASSETS_PATH.
        let asset = DirkAsset {
            meta: model_meta(""),
            model: Some(ModelConfig {
                gltf: gltf_path.to_string_lossy().into_owned(),
            }),
        };
        assert!(asset.validate(), "Existing gltf file must pass validation");
    }

    #[test]
    fn validation_does_not_panic_on_empty_handle_path() {
        let asset = DirkAsset {
            meta: model_meta(""),
            model: Some(ModelConfig {
                gltf: "missing.gltf".to_string(),
            }),
        };
        // Should return false, not panic.
        assert!(!asset.validate());
    }
}

// AssetRegistry — isolated integration tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod registry {
    use super::*;
    use parking_lot::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn registry_with_models(
        names: &[&str],
    ) -> (TempDir, EventManager, AssetRegistry, Vec<AssetHandle>) {
        let root = TempDir::new().expect("a temporary directory should be created");
        for name in names {
            write_model_fixture(root.path(), name);
        }
        let workers = WorkerPool::new("asset-test");
        let events = EventManager::new(workers.clone());
        let registry = AssetRegistry::init_at(&events, workers, root.path())
            .expect("the registry should open its asset root");
        let ids = names
            .iter()
            .map(|name| AssetHandle::from_raw(format!("{name}.dirkasset"), AssetType::Model))
            .collect();
        (root, events, registry, ids)
    }

    fn registry_with_model(name: &str) -> (TempDir, EventManager, AssetRegistry, AssetHandle) {
        let (root, events, registry, mut ids) = registry_with_models(&[name]);
        (root, events, registry, ids.remove(0))
    }

    /// Follows unloads through a registry: the internal event its tick
    /// drains, then the public event the tick emits for it.
    struct Unloads {
        internal: Consumer<InternalAssetUnloaded>,
        public: Consumer<AssetUnloaded>,
    }

    impl Unloads {
        /// Subscribes to the unloads dispatched from now on.
        fn subscribe(events: &EventManager) -> Self {
            Self {
                internal: events.subscribe(),
                public: events.subscribe(),
            }
        }

        /// Waits for the next unload, ticks `registry` to process it, and
        /// returns the event the tick emits.
        fn next(&mut self, registry: &AssetRegistry) -> AssetUnloaded {
            // The registry is the topic's first subscriber and never
            // unsubscribes, so routing reaches it before this one, and its
            // tick finds the event this one received.
            drop(next_event(&mut self.internal));
            registry.tick();
            next_event(&mut self.public)
        }
    }

    #[test]
    fn explicit_root_loads_model_and_resolves_source_paths() {
        let (_root, _events, registry, id) = registry_with_model("hero");
        let handle =
            wait_for_load(registry.load_asset::<Model>(&id)).expect("the asset should load");
        assert_eq!(
            handle
                .get()
                .expect("the asset should not be taken yet")
                .gltf
                .scenes()
                .count(),
            1
        );
        assert_eq!(
            handle.handle().dir(),
            handle
                .handle()
                .path()
                .parent()
                .expect("an asset path should have a parent directory")
        );
    }

    #[test]
    fn async_load_works_inside_runtime() {
        let (_root, _events, registry, id) = registry_with_model("async");
        let runtime = tokio::runtime::Runtime::new().expect("a Tokio runtime should start");
        let handle = runtime
            .block_on(registry.load_asset::<Model>(&id))
            .expect("the asset should load");
        assert_eq!(
            handle
                .get()
                .expect("the asset should not be taken yet")
                .gltf
                .scenes()
                .count(),
            1
        );
    }

    #[test]
    fn missing_root_type_mismatch_and_unknown_handle_report_errors() {
        let root = TempDir::new().expect("a temporary directory should be created");
        let workers = WorkerPool::new("asset-test");
        let events = EventManager::new(workers.clone());
        assert!(matches!(
            AssetRegistry::init_at(&events, workers.clone(), root.path().join("missing")),
            Err(Error::IoError(_))
        ));
        let registry = AssetRegistry::init_at(&events, workers, root.path())
            .expect("the registry should open its asset root");
        let wrong = AssetHandle::from_raw("wrong.dirkasset", AssetType::Unknown);
        assert!(matches!(
            wait_for_load(registry.load_asset::<Model>(&wrong)),
            Err(Error::TypeMismatch(path)) if path == "wrong.dirkasset"
        ));
        let absent = AssetHandle::from_raw("absent.dirkasset", AssetType::Model);
        assert!(matches!(
            wait_for_load(registry.load_asset::<Model>(&absent)),
            Err(Error::NotFound(path)) if path == "absent.dirkasset"
        ));
        assert!(registry.inner.load_locks.lock().is_empty());
    }

    #[test]
    fn resolve_binds_unresolved_handles_to_registry_root() {
        let (root, _events, registry, id) = registry_with_model("scene");
        let stored: AssetHandle = serde_json::from_str(
            &serde_json::to_string(&id).expect("the value should serialize to JSON"),
        )
        .expect("the value should serialize to JSON");
        let resolved = registry
            .resolve(&stored)
            .expect("the registry should resolve the stored handle");
        assert_eq!(resolved, stored);
        assert_eq!(
            resolved.path(),
            root.path()
                .canonicalize()
                .expect("the asset root should exist")
                .join("scene.dirkasset")
        );
        let wrong_type = AssetHandle::from_raw("scene.dirkasset", AssetType::Unknown);
        assert!(registry.resolve(&wrong_type).is_none());
    }

    #[test]
    fn cached_load_shares_data_and_emits_one_loaded_event() {
        let (_root, events, registry, ids) = registry_with_models(&["cached", "sentinel"]);
        let (id, sentinel) = (&ids[0], &ids[1]);
        let mut loaded = events.subscribe::<AssetLoaded<Model>>();
        let first = wait_for_load(registry.load_asset::<Model>(id)).expect("the asset should load");
        let event = next_event(&mut loaded);
        assert_eq!(event.handle.generation(), first.generation());
        drop(event);
        let second =
            wait_for_load(registry.load_asset::<Model>(id)).expect("the asset should load");
        assert_eq!(first.generation(), second.generation());
        // Loaded events share one ordered producer queue, so a duplicate
        // event for `second` would arrive before the sentinel's event.
        let _sentinel =
            wait_for_load(registry.load_asset::<Model>(sentinel)).expect("the asset should load");
        assert_eq!(&next_event(&mut loaded).handle.handle(), sentinel);
        first.take().expect("the asset should not be taken yet");
        assert!(matches!(second.take(), Err(Error::AlreadyTaken)));
    }

    /// Counts its decodes, each of which waits for `DECODE_GATE`.
    #[derive(Clone)]
    struct CountingAsset;

    static DECODE_COUNT: AtomicUsize = AtomicUsize::new(0);
    static DECODE_GATE: Mutex<()> = Mutex::new(());

    impl Asset for CountingAsset {
        type Config = ModelConfig;

        fn load(_: &ModelConfig, _: &AssetHandle) -> Result<Self> {
            DECODE_COUNT.fetch_add(1, Ordering::SeqCst);
            drop(DECODE_GATE.lock());
            Ok(Self)
        }

        fn asset_type() -> AssetType {
            AssetType::Model
        }
    }

    #[test]
    fn concurrent_same_key_loads_share_one_decode_and_generation() {
        DECODE_COUNT.store(0, Ordering::SeqCst);
        let (_root, _events, registry, id) = registry_with_model("concurrent");
        let gate = DECODE_GATE.lock();
        let threads = (0..2)
            .map(|_| {
                let registry = registry.clone();
                let id = id.clone();
                std::thread::spawn(move || {
                    registry
                        .load_asset_immediate::<CountingAsset>(&id)
                        .expect("the asset should load")
                })
            })
            .collect::<Vec<_>>();
        // One load holds the asset's lock, held up by the gate before it can
        // cache anything, and the other waits for it.
        wait(registry.inner.load_waits.notified());
        drop(gate);
        let handles = threads
            .into_iter()
            .map(|thread| thread.join().expect("the loading thread should not panic"))
            .collect::<Vec<_>>();
        assert_eq!(DECODE_COUNT.load(Ordering::SeqCst), 1);
        assert_eq!(handles[0].generation(), handles[1].generation());
    }

    #[test]
    fn old_unload_preserves_new_generation_and_identifies_old_instance() {
        let (_root, events, registry, id) = registry_with_model("reloaded");
        let mut loaded = events.subscribe::<AssetLoaded<Model>>();
        let mut unloads = Unloads::subscribe(&events);
        let first =
            wait_for_load(registry.load_asset::<Model>(&id)).expect("the asset should load");
        let first_generation = first.generation();
        drop(next_event(&mut loaded));
        drop(first);
        let second =
            wait_for_load(registry.load_asset::<Model>(&id)).expect("the asset should load");
        assert_ne!(first_generation, second.generation());
        drop(next_event(&mut loaded));
        let old_unload = unloads.next(&registry);
        assert_eq!(old_unload.handle, id);
        assert_eq!(old_unload.generation, first_generation);
        assert_eq!(
            registry
                .cached_handle::<Model>(&id)
                .expect("the asset should be cached")
                .generation(),
            second.generation()
        );
        let second_generation = second.generation();
        drop(second);
        assert_eq!(unloads.next(&registry).generation, second_generation);
    }

    #[test]
    fn unloads_continue_after_all_assets_are_released() {
        let (_root, events, registry, id) = registry_with_model("reloaded");
        let mut unloads = Unloads::subscribe(&events);

        // Every cycle drops the last asset and with it every unload dispatcher.
        for _ in 0..2 {
            let handle =
                wait_for_load(registry.load_asset::<Model>(&id)).expect("the asset should load");
            let generation = handle.generation();
            drop(handle);

            let event = unloads.next(&registry);
            assert_eq!(event.handle, id);
            assert_eq!(event.generation, generation);
            assert!(!registry.inner.loaded_assets.read().contains_key(&id));
        }
    }
}

#[cfg(test)]
mod shipped_assets {
    use super::*;
    use crate::DIRK_ASSET_EXT;
    use std::collections::BTreeSet;

    /// Checks that every `.dirkasset` the repository ships passes validation
    /// and loads, so an asset the engine can't load fails here instead of
    /// when someone picks it.
    #[test]
    fn every_shipped_model_loads() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        let workers = WorkerPool::new("asset-test");
        let events = EventManager::new(workers.clone());
        let registry = AssetRegistry::init_at(&events, workers, &root)
            .expect("the registry should open the repository's assets");
        let handles: Vec<AssetHandle> = registry.inner.assets.keys().cloned().collect();
        assert!(!handles.is_empty(), "the repository should ship assets");

        let mut shipped = BTreeSet::new();
        let mut dirs = vec![root.clone()];
        while let Some(dir) = dirs.pop() {
            for entry in fs::read_dir(&dir).expect("the asset directory should be readable") {
                let path = entry
                    .expect("the directory entry should be readable")
                    .path();
                if path.is_dir() {
                    dirs.push(path);
                } else if path.extension().is_some_and(|ext| ext == DIRK_ASSET_EXT) {
                    let relative = path
                        .strip_prefix(&root)
                        .expect("the path is under the root");
                    shipped.insert(relative.to_string_lossy().into_owned());
                }
            }
        }
        let valid: BTreeSet<String> = handles
            .iter()
            .map(|handle| handle.raw().to_owned())
            .collect();
        assert_eq!(
            valid, shipped,
            "every shipped `.dirkasset` should pass validation"
        );

        for handle in handles {
            if let Err(error) = wait_for_load(registry.load_asset::<Model>(&handle)) {
                panic!("{handle} should load: {error:?}");
            }
        }
    }
}
