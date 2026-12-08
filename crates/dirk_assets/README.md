# `dirk_assets`

Finds the engine's assets on disk, loads them on worker threads and unloads
them when nothing uses them any more. It provides:

- **[`AssetHandle`]** — a lightweight identifier (path + type tag) that
  locates an asset inside the asset tree.
- **[`Handle<T>`]** — a ref-counted, typed wrapper around loaded asset
  data; the last [drop] triggers an [`AssetUnloaded`] event.
- **[`AssetRegistry`]** — scans the asset directory at startup, validates
  every `.dirkasset` descriptor, and loads assets on demand.
- **[`AssetsPlugin`]** — installs the registry as an engine subsystem and
  publishes an `AssetRegistry` resource for other subsystem factories.

## Asset file format

Every asset on disk is described by a JSON file with the `.dirkasset`
extension, under the `assets/` directory of the directory the engine runs
from. Example for a model:

```json
{
  "meta": { "asset_type": "Model" },
  "model": { "gltf": "hero.gltf" }
}
```

The `meta.asset_type` field determines which config section is used. Each
asset type has its own config object, which a descriptor of that type must
have. The only one is `"model"`, whose `gltf` path is relative to the
directory holding the `.dirkasset` file.

At startup the registry logs a warning for each descriptor that fails
validation, such as one whose glTF file is missing or that has no `"model"`
object, and leaves it out. A descriptor that can't be read or deserialized,
such as invalid JSON, an unrecognised `asset_type` or a `"model"` object
without `gltf`, fails `AssetRegistry::init` instead.

## Engine integration

Most applications should register `AssetsPlugin` with `EngineBuilder`. The
plugin initializes `AssetRegistry`, publishes it as a resource, and ticks it
once per engine frame.

```rust
# fn main() -> anyhow::Result<()> {
let mut builder = dirk_engine::Engine::builder();
builder.with_plugin(dirk_assets::AssetsPlugin)?;
# Ok(()) }
```

## Manual registry usage

[`AssetRegistry::init_at`] creates a registry over another asset root, such
as a test's temporary directory. A load runs on the worker pool: await the
[`AssetLoad`] it returns, or poll it with [`AssetLoad::try_poll`] once per
frame until it yields its result. Polling it after that panics. The asset
stays loaded while you hold the [`Handle<T>`] the load returns.

```rust
use dirk_assets::{AssetRegistry, AssetHandle, AssetType, AssetLoaded, AssetUnloaded, Model};
use dirk_events::EventManager;
use dirk_threads::WorkerPool;

# fn test() -> anyhow::Result<()> {
// 1. Initialise — scans `assets/` and validates all .dirkasset files.
let workers = WorkerPool::new("test");
let events = EventManager::new(workers.clone());
let registry = AssetRegistry::init(&events, workers)?;

// 2. Subscribe before loading: a consumer only receives later events.
let mut loaded_consumer = events.subscribe::<AssetLoaded<Model>>();
let mut unloaded_consumer = events.subscribe::<AssetUnloaded>();

// 3. Load an asset by its path relative to the asset root.
let mut load = Some(registry.load_asset::<Model>(
    &AssetHandle::from_raw("models/Duck/Duck.dirkasset", AssetType::Model)));
// Keeps the model loaded once the load completes.
let mut _model = None;

// 4. Game loop — call once per frame.
loop {
    registry.tick();

    // Poll until the load yields its result, then stop polling.
    if let Some(result) = load.as_mut().and_then(|load| load.try_poll()) {
        load = None;
        _model = Some(result?);
    }

    for event in loaded_consumer.consume_all() {
        let data = event.handle.take()?;
        // ... upload data to GPU
    }
    for AssetUnloaded { handle, generation } in unloaded_consumer.consume_all() {
        // ... remove data from the GPU only if this generation is still uploaded
    }
}
# Ok(()) }
```
