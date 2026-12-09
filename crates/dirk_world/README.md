# `dirk_world`

The components and ECS systems that fill a world: where each entity is and
what it looks like. It is not the ECS's `World`, which lives in
`dirk_universe`.

- `components::Transform` places an entity: its location, rotation and
  scale.
- `components::Renderable` draws an entity with a model asset, named by its
  `.dirkasset` handle.
- `projection::Projection` is a camera's perspective projection. Its default
  is the one the renderer draws every viewport with.

Register `WorldPlugin` with an `EngineBuilder` to install the world's ECS
systems. It registers `AssetsPlugin` too. When a `Renderable` is added to an
entity, its system loads the model through the `AssetRegistry` resource, and
the renderer uploads it if one is registered, as `DefaultPlugins` does. To show
another model, change the `model` of the entity's `Renderable`, or set a new
`Renderable::new(handle)` on it: the system loads the new model and releases
the old one.

A `Renderable` keeps its model loaded. The model unloads once no `Renderable`
and no other `Handle` holds it, such as one game code kept from
`AssetRegistry::load_asset`, and the renderer then frees its GPU copy.
