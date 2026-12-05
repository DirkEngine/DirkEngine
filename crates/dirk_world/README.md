# `dirk_world`

The components and ECS systems that fill a world: where each entity is and
what it looks like. It is not the ECS's `World`, which lives in
`dirk_universe`.

- `components::Transform` places an entity: its location, rotation and
  scale.
- `components::Renderable` draws an entity with a model asset, named by its
  `.dirkasset` handle.

Register `WorldPlugin` with an `EngineBuilder` to install the world's ECS
systems. It registers `AssetsPlugin` too. When a `Renderable` is added to an
entity, its system loads the model through the `AssetRegistry` resource, and
the renderer uploads it. To show another model, set a new
`Renderable::new(handle)` on the entity: changing the `model` of a
`Renderable` that already loaded one loads nothing.

A `Renderable` keeps its model loaded. Once no `Renderable` holds the model,
it unloads when the last other `Handle` to it, such as the renderer's, drops.
