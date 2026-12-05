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
entity or changed, its system loads the model through the `AssetRegistry`
resource, and the renderer uploads it. The model stays loaded while a
`Renderable` holds it, and unloads once the last one is removed.
