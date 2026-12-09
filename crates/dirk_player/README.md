# `dirk_player`

Players: which ones exist, the input each one receives, and how it moves the
entity that represents it.

Register `PlayerPlugin` with an `EngineBuilder` to install the player
subsystem and its movement ECS system. The plugin publishes these resources
for other subsystem factories:

- `PlayerRegistry`, which creates, removes and looks up players.
- `PlayerInputSender`, which sends a `dirk_input::InputEvent` to one player.
  In editor builds (`dirk_renderer`'s `editor` feature), the editor's
  viewports send their input through it.
- `PlayerPresentationAssignments`, which maps each platform window to the
  player it shows. The subsystem sends each window's input to its player.
  Without the editor the renderer assigns a player to each window; in editor
  builds nothing does, and the editor's viewports route input instead.

## Spawn a player

`dirk_player` owns no ECS entities and no camera state. Game code links a
player to an entity:

1. Create the player with `PlayerRegistry::new_player`, which returns its
   `PlayerId` and dispatches `PlayerSpawned`. Do it in `Subsystem::start` or
   later: the renderer subscribes to `PlayerSpawned` when its factory runs, so
   a player created in an earlier factory gets no viewport.
2. Spawn an entity with that `PlayerId` as a component and a
   `dirk_world::components::Transform`.

`PlayerRegistry::remove_player` removes a player and dispatches
`PlayerDespawned`: game code then despawns the player's entity. The renderer
gives each spawned player a viewport and removes it when the player
despawns.

## Movement

Each tick, the movement system moves and turns every entity with a `PlayerId`
and a `Transform` from its player's input. While the right mouse button is
held, `W`, `A`, `S` and `D` move the entity, `Space` and `C` move it up and
down, and the pointer turns it, tilting it no further than just short of
straight up or down. `DEFAULT_PLAYER_MOVE_SPEED` and
`DEFAULT_PLAYER_LOOK_SENSITIVITY` set how fast.
