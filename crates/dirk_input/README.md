# `dirk_input`

The engine's input, independent of any window or platform library. It
describes what the player pressed or moved, and maps it to actions.

- `InputEvent` is one key, pointer, scroll, modifier or focus change. Pointer
  positions and deltas are fractions of the input region's size: a position
  runs from 0 to 1 across it. `dirk_platform` produces these events from each
  window, and the renderer from the editor's viewports.
- `InputAction` is a named action, active while any of its `InputBinding`s
  (keys or pointer buttons) is held. `InputAxis` pairs two actions, which
  `InputState::axis_value` reads as a value from -1 to 1.
- `InputState` tracks what is held, from the events you pass to
  `InputState::handle_event`. It forgets everything held when the pointer
  leaves the region or focus is lost, until the next press.
- `InputMap` is the player's movement bindings, which `dirk_player` reads.

The `egui` feature adds conversions between these types and egui's.
