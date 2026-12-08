# `dirk_platform`

The platform layer: windows and the events the OS sends about them. It is the
only crate that uses `winit`, so the rest of the engine depends on this
crate's types instead.

Register `PlatformPlugin` with an `EngineBuilder` to install the platform
subsystem. The plugin creates the main window and publishes a
`PlatformWindows` resource, which the renderer uses to reach the windows.
As the OS reports them, the subsystem dispatches these events on the event
bus:

- `PlatformEvent` when a window is created, asked to close or destroyed;
- `WindowEvent` when a window is resized, gains or loses focus, is occluded
  or changes theme;
- `WindowInputEvent` for each key, pointer, scroll, modifier or focus input a
  window receives that the engine maps, as a `dirk_input::InputEvent`; others,
  such as IME input, are dropped.

The engine exits once every window has closed.
