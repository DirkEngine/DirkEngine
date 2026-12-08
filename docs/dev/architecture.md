# Architecture

How DirkEngine's crates fit together, how a feature enters the engine, and
which builds and platforms the code compiles for. `AGENTS.md` lists the
crates and what each one holds, and [the rendering architecture](../rhi/architecture.md)
describes the render hardware interface and the renderer built on it.

## The crate stack

The crates form layers, and each crate's normal dependencies are crates in
the layers below it:

1. `dirk_utils`, `dirk_threads`, `dirk_proc` and `dirk_input`, which depend
   on no other crate of the workspace.
2. `dirk_events`, `dirk_universe` and `dirk_shaders`.
3. `dirk_engine`, and beside it the render hardware interface: `dirk_rhi`,
   which depends on `dirk_shaders` and `dirk_utils` alone, and
   `dirk_render_utils`, which depends on `dirk_rhi` alone.
4. The feature crates: `dirk_assets`, `dirk_platform`, `dirk_world` and
   `dirk_player`. Within this layer, `dirk_world` depends on `dirk_assets`,
   and `dirk_player` on `dirk_platform` and `dirk_world`.
5. `dirk_renderer` and `dirk_editor`.
6. The `dirkengine` binary, in `apps/`.

Build and dev-dependencies sit outside the layers. Build scripts, such as
`dirk_utils`', use `dirk_build`, which depends on `dirk_shaders`. The shader
crates, `dirk_shaders_gpu` and `dirk_rhi_test_shaders_gpu`, depend on
`dirk_shaders`, and build scripts compile them with rust-gpu: the
renderer's compiles the first, and `dirk_rhi_test_shaders`' the second.
`dirk_rhi_test_shaders` is a host crate on `dirk_rhi` and `dirk_utils`,
which the native tests of `dirk_rhi`, `dirk_render_utils` and
`dirk_renderer` alone depend on.

Platform and graphics libraries stay behind the crate that wraps them: `ash`,
`gpu-allocator` and `objc2-metal` behind `dirk_rhi`, `winit` behind
`dirk_platform` (and `dirk_rhi`'s presentation example), and `egui` behind the
editor and the crates that feed it. `deny.toml` bans each one everywhere else.

## Plugins and subsystems

A feature enters the engine as an `EnginePlugin`, which configures the
`EngineBuilder`. Its `build` registers subsystems, ECS systems, events and
editor panels, and requests the plugins it depends on with `with_plugin`,
which builds each plugin once however many plugins request it.

State the engine loop drives lives in a subsystem, which the engine starts,
ticks and shuts down. The module docs of
[`subsystem.rs`](https://github.com/DirkEngine/DirkEngine/blob/main/crates/dirk_engine/src/subsystem.rs)
describe its lifecycle. `DefaultPlugins`, in `apps/dirkengine/src/lib.rs`,
registers the engine's default plugins; the binary adds its demo's
`DemoPlugin` beside them.

## Features

- `editor` adds the editor to `dirk_engine`, `dirk_renderer` and
  `dirk_player`. `dirk_editor` holds its default windows, and always enables
  it.
- `cli` adds the `dirkengine` binary's command line.
- `egui` adds `dirk_input`'s egui key mapping, which the renderer's `editor`
  feature enables.
- `gpu` gives `dirk_shaders`' shader crates their side of the bindless heap.

The binary turns on `editor` and `cli` by default. CI builds and tests the
workspace both with every feature and with none, leaving out `dirk_editor`,
which is the editor, from the tests with none.

## Platforms

Platform-specific code uses the compiler's built-in `target_os` cfg, such as
`#[cfg(target_os = "macos")]`. `dirk_rhi` picks its native backend the same
way: Metal on Apple targets, Vulkan everywhere else.
