# Architecture

How DirkEngine's crates fit together, how a feature enters the engine, and
which builds and platforms the code compiles for. `AGENTS.md` lists the
crates and what each one holds.

## The crate stack

The crates form layers, and each crate depends only on crates in the layers
below it:

1. `dirk_utils`, `dirk_threads`, `dirk_proc`, `dirk_build`, `dirk_shaders`
   and `dirk_input`, which depend on no other crate of the workspace but
   `dirk_build`, from their build scripts. The shaders, `dirk_shaders_gpu`,
   depend only on `dirk_shaders`; the renderer's build script compiles them.
2. `dirk_events` and `dirk_universe`.
3. `dirk_engine`.
4. The feature crates: `dirk_assets`, `dirk_platform`, `dirk_world` and
   `dirk_player`. Within this layer, `dirk_world` depends on `dirk_assets`,
   and `dirk_player` on `dirk_platform` and `dirk_world`.
5. `dirk_renderer` and `dirk_editor`.
6. The `dirkengine` binary, in `apps/`.

Platform and graphics libraries stay behind the crate that wraps them:
`ash` and `gpu-allocator` behind `dirk_renderer`, `winit` behind
`dirk_platform`, and `egui` behind the editor and the crates that feed it.
`deny.toml` bans each one everywhere else.

## Plugins and subsystems

A feature enters the engine as an `EnginePlugin`, which configures the
`EngineBuilder`. Its `build` registers subsystems, ECS systems, events and
editor panels, and requests the plugins it depends on with `with_plugin`,
which builds each plugin once however many plugins request it.

State the engine loop drives lives in a subsystem, which the engine starts,
ticks and shuts down. The module docs of
[`subsystem.rs`](https://github.com/DirkEngine/DirkEngine/blob/main/crates/dirk_engine/src/subsystem.rs)
describe its lifecycle. `DefaultPlugins`, in `apps/dirkengine/src/lib.rs`,
registers every plugin the binary runs.

## Features

- `editor` adds the editor to `dirk_engine`, `dirk_renderer` and
  `dirk_player`. `dirk_editor` holds its default windows, and always enables
  it.
- `cli` adds the `dirkengine` binary's command line.
- `egui` adds `dirk_input`'s egui key mapping, which the renderer's `editor`
  feature enables.

The binary turns on `editor` and `cli` by default. CI builds and tests the
workspace both with every feature and with none.

## Platforms

Platform-specific code uses the `platform_windows`, `platform_linux`,
`platform_macos`, `platform_android` and `platform_ios` cfgs, which
`.cargo/config.toml` sets for the target's operating system. The root
`Cargo.toml` declares them for every crate, in the `unexpected_cfgs` lint of
`[workspace.lints.rust]`.
