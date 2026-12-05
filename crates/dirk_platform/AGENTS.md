`dirk_platform` is DirkEngine's platform layer, and the only crate that
depends on `winit`: `deny.toml` bans it everywhere else. The owner may replace
`winit` with a platform layer of their own, so keep it from leaking out: other
crates use the `winit` types this crate re-exports, or wrapper types it
defines.
