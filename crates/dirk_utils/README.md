# `dirk_utils`

Small utilities shared across the engine, with no engine systems of their own:

- `UP_DIRECTION` and `FORWARD_DIRECTION`, the world's axes: Y is up and Z is
  forward, in a right-handed frame where X points left.
- `Version`, a major, minor and patch version packed in the 10/10/12-bit
  layout of Vulkan's deprecated `VK_MAKE_VERSION`. A `Version` parses from and
  prints as `major.minor.patch`.
- `CausesOnce`, which wraps a dependency error whose message ends with its
  source's. Its source is the first cause the message doesn't already end
  with, so `anyhow`'s `{:#}` doesn't print those causes twice.
