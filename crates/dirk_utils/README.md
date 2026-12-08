# `dirk_utils`

Small utilities shared across the engine, with no engine systems of their own:

- `UP_DIRECTION` and `FORWARD_DIRECTION`, the world's axes: Y is up and Z is
  forward.
- `Version`, a major, minor and patch version packed in the 10/10/12-bit
  layout of Vulkan's deprecated `VK_MAKE_VERSION`, which parses from and
  prints as `major.minor.patch`.
- `format_path`, which returns a path relative to a base directory.
