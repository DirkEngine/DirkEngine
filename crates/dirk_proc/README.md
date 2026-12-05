# `dirk_proc`

The engine's procedural macros. Use the derives through the crates that
re-export them, which also define the traits they implement:

- `#[derive(Event)]`, from `dirk_events`, implements `Event` and its
  `#[event("…")]` log string.
- `#[derive(Component)]`, from `dirk_universe::components`, marks a type as
  an ECS component.
- `#[derive(System)]`, from `dirk_universe::systems`, names a system after
  its type, or after its `#[system(name = "…")]` attribute.

`#[system_trait]` isn't re-exported: use it as `dirk_proc::system_trait`, as
`dirk_universe` does on its system traits. It turns a trait into a kind of
system, with a storage type that holds and iterates its systems.
