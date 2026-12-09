# Events

Subsystems tell each other what happened through the engine's event bus.
This page shows how a plugin's subsystem sends events and reacts to them.
The [`dirk_events` README](https://github.com/DirkEngine/DirkEngine/tree/main/crates/dirk_events)
is the reference for the bus itself: delivery, ordering, cloning and
shutdown.

## Define an event

```rust
use dirk_events::Event;

#[derive(Debug, Clone, Event)]
#[event("player scored {points} points")]
struct PlayerScored {
    points: u32,
}
```

`#[derive(Event)]` makes the type an event. The optional `#[event("…")]`
string is what the logs print for it; without one they print its `Debug`
output. The string takes `format!`'s format specs, such as `{x:.1}`. Every
placeholder names a field (`{points}`, or `{0}` in a tuple struct) or `self`,
never `{}`, and a width or precision can't be `.*` or `N$`. A unit struct
gives a static message:

```rust
use dirk_events::Event;

#[derive(Debug, Clone, Event)]
#[event("shutdown requested")]
struct ShutdownRequested;
```

The `dirk_events` README shows the string's forms for tuple structs and
enums.

## Send events from a subsystem

1. In your subsystem's factory, register a dispatcher with
   `ctx.events().register::<PlayerScored>()` and keep it in the subsystem.
2. Call `dispatch` on it wherever the event happens:

   ```rust
   self.dispatcher.dispatch(PlayerScored { points: 10 });
   ```

`dispatch` queues the event and returns without waiting for it to be
delivered: a worker thread delivers it to every consumer. Any number of
subsystems can register a dispatcher for the same event.

## React to events in a subsystem

1. In your subsystem's factory, subscribe with
   `ctx.events().subscribe::<PlayerScored>()` and keep the consumer in the
   subsystem.
2. In its `tick`, read every event that arrived since the last tick with
   `consume_all`.

```rust
use dirk_engine::{EngineBuilder, EngineHandle, EnginePlugin, Subsystem};
use dirk_events::{Consumer, Event};
use dirk_universe::Universe;

#[derive(Debug, Clone, Event)]
#[event("player scored {points} points")]
struct PlayerScored {
    points: u32,
}

/// Keeps the total score.
struct ScorePlugin;

impl EnginePlugin for ScorePlugin {
    fn name(&self) -> &'static str {
        "score"
    }

    fn build(&self, builder: &mut EngineBuilder) -> anyhow::Result<()> {
        builder.add_subsystem(|ctx| {
            Ok(Scoreboard {
                scored: ctx.events().subscribe(),
                total: 0,
            })
        });
        Ok(())
    }
}

struct Scoreboard {
    scored: Consumer<PlayerScored>,
    total: u32,
}

impl Subsystem for Scoreboard {
    fn name(&self) -> &'static str {
        "scoreboard"
    }

    fn tick(
        &mut self,
        _delta_time: f64,
        _handle: &EngineHandle,
        _universe: &Universe,
    ) -> anyhow::Result<()> {
        for PlayerScored { points } in self.scored.consume_all() {
            self.total += points;
        }
        Ok(())
    }
}
```

A consumer receives only the events dispatched after it subscribed, so
subscribe in the factory, before the engine starts ticking. Each consumer
receives its own copy of every event. The renderer reads `PlayerSpawned`
this way to give each new player a viewport.

Outside a factory, `EngineHandle::events` returns the same bus.

## Check that it works

1. Register the plugin with `builder.with_plugin(ScorePlugin)?`. `just run`
   runs the `dirkengine` binary, which registers `DefaultPlugins`
   (`apps/dirkengine/src/lib.rs`), so add it there to try it.
2. Have a subsystem dispatch `PlayerScored`, as in
   [Send events from a subsystem](#send-events-from-a-subsystem): the example
   above only reads it.
3. Run the engine with `-vv` to log at trace level, and keep your event's
   lines:

   ```console
   just run -vv 2>&1 | grep 'player scored'
   ```

Each dispatch is logged as `dispatching event <event>` and each read as
`consuming <event>`, with the event's `#[event("…")]` string:

```text
2026-12-08 21:07:56 [TRACE] dirk_events: dispatching event player scored 10 points
2026-12-08 21:07:56 [TRACE] dirk_events: consuming player scored 10 points
```
