//! Unit tests for the `events` crate.
//!
//! Covers:
//!   • `EventManager`: register, subscribe, multi-type, multi-subscriber,
//!     dropped-consumer pruning, buffering, zero-subscriber robustness,
//!     subscription lifetime and shutdown.
//!   • `#[derive(Event)]` macro: every combination of struct / enum × unit / named / unnamed
//!     fields, with and without `#[event("…")]` format strings, partial field references,
//!     and fields that appear in the format string vs. those that are silently ignored.

#![cfg(test)]

use crate::{Consumer, Dispatcher, Event, EventManager, Topic};

// =========================================================================
// Helper: drain every pending event from a Consumer into a Vec.
// =========================================================================

fn collect<T: Event>(consumer: &mut Consumer<T>, count: usize) -> Vec<T> {
    let received = async {
        let mut events = Vec::with_capacity(count);
        while events.len() < count {
            events.push(
                consumer
                    .consume()
                    .await
                    .expect("the event bus should stay open"),
            );
        }
        events
    };
    let events = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("a Tokio runtime should start")
        .block_on(async { tokio::time::timeout(std::time::Duration::from_secs(5), received).await })
        .expect("timed out waiting for event");
    assert!(
        consumer.try_consume().is_none(),
        "received more than {count} events"
    );
    events
}

fn wait_for<T: Event>(consumer: &mut Consumer<T>) -> T {
    collect(consumer, 1).pop().expect("one event was collected")
}

// =========================================================================
// Section 1 – Derive-macro test types
//
// Rule: the macro must compile and `debug()` must return the expected string.
// Every combination of struct / enum shape and attribute presence is exercised.
// =========================================================================

// ── 1.1  Unit struct ─────────────────────────────────────────────────────

/// No `#[event]` attribute → falls back to `format!("{self:?}")`.
#[derive(Debug, Clone, Event)]
struct UnitStructDefault;

/// Explicit static message.
#[derive(Debug, Clone, Event)]
#[event("unit-struct-event")]
struct UnitStructWithAttr;

// ── 1.2  Named-field struct ───────────────────────────────────────────────

/// No attribute → `{self:?}`.
#[derive(Debug, Clone, Event)]
struct NamedStructDefault {
    x: i32,
    y: i32,
}

/// All fields referenced in the format string.
#[derive(Debug, Clone, Event)]
#[event("moved to ({x}, {y})")]
struct NamedStructAllFields {
    x: i32,
    y: i32,
}

/// Only *some* fields referenced – the rest must be silently allowed (the
/// macro uses `..` in the destructure pattern).
#[derive(Debug, Clone, Event)]
#[event("x only: {x}")]
struct NamedStructPartialFields {
    x: i32,
    _y: i32,
}

/// Static string (no field interpolation), but struct *has* fields.
#[derive(Debug, Clone, Event)]
#[event("something happened")]
struct NamedStructStaticMessage {
    _payload: String,
}

/// Named fields with a precision spec.
#[derive(Debug, Clone, Event)]
#[event("mouse moved to ({x:.1}, {y:.1})")]
struct NamedStructPrecision {
    x: f64,
    y: f64,
}

/// Named fields whose fill characters look like format braces.
#[derive(Clone, Event)]
#[event("{x:}>5}|{x:{<5}|{x:🦀^5}")]
struct NamedStructFill {
    x: u32,
}

/// Named fields captured as width and precision under Unicode names.
#[derive(Clone, Event)]
#[event("{x:>é2$.é3$}")]
struct NamedStructUnicodeCaptures {
    x: f64,
    é2: usize,
    é3: usize,
}

// ── 1.3  Unnamed-field struct ─────────────────────────────────────────────

/// No attribute → `{self:?}`.
#[derive(Debug, Clone, Event)]
struct UnnamedStructDefault(i32, String);

/// All positional fields referenced.
#[derive(Debug, Clone, Event)]
#[event("code={0} label={1}")]
struct UnnamedStructAllFields(i32, String);

/// Only the first field referenced; the second must not cause a compile error.
#[derive(Debug, Clone, Event)]
#[event("first={0}")]
struct UnnamedStructFirstOnly(i32, String, f64);

/// Only the last field of three referenced.
#[derive(Debug, Clone, Event)]
#[event("last={2}")]
struct UnnamedStructLastOnly(i32, String, f64);

/// Static string, no positional references.
#[derive(Debug, Clone, Event)]
#[event("unnamed static")]
struct UnnamedStructStatic(u8, u8);

#[derive(Debug, Clone, Event)]
#[event("literal {{0}}, debug={0:?}, rounded={1:.2}")]
struct UnnamedStructFormatting(u32, f32);

/// Unnamed fields whose fill characters look like format braces.
#[derive(Clone, Event)]
#[event("{0:}>5}|{0:{<5}|{0:🦀^5}")]
struct UnnamedStructFill(u32);

// ── 1.4  Unit enum ────────────────────────────────────────────────────────

#[derive(Debug, Clone, Event)]
enum UnitEnum {
    #[event("alpha occurred")]
    Alpha,
    #[event("beta occurred")]
    Beta,
}

/// No attribute on variants → `{self:?}`.
#[derive(Debug, Clone, Event)]
enum UnitEnumDefault {
    Foo,
    Bar,
}

// ── 1.5  Named-field enum ─────────────────────────────────────────────────

#[derive(Debug, Clone, Event)]
enum NamedEnum {
    #[event("resized to {width}×{height}")]
    Resized { width: u32, height: u32 },

    /// Only one field used; `_z` is bound but then ignored.
    #[event("moved to ({x}, {y})")]
    Moved { x: f32, y: f32, _z: f32 },

    /// Static message, all fields ignored.
    #[event("reset")]
    Reset { _dummy: bool },
}

// ── 1.6  Unnamed-field enum ───────────────────────────────────────────────

#[derive(Debug, Clone, Event)]
enum UnnamedEnum {
    #[event("single={0}")]
    Single(i32),

    #[event("pair: {0} / {1}")]
    Pair(String, String),

    /// First field only, second silently discarded.
    #[event("head={0}")]
    Head(u8, u8),
}

// ── 1.7  Mixed enum (unit + named + unnamed variants) ────────────────────

#[derive(Debug, Clone, Event)]
enum MixedEnum {
    #[event("just a unit")]
    Unit,

    #[event("named: id={id}")]
    Named { id: u64 },

    #[event("unnamed: {0}")]
    Unnamed(String),
}

// ── 1.8  Enum – no attributes at all (every variant defaults to {self:?}) ─

#[derive(Debug, Clone, Event)]
enum NoAttrEnum {
    Alpha,
    Beta(i32),
    Gamma { label: String },
}

// can't really be tested as it doesn't have any fields.
// just an easy feature to have when in development
#[expect(
    dead_code,
    reason = "Only checks that `#[derive(Event)]` compiles for an enum with no variants, which can't be constructed."
)]
#[derive(Debug, Clone, Event)]
#[event("empty enum")]
enum EmptyEnum {}

// =========================================================================
// Section 2 – Derive-macro: `debug()` output assertions
// =========================================================================

mod macro_debug_output {
    use std::fmt::Debug;

    use super::*;

    /// Returns `event`'s `debug()` paired with its `Debug` representation.
    fn with_debug_repr(event: &(impl Event + Debug)) -> (String, String) {
        (event.debug(), format!("{event:?}"))
    }

    #[test]
    fn event_attribute_formats_the_message() {
        let cases = [
            (UnitStructWithAttr.debug(), "unit-struct-event"),
            (
                NamedStructAllFields { x: 10, y: -5 }.debug(),
                "moved to (10, -5)",
            ),
            (
                NamedStructPartialFields { x: 42, _y: 99 }.debug(),
                "x only: 42",
            ),
            (
                NamedStructStaticMessage {
                    _payload: "ignored".into(),
                }
                .debug(),
                "something happened",
            ),
            (
                NamedStructPrecision { x: 12.34, y: 45.64 }.debug(),
                "mouse moved to (12.3, 45.6)",
            ),
            (NamedStructFill { x: 7 }.debug(), "}}}}7|7{{{{|🦀🦀7🦀🦀"),
            (
                NamedStructUnicodeCaptures {
                    x: 1.234,
                    é2: 6,
                    é3: 2,
                }
                .debug(),
                "  1.23",
            ),
            (
                UnnamedStructAllFields(404, "not found".into()).debug(),
                "code=404 label=not found",
            ),
            (
                UnnamedStructFirstOnly(1, "ignored".into(), 3.5).debug(),
                "first=1",
            ),
            (
                UnnamedStructLastOnly(0, "skip".into(), 2.72).debug(),
                "last=2.72",
            ),
            (UnnamedStructStatic(1, 2).debug(), "unnamed static"),
            (
                UnnamedStructFormatting(12, 1.234).debug(),
                "literal {0}, debug=12, rounded=1.23",
            ),
            (UnnamedStructFill(7).debug(), "}}}}7|7{{{{|🦀🦀7🦀🦀"),
            (UnitEnum::Alpha.debug(), "alpha occurred"),
            (UnitEnum::Beta.debug(), "beta occurred"),
            (
                NamedEnum::Resized {
                    width: 1920,
                    height: 1080,
                }
                .debug(),
                "resized to 1920×1080",
            ),
            (
                NamedEnum::Moved {
                    x: 1.0,
                    y: 2.5,
                    _z: 0.0,
                }
                .debug(),
                "moved to (1, 2.5)",
            ),
            (NamedEnum::Reset { _dummy: true }.debug(), "reset"),
            (UnnamedEnum::Single(99).debug(), "single=99"),
            (
                UnnamedEnum::Pair("hello".into(), "world".into()).debug(),
                "pair: hello / world",
            ),
            (UnnamedEnum::Head(7, 255).debug(), "head=7"),
            (MixedEnum::Unit.debug(), "just a unit"),
            (
                MixedEnum::Named { id: 1_234_567_890 }.debug(),
                "named: id=1234567890",
            ),
            (
                MixedEnum::Unnamed("payload".into()).debug(),
                "unnamed: payload",
            ),
        ];
        for (actual, expected) in cases {
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn missing_attribute_falls_back_to_debug_repr() {
        let cases = [
            with_debug_repr(&UnitStructDefault),
            with_debug_repr(&NamedStructDefault { x: 3, y: 7 }),
            with_debug_repr(&UnnamedStructDefault(7, "hello".into())),
            with_debug_repr(&UnitEnumDefault::Foo),
            with_debug_repr(&UnitEnumDefault::Bar),
            with_debug_repr(&NoAttrEnum::Alpha),
            with_debug_repr(&NoAttrEnum::Beta(42)),
            with_debug_repr(&NoAttrEnum::Gamma { label: "hi".into() }),
        ];
        for (actual, expected) in cases {
            assert_eq!(actual, expected);
        }
    }
}

// =========================================================================
// Section 3 – EventManager: core behaviour
// =========================================================================

mod event_manager {
    use dirk_threads::WorkerPool;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    };
    use std::time::Duration;

    use super::*;

    // A minimal event used by most tests below.
    #[derive(Debug, Clone, Event)]
    #[event("counter={0}")]
    struct CounterEvent(u32);

    // A second, distinct event type to test type isolation.
    #[derive(Debug, Clone, Event)]
    #[event("label={0}")]
    struct LabelEvent(String);

    // ── 3.1  Async routing ────────────────────────────────────────────────

    #[test]
    fn successive_dispatches_reach_consumer() {
        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers);
        let dispatcher = mgr.register::<CounterEvent>();
        let mut consumer = mgr.subscribe::<CounterEvent>();

        // Each receive waits for the event dispatched so far.
        dispatcher.dispatch(CounterEvent(1));

        let first = collect(&mut consumer, 1);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].0, 1);

        dispatcher.dispatch(CounterEvent(2));

        let second = collect(&mut consumer, 1);
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].0, 2);
    }

    // ── 3.2  Fan-out: multiple subscribers ────────────────────────────────

    /// Producer fires many events; multiple consumers should each receive all of them.
    #[test]
    fn fan_out_to_many_consumers() {
        const N: u32 = 500;

        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers);
        let dispatcher = mgr.register::<CounterEvent>();

        let mut consumers: Vec<Consumer<CounterEvent>> = (0..8).map(|_| mgr.subscribe()).collect();

        for i in 0..N {
            dispatcher.dispatch(CounterEvent(i));
        }

        for consumer in &mut consumers {
            let values: Vec<u32> = collect(consumer, N as usize)
                .into_iter()
                .map(|e| e.0)
                .collect();
            assert_eq!(values, (0..N).collect::<Vec<_>>());
        }
    }

    // ── 3.3  Type isolation ───────────────────────────────────────────────

    #[test]
    fn subscribers_only_receive_their_event_type() {
        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers);
        let counter_dispatcher = mgr.register::<CounterEvent>();
        let label_dispatcher = mgr.register::<LabelEvent>();

        let mut counter_consumer = mgr.subscribe::<CounterEvent>();
        let mut label_consumer = mgr.subscribe::<LabelEvent>();

        counter_dispatcher.dispatch(CounterEvent(7));
        label_dispatcher.dispatch(LabelEvent("hello".into()));

        let counters = collect(&mut counter_consumer, 1);
        assert_eq!(counters.len(), 1);
        assert_eq!(counters[0].0, 7);

        let labels = collect(&mut label_consumer, 1);
        assert_eq!(labels.len(), 1);
        assert_eq!(labels[0].0, "hello");
    }

    // ── 3.4  No subscribers registered ───────────────────────────────────

    #[test]
    fn dispatching_with_no_subscribers_discards_the_event() {
        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers);
        let dispatcher = mgr.register::<CounterEvent>();

        dispatcher.dispatch(CounterEvent(0));
        drop(mgr.subscribe::<CounterEvent>());
        dispatcher.dispatch(CounterEvent(0));
        let mut consumer = mgr.subscribe::<CounterEvent>();
        dispatcher.dispatch(CounterEvent(1));

        // Routing is ordered, so `0` would have arrived before `1`.
        assert_eq!(wait_for(&mut consumer).0, 1);
    }

    // ── 3.5  Dropped-consumer pruning ────────────────────────────────────

    /// Consumers that are dropped are silently pruned; remaining consumers
    /// and subsequent dispatches must be unaffected.
    #[test]
    fn dropped_consumer_is_pruned_silently() {
        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers);
        let dispatcher = mgr.register::<CounterEvent>();
        let mut alive = mgr.subscribe::<CounterEvent>();

        {
            let _dying = mgr.subscribe::<CounterEvent>();
            dispatcher.dispatch(CounterEvent(1));
            // `_dying` dropped here.
        }
        assert_eq!(
            mgr.topic::<CounterEvent>().state.read().subscribers.len(),
            1
        );

        // After the dropped consumer is pruned, further dispatches must work fine.
        dispatcher.dispatch(CounterEvent(2));

        let events: Vec<u32> = collect(&mut alive, 2).into_iter().map(|e| e.0).collect();
        // Both events delivered to `alive` (which was never dropped).
        assert_eq!(events, vec![1, 2]);
    }

    // ── 3.6  High-volume stress ───────────────────────────────────────────

    #[test]
    fn high_volume_events_all_delivered() {
        const N: u32 = 10_000;

        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers);
        let dispatcher = mgr.register::<CounterEvent>();
        let mut consumer = mgr.subscribe::<CounterEvent>();

        for i in 0..N {
            dispatcher.dispatch(CounterEvent(i));
        }

        let events = collect(&mut consumer, N as usize);
        assert_eq!(
            u32::try_from(events.len()).expect("event count should fit in u32"),
            N
        );
        for (i, event) in events.iter().enumerate() {
            assert_eq!(
                event.0,
                u32::try_from(i).expect("event index should fit in u32")
            );
        }
    }

    // ── 3.7  try_consume ──────────────────────────────────────────────────

    #[test]
    fn try_consume_returns_none_when_empty() {
        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers);
        let _dispatcher = mgr.register::<CounterEvent>();
        let mut consumer = mgr.subscribe::<CounterEvent>();

        assert!(consumer.try_consume().is_none());
    }

    #[test]
    fn try_consume_drains_one_at_a_time() {
        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers);
        let dispatcher = mgr.register::<CounterEvent>();
        let mut consumer = mgr.subscribe::<CounterEvent>();
        let mut barrier = consumer.clone();

        dispatcher.dispatch(CounterEvent(1));
        dispatcher.dispatch(CounterEvent(2));

        // Both events use one producer queue; the second receipt is a routing barrier.
        collect(&mut barrier, 2);

        assert_eq!(
            consumer
                .try_consume()
                .expect("first event should be present")
                .0,
            1
        );
        assert_eq!(
            consumer
                .try_consume()
                .expect("second event should be present")
                .0,
            2
        );
        assert!(consumer.try_consume().is_none());
    }

    // ── 3.8  Multiple dispatchers for the same type ───────────────────────

    #[test]
    fn dispatchers_for_same_type_share_one_ordered_queue() {
        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers);
        let d1 = mgr.register::<CounterEvent>();
        let d2 = mgr.register::<CounterEvent>();
        let d3 = d1.clone();
        let mut consumer = mgr.subscribe::<CounterEvent>();

        d1.dispatch(CounterEvent(1));
        d2.dispatch(CounterEvent(2));
        d3.dispatch(CounterEvent(3));

        let values: Vec<u32> = collect(&mut consumer, 3).into_iter().map(|e| e.0).collect();
        assert_eq!(values, vec![1, 2, 3]);
    }

    /// Dispatcher is moved to a background thread; the event manager dispatches on the
    /// main thread. Tests `Send` bounds on Dispatcher and Event.
    #[test]
    fn dispatcher_is_send_and_can_be_moved_to_thread() {
        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers);
        let dispatcher = mgr.register::<CounterEvent>();
        let mut consumer = mgr.subscribe::<CounterEvent>();

        let handle = std::thread::spawn(move || {
            for i in 0..10u32 {
                dispatcher.dispatch(CounterEvent(i));
            }
        });

        handle.join().expect("thread panicked");

        let events = collect(&mut consumer, 10);
        assert_eq!(events.len(), 10);
    }

    // ── 3.9  Lifetime ─────────────────────────────────────────────────────

    #[test]
    fn consumer_survives_all_dispatchers_being_dropped() {
        let mgr = EventManager::new(WorkerPool::new("test"));
        let mut consumer = mgr.subscribe::<CounterEvent>();

        let first = mgr.register::<CounterEvent>();
        first.dispatch(CounterEvent(1));
        drop(first);
        assert_eq!(wait_for(&mut consumer).0, 1);

        // A transient producer must not end long-lived subscriptions.
        let second = mgr.register::<CounterEvent>();
        second.dispatch(CounterEvent(2));
        drop(second);
        assert_eq!(wait_for(&mut consumer).0, 2);
    }

    /// Drains `consumer` on another thread until it reports closure.
    fn drain_until_closed(mut consumer: Consumer<CounterEvent>) -> Vec<u32> {
        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut events = Vec::new();
            while let Some(event) = consumer.consume_blocking() {
                events.push(event.0);
            }
            done_tx
                .send(events)
                .expect("test receiver should remain open");
        });
        done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("consumer should close after pending events")
    }

    #[test]
    fn manager_drop_closes_consumer_after_queued_events() {
        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers.clone());
        let dispatcher = mgr.register::<CounterEvent>();
        let consumer = mgr.subscribe::<CounterEvent>();
        dispatcher.dispatch(CounterEvent(1));
        dispatcher.dispatch(CounterEvent(2));
        drop(mgr);

        // Live dispatchers do not keep the bus open.
        assert_eq!(drain_until_closed(consumer), vec![1, 2]);
        dispatcher.dispatch(CounterEvent(3));
    }

    #[test]
    fn blocked_consumer_wakes_on_manager_drop() {
        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers.clone());
        let consumer = mgr.subscribe::<CounterEvent>();
        let (started_tx, started_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut consumer = consumer;
            started_tx
                .send(())
                .expect("test receiver should remain open");
            done_tx
                .send(consumer.consume_blocking().is_none())
                .expect("test receiver should remain open");
        });
        started_rx.recv().expect("consumer thread should start");
        drop(mgr);
        assert!(
            done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("blocked consumer should wake")
        );
    }

    #[test]
    fn subscriptions_after_shutdown_are_closed() {
        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers.clone());
        let consumer = mgr.subscribe::<CounterEvent>();
        drop(mgr);
        assert_eq!(drain_until_closed(consumer.clone()), [] as [u32; 0]);
        assert_eq!(drain_until_closed(consumer), [] as [u32; 0]);
    }

    #[test]
    fn async_consumer_observes_manager_shutdown() {
        let workers = WorkerPool::new("test");
        let mgr = EventManager::new(workers.clone());
        let dispatcher = mgr.register::<CounterEvent>();
        let mut consumer = mgr.subscribe::<CounterEvent>();
        dispatcher.dispatch(CounterEvent(9));
        drop(mgr);

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime should build");
        runtime.block_on(async {
            let event = tokio::time::timeout(Duration::from_secs(5), consumer.consume())
                .await
                .expect("queued event should arrive")
                .expect("queued event should remain available");
            assert_eq!(event.0, 9);
            assert!(
                tokio::time::timeout(Duration::from_secs(5), consumer.consume())
                    .await
                    .expect("consumer should close")
                    .is_none()
            );
        });
    }

    // ── 3.10  Routing internals ───────────────────────────────────────────

    #[test]
    fn new_subscriber_is_excluded_from_already_dispatched_event() {
        // Intercept the routing queue so routing cannot race with subscription.
        let (queue, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let topic = Arc::new(Topic::new(queue));
        let dispatcher = Dispatcher {
            topic: Arc::clone(&topic),
        };
        let mut early = topic.subscribe();
        dispatcher.dispatch(CounterEvent(7));
        let mut late = topic.subscribe();

        let routed = receiver.try_recv().expect("event should be queued");
        assert_eq!(routed.subscribers.len(), 1);
        for subscriber in routed.subscribers.iter() {
            subscriber
                .sender
                .send(routed.event.clone())
                .expect("early subscriber should remain open");
        }
        assert_eq!(
            early
                .try_consume()
                .expect("early subscriber should receive")
                .0,
            7
        );
        assert!(late.try_consume().is_none());
    }

    /// The event is zero-sized, which routing must still deliver to every
    /// subscriber.
    #[test]
    fn routing_clones_event_once_per_extra_subscriber() {
        static CLONES: AtomicUsize = AtomicUsize::new(0);

        #[derive(Debug)]
        struct TrackedEvent;

        impl Clone for TrackedEvent {
            fn clone(&self) -> Self {
                CLONES.fetch_add(1, Ordering::Relaxed);
                Self
            }
        }

        impl Event for TrackedEvent {
            fn debug(&self) -> String {
                "tracked".into()
            }
        }

        let mgr = EventManager::new(WorkerPool::new("test"));
        let dispatcher = mgr.register::<TrackedEvent>();
        let mut first = mgr.subscribe::<TrackedEvent>();
        let mut second = mgr.subscribe::<TrackedEvent>();
        dispatcher.dispatch(TrackedEvent);
        wait_for(&mut first);
        wait_for(&mut second);
        // The last subscriber receives the original; consuming never clones.
        assert_eq!(CLONES.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn router_panic_closes_consumers() {
        #[derive(Debug)]
        struct PanicOnClone;

        impl Clone for PanicOnClone {
            fn clone(&self) -> Self {
                panic!("clone failed");
            }
        }

        impl Event for PanicOnClone {
            fn debug(&self) -> String {
                "panic-on-clone".into()
            }
        }

        let mgr = EventManager::new(WorkerPool::new("test"));
        let dispatcher = mgr.register::<PanicOnClone>();
        // Two subscribers force the router to clone, which panics.
        let consumers: [Consumer<PanicOnClone>; 2] = [mgr.subscribe(), mgr.subscribe()];
        dispatcher.dispatch(PanicOnClone);

        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let closed = consumers
                .into_iter()
                .all(|mut consumer| consumer.consume_blocking().is_none());
            done_tx
                .send(closed)
                .expect("test receiver should remain open");
        });
        // `mgr` is still alive, so closure can only come from the failed router.
        assert!(
            done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("consumers should close after the router panics")
        );
        drop(mgr);
    }
}
