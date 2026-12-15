//! The I/O thread marks a lane ready or failed before updating the corresponding count.
//! On a failed open or a stream end, it must fail the lane before reporting the failure.
//! A panic in the host clock during reporting could otherwise leave the lane connecting
//! or open over a dead stream.
//!
//! Here a cold decision falls back without waiting for a connection. After failure, a
//! decision can trigger a retry only after the reconnect pause, regardless of breaker
//! settings. An explicit `Plugin::warm` during apply skips that pause.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_grand_central::plugins::{
    grpc::{Plugin, Runtime},
    shared::{BreakerSpec, OpenDecisions},
};

use crate::{
    decide, decide_pair, decide_short, facts, lead, load, made_again, pool, profile, runtime,
    single_engine, spec,
    support::{
        grpc_plugin::{eventually, Behaviour, TestPlugin, ALL},
        said::{lines, said},
    },
};

#[test]
fn a_stream_that_ends_is_counted_once_and_reopens_behind_a_decision_a_pause_later() {
    let served = TestPlugin::serve();
    served.behave(Behaviour::EndStream);
    let runtime = runtime();
    let plugin = load(&runtime, &served, "leaving");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    assert_eq!(
        lead(&decide(&engine, &candidates, 1)),
        Some(103),
        "the decision in flight falls back when its stream goes"
    );
    assert!(!plugin.is_warm());
    assert!(eventually(|| plugin.stats().failed_streams == 1));
    let stats = plugin.stats();
    assert_eq!(
        (stats.failed_streams, stats.missed, stats.cold),
        (1, 0, 0),
        "the stream's end, not a missed deadline"
    );

    served.behave(Behaviour::Honest);
    assert_eq!(lead(&decide(&engine, &candidates, 2)), Some(103));
    assert_eq!(plugin.stats().cold, 1);
    assert!(
        eventually(|| {
            decide(&engine, &candidates, 2);
            plugin.is_warm()
        }),
        "reopened behind a decision"
    );
    let before = plugin.stats();
    assert_eq!(lead(&decide(&engine, &candidates, 3)), Some(103));
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.answered - before.answered,
            stats.connects,
            stats.failed_streams
        ),
        (1, 2, 1)
    );
    assert_eq!(served.seen().hellos.len(), 2);
}

#[test]
fn a_stream_that_ends_under_a_clock_that_panics_still_reopens() {
    let served = TestPlugin::serve();
    let armed = Arc::new(AtomicBool::new(false));
    let told = Arc::clone(&armed);
    let deciding = std::thread::current().id();
    let runtime = Runtime::with_clock(&OpenDecisions::new(), move || {
        assert!(
            std::thread::current().id() == deciding || !told.swap(false, Ordering::Relaxed),
            "the runtime's clock panics on the I/O thread"
        );
        1_000_000
    })
    .expect("a runtime");
    let plugin = load(&runtime, &served, "ends-under-a-panic");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    assert_eq!(lead(&decide(&engine, &candidates, 1)), Some(103));
    assert_eq!(plugin.stats().answered, 1);
    served.behave(Behaviour::EndStream);
    armed.store(true, Ordering::Relaxed);
    assert_eq!(lead(&decide_short(&engine, &candidates, 2)), Some(103));
    // The short decision may time out before the plugin takes the frame. Wait until
    // it reads the behaviour for that frame before switching back.
    assert!(
        eventually(|| served.frames() == 2),
        "the plugin took the frame it ends its stream at"
    );
    served.behave(Behaviour::Honest);
    assert!(
        eventually(|| {
            decide(&engine, &candidates, 3);
            plugin.stats().connects == 2
        }),
        "the lane was left open over a dead stream: {:?}",
        plugin.stats()
    );
    let before = plugin.stats().answered;
    assert_eq!(lead(&decide(&engine, &candidates, 4)), Some(103));
    assert_eq!(
        plugin.stats().answered - before,
        1,
        "the reopened stream answers"
    );
}

#[test]
fn a_refused_socket_under_a_cool_down_of_zero_is_asked_once_a_pause() {
    let mut served = TestPlugin::serve();
    let runtime = runtime();
    let mut spec = spec(&served, "refused");
    spec.breaker = BreakerSpec::default();
    spec.breaker.cooldown_micros = 0;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    assert_eq!(lead(&decide(&engine, &candidates, 1)), Some(103));
    served.stop();
    assert!(
        eventually(|| plugin.stats().failed_streams == 1),
        "the stream went with the server"
    );
    let started = Instant::now();
    let mut decisions = 0_u64;
    while started.elapsed() < Duration::from_millis(300) {
        assert_eq!(lead(&decide(&engine, &candidates, 2)), Some(103));
        decisions += 1;
    }
    let asked = plugin.stats().failed_streams - 1;
    assert!(
        decisions > 100,
        "a failed lane's decisions fall back at once"
    );
    assert!(
        asked <= 6,
        "{asked} streams asked for by {decisions} decisions in 300 ms"
    );
}

/// The stream failure counts on the breaker independently of a decision.
#[test]
fn a_stream_that_ends_counts_on_the_breaker() {
    let served = TestPlugin::serve();
    served.behave(Behaviour::EndStream);
    let runtime = runtime();
    let mut spec = spec(&served, "leaving-once");
    spec.breaker = BreakerSpec::default();
    spec.breaker.failures = 1;
    spec.breaker.window_micros = 60_000_000;
    spec.breaker.cooldown_micros = 60_000_000;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    assert_eq!(lead(&decide(&engine, &candidates, 1)), Some(103));
    assert!(
        eventually(|| plugin.stats().breaker_opens == 1),
        "the stream's end reached the breaker: {:?}",
        plugin.stats()
    );
    assert_eq!(lead(&decide(&engine, &candidates, 2)), Some(103));
    assert_eq!(plugin.stats().bypassed, 1);
}

/// After one plugin loses both streams together, a failed retry after the pause counts again.
#[test]
fn streams_that_end_together_are_one_failure_on_the_breaker() {
    let mut served = TestPlugin::serve();
    let runtime = runtime();
    let mut spec = spec(&served, "gone-once");
    spec.breaker = BreakerSpec::default();
    spec.breaker.failures = 2;
    spec.breaker.window_micros = 60_000_000;
    spec.breaker.cooldown_micros = 60_000_000;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    std::thread::scope(|scope| {
        let warmed = scope.spawn(|| plugin.warm()).join();
        assert!(matches!(warmed, Ok(Ok(()))), "the second thread's stream");
    });
    assert!(
        eventually(|| plugin.stats().connects == 2),
        "{:?}",
        plugin.stats()
    );
    served.stop();
    assert!(
        eventually(|| plugin.stats().failed_streams == 2),
        "both streams ended: {:?}",
        plugin.stats()
    );
    assert_eq!(
        plugin.stats().breaker_opens,
        0,
        "one outage is one failure: {:?}",
        plugin.stats()
    );
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    assert!(
        eventually(|| {
            decide(&engine, &candidates, 1);
            plugin.stats().breaker_opens == 1
        }),
        "a failed open a pause later is the second failure: {:?}",
        plugin.stats()
    );
}

#[test]
fn the_applys_ask_does_not_wait_the_pause() {
    let mut first = TestPlugin::serve();
    let second = TestPlugin::serve();
    let runtime = runtime();
    let plugin = load(&runtime, &first, "warmed-again");
    let path = first.socket.clone();
    first.stop();
    std::fs::rename(&second.socket, &path).expect("the second server takes the first's path");
    assert!(
        eventually(|| plugin.stats().failed_streams == 1),
        "{:?}",
        plugin.stats()
    );
    let warmed = plugin.warm();
    assert!(
        warmed.is_ok(),
        "the ask inside the pause was refused: {warmed:?}"
    );
    assert!(
        eventually(|| plugin.stats().connects == 2),
        "{:?}",
        plugin.stats()
    );
}

/// If the byte limit falls inside a three-byte character, the logged prefix must back up.
#[test]
fn a_streams_status_is_cut_in_the_hosts_line() {
    said();
    let served = TestPlugin::serve();
    served.script(|s| {
        s.behaviour = Behaviour::EndStream;
        s.end_status = "\u{20ac}".repeat(1_000);
    });
    let runtime = runtime();
    let plugin = load(&runtime, &served, "wordy-status");
    let engine = single_engine(profile(&plugin, ALL));
    assert_eq!(lead(&decide(&engine, &pool(4), 1)), Some(103));
    assert!(
        eventually(|| !lines("wordy-status", "a plugin stream failed").is_empty()),
        "no line of the stream: {:?}",
        plugin.stats()
    );
    let line = lines("wordy-status", "a plugin stream failed").remove(0);
    let words = line.matches('\u{20ac}').count();
    assert!(
        (20..=85).contains(&words),
        "the line carries {words} of the plugin's characters"
    );
}

#[test]
fn an_open_that_fails_under_a_clock_that_panics_is_asked_for_again() {
    let kept = said();
    let mut served = TestPlugin::serve();
    let armed = Arc::new(AtomicBool::new(false));
    let told = Arc::clone(&armed);
    let deciding = std::thread::current().id();
    let runtime = Runtime::with_clock(&OpenDecisions::new(), move || {
        assert!(
            std::thread::current().id() == deciding || !told.swap(false, Ordering::Relaxed),
            "the clock panics where a failed open is told"
        );
        1_000_000
    })
    .expect("a runtime");
    let plugin = load(&runtime, &served, "opens-under-a-panic");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    assert_eq!(lead(&decide(&engine, &candidates, 1)), Some(103));
    served.stop();
    assert!(eventually(|| plugin.stats().failed_streams == 1));
    armed.store(true, Ordering::Relaxed);
    assert!(
        eventually(|| {
            decide(&engine, &candidates, 2);
            !armed.load(Ordering::Relaxed)
        }),
        "no failed open was told: {:?}",
        plugin.stats()
    );
    assert!(
        eventually(|| {
            kept.lock().expect("the kept lines").iter().any(|line| {
                line.contains("task panicked") && line.contains("a failed open is told")
            })
        }),
        "the host said nothing of the task that panicked"
    );
    let before = plugin.stats().failed_streams;
    assert!(
        eventually(|| {
            decide(&engine, &candidates, 3);
            plugin.stats().failed_streams > before
        }),
        "the lane was left connecting over a failed open: {:?}",
        plugin.stats()
    );
}

/// The I/O thread allows one connect frame for the hello ack.
#[test]
fn a_hello_never_acked_fails_a_cold_threads_stream_at_the_connect_frame() {
    let runtime = runtime();
    // Loading also waits for a hello ack. Retry with a fresh server so a delayed
    // hello from a failed load cannot enter the count.
    let until = Instant::now() + Duration::from_secs(60);
    let (served, plugin) = loop {
        let served = TestPlugin::serve();
        let mut spec = spec(&served, "mute-hello");
        spec.connect_micros = 100_000;
        match Plugin::load(&runtime, spec) {
            Ok(plugin) => break (served, plugin),
            Err(why) => {
                assert!(Instant::now() < until, "the plugin loads: {why:?}");
                made_again(
                    "a mute hello's load",
                    "the load's own hello was acked past the connect frame",
                );
            }
        }
    };
    served.script(|s| s.hello_delay = Duration::from_secs(30));
    let engine = single_engine(profile(&plugin, ALL));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            // The first decision falls back while the I/O thread tries to open this stream.
            assert_eq!(lead(&decide(&engine, &pool(4), 1)), Some(103));
            assert!(
                eventually(|| plugin.stats().failed_streams == 1),
                "the wait for the ack ended: {:?}",
                plugin.stats()
            );
            assert!(
                eventually(|| {
                    decide(&engine, &pool(4), 2);
                    served.seen().hellos.len() >= 3
                }),
                "the failed stream is asked for again"
            );
        });
    });
}

/// Only one frame was in flight at failure. The pair needs two slots at once after reopening.
#[test]
fn a_place_free_when_its_stream_went_serves_the_reopened_stream() {
    let served = TestPlugin::serve();
    served.behave(Behaviour::EndStream);
    let runtime = runtime();
    let plugin = load(&runtime, &served, "leaving-a-free-place");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    assert_eq!(lead(&decide(&engine, &candidates, 1)), Some(103));
    assert!(
        eventually(|| plugin.stats().failed_streams == 1),
        "the stream went"
    );
    served.behave(Behaviour::Honest);
    assert!(
        eventually(|| {
            decide(&engine, &candidates, 2);
            plugin.is_warm()
        }),
        "reopened behind a decision"
    );
    drop(engine);
    let before = plugin.stats();
    assert!(decide_pair(&plugin, &facts(9)).pick().is_some());
    let stats = plugin.stats();
    assert_eq!(
        (stats.answered - before.answered, stats.failed_streams),
        (2, 1),
        "both frames of the pair were answered on the reopened stream: {stats:?}"
    );
}

#[test]
fn a_thread_whose_stream_is_cold_takes_its_fallbacks_at_once() {
    let served = TestPlugin::serve();
    let runtime = runtime();
    let plugin = load(&runtime, &served, "per-thread");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                assert!(!plugin.is_warm(), "this thread has no stream yet");
                assert_eq!(lead(&decide(&engine, &candidates, 1)), Some(103));
                assert_eq!(
                    plugin.stats().cold,
                    1,
                    "no frame and no wait: the stream opens behind"
                );
                assert_eq!(served.frames(), 0);
                assert!(eventually(|| plugin.is_warm()));
                assert_eq!(lead(&decide(&engine, &candidates, 2)), Some(103));
                assert_eq!(plugin.stats().answered, 1);
            })
            .join()
            .expect("the deciding thread");
    });
    assert_eq!(plugin.stats().connects, 2, "one stream per deciding thread");
}

#[test]
fn a_dropped_plugin_ends_its_streams() {
    let served = TestPlugin::serve();
    let runtime = runtime();
    let plugin = load(&runtime, &served, "leaving");
    let engine = single_engine(profile(&plugin, ALL));
    assert_eq!(lead(&decide(&engine, &pool(4), 1)), Some(103));
    assert!(
        eventually(|| served.seen().observe_hellos.len() == 1),
        "the observe stream opened behind the first decide stream"
    );
    drop(engine);
    drop(plugin);
    assert!(
        eventually(|| served.seen().ended_streams == 1),
        "the decide stream ended with the plugin"
    );
    assert!(
        eventually(|| served.seen().acked_observes == 1),
        "the observe stream ended and took its ack"
    );
}
