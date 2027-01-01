use tracing_test::traced_test;

use super::*;

fn wait_until_older_than(created_at: Instant) {
    while Instant::now() <= created_at {
        std::thread::yield_now();
    }
}

#[tokio::test]
#[traced_test]
async fn start_reaper_clamps_zero_interval_and_reaps_without_panicking() {
    let registry = Arc::new(RealtimeRegistry::new());
    let first = registry.register_session("s-zero-1".into(), "m".into(), "http://w".into());
    wait_until_older_than(first.created_at);

    let shutdown = registry.start_reaper(Duration::ZERO, Duration::ZERO, Duration::ZERO);

    tokio::time::timeout(Duration::from_secs(2), first.cancel_token.cancelled())
        .await
        .expect("reaper with Duration::ZERO must clamp and reap stale session");
    assert_eq!(registry.session_count(), 0);
    assert!(logs_contain("interval=1ms"));

    // Confirm subsequent clamped 1ms ticks keep running and reap new stale entries.
    let second = registry.register_session("s-zero-2".into(), "m".into(), "http://w".into());
    wait_until_older_than(second.created_at);
    tokio::time::timeout(Duration::from_secs(2), second.cancel_token.cancelled())
        .await
        .expect("reaper must keep ticking at the clamped 1ms interval");
    assert_eq!(registry.session_count(), 0);

    shutdown.cancel();
}

#[tokio::test]
#[traced_test]
async fn start_reaper_clamps_duration_max_and_reaps_without_panicking() {
    let registry = Arc::new(RealtimeRegistry::new());
    let first = registry.register_session("s-max-1".into(), "m".into(), "http://w".into());
    wait_until_older_than(first.created_at);

    let shutdown = registry.start_reaper(Duration::ZERO, Duration::ZERO, Duration::MAX);

    tokio::time::timeout(Duration::from_secs(2), first.cancel_token.cancelled())
        .await
        .expect("reaper with Duration::MAX must clamp and reap stale session");
    assert_eq!(registry.session_count(), 0);
    assert!(logs_contain("interval=31536000s"));

    shutdown.cancel();
}

#[tokio::test]
#[traced_test]
async fn start_reaper_preserves_normal_interval_and_stops_on_cancel() {
    let registry = Arc::new(RealtimeRegistry::new());
    let disconnected = registry.register_session("s-disc".into(), "m".into(), "http://w".into());
    registry.set_session_state("s-disc", ConnectionState::Disconnected);
    let connected = registry.register_session("s-conn".into(), "m".into(), "http://w".into());
    registry.set_session_state("s-conn", ConnectionState::Connected);
    wait_until_older_than(connected.created_at);

    let shutdown = registry.start_reaper(
        Duration::ZERO,
        Duration::from_secs(60),
        Duration::from_millis(20),
    );

    tokio::time::timeout(
        Duration::from_secs(2),
        disconnected.cancel_token.cancelled(),
    )
    .await
    .expect("disconnected session must be reaped");
    assert_eq!(registry.session_count(), 1);
    assert!(!connected.cancel_token.is_cancelled());
    assert!(logs_contain("interval=20ms"));

    let later = registry.register_session("s-disc-2".into(), "m".into(), "http://w".into());
    registry.set_session_state("s-disc-2", ConnectionState::Disconnected);
    wait_until_older_than(later.created_at);
    tokio::time::timeout(Duration::from_secs(2), later.cancel_token.cancelled())
        .await
        .expect("second reaper tick must reap new disconnected session");
    assert_eq!(registry.session_count(), 1);

    shutdown.cancel();
    tokio::time::timeout(Duration::from_secs(2), async {
        while !logs_contain("Realtime registry reaper shutting down") {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("reaper task must exit cleanly on cancellation");
}
