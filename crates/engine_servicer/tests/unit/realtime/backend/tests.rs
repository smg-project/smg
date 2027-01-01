use std::time::Duration;

use super::RealtimeAudioCredits;
use crate::realtime::RealtimeDriverConfig;

#[tokio::test]
async fn default_audio_credits_records_aggregates_wakes_and_enforces_cap() {
    let expected_cap = RealtimeDriverConfig::default()
        .max_pending_commits
        .saturating_add(4);
    let credits = RealtimeAudioCredits::default();
    assert!(
        credits.record(1, 1024, 32),
        "default credits must record non-zero consumption"
    );
    assert_eq!(credits.max_entries, expected_cap);
    tokio::time::timeout(Duration::from_secs(1), credits.notified())
        .await
        .expect("record must wake notified waiter");

    // Repeated updates for the same generation aggregate without consuming another slot.
    assert!(credits.record(1, 512, 16));
    assert_eq!(credits.drain(), vec![(1, 1536, 48)]);
    assert!(credits.drain().is_empty());

    // Fill up to the default entry cap with distinct generations, then verify cap enforcement.
    for generation in 1..=expected_cap as u64 {
        assert!(
            credits.record(generation, 64, 2),
            "generation {generation} within cap {expected_cap}"
        );
    }
    assert!(
        !credits.record(expected_cap as u64 + 1, 64, 2),
        "generation past cap must return false"
    );
    // Existing generation still aggregates at cap, and zero-credit calls stay no-ops.
    assert!(credits.record(1, 32, 1));
    assert!(credits.record(expected_cap as u64 + 2, 0, 0));

    let drained = credits.drain();
    assert_eq!(drained.len(), expected_cap);
    assert_eq!(drained[0], (1, 96, 3));

    // Draining frees capacity for new generations.
    assert!(credits.record(expected_cap as u64 + 1, 128, 4));
    assert_eq!(credits.drain(), vec![(expected_cap as u64 + 1, 128, 4)]);
}

#[test]
fn new_clamps_zero_cap_to_one_and_preserves_explicit_caps() {
    let clamped = RealtimeAudioCredits::new(0);
    assert!(clamped.record(1, 64, 4));
    assert!(!clamped.record(2, 64, 4));
    assert_eq!(clamped.drain(), vec![(1, 64, 4)]);

    let bounded = RealtimeAudioCredits::new(2);
    assert!(bounded.record(1, 10, 1));
    assert!(bounded.record(2, 20, 2));
    assert!(!bounded.record(3, 30, 3));
    assert_eq!(bounded.drain(), vec![(1, 10, 1), (2, 20, 2)]);
}
