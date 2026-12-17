use std::time::Duration;

use super::*;
use crate::runtime::{published_word, PublishedRouting};

#[test]
fn published_routing_tracks_overload_unavailability_and_breaker_moves() {
    let worker = BasicWorkerBuilder::new("http://worker:8000")
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::ZERO,
            ..CircuitBreakerConfig::default()
        })
        .build();
    let rt = worker.runtime_state().expect("basic worker runtime");

    assert_eq!(rt.published_routing(), PublishedRouting::Other);

    let moves = |write: &dyn Fn(), expected: PublishedRouting| {
        let before = published_word();
        write();
        assert!(published_word() > before, "expected published_word to move");
        assert_eq!(rt.published_routing(), expected);
    };

    moves(
        &|| worker.set_status(WorkerStatus::Ready),
        PublishedRouting::Available,
    );
    moves(
        &|| worker.set_status(WorkerStatus::Pending),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| worker.set_status(WorkerStatus::NotReady),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| worker.set_status(WorkerStatus::Failed),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| worker.set_status(WorkerStatus::Draining),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| worker.set_status(WorkerStatus::Ready),
        PublishedRouting::Available,
    );
    moves(
        &|| assert!(worker.set_overloaded(true)),
        PublishedRouting::Overloaded,
    );
    // Tripping the breaker while overloaded must move published_word and leave Overloaded.
    moves(
        &|| worker.record_circuit_breaker_outcome(false),
        PublishedRouting::Unavailable,
    );
    // Timeout read moves the breaker to half-open, bumps published_word and restores Overloaded.
    moves(
        &|| assert!(worker.routing_state().can_execute),
        PublishedRouting::Overloaded,
    );
    moves(
        &|| assert!(worker.set_overloaded(false)),
        PublishedRouting::Available,
    );
    moves(
        &|| assert!(worker.set_stall(Some(StallReason::Unreachable))),
        PublishedRouting::Other,
    );
    moves(
        &|| assert!(worker.set_overloaded(true)),
        PublishedRouting::Overloaded,
    );
    moves(
        &|| assert!(worker.set_overloaded(false)),
        PublishedRouting::Other,
    );
    moves(
        &|| assert!(worker.set_stall(None)),
        PublishedRouting::Available,
    );
    moves(
        &|| worker.record_circuit_breaker_outcome(false),
        PublishedRouting::Other,
    );
    moves(
        &|| assert!(worker.routing_state().can_execute),
        PublishedRouting::Available,
    );
    worker.abort_background_tasks();
    moves(
        &|| assert!(worker.set_overloaded(true)),
        PublishedRouting::Other,
    );
}
