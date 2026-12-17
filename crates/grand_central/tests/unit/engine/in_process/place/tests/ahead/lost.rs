//! After an empty pass, a refused turn skips the pass while the process's published
//! word is unchanged and the skip count lasts. A state change on another list can
//! invalidate the cached miss. The whole decision still reads the list once per request.

use smg_worker::{
    health::circuit_breaker::CircuitBreakerConfig,
    identity::{basic::ConnectionMode, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    runtime::published_word,
    test_support::no_health_check,
    worker::WorkerType,
};

use super::*;
use crate::engine::records::PoolRecords;

fn none_ready(size: usize) -> (Arc<[Arc<dyn Worker>]>, PublishedList) {
    let list = pool(size);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    (list, members)
}

/// Requires a list with no sendable worker. Distinguishes an empty pass from no pass.
fn passed_over(engine: &'static InProcess, members: &PublishedList) -> bool {
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let (passed, placed) = passed_by(|| engine.place(&request));
    assert!(placed.is_err(), "no worker can be sent to");
    assert!(passed.iter().all(Vec::is_empty), "a pass keeps nobody");
    passed.is_some()
}

/// Other tests can change the process-wide word, so discard rounds that overlap a change.
fn while_the_word_stands<T>(mut round: impl FnMut() -> T) -> T {
    for _ in 0..100_000 {
        let word = published_word();
        let answer = round();
        if published_word() == word {
            return answer;
        }
    }
    panic!("the process's word of published states never stood still");
}

/// Like `while_the_word_stands`, but publish from an unrelated worker before each
/// round so the test list cannot have cached the new word.
fn under_a_new_word<T>(mut round: impl FnMut(u64) -> T) -> T {
    let other = pool(1);
    let mut overloaded = false;
    for _ in 0..100_000 {
        overloaded = !overloaded;
        assert!(other[0].set_overloaded(overloaded), "a state that moves");
        let word = published_word();
        let answer = round(word);
        if published_word() == word {
            return answer;
        }
    }
    panic!("the process's word of published states never stood still");
}

#[test]
fn a_list_that_kept_nobody_is_passed_over_once_while_its_word_stands() {
    for (name, size) in [("round_robin", 3), ("round_robin", 16), ("random", 16)] {
        let engine = hosted(preset(name));
        assert_eq!(first_under(engine), SingleFirst::Place, "{name}");
        let (_list, members) = none_ready(size);
        let first = passed_over(engine, &members);
        assert!(first, "{name}, {size} workers: the pass");
        // Prime the cache inside the round in case another test invalidated the first pass.
        let behind = while_the_word_stands(|| {
            passed_over(engine, &members);
            [passed_over(engine, &members), passed_over(engine, &members)]
        });
        assert_eq!(behind, [false, false], "{name}, {size} workers: no pass");
    }
}

#[test]
fn a_published_state_that_moves_ends_what_a_list_kept() {
    let engine = hosted(preset("round_robin"));
    let (_list, members) = none_ready(3);
    let other = pool(1);
    assert!(passed_over(engine, &members), "the list's first pick");
    for round in 0..4 {
        assert!(other[0].set_overloaded(round % 2 == 0), "round {round}");
        let passed = passed_over(engine, &members);
        assert!(passed, "round {round}: the pass, behind a word that moved");
    }
}

/// After `LOST_SKIPS` skips on one thread, rescan even workers that publish nothing.
/// Another empty pass resets the count. Concurrent picks may share a decrement.
#[test]
fn a_kept_word_serves_a_count_of_picks_and_then_the_list_is_read_again() {
    let skips = usize::try_from(PoolRecords::LOST_SKIPS).expect("a small count");
    let engine = hosted(preset("round_robin"));
    let (_list, members) = none_ready(2);
    let passes = under_a_new_word(|_| {
        let passes = (0..skips + 2).map(|_| passed_over(engine, &members));
        passes.collect::<Vec<bool>>()
    });
    let mut held = vec![false; skips + 2];
    held[0] = true;
    held[skips + 1] = true;
    assert_eq!(passes, held, "the pass, the count of picks, the pass");
}

/// Pickers like passthrough that check every worker on a miss need no separate pass.
/// They neither cache nor reuse an empty pass.
#[test]
fn a_rule_that_asks_every_worker_keeps_no_word() {
    let engine = hosted(preset("passthrough"));
    assert_eq!(first_under(engine), SingleFirst::Place);
    let (_list, members) = none_ready(4);
    let own = engine.members_of(members.lent());
    let records = own.records.get();
    let records = records.expect("a published list's records");
    for _ in 0..3 {
        assert!(!passed_over(engine, &members), "no pass");
        assert!(!records.lost_under(published_word()), "no word is kept");
    }
}

/// A breaker timeout can expire without a publication. The whole decision must read
/// the skipped worker, let the request through and publish the change.
#[test]
fn a_worker_whose_circuits_timeout_ran_out_is_placed_behind_a_pick_that_read_it_not() {
    const TIMEOUT: Duration = Duration::from_millis(40);
    let breaker = CircuitBreakerConfig {
        timeout_duration: TIMEOUT,
        ..CircuitBreakerConfig::default()
    };
    // Restore the cached miss after the timeout to simulate an unchanged word.
    // If another test invalidates it before the pick, discard that attempt.
    for attempt in 0..50 {
        let engine = hosted(preset("round_robin"));
        let down = ready_worker("http://worker-0:8000", MODEL);
        down.set_status(WorkerStatus::NotReady);
        let tripped = <BasicWorkerBuilder>::new("http://worker-1:8000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .circuit_breaker_config(breaker.clone())
            .build();
        tripped.set_status(WorkerStatus::Ready);
        let tripped: Arc<dyn Worker> = Arc::new(tripped);
        trip(&tripped);
        let list: Arc<[Arc<dyn Worker>]> = [down, tripped].into();
        let members = PublishedList::new(Arc::clone(&list));
        let lent = members.lent();
        assert!(passed_over(engine, &members), "attempt {attempt}");
        thread::sleep(TIMEOUT + Duration::from_millis(20));
        // The next turn lands on the worker that is not ready.
        let of_list = engine.members_of(lent);
        of_list.rotation.0.store(0, atomic::Ordering::Relaxed);
        let records = of_list.records.get();
        let records = records.expect("a published list's records");
        let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        let kept = published_word();
        records.lose(kept);
        let (passed, placement) = passed_by(|| engine.place(&request));
        if passed.is_some() {
            continue;
        }
        let placement = placement.expect("the circuit lets the request through");
        assert_eq!(
            place_in(&list, &placement),
            1,
            "the worker behind the circuit"
        );
        assert_ne!(published_word(), kept, "the read published the move");
        return;
    }
    panic!("no pick ran under the word its list kept");
}
