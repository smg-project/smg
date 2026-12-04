//! The cases of a list whose pass kept nobody of a pick asked ahead of a
//! whole decision ([`Loaded::pick_ahead`]): the list keeps the process's
//! word of published states, and while that word stands a pick whose turn
//! finds its worker refused runs no pass. That the pass runs again behind
//! a published state that moved and when the kept word's count is spent,
//! that a rule which asks every worker keeps no word, and that a worker
//! whose circuit's timeout ran out is placed by the decision behind a pick
//! that did not read it.

use smg_worker::{
    health::circuit_breaker::CircuitBreakerConfig,
    identity::{basic::ConnectionMode, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    runtime::published_word,
    test_support::no_health_check,
    worker::WorkerType,
};

use super::*;
use crate::engine::{in_process::PASS_READS, records::PoolRecords};

/// A list of `size` workers none of which is ready, as a host publishes it.
fn none_ready(size: usize) -> (Arc<[Arc<dyn Worker>]>, PublishedList) {
    let list = pool(size);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    (list, members)
}

/// One plain request placed by the call over `members`, a list no worker
/// of which can be sent to: how many workers a pass read for it
/// ([`PASS_READS`]). The request is answered no place.
fn pass_reads(engine: &'static InProcess, members: &PublishedList) -> u32 {
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    PASS_READS.with(|reads| reads.set(0));
    assert!(engine.place(&request).is_err(), "no worker can be sent to");
    PASS_READS.with(Cell::get)
}

/// What `round` answers once no worker of the process published a state
/// while it ran: another case's worker moves the process's word at any
/// instant, and a round it moved under is run again.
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

/// What `round` answers under a word of published states that no list
/// kept: a worker of no list publishes a state first, `round` is handed
/// the word that leaves, and a round the word moved under is run again.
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

/// A list's first pick ahead that finds its turn's worker refused passes
/// over the list, each worker read once, and keeps nobody. Behind it, while
/// no published state of the process moves, a pick over that list runs no
/// pass: the whole decision behind it reads the list, once a request. Under
/// the rotation and under the picker that draws, over 3 and 16 workers.
#[test]
fn a_list_that_kept_nobody_is_passed_over_once_while_its_word_stands() {
    for (name, size) in [("round_robin", 3), ("round_robin", 16), ("random", 16)] {
        let engine = hosted(preset(name));
        assert_eq!(first_under(engine), SingleFirst::Place, "{name}");
        let (_list, members) = none_ready(size);
        let first = pass_reads(engine, &members);
        assert_eq!(first, size as u32, "{name}, {size} workers: the pass");
        // The round's own first pick keeps the word it runs under, where
        // another case moved the word the list kept.
        let behind = while_the_word_stands(|| {
            pass_reads(engine, &members);
            [pass_reads(engine, &members), pass_reads(engine, &members)]
        });
        assert_eq!(behind, [0, 0], "{name}, {size} workers: no pass");
    }
}

/// A published state that moves ends what a list kept: the next pick over
/// the list passes over it again, and keeps the new word. The state is
/// another list's worker's: the word is the process's.
#[test]
fn a_published_state_that_moves_ends_what_a_list_kept() {
    let engine = hosted(preset("round_robin"));
    let (_list, members) = none_ready(3);
    let other = pool(1);
    assert_eq!(pass_reads(engine, &members), 3, "the list's first pick");
    for round in 0..4 {
        assert!(other[0].set_overloaded(round % 2 == 0), "round {round}");
        let reads = pass_reads(engine, &members);
        assert_eq!(
            reads, 3,
            "round {round}: the pass, behind a word that moved"
        );
    }
}

/// A kept word serves a count of picks and no more: the pick that keeps
/// nobody passes over the list, [`PoolRecords::LOST_SKIPS`] picks behind it
/// run no pass, and the next passes over the list again and keeps the word
/// with a full count. So a worker that publishes no state, whose read
/// could pass under a word that never moved, is read again within that
/// many requests of one thread. Picks of more threads at the same moment
/// may take one of the count between them
/// ([`PoolRecords::lost_under`]), so it can serve more of them.
#[test]
fn a_kept_word_serves_a_count_of_picks_and_then_the_list_is_read_again() {
    let skips = usize::try_from(PoolRecords::LOST_SKIPS).expect("a small count");
    let engine = hosted(preset("round_robin"));
    let (_list, members) = none_ready(2);
    // The list keeps nothing under the word the round runs under.
    let reads = under_a_new_word(|_| {
        let reads = (0..skips + 2).map(|_| pass_reads(engine, &members));
        reads.collect::<Vec<u32>>()
    });
    let mut held = vec![0; skips + 2];
    held[0] = 2;
    held[skips + 1] = 2;
    assert_eq!(reads, held, "the pass, the count of picks, the pass");
}

/// A rule that asks every worker itself runs no pass, and its list keeps
/// no word: the rule's own pick read every worker, and the pick behind it
/// reads them again, as before. So no pick of such a rule is answered by
/// what a list kept.
#[test]
fn a_rule_that_asks_every_worker_keeps_no_word() {
    let engine = hosted(preset("passthrough"));
    assert_eq!(first_under(engine), SingleFirst::Place);
    let (_list, members) = none_ready(4);
    let records = engine.members_of(members.lent()).records.get();
    let records = records.expect("a published list's records");
    for _ in 0..3 {
        assert_eq!(pass_reads(engine, &members), 0, "no pass");
        // A list that kept nothing answers no under every word.
        assert!(!records.lost_under(published_word()), "no word is kept");
    }
}

/// The one way a pick that reads no worker could turn a place into no
/// place, held: a worker whose circuit is open, and whose timeout ran out
/// while the list's kept word stood. No published state moved, so the pick
/// behind a refused turn reads no other worker and runs no pass. The whole
/// decision behind it reads every worker, and its read of that worker lets
/// the circuit through and publishes the move: the request is placed on
/// it, and the process's word has moved.
///
/// The timeout is long beside the pace at which the other cases' workers
/// move the process's word. So behind the timeout the case keeps the
/// list's answer again, under the word that stands at the pick: what the
/// list holds where no worker of the process published a state meanwhile.
#[test]
fn a_worker_whose_circuits_timeout_ran_out_is_placed_behind_a_pick_that_read_it_not() {
    const TIMEOUT: Duration = Duration::from_millis(40);
    let breaker = CircuitBreakerConfig {
        timeout_duration: TIMEOUT,
        ..CircuitBreakerConfig::default()
    };
    // Another case's worker may still move the word between the keeping
    // and the pick's own read of it. Such a pick runs its pass and says
    // nothing here: the next attempt is made over a list of its own.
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
        // The list's first pick passes over both workers and keeps nobody.
        assert_eq!(pass_reads(engine, &members), 2, "attempt {attempt}");
        thread::sleep(TIMEOUT + Duration::from_millis(20));
        // The next turn lands on the worker that is not ready.
        let of_list = engine.members_of(lent);
        of_list.rotation.0.store(0, atomic::Ordering::Relaxed);
        let records = of_list.records.get();
        let records = records.expect("a published list's records");
        let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        PASS_READS.with(|reads| reads.set(0));
        let kept = published_word();
        records.lose(kept);
        let placement = engine.place(&request);
        if PASS_READS.with(Cell::get) != 0 {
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
