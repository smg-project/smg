use std::{
    sync::{atomic::AtomicUsize, mpsc},
    thread,
    time::{Duration, Instant},
};

use super::*;
#[cfg(feature = "controller")]
use crate::service::elector::{ElectionSettings, Elector, TickOutcome};
use crate::{
    service::replication::tests::ascends,
    store::{pairing::PairingDescriptor, Registrant, WorkerFacts},
};

impl Log {
    pub(in crate::service) fn held(&self) -> impl Sized + '_ {
        self.ring.lock()
    }
}

const TERM: u32 = u32::MAX;
const MEMBER: u32 = 1_000_000;
const GENERATION: u32 = 2_000_000;

fn status(log: &Log, epoch: u32) {
    assert!(drains(log, None, None, epoch));
}

fn status_at(log: &Log, at: Position, epoch: u32) {
    assert!(drains(log, Some(at), None, epoch));
}

fn drains(log: &Log, at: Option<Position>, term: Option<u64>, epoch: u32) -> bool {
    let id = WorkerId(u64::from(epoch));
    let (from, to) = (WorkerStatus::Ready, WorkerStatus::Draining);
    log.status(
        at,
        term,
        u64::from(epoch),
        id,
        from,
        to,
        false,
        Arc::default(),
    )
}

fn member(log: &Log, epoch: u32) {
    assert!(log.member(None, None, u64::from(epoch), relabel(epoch), None, None));
}

fn member_at(log: &Log, at: Position, epoch: u32) {
    let change = relabel(epoch);
    assert!(log.member(Some(at), None, u64::from(epoch), change, None, None));
}

fn relabel(epoch: u32) -> MembershipChange {
    MembershipChange::Relabelled {
        id: WorkerId(u64::from(epoch)),
    }
}

fn marks(entries: &[Entry]) -> Vec<u32> {
    entries
        .iter()
        .map(|entry| match &entry.event {
            Event::Status { epoch, .. } => u32::try_from(*epoch).expect("a test's epoch"),
            Event::Member { epoch, .. } => MEMBER + u32::try_from(*epoch).expect("a test's epoch"),
            Event::Term => TERM,
            Event::Generation { generation } => {
                GENERATION + u32::try_from(*generation).expect("a test's generation")
            }
            Event::RateLimits { limit, .. } => 3_000_000 + u32::try_from(*limit).expect("a limit"),
        })
        .collect()
}

fn places(entries: &[Entry]) -> Vec<Position> {
    entries.iter().map(|entry| entry.at).collect()
}

fn at(seq: u64, term: u64) -> Position {
    Position { seq, term }
}

fn all(log: &Log) -> Vec<Entry> {
    all_after(log, Position::default())
}

fn all_after(log: &Log, after: Position) -> Vec<Entry> {
    let mut entries: Vec<Entry> = Vec::new();
    let mut out = Vec::new();
    loop {
        let from = entries.last().map_or(after, |entry| entry.at);
        if log.read(from, 3, &mut out) != Ok(()) || out.is_empty() {
            return entries;
        }
        ascends(from, &out);
        entries.append(&mut out);
        assert!(
            entries.len() <= log.watched,
            "a walk of more than the ring holds"
        );
    }
}

fn apply(log: &Log, at: Position, mark: u32) {
    let adopting = log.adopt(at).expect("the next position");
    status_at(log, at, mark);
    assert!(adopting.landed());
}

fn applies(follower: &Log, led: &[Entry]) {
    for entry in led {
        let adopting = follower.adopt(entry.at).expect("the next position");
        assert!(!adopting.landed());
        match &entry.event {
            Event::Term => follower.term_followed(entry.at),
            Event::Generation { generation } => {
                follower.generation(Some(entry.at), *generation);
            }
            Event::RateLimits { generation, limit } => {
                assert!(adopting.rate_limits(*generation, *limit, || true));
            }
            Event::Member {
                epoch,
                change,
                row,
                left,
            } => assert!(follower.member(
                Some(entry.at),
                None,
                *epoch,
                *change,
                row.as_deref(),
                left.as_deref(),
            )),
            Event::Status {
                epoch,
                id,
                from,
                to,
                overloaded,
                models,
            } => {
                let models = Arc::clone(models);
                assert!(follower.status(
                    Some(entry.at),
                    None,
                    *epoch,
                    *id,
                    *from,
                    *to,
                    *overloaded,
                    models
                ));
            }
        }
        assert!(adopting.landed());
    }
}

fn counted(log: Log) -> (Log, Arc<AtomicUsize>) {
    let told = Arc::new(AtomicUsize::new(0));
    let log = {
        let told = Arc::clone(&told);
        log.on_watched(move || {
            told.fetch_add(1, Ordering::Relaxed);
        })
    };
    (log, told)
}

#[test]
fn a_slot_is_at_most_120_bytes_and_a_membership_row_stands_apart() {
    // The log's byte bound is told from these sizes: a ring's slots, and apart from its slot a
    // membership event's rows (two for a replacement).
    assert!(size_of::<Entry>() <= 120);
    assert!(size_of::<WorkerRow>() <= 376);
    assert!(size_of::<crate::store::ProviderKey>() + 2 * size_of::<usize>() <= 64);
    assert!(size_of::<PairingDescriptor>() <= 192);
}

#[test]
fn one_count_of_positions_runs_through_the_log_and_a_term_starts_with_its_own() {
    let log = Log::new(16);
    assert_eq!(log.head(), Position::default());
    assert_eq!(log.floor(), Position::default());
    status(&log, 10);
    log.term_rose(3);
    assert_eq!(
        log.head(),
        at(2, 3),
        "the take is the term's first position"
    );
    status(&log, 11);
    member(&log, 1);
    status(&log, 12);
    assert_eq!(log.head(), at(5, 3));
    let mut out = Vec::new();
    assert_eq!(log.read(at(0, 0), 8, &mut out), Ok(()));
    assert_eq!(
        places(&out),
        [at(1, 0)],
        "a batch stops where the term changes"
    );
    assert_eq!(log.read(at(1, 0), 8, &mut out), Ok(()));
    assert_eq!(places(&out), [at(2, 3), at(3, 3), at(4, 3), at(5, 3)]);
    assert_eq!(
        marks(&out),
        [TERM, 11, MEMBER + 1, 12],
        "the writes in the log's order"
    );
}

#[cfg(feature = "controller")]
#[test]
fn a_former_leader_can_finish_only_its_own_old_term() {
    let log = Log::new(16);
    log.term_rose(3);
    log.restart(at(5, 4)).expect("the successor");
    for (led, allowed) in [(2, false), (3, true), (4, false)] {
        let mut called = false;
        let finished = log.finish_before_take(led, || {
            called = true;
            assert!(
                log.ring.try_lock().is_some(),
                "no journal lock during cleanup"
            );
            assert!(log.promotion.try_write().is_none(), "no intervening take");
            true
        });
        assert_eq!((called, finished), (allowed, allowed));
    }
    log.term_rose(5);
    assert!(!log.finish_before_take(3, || panic!("the new term has its own leases")));
}

#[cfg(feature = "controller")]
#[test]
fn a_retired_lead_permits_finish_before_take_while_an_active_lead_refuses_it() {
    let log = Log::new(16);
    log.term_rose(3);
    assert!(!log.retired_lead(3));
    assert!(!log.finish_before_take(3, || panic!("active lead must not finish")));

    assert!(!log.retire_lead(3, || false));
    assert!(!log.retired_lead(3));
    assert!(!log.finish_before_take(3, || panic!("unclosed fence must not retire")));

    assert!(log.retire_lead(3, || true));
    assert!(log.retired_lead(3));
    assert!(!log.retire_lead(3, || true));
    let mut ran = false;
    assert!(log.finish_before_take(3, || {
        ran = true;
        true
    }));
    assert!(ran);

    log.term_rose(4);
    assert!(!log.retired_lead(4));
    assert!(!log.finish_before_take(3, || panic!("promoted term changed led")));
    assert!(!log.finish_before_take(4, || panic!("new active lead must not finish")));
}

#[test]
fn a_term_never_falls_and_only_a_rise_takes_a_position() {
    let log = Log::new(16);
    log.term_rose(5);
    log.term_rose(2);
    log.term_rose(5);
    assert_eq!(log.term(), 5);
    assert_eq!(log.head(), at(1, 5), "one rise, one position");
    status(&log, 1);
    assert_eq!(log.head(), at(2, 5));
}

#[test]
fn a_reader_continues_only_from_a_place_the_log_has_under_its_term() {
    let unled = Log::new(8);
    status(&unled, 1);
    assert_eq!(unled.head(), at(1, 0));
    assert!(!unled.holds(at(1, 0)), "had, but under no term");
    assert!(unled.holds(at(0, 0)));
    let mut out = Vec::new();
    assert_eq!(unled.read(at(1, 0), 4, &mut out), Ok(()));

    let log = Log::new(4);
    assert!(log.holds(at(0, 0)), "an empty log is joined at its start");
    assert!(!log.holds(at(1, 1)), "past the head of an empty log");
    log.term_rose(2);
    status(&log, 1);
    status(&log, 2);
    log.term_rose(3);
    assert_eq!(places(&all(&log)), [at(1, 2), at(2, 2), at(3, 2), at(4, 3)]);
    assert!(log.holds(at(0, 0)), "no first write left the ring");
    assert!(log.holds(at(3, 2)), "a status write's place");
    assert!(log.holds(at(4, 3)), "a term's first place");
    assert!(!log.holds(at(3, 3)), "had under another term");
    assert!(!log.holds(at(4, 2)), "had under another term");
    assert!(!log.holds(at(5, 3)), "past the head");
    assert!(!log.holds(at(3, 0)), "a position that names no term");
    assert!(!log.holds(at(0, 2)), "a term with no position");
    for epoch in 1..=3 {
        member(&log, epoch);
    }
    assert_eq!(log.floor(), at(3, 2));
    assert!(!log.holds(at(0, 0)), "the first write left the ring");
    assert!(log.holds(at(3, 2)), "the place before the oldest retained");
    assert!(!log.holds(at(3, 3)), "that place under another term");
    member(&log, 4);
    assert_eq!(log.floor(), at(4, 3));
    assert!(!log.holds(at(3, 2)), "behind the ring");
    assert!(log.holds(at(4, 3)));
}

#[test]
fn a_read_is_bounded_and_a_reader_at_the_head_reads_nothing() {
    let log = Log::new(20);
    for mark in 0..10 {
        status(&log, mark);
    }
    let mut out = Vec::new();
    assert_eq!(log.read(at(0, 0), 4, &mut out), Ok(()));
    assert_eq!(marks(&out), [0, 1, 2, 3]);
    assert_eq!(log.read(at(4, 0), 100, &mut out), Ok(()));
    assert_eq!(marks(&out), [4, 5, 6, 7, 8, 9]);
    assert_eq!(log.read(at(10, 0), 4, &mut out), Ok(()));
    assert!(out.is_empty(), "the reader is at the head");
    assert_eq!(
        log.read(at(11, 0), 4, &mut out),
        Err(LogPositionLost),
        "past the head"
    );
    assert_eq!(
        log.read(at(4, 1), 4, &mut out),
        Err(LogPositionLost),
        "a place the log has under another term"
    );
    assert_eq!(log.read(at(4, 0), 0, &mut out), Ok(()));
    assert!(out.is_empty(), "a read of nothing says the place stands");
    let log = Log::new(2 * Log::BATCH);
    for mark in 0..300 {
        status(&log, mark);
    }
    assert_eq!(log.read(at(0, 0), usize::MAX, &mut out), Ok(()));
    assert_eq!(out.len(), Log::BATCH);
}

#[test]
fn a_ring_keeps_its_last_writes_and_a_reader_behind_it_is_lost() {
    let log = Log::new(4);
    for mark in 0..10 {
        status(&log, mark);
    }
    assert_eq!(log.head(), at(10, 0));
    assert_eq!(log.floor(), at(6, 0));
    let mut out = vec![Entry {
        at: at(99, 99),
        event: Event::Term,
    }];
    assert_eq!(log.read(at(5, 0), 8, &mut out), Err(LogPositionLost));
    assert!(
        out.is_empty(),
        "a lost read leaves nothing of an earlier one"
    );
    assert_eq!(log.read(at(6, 0), 8, &mut out), Ok(()));
    assert_eq!(marks(&out), [6, 7, 8, 9]);
    assert_eq!(out.first().map(|entry| entry.at), Some(at(7, 0)));
    // A log asked for no slot keeps one.
    let log = Log::new(0);
    member(&log, 1);
    member(&log, 2);
    assert_eq!(log.floor(), at(1, 0));
    assert_eq!(marks(&all_after(&log, at(1, 0))), [MEMBER + 2]);
}

#[test]
fn writers_on_many_threads_leave_dense_positions_under_rising_terms() {
    const WRITERS: u32 = 4;
    const EACH: u32 = 500;
    const TERMS: u32 = EACH / 50;
    let log = Arc::new(Log::new((WRITERS * EACH + TERMS) as usize));
    thread::scope(|scope| {
        for writer in 0..WRITERS {
            let log = Arc::clone(&log);
            scope.spawn(move || {
                for write in 0..EACH {
                    if write % 50 == 0 {
                        log.term_rose(u64::from(write / 50 + 1));
                    }
                    if write % 100 == 7 {
                        member(&log, writer * EACH + write);
                    } else {
                        status(&log, writer * EACH + write);
                    }
                }
            });
        }
    });
    let total = u64::from(WRITERS * EACH + TERMS);
    assert_eq!(log.head().seq, total);
    let entries = all(&log);
    assert_eq!(entries.len() as u64, total);
    for (index, pair) in entries.windows(2).enumerate() {
        assert_eq!(pair[1].at.seq, pair[0].at.seq + 1, "a gap after {index}");
        assert!(
            pair[1].at.term >= pair[0].at.term,
            "a term fell after {index}"
        );
    }
    let mut seen = marks(&entries);
    seen.sort_unstable();
    let mut wanted: Vec<u32> = (0..WRITERS * EACH)
        .map(|write| {
            if write % EACH % 100 == 7 {
                MEMBER + write
            } else {
                write
            }
        })
        .collect();
    wanted.extend([TERM; TERMS as usize]);
    wanted.sort_unstable();
    assert_eq!(seen, wanted);
    for term in 1..=u64::from(TERMS) {
        let first = entries.iter().find(|entry| entry.at.term == term);
        assert_eq!(
            first.map(|entry| &entry.event),
            Some(&Event::Term),
            "{term}"
        );
    }
}

#[test]
fn the_log_tells_a_write_once_it_is_released() {
    let (log, told) = counted(Log::new(16));
    let told = || (told.load(Ordering::Relaxed), log.head());
    status(&log, 1);
    member(&log, 1);
    assert_eq!(told().0, 0, "told inside the write");
    log.released();
    assert_eq!(told(), (1, at(2, 0)));
    log.term_rose(2);
    member(&log, 2);
    status(&log, 2);
    log.released();
    log.released();
    assert_eq!(told(), (2, at(5, 2)));
    log.adopt(at(6, 3)).expect("the next position").mark();
    assert_eq!(told(), (3, at(6, 3)));
    apply(&log, at(7, 3), 3);
    log.restart(at(11, 4)).expect("a place the log takes");
    assert_eq!(told(), (4, at(11, 4)));
}

#[test]
fn a_telling_takes_no_lock_of_the_log() {
    let (told, heard) = mpsc::channel();
    let log = Arc::new(Log::new(16).on_watched(move || {
        let _ = told.send(());
    }));
    member(&log, 1);
    let ring = log.ring.lock();
    let teller = {
        let log = Arc::clone(&log);
        thread::spawn(move || log.released())
    };
    heard
        .recv_timeout(Duration::from_secs(10))
        .expect("the telling waited for the log's lock");
    drop(ring);
    teller.join().expect("the teller");
}

#[derive(Debug, Default)]
struct Reader {
    stamp: ReadStamp,
    at: Position,
}

impl Reader {
    fn reads(&mut self, log: &Log, at_most: usize) -> Result<Vec<u32>, LogPositionLost> {
        let mut out = Vec::new();
        log.read_if_moved(&mut self.stamp, self.at, at_most, &mut out)?;
        if let Some(last) = out.last() {
            self.at = last.at;
        }
        Ok(marks(&out))
    }

    /// One read made while this thread holds the log's lock: `None`
    /// where the read waited for the lock.
    fn reads_beside_the_lock(&mut self, log: &Log) -> Option<Result<Vec<u32>, LogPositionLost>> {
        let (done, read) = mpsc::channel();
        thread::scope(|scope| {
            let held = log.held();
            scope.spawn(move || {
                let _ = done.send(self.reads(log, 8));
            });
            let read = read.recv_timeout(Duration::from_secs(10)).ok();
            drop(held);
            read
        })
    }
}

#[test]
fn a_reader_at_its_stamp_takes_no_lock_until_the_log_moves() {
    let log = Log::new(16);
    let mut reader = Reader::default();
    log.term_rose(2);
    member(&log, 1);
    assert_eq!(reader.reads(&log, 8), Ok(vec![TERM, MEMBER + 1]));
    assert_eq!(reader.reads_beside_the_lock(&log), Some(Ok(vec![])));
    member(&log, 2);
    assert_eq!(reader.reads(&log, 8), Ok(vec![MEMBER + 2]));
    assert_eq!(reader.reads_beside_the_lock(&log), Some(Ok(vec![])));
    log.adopt(at(4, 3)).expect("the next position").mark();
    assert_eq!(reader.reads(&log, 8), Ok(vec![TERM]));
    assert_eq!(reader.reads_beside_the_lock(&log), Some(Ok(vec![])));
    log.restart(at(11, 4)).expect("a place the log takes");
    assert_eq!(reader.reads(&log, 8), Err(LogPositionLost));
    assert_eq!(reader.reads(&log, 8), Err(LogPositionLost));
}

#[test]
fn a_read_that_stops_short_of_the_logs_end_sets_no_stamp() {
    let log = Log::new(16);
    for epoch in 1..=5 {
        member(&log, epoch);
    }
    log.term_rose(2);
    member(&log, 6);
    let mut reader = Reader::default();
    assert_eq!(reader.reads(&log, 2), Ok(vec![MEMBER + 1, MEMBER + 2]));
    assert_eq!(reader.reads(&log, 2), Ok(vec![MEMBER + 3, MEMBER + 4]));
    assert_eq!(reader.reads(&log, 8), Ok(vec![MEMBER + 5]));
    assert_eq!(reader.reads(&log, 8), Ok(vec![TERM, MEMBER + 6]));
    assert_eq!(reader.reads_beside_the_lock(&log), Some(Ok(vec![])));
}

#[cfg(feature = "controller")]
#[test]
fn a_limited_policy_and_its_replacement_count_even_if_no_sample_reached_the_log() {
    for (policy, sampled, boundary) in [
        (Some(false), false, None),
        (None, true, Some(4)),
        (Some(true), false, Some(2)),
        (Some(true), true, Some(4)),
    ] {
        let log = Log::new(1);
        if let Some(limited) = policy {
            log.track_limits(move |number| limited && number == 1);
        }
        log.term_rose(1);
        log.generation(None, 1);
        assert_eq!(log.spending_through(), (policy == Some(true)).then_some(2));
        if sampled {
            assert_eq!(log.publish_limits(1, 1, &[0, 1], || true), Some(3));
        }
        status(&log, 1);
        status(&log, 2);
        assert_eq!(log.spending_through(), boundary, "the entry left the ring");
        log.generation(None, 2);
        let replaced = boundary.map(|_| log.head().seq);
        status(&log, 3);
        assert_eq!(log.spending_through(), replaced);
        log.generation(None, 3);
        assert_eq!(
            log.spending_through(),
            replaced.map(|_| log.head().seq),
            "only the latest policy carries the removal's document"
        );
        log.restart(at(1, 2)).expect("a new history");
        assert_eq!(
            log.spending_through(),
            Some(1),
            "limits may stand before a cut"
        );
        log.term_rose(3);
        log.generation(None, 1);
        assert_eq!(
            log.spending_through(),
            Some(3),
            "a policy after a cut counts"
        );
    }
}

#[test]
fn a_search_from_the_head_answers_as_a_count_of_the_whole_ring() {
    for capacity in [1, 2, 3, 5, 16, 64] {
        for pushed in 0..=capacity + 20 {
            // Places three apart from 10, so places lie between the ring's events.
            let mut kept = Kept::of(capacity);
            let mut next = 10;
            for _ in 0..pushed {
                let entry = Entry {
                    at: at(next, 1),
                    event: Event::Term,
                };
                kept.push(capacity, entry);
                next += 3;
            }
            for seq in 0..next + 2 {
                let before = kept
                    .events
                    .iter()
                    .filter(|entry| entry.at.seq <= seq)
                    .count();
                let of = format!("place {seq} of {pushed} pushed to {capacity}");
                assert_eq!(kept.until(seq), before, "{of}");
                let held = kept.events.iter().any(|entry| entry.at.seq == seq);
                assert_eq!(
                    kept.has_at(at(seq, 1), before),
                    held || at(seq, 1) == kept.floor,
                    "{of}"
                );
                assert!(!kept.has_at(at(seq, 2), before), "{of}, under another term");
            }
        }
    }
}

#[test]
fn a_search_from_the_head_takes_its_looks_by_the_distance_from_it() {
    for len in [1usize, 2, 3, 7, 100, 4_096, 65_536] {
        let near = (0..=len).take(130);
        let far = (7..=16).flat_map(|bit| [(1usize << bit) - 1, 1 << bit, (1 << bit) + 1]);
        for behind in near.chain(far.filter(|&behind| behind <= len)) {
            let first = len - behind;
            let mut looks = 0u32;
            let found = first_after(len, |index| {
                looks += 1;
                index < first
            });
            let of = format!("{behind} behind the end of {len}");
            assert_eq!(found, first, "{of}");
            let bits = usize::BITS - behind.leading_zeros();
            assert!(looks <= (2 * bits).max(1), "{looks} looks at {of}");
            match behind {
                0 => assert_eq!(looks, 1, "{of}"),
                1 => assert_eq!(looks, 1 + u32::from(len > 1), "{of}"),
                _ => {}
            }
        }
    }
}

#[test]
fn a_reader_is_handed_what_a_count_of_the_ring_finds_after_its_place() {
    let has = |kept: &Kept, place: Position| {
        place == kept.floor || kept.events.iter().any(|entry| entry.at == place)
    };
    let after = |kept: &Kept, seq: u64| {
        kept.events
            .iter()
            .filter(|entry| entry.at.seq > seq)
            .count()
    };
    for watched in [1, 2, 5, 16] {
        for writes in 0..=2 * watched + 3 {
            let log = Log::new(watched);
            log.term_rose(1);
            for turn in 0..writes {
                let mark = u32::try_from(turn).expect("a test's turn");
                if turn % 3 == 0 {
                    member(&log, mark);
                } else {
                    status(&log, mark);
                }
            }
            let ring = log.ring.lock();
            for seq in 0..ring.head.seq + 2 {
                for term in 0..3 {
                    let place = at(seq, term);
                    let retained = seq >= ring.watched.floor.seq;
                    let counted =
                        (retained && has(&ring.watched, place)).then(|| after(&ring.watched, seq));
                    let of = format!("{place:?} after {writes} writes to {watched}");
                    let handed = ring.after(place).map(|events| events.len());
                    assert_eq!(handed, counted, "{of}");
                    assert_eq!(
                        ring.continues(place),
                        counted.is_some(),
                        "the question, {of}"
                    );
                }
            }
        }
    }
}

#[test]
fn an_applied_event_takes_the_leaders_position_and_term() {
    let leader = Log::new(32);
    status(&leader, 1);
    leader.term_rose(4);
    status(&leader, 2);
    leader.term_rose(6);
    member(&leader, 1);
    status(&leader, 3);
    let led = all(&leader);
    assert_eq!(
        places(&led),
        [at(1, 0), at(2, 4), at(3, 4), at(4, 6), at(5, 6), at(6, 6)]
    );
    let follower = Log::new(32);
    follower.term_rose(3);
    follower.restart(at(2, 4)).expect("a place the log takes");
    applies(&follower, &led[2..]);
    assert_eq!(follower.head(), leader.head());
    assert_eq!(follower.floor(), at(2, 4));
    assert_eq!(all_after(&follower, at(2, 4)), led[2..]);
    for held in [at(3, 4), at(5, 6), at(6, 6)] {
        assert!(follower.holds(held), "{held:?}");
        assert!(leader.holds(held), "{held:?}");
    }
    assert!(
        !follower.holds(at(3, 3)),
        "never under the term the follower led"
    );
    assert_eq!(follower.term(), 6, "the highest term it followed");
}

#[test]
fn an_applied_event_is_refused_at_a_gap_a_replay_or_a_falling_term() {
    let log = Log::new(16);
    assert_eq!(log.adopt(at(2, 3)).err(), Some(LogPositionLost), "a gap");
    assert_eq!(log.adopt(at(1, 0)).err(), Some(LogPositionLost), "no term");
    apply(&log, at(1, 3), 1);
    assert_eq!(log.head(), at(1, 3));
    assert_eq!(log.adopt(at(1, 3)).err(), Some(LogPositionLost), "a replay");
    assert_eq!(log.adopt(at(3, 3)).err(), Some(LogPositionLost), "a gap");
    assert_eq!(
        log.adopt(at(2, 2)).err(),
        Some(LogPositionLost),
        "a falling term"
    );
    assert!(log.adopt(at(2, 3)).is_ok());
    let log = Log::new(16);
    log.term_rose(7);
    assert_eq!(
        log.adopt(at(2, 6)).err(),
        Some(LogPositionLost),
        "below a term the log took"
    );
    assert_eq!(
        log.restart(at(10, 6)),
        Err(LogPositionLost),
        "below a term the log took"
    );
    assert_eq!(
        log.restart(at(10, 7)),
        Err(LogPositionLost),
        "the term the store leads"
    );
    assert_eq!(log.restart(at(10, 0)), Err(LogPositionLost), "no term");
    assert_eq!((log.head(), log.followed()), (at(1, 7), None));
    assert!(log.adopt(at(2, 8)).is_ok());
}

#[test]
fn an_own_write_under_no_term_takes_no_number_an_earlier_one_took() {
    let log = Log::new(16);
    let mut out = Vec::new();
    member(&log, 1);
    assert_eq!(log.head(), at(1, 0));
    assert_eq!(log.read(at(1, 0), 8, &mut out), Ok(()));
    log.restart(at(2, 2)).expect("a place the log takes");
    member(&log, 2);
    assert_eq!(log.read(at(2, 2), 8, &mut out), Ok(()));
    assert_eq!(places(&out), [at(3, 0)]);
    log.restart(at(2, 3)).expect("a place the log takes");
    assert_eq!(log.read(at(3, 0), 8, &mut out), Err(LogPositionLost));
    member(&log, 3);
    assert_eq!(log.read(at(3, 0), 8, &mut out), Err(LogPositionLost));
    assert_eq!(log.head(), at(4, 0));
    assert_eq!(log.read(at(2, 3), 8, &mut out), Ok(()));
    assert_eq!(places(&out), [at(4, 0)]);
    assert_eq!(marks(&out), [MEMBER + 3]);
}

#[test]
fn a_reader_at_a_restarted_logs_own_write_reads_on() {
    let log = Log::new(16);
    let mut out = Vec::new();
    log.restart(at(2, 2)).expect("a place the log takes");
    member(&log, 1);
    let cut = log.head();
    assert_eq!(cut, at(3, 0));
    assert_eq!(log.read(cut, 8, &mut out), Ok(()));
    assert!(out.is_empty());
    member(&log, 2);
    status(&log, 9);
    assert_eq!(log.read(cut, 8, &mut out), Ok(()));
    assert_eq!(places(&out), [at(4, 0), at(5, 0)]);
    assert_eq!(marks(&out), [MEMBER + 2, 9]);
}

#[derive(Clone, Copy, Debug)]
enum Move {
    Restart(u64, u64),
    Own,
    Row,
    Led(u64, u64),
    Take(u64),
}

fn make(log: &Log, moves: &[Move]) {
    for made in moves {
        match *made {
            Move::Restart(seq, term) => {
                log.restart(at(seq, term)).expect("a place the log takes");
            }
            Move::Own => member(log, 1),
            Move::Row => status(log, 1),
            Move::Led(seq, term) => apply(log, at(seq, term), 1),
            Move::Take(term) => log.term_rose(term),
        }
    }
}

#[test]
fn a_place_under_no_term_names_one_write_for_as_long_as_the_log_lives() {
    use Move::{Led, Own, Restart, Row, Take};
    let walks: [(&str, &[Move], &[Move]); 9] = [
        (
            "one number under another term",
            &[Restart(2, 2), Own],
            &[Restart(2, 3), Own, Own],
        ),
        (
            "the same place twice",
            &[Restart(2, 2), Own],
            &[Restart(2, 2), Own, Own],
        ),
        (
            "an earlier number",
            &[Restart(4, 2), Own],
            &[Restart(2, 3), Own, Own, Own, Own],
        ),
        (
            "a later place",
            &[Restart(2, 2), Own],
            &[Restart(5, 3), Own, Own],
        ),
        (
            "a leader's event first",
            &[Restart(2, 2), Led(3, 2), Own],
            &[Restart(2, 3), Led(3, 3), Own, Own],
        ),
        (
            "a take since",
            &[Restart(2, 2), Own],
            &[Restart(2, 3), Own, Take(4), Own],
        ),
        (
            "a status write",
            &[Restart(2, 2), Row],
            &[Restart(2, 3), Row, Row],
        ),
        (
            "three restarts",
            &[Restart(2, 2), Own],
            &[Restart(2, 3), Restart(2, 4), Own, Own],
        ),
        (
            "writes before the first restart",
            &[Own, Own],
            &[Restart(1, 2), Own, Own],
        ),
    ];
    for (walk, first, then) in walks {
        let log = Log::new(16);
        let mut out = Vec::new();
        make(&log, first);
        let stood = log.head();
        assert_eq!(stood.term, 0, "{walk}");
        for (nth, made) in then.iter().enumerate() {
            make(&log, std::slice::from_ref(made));
            let read = log.read(stood, 8, &mut out);
            assert_eq!(read, Err(LogPositionLost), "{walk}: after move {nth}");
            let read = log.read(log.head(), 8, &mut out);
            assert_eq!(read, Ok(()), "{walk}: at the head after move {nth}");
        }
    }
}

#[test]
fn a_leaders_positions_follow_its_head_whatever_its_own_line_reached() {
    let leader = Log::new(16);
    leader.restart(at(2, 2)).expect("a place the log takes");
    member(&leader, 1);
    member(&leader, 2);
    assert_eq!(leader.head(), at(4, 0));
    leader.restart(at(1, 5)).expect("a place the log takes");
    leader.term_rose(6);
    status(&leader, 1);
    member(&leader, 3);
    let led = all_after(&leader, at(1, 5));
    assert_eq!(places(&led), [at(2, 6), at(3, 6), at(4, 6)]);
    let follower = Log::new(16);
    follower.restart(at(1, 5)).expect("a place the log takes");
    applies(&follower, &led);
    assert_eq!(follower.head(), leader.head());
    let mut out = Vec::new();
    assert_eq!(leader.read(at(4, 0), 8, &mut out), Err(LogPositionLost));
}

#[test]
fn a_place_no_write_took_is_not_kept_for_the_stores_next_write() {
    let log = Log::new(16);
    log.term_rose(2);
    let adopting = log.adopt(at(2, 9)).expect("the next position");
    assert!(!adopting.landed());
    drop(adopting);
    status(&log, 1);
    assert_eq!(
        log.head(),
        at(2, 2),
        "the store's own write, under its own term"
    );
}

#[test]
fn a_guard_gives_up_its_own_place_and_no_later_guards() {
    let log = Log::new(16);
    let mut adopting = log.adopt(at(1, 3)).expect("the next position");
    status_at(&log, at(1, 3), 1);
    assert!(adopting.landed());
    adopting = log.adopt(at(2, 3)).expect("the next position");
    status_at(&log, at(2, 3), 2);
    assert!(adopting.landed(), "the first guard's drop took the place");
    let first = log.adopt(at(3, 3)).expect("the next position");
    let second = log.adopt(at(3, 3)).expect("the same position");
    first.mark();
    assert_eq!(log.head(), at(2, 3), "the first guard's mark wrote");
    drop(first);
    status_at(&log, at(3, 3), 3);
    assert!(second.landed(), "the first guard's drop took the place");
    assert_eq!(marks(&all(&log)), [1, 2, 3]);
}

#[test]
fn the_count_of_adoptions_wraps_and_a_guard_still_reads_its_own() {
    let log = Log::new(16);
    // One short of the count's last value: the first guard takes that
    // value and the second wraps to zero.
    log.ring.lock().adoptions = u32::MAX - 1;
    let first = log.adopt(at(1, 3)).expect("the next position");
    let second = log.adopt(at(1, 3)).expect("the same position");
    drop(first);
    status_at(&log, at(1, 3), 1);
    assert!(second.landed(), "the first guard's drop took the place");
    drop(log.adopt(at(2, 3)).expect("the next position"));
    status_at(&log, at(2, 3), 2);
    assert_ne!(log.head(), at(2, 3), "a dropped guard's place was taken");
}

/// With the lock further in, a read keeps the lock's address in a register of its own and its loop
/// runs three instructions more an entry.
#[test]
fn the_logs_lock_is_its_first_field() {
    assert_eq!(std::mem::offset_of!(Log, ring), 0);
}

#[test]
fn a_write_of_the_stores_own_takes_no_place_a_guard_holds_and_ends_the_hold() {
    for own in ["a status write", "a member"] {
        for led in ["a status write", "a member", "a term's start"] {
            let log = Log::new(16);
            apply(&log, at(1, 3), 1);
            let adopting = log.adopt(at(2, 4)).expect("the next position");
            match own {
                "a status write" => status(&log, 9),
                _ => member(&log, 9),
            }
            match led {
                "a status write" => status_at(&log, at(2, 4), 2),
                "a member" => member_at(&log, at(2, 4), 2),
                _ => log.term_followed(at(2, 4)),
            }
            assert!(!adopting.landed(), "{own} inside {led}");
            assert_eq!(
                places(&all(&log)),
                [at(1, 3), at(2, 0)],
                "{own} inside {led}"
            );
            assert_eq!(log.term(), 3, "{own} inside {led}");
            drop(adopting);
            assert_eq!(
                log.adopt(at(3, 4)).err(),
                Some(LogPositionLost),
                "{own} inside {led}"
            );
        }
    }
}

#[test]
fn a_take_ends_an_application_and_starts_its_term_after_the_head() {
    let log = Log::new(16);
    apply(&log, at(1, 3), 1);
    let adopting = log.adopt(at(2, 3)).expect("the next position");
    log.term_rose(4);
    assert!(!adopting.landed());
    assert_eq!(log.head(), at(2, 4));
    status(&log, 2);
    assert_eq!(places(&all(&log)), [at(1, 3), at(2, 4), at(3, 4)]);
    assert_eq!(marks(&all(&log)), [1, TERM, 2]);
}

#[test]
fn a_same_term_take_that_overtakes_an_adoption_does_not_mark_it_landed() {
    let log = Log::new(16);
    apply(&log, at(1, 3), 1);
    let adopting = log.adopt(at(2, 4)).expect("adopts term 4");
    log.term_rose(4);
    log.term_followed(at(2, 4));
    assert_eq!(log.head(), at(2, 4));
    assert!(
        !adopting.landed(),
        "local term_rose at the same position must not satisfy the follower's adoption"
    );
    assert_eq!(log.leads(4), Ok(()));
    #[cfg(feature = "controller")]
    {
        let remote = Take {
            holder: "remote@10.0.0.2:30100".to_owned(),
            stamp: 11,
        };
        let local = Take {
            holder: "local@10.0.0.1:30100".to_owned(),
            stamp: 22,
        };
        log.note_take(4, None, true, remote);
        assert_eq!(
            log.place_with_take().1,
            None,
            "follower attribution must be rejected for a term the log leads"
        );
        log.note_take(4, None, false, local.clone());
        assert_eq!(log.place_with_take().1, Some(local));
    }
}

#[test]
fn an_appliers_write_that_a_take_overtook_stands_as_the_stores_own() {
    for led in ["a status write", "a member", "a term's start"] {
        let log = Log::new(16);
        apply(&log, at(1, 3), 1);
        let adopting = log.adopt(at(2, 3)).expect("the next position");
        log.term_rose(4);
        match led {
            "a status write" => status_at(&log, at(2, 3), 2),
            "a member" => member_at(&log, at(2, 3), 2),
            _ => log.term_followed(at(2, 3)),
        }
        assert!(!adopting.landed(), "{led}");
        let (places_held, marks_held) = match led {
            "a status write" => (vec![at(1, 3), at(2, 4), at(3, 4)], vec![1, TERM, 2]),
            "a member" => (
                vec![at(1, 3), at(2, 4), at(3, 4)],
                vec![1, TERM, MEMBER + 2],
            ),
            _ => (vec![at(1, 3), at(2, 4)], vec![1, TERM]),
        };
        assert_eq!(places(&all(&log)), places_held, "{led}");
        assert_eq!(marks(&all(&log)), marks_held, "{led}");
        assert_eq!(log.leads(4), Ok(()), "{led}");
    }
    let log = Log::new(16);
    log.term_rose(5);
    let adopting = log.adopt(at(2, 6)).expect("the next position");
    status(&log, 9);
    status_at(&log, at(2, 6), 2);
    assert!(!adopting.landed());
    assert_eq!(places(&all(&log)), [at(1, 5), at(2, 5)]);
    assert_eq!(marks(&all(&log)), [TERM, 9]);
    let log = Log::new(16);
    apply(&log, at(1, 3), 1);
    let earlier = log.adopt(at(2, 3)).expect("the next position");
    let later = log.adopt(at(2, 4)).expect("the next position");
    member_at(&log, at(2, 4), 2);
    assert!(later.landed());
    member_at(&log, at(2, 3), 9);
    assert!(!earlier.landed());
    assert_eq!(places(&all(&log)), [at(1, 3), at(2, 4)]);
    assert_eq!(marks(&all(&log)), [1, MEMBER + 2]);
}

#[test]
fn a_store_leads_the_term_its_take_started_and_the_log_says_why_it_leads_no_other() {
    let log = Log::new(16);
    assert_eq!(log.leads(3), Err(NotLeading::NotYet), "before a take");
    log.term_rose(3);
    assert_eq!(log.leads(3), Ok(()));
    assert_eq!(
        log.leads(4),
        Err(NotLeading::NotYet),
        "a term the log has not seen"
    );
    assert_eq!(
        log.leads(2),
        Err(NotLeading::Past(3)),
        "a term below its own"
    );
    apply(&log, at(2, 5), 1);
    assert_eq!(log.leads(3), Err(NotLeading::Follows(5)), "the term it led");
    assert_eq!(
        log.leads(5),
        Err(NotLeading::Follows(5)),
        "the term it follows"
    );
    log.term_rose(5);
    assert_eq!(
        log.leads(5),
        Err(NotLeading::Follows(5)),
        "a take that started no term"
    );
    log.term_rose(6);
    assert_eq!(log.leads(6), Ok(()));
}

#[test]
fn a_store_leads_from_a_take_that_starts_a_term_until_it_follows() {
    let log = Log::new(16);
    assert_eq!(log.followed(), Some(0), "before a take");
    log.term_rose(3);
    assert_eq!(log.followed(), None, "its take");
    apply(&log, at(2, 5), 1);
    assert_eq!(log.followed(), Some(5), "an applied event");
    log.term_rose(6);
    assert_eq!(log.followed(), None, "a later take");
    log.adopt(at(4, 7)).expect("the next position").mark();
    assert_eq!(log.followed(), Some(7), "a term's start marked");
    log.term_rose(8);
    assert_eq!(log.followed(), None, "a later take");
    log.restart(at(40, 9)).expect("a place the log takes");
    assert_eq!(log.followed(), Some(9), "a restart");
    for take in [9, 4] {
        log.term_rose(take);
        assert_eq!(log.followed(), Some(9), "a take of term {take}");
        assert_eq!(log.head(), at(40, 9));
    }
    status(&log, 2);
    assert_eq!(log.head(), at(41, 0));
    log.term_rose(10);
    assert_eq!(log.followed(), None, "a take above every term seen");
    assert_eq!(log.head(), at(42, 10));
}

#[test]
fn a_restart_under_an_open_guard_leaves_no_adopted_place() {
    let log = Log::new(16);
    apply(&log, at(1, 3), 1);
    let adopting = log.adopt(at(2, 3)).expect("the next position");
    log.restart(at(40, 5)).expect("a place the log takes");
    status(&log, 2);
    assert_eq!(log.head(), at(41, 0));
    assert!(!adopting.landed());
    adopting.mark();
    drop(adopting);
    assert_eq!(log.head(), at(41, 0));
    assert_eq!(log.adopt(at(42, 5)).err(), Some(LogPositionLost));
}

#[test]
fn a_log_restarted_at_a_snapshot_has_that_place_alone_and_continues_after_it() {
    let log = Log::new(16);
    log.term_rose(4);
    for mark in 0..3 {
        status(&log, mark);
    }
    log.restart(at(100, 7)).expect("a place the log takes");
    assert_eq!(log.term(), 7, "the term of the snapshot's place");
    assert_eq!(log.head(), at(100, 7));
    assert_eq!(log.floor(), at(100, 7));
    assert!(
        log.holds(at(100, 7)),
        "its place, though no event is retained"
    );
    assert!(!log.holds(at(100, 4)));
    assert!(
        !log.holds(at(3, 4)),
        "what stood before the restart is gone"
    );
    assert!(!log.holds(at(0, 0)));
    let mut out = Vec::new();
    assert_eq!(log.read(at(100, 7), 8, &mut out), Ok(()));
    assert!(out.is_empty());
    assert_eq!(log.read(at(99, 7), 8, &mut out), Err(LogPositionLost));
    assert_eq!(
        log.read(at(4, 4), 8, &mut out),
        Err(LogPositionLost),
        "a reader at the head before the restart"
    );
    assert_eq!(
        log.read(at(100, 4), 8, &mut out),
        Err(LogPositionLost),
        "the same position of another history"
    );
    apply(&log, at(101, 7), 9);
    assert_eq!(log.read(at(100, 7), 8, &mut out), Ok(()));
    assert_eq!(marks(&out), [9]);
    assert_eq!(out.first().map(|entry| entry.at), Some(at(101, 7)));
}

#[test]
fn a_log_says_its_first_place_while_it_is_its_stores_whole_history() {
    assert_eq!(Log::new(4).first(), Some(at(0, 0)), "no draw");
    let log = Log::new(4).starting_after(1_000);
    assert_eq!(log.head(), at(1_000, 0));
    assert_eq!(log.floor(), at(1_000, 0));
    assert_eq!(log.first(), Some(at(1_000, 0)));
    assert!(!log.holds(at(0, 0)), "no place of this run");
    log.term_rose(3);
    status(&log, 1);
    status(&log, 2);
    assert_eq!(
        places(&all_after(&log, at(1_000, 0))),
        [at(1_001, 3), at(1_002, 3), at(1_003, 3)]
    );
    status(&log, 3);
    assert_eq!(log.first(), Some(at(1_000, 0)), "every write retained");
    member(&log, 1);
    assert_eq!(log.first(), None, "the term's start is let go");
}

#[test]
fn a_log_restarted_at_a_snapshots_place_has_no_first_place() {
    let log = Log::new(16).starting_after(1_000);
    log.restart(at(1_050, 7)).expect("a place the log takes");
    assert_eq!(log.first(), None);
    let log = Log::new(16).starting_after(1_000);
    log.restart(at(5, 7)).expect("a place the log takes");
    member(&log, 1);
    assert_eq!(log.head(), at(1_001, 0));
    assert_eq!(log.first(), None);
}

#[cfg(feature = "controller")]
#[test]
fn a_log_says_which_places_its_line_passed_and_none_that_it_cannot_tell() {
    let log = Log::new(4).starting_after(1_000);
    log.term_rose(3);
    for mark in 0..3 {
        status(&log, mark);
    }
    assert!(!log.passed(at(1_000, 3)), "every write retained");
    for mark in 3..6 {
        status(&log, mark);
    }
    assert_eq!((log.floor(), log.head()), (at(1_003, 3), at(1_007, 3)));
    for seq in 1_000..1_003 {
        assert!(log.passed(at(seq, 3)), "{seq}");
    }
    assert!(log.passed(at(1_001, 9)), "whatever term names it");
    let untold = [
        at(999, 3),
        at(1_003, 3),
        at(1_005, 3),
        at(1_008, 3),
        at(1_001, 0),
    ];
    for place in untold {
        assert!(!log.passed(place), "{place:?}");
    }

    log.restart(at(5_000, 4)).expect("a place the log takes");
    assert!(!log.passed(at(1_001, 3)) && !log.passed(at(3_000, 4)));
    log.term_rose(5);
    for mark in 0..5 {
        status(&log, mark);
    }
    assert_eq!(log.floor(), at(5_002, 5));
    assert!(log.passed(at(5_000, 4)) && log.passed(at(5_001, 5)));
    for place in [at(4_999, 4), at(3_000, 4), at(1_001, 3)] {
        assert!(!log.passed(place), "{place:?}");
    }
}

#[test]
fn a_log_that_holds_nothing_joins_its_leaders_history_at_the_first_position() {
    for (led_after, own) in [(1_000, 2_000), (2_000, 1_000), (1_000, 1_000)] {
        let leader = Log::new(32).starting_after(led_after);
        leader.term_rose(4);
        member(&leader, 1);
        status(&leader, 2);
        let first = at(led_after, 0);
        let led = all_after(&leader, first);
        assert_eq!(marks(&led), [TERM, MEMBER + 1, 2]);
        let follower = Log::new(32).starting_after(own);
        assert_eq!(
            follower.adopt(led[0].at).err(),
            Some(LogPositionLost),
            "{own}"
        );
        assert_eq!(follower.join(led[0].at), Ok(()), "{own}");
        assert_eq!((follower.term(), follower.followed()), (4, Some(4)));
        applies(&follower, &led[1..]);
        assert_eq!(follower.head(), leader.head());
        assert_eq!(follower.first(), Some(first), "{own}");
        assert_eq!(all_after(&follower, first), led);
        status(&follower, 9);
        let past = (led_after + 3).max(own) + 1;
        assert_eq!(follower.head(), at(past, 0), "{own}");
    }
}

#[test]
fn a_join_is_refused_once_the_log_holds_a_history_and_under_no_term() {
    let log = Log::new(16).starting_after(1_000);
    assert_eq!(log.join(at(501, 0)), Err(LogPositionLost), "no term");
    assert_eq!(
        log.join(at(0, 3)),
        Err(LogPositionLost),
        "no place before it"
    );
    assert_eq!(
        (log.head(), log.first(), log.term()),
        (at(1_000, 0), Some(at(1_000, 0)), 0),
        "the log as it was"
    );
    for held in ["a write", "a take", "a restart", "a join"] {
        let log = Log::new(16).starting_after(1_000);
        match held {
            "a write" => status(&log, 1),
            "a take" => log.term_rose(2),
            "a restart" => log.restart(at(40, 3)).expect("a place the log takes"),
            _ => log.join(at(501, 3)).expect("a log that holds nothing"),
        }
        let (head, first) = (log.head(), log.first());
        assert_eq!(log.join(at(601, 5)), Err(LogPositionLost), "{held}");
        assert_eq!((log.head(), log.first()), (head, first), "{held}");
    }
}

#[test]
fn a_joined_log_follows_its_leaders_term_and_a_take_of_it_again_starts_no_lead() {
    let (log, told) = counted(Log::new(16).starting_after(500));
    log.join(at(1_001, 1)).expect("a log that holds nothing");
    assert_eq!((log.head(), log.followed()), (at(1_001, 1), Some(1)));
    assert_eq!(told.load(Ordering::Relaxed), 1);
    log.term_rose(1);
    status(&log, 1);
    assert_eq!((log.head(), log.followed()), (at(1_002, 0), Some(1)));
    assert!(!log.holds(at(1_002, 1)));
    log.term_rose(2);
    assert_eq!((log.head(), log.followed()), (at(1_003, 2), None));
}

#[test]
fn no_join_leaves_a_log_empty_at_another_place() {
    for joined in [
        at(501, 3),
        at(1_001, 3),
        at(2_001, 1),
        at(1, 1),
        at(501, 0),
        at(0, 3),
    ] {
        let log = Log::new(16).starting_after(1_000);
        let before = (log.head(), log.first(), log.term());
        match log.join(joined) {
            Ok(()) => {
                let first = at(joined.seq - 1, 0);
                assert_eq!((log.head(), log.first()), (joined, Some(first)));
                assert_eq!(all_after(&log, first).len(), 1, "{joined:?}");
                assert_eq!(log.followed(), Some(joined.term), "{joined:?}");
            }
            Err(LogPositionLost) => {
                assert_eq!(joined.seq.min(joined.term), 0, "{joined:?}");
                assert_eq!((log.head(), log.first(), log.term()), before);
            }
        }
    }
}

#[test]
fn a_join_under_an_open_guard_leaves_no_adopted_place() {
    let log = Log::new(16);
    let adopting = log.adopt(at(1, 3)).expect("the next position");
    log.join(at(7, 3)).expect("a log that holds nothing");
    status(&log, 2);
    assert_eq!(log.head(), at(8, 0));
    assert!(!adopting.landed());
    adopting.mark();
    drop(adopting);
    assert_eq!(log.head(), at(8, 0));
}

#[test]
fn a_joined_logs_own_line_stands_past_its_first_place_and_the_number_it_drew() {
    for (own, past) in [(500, 1_001), (2_000, 2_001)] {
        let log = Log::new(16).starting_after(own);
        log.join(at(1_001, 3)).expect("a log that holds nothing");
        log.restart(at(999, 4)).expect("a place the log takes");
        member(&log, 1);
        assert_eq!(log.head(), at(past, 0), "{own}");
        let mut out = Vec::new();
        for held in [at(1_000, 0), at(own, 0)] {
            assert_eq!(log.read(held, 8, &mut out), Err(LogPositionLost), "{own}");
        }
    }
}

#[test]
fn a_store_that_follows_writes_under_no_term_until_it_takes_one() {
    for way in ["a write", "a mark", "a restart", "the term told"] {
        let log = Log::new(16);
        log.term_rose(3);
        status(&log, 1);
        assert_eq!(log.head(), at(2, 3), "its own write while it leads");
        match way {
            "a write" => apply(&log, at(3, 5), 7),
            "a mark" => log.adopt(at(3, 5)).expect("the next position").mark(),
            "a restart" => log.restart(at(3, 5)).expect("a place the log takes"),
            _ => {
                let adopting = log.adopt(at(3, 5)).expect("the next position");
                log.term_followed(at(3, 5));
                assert!(adopting.landed());
            }
        }
        assert_eq!((log.head(), log.term()), (at(3, 5), 5), "{way}");
        status(&log, 2);
        assert_eq!(log.head(), at(4, 0), "{way}");
        assert!(!log.holds(at(4, 0)), "{way}");
        assert!(!log.holds(at(4, 3)), "{way}");
        assert_eq!(log.adopt(at(5, 5)).err(), Some(LogPositionLost), "{way}");
        log.term_rose(5);
        log.term_rose(4);
        assert_eq!(log.head(), at(4, 0), "{way}: no take at term 5");
        log.term_rose(6);
        status(&log, 3);
        assert_eq!(log.head(), at(6, 6), "{way}: it leads again");
    }
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a write names an applier's place or a term, never both")]
fn a_write_that_names_a_place_and_a_term_stops_a_debug_build() {
    let log = Log::new(16);
    log.term_rose(3);
    let _ = log.member(Some(at(2, 4)), Some(3), 1, relabel(1), None, None);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a write names an applier's place or a term, never both")]
fn a_status_that_names_a_place_and_a_term_stops_a_debug_build() {
    let log = Log::new(16);
    log.term_rose(3);
    let _ = drains(&log, Some(at(2, 4)), Some(3), 1);
}

#[test]
fn a_store_that_leads_applies_no_event_under_its_own_term() {
    let log = Log::new(16);
    log.term_rose(3);
    status(&log, 1);
    assert_eq!(log.adopt(at(3, 3)).err(), Some(LogPositionLost));
    apply(&log, at(3, 4), 7);
    apply(&log, at(4, 4), 8);
    assert_eq!(log.head(), at(4, 4));
}

#[test]
fn a_restored_leaders_late_write_takes_no_place_its_term_wrote_before() {
    let (first, ahead, behind) = (Log::new(16), Log::new(16), Log::new(16));
    first.term_rose(1);
    for mark in 2..=4 {
        status(&first, mark);
    }
    let led = all(&first);
    applies(&ahead, &led);
    applies(&behind, &led[..2]);
    behind.term_rose(2);
    assert_eq!(behind.head(), at(3, 2));
    assert!(!behind.holds(first.head()));
    first.restart(behind.head()).expect("a place the log takes");
    assert!(!first.holds(at(4, 1)), "a place of the history it left");
    status(&first, 99);
    assert_eq!(
        first.head(),
        at(4, 0),
        "term 1 wrote position 4 before, in another history"
    );
    ahead.term_rose(3);
    assert!(ahead.holds(at(4, 1)));
    assert!(!ahead.holds(first.head()));
    assert_eq!(
        first.adopt(at(5, 3)).err(),
        Some(LogPositionLost),
        "it starts again from a snapshot"
    );
}

#[test]
fn a_term_told_while_its_start_is_applied_is_the_leaders_and_no_take() {
    let log = Log::new(16);
    apply(&log, at(1, 3), 1);
    let adopting = log.adopt(at(2, 5)).expect("the next position");
    log.term_followed(at(2, 5));
    assert!(adopting.landed());
    drop(adopting);
    assert_eq!(places(&all(&log)), [at(1, 3), at(2, 5)]);
    assert_eq!(marks(&all(&log)), [1, TERM]);
    status(&log, 2);
    assert_eq!(
        log.head(),
        at(3, 0),
        "the store follows term 5 and does not lead it"
    );
}

#[test]
fn a_write_under_a_term_lands_only_while_the_log_leads_that_term() {
    type Door = fn(&Log, u64, u32) -> bool;
    let drain: Door = |log, term, epoch| drains(log, None, Some(term), epoch);
    let relabels: Door = |log, term, epoch| {
        let change = relabel(epoch);
        log.member(None, Some(term), u64::from(epoch), change, None, None)
    };
    for (under, mark) in [(drain, 0), (relabels, MEMBER)] {
        let log = Log::new(16);
        assert!(!under(&log, 3, 1), "a term the log has not been told");
        assert_eq!(log.head(), Position::default());
        log.term_rose(3);
        assert!(under(&log, 3, 1));
        assert_eq!(log.head(), at(2, 3));
        assert!(!under(&log, 4, 2), "a term the log has not been told");
        log.term_rose(4);
        assert!(!under(&log, 3, 2), "a term a later take left");
        assert_eq!(log.head(), at(3, 4), "the take's own place alone");
        apply(&log, at(4, 5), 3);
        for term in [3, 4, 5] {
            assert!(!under(&log, term, 4), "term {term} while the store follows");
        }
        assert_eq!(log.head(), at(4, 5));
        status(&log, 4);
        assert_eq!(log.head(), at(5, 0));
        assert_eq!(marks(&all(&log)), [TERM, mark + 1, TERM, 3, 4]);
    }
}

#[cfg(feature = "controller")]
#[test]
fn a_copy_is_journaled_under_its_leading_term_and_never_installed_after_a_take() {
    let leader = Log::new(8);
    leader.term_rose(3);
    assert_eq!(leader.publish_limits(3, 7, &[1, 4], || true), Some(2));
    assert_eq!(marks(&all(&leader)), [TERM, 3_000_001, 3_000_004]);
    assert_eq!(leader.publish_limits(3, 7, &[2], || false), None);
    assert_eq!(marks(&all(&leader)), [TERM, 3_000_001, 3_000_004]);
    let standby = Log::new(8);
    applies(&standby, &all(&leader));
    assert_eq!(all(&standby), all(&leader));
    assert_eq!(standby.publish_limits(3, 7, &[2], || true), None);
    let cut = standby.head();
    let late = standby.adopt(at(4, 3)).expect("the next copy");
    standby.term_rose(4);
    assert!(!late.rate_limits(7, 1, || panic!("the take won")));
    assert!(!standby.restore_limits(cut, || panic!("the cut is old")));
    assert_eq!(standby.publish_limits(3, 7, &[2], || true), None);
    assert_eq!(standby.head(), at(4, 4));
}

#[cfg(feature = "controller")]
#[test]
fn a_reply_keeps_its_own_write_across_a_concurrent_probe_and_eviction() {
    let log = Log::new(1);
    log.term_rose(3);
    for (term, accepted) in [(2, false), (3, true), (4, false), (3, true)] {
        let start = log.head();
        let recorded = log.recorded(|| {
            thread::scope(|scope| {
                scope.spawn(|| {
                    assert!(log.member(None, Some(3), 1, relabel(1), None, None));
                });
            });
            let took = log.member(None, Some(term), 2, relabel(1), None, None);
            assert!(drains(&log, None, Some(3), 3));
            took.then_some(())
        });
        assert_eq!(recorded.is_some(), accepted);
        if let Some(((), written)) = recorded {
            assert_eq!(written.at, at(start.seq + 2, 3));
            assert_eq!(marks(&[written]), [MEMBER + 2]);
            assert_eq!(log.head(), at(start.seq + 3, 3));
        }
    }
}

/// The log leads its term from the take until a later leader's entry, past both ends of the lease.
#[cfg(feature = "controller")]
#[test]
fn a_row_write_and_a_drain_that_name_a_term_land_only_while_the_lease_is_held() {
    let hour = Duration::from_secs(3_600);
    let settings = ElectionSettings {
        duration: 2 * hour,
        renew_period: Duration::from_secs(1),
        renew_deadline: hour,
    };
    let mut elector = Elector::alone("controller-0", settings).expect("the settings are in order");
    let log = Log::new(64);
    log.fenced_by(elector.fence());
    let told = |term, from, to, veto| {
        log.status(None, term, 1, WorkerId(1), from, to, veto, Arc::default())
    };
    let heard = |term| {
        let member = log.member(None, term, 1, relabel(1), None, None);
        (member, drains(&log, None, term, 1))
    };
    let unheard = |term| {
        let (ready, draining) = (WorkerStatus::Ready, WorkerStatus::Draining);
        [
            told(term, WorkerStatus::Pending, ready, false),
            told(term, ready, ready, false),
            told(term, draining, draining, false),
        ]
    };
    let asks = |held: bool| {
        log.start_turn();
        assert_eq!(log.admits(1), held, "asked ahead of any write");
        assert_eq!((heard(Some(1)), log.admits(1)), ((held, held), held));
        assert_eq!(heard(None), (true, true), "names no term, held: {held}");
        for term in [None, Some(1)] {
            assert_eq!(unheard(term), [true; 3], "{term:?}, held: {held}");
        }
    };
    log.term_rose(1);
    asks(false);
    let taken = elector.tick(Instant::now()).expect("the lease is free");
    assert_eq!(taken, TickOutcome::Acquired { term: 1 });
    asks(true);
    assert!(elector.release().expect("the lease is held"));
    assert_eq!(log.leads(1), Ok(()));
    asks(false);
}

/// The probe writes an engine's id beside the door's turn, and the lease can refuse both.
#[cfg(feature = "controller")]
#[test]
fn a_refusal_outlasts_a_late_renewal_for_the_turn_of_its_writer_alone() {
    let settings = ElectionSettings {
        duration: Duration::from_secs(60),
        renew_period: Duration::from_secs(1),
        renew_deadline: Duration::from_secs(30),
    };
    let mut elector = Elector::alone("controller-0", settings).expect("the settings are in order");
    elector.lead_at(Instant::now());
    let log = Log::new(64);
    log.fenced_by(elector.fence());
    log.term_rose(1);
    let mut refused_and_renewed = |write: &dyn Fn() -> bool| {
        for late in [
            settings.renew_deadline + settings.renew_period,
            Duration::ZERO,
        ] {
            let renewed = elector.tick(Instant::now() - late).expect("a renewal");
            assert_eq!(renewed, TickOutcome::Renewed { term: 1 });
            assert_eq!(write(), late.is_zero());
        }
    };
    let relabels = || log.member(None, Some(1), 1, relabel(1), None, None);
    let elsewhere = || thread::scope(|on| on.spawn(relabels).join().expect("no panic"));

    log.start_turn();
    refused_and_renewed(&elsewhere);
    assert!(log.admits(1), "another writer's refusal");
    for write in [&relabels as &dyn Fn() -> bool, &|| {
        drains(&log, None, Some(1), 1)
    }] {
        log.start_turn();
        assert!(log.admits(1), "a turn starts with no refusal");
        refused_and_renewed(write);
        assert!(!log.admits(1), "the writer's own refusal");
    }
}

#[test]
fn a_write_refused_for_its_term_ends_no_hold_of_an_applier() {
    let log = Log::new(16);
    log.term_rose(3);
    apply(&log, at(2, 4), 1);
    let adopting = log.adopt(at(3, 4)).expect("the next position");
    assert!(!drains(&log, None, Some(3), 9));
    status_at(&log, at(3, 4), 2);
    assert!(
        adopting.landed(),
        "the hold stood through the refused write"
    );
    assert_eq!(places(&all(&log)), [at(1, 3), at(2, 4), at(3, 4)]);
    assert_eq!(marks(&all(&log)), [TERM, 1, 2]);
}

#[test]
fn a_status_told_as_a_membership_change_is_refused_and_keeps_no_entry() {
    let (log, told) = counted(Log::new(16));
    log.term_rose(3);
    log.released();
    let (id, from, to) = (WorkerId(7), WorkerStatus::Ready, WorkerStatus::Draining);
    let change = MembershipChange::StatusChanged {
        id,
        from,
        to,
        overloaded: false,
    };
    let record = WorkerRow {
        id,
        facts: WorkerFacts::default(),
        status: to,
        overloaded: false,
        revision: 1,
        admitted_at: Instant::now(),
        maker: Registrant::default(),
    };
    let before = WorkerRow {
        status: from,
        ..record.clone()
    };
    let records = [
        (None, None),
        (Some(&record), None),
        (None, Some(&before)),
        (None, Some(&record)),
        (Some(&record), Some(&before)),
        (Some(&record), Some(&record)),
    ];
    for term in [None, Some(3), Some(2), Some(4)] {
        for (row, left) in records {
            let took = log.member(None, term, 1, change, row, left);
            let (leaves, took_out) = (row.is_some(), left.is_some());
            assert!(
                !took,
                "under the term {term:?}, with the row it leaves: {leaves}, \
                 with the row it took out: {took_out}"
            );
        }
    }
    assert_eq!(log.head(), at(1, 3), "the term's start alone");
    log.released();
    assert_eq!(told.load(Ordering::Relaxed), 1, "the term's start alone");
    apply(&log, at(2, 4), 1);
    let adopting = log.adopt(at(3, 4)).expect("the next position");
    assert_eq!(told.load(Ordering::Relaxed), 1, "told ahead of the call");
    assert!(!log.member(Some(at(3, 4)), None, 2, change, None, None));
    assert_eq!(told.load(Ordering::Relaxed), 1, "told at the held place");
    assert!(!adopting.landed(), "nothing landed at the held place");
    status_at(&log, at(3, 4), 2);
    assert!(
        adopting.landed(),
        "the hold stood through the refused write"
    );
    assert_eq!(marks(&all(&log)), [TERM, 1, 2]);
}

#[test]
fn a_status_refused_at_the_membership_call_tells_nothing_inside_it() {
    let (log, told) = counted(Log::new(16));
    log.term_rose(3);
    assert_eq!(told.load(Ordering::Relaxed), 0, "told at the term's start");
    let (id, from, to) = (WorkerId(7), WorkerStatus::Ready, WorkerStatus::Draining);
    let change = MembershipChange::StatusChanged {
        id,
        from,
        to,
        overloaded: false,
    };
    assert!(!log.member(None, Some(3), 1, change, None, None));
    assert_eq!(told.load(Ordering::Relaxed), 0, "told inside the call");
    log.released();
    assert_eq!(told.load(Ordering::Relaxed), 1, "the term's start");
}

#[test]
fn a_status_entry_shares_the_list_of_models_it_was_handed() {
    let log = Log::new(4);
    let handed: Arc<[String]> = ["m".to_owned(), "n".to_owned()].into();
    let (from, to) = (WorkerStatus::Ready, WorkerStatus::Draining);
    assert!(log.status(
        None,
        None,
        1,
        WorkerId(1),
        from,
        to,
        false,
        Arc::clone(&handed)
    ));
    let told = all(&log);
    let [Entry {
        event: Event::Status { models, .. },
        ..
    }] = told.as_slice()
    else {
        panic!("one status entry: {told:?}");
    };
    assert!(Arc::ptr_eq(models, &handed), "the handed list itself");
}

#[test]
fn a_same_term_restart_rejects_reused_positions_in_holds_while_reading_from_the_floor_still_works()
{
    let log = Log::new(16);
    apply(&log, at(1, 3), 1);
    apply(&log, at(2, 3), 2);
    assert!(log.holds(at(2, 3)));

    log.restart(at(2, 3)).expect("same-term replacement");
    assert!(
        !log.holds(at(2, 3)),
        "reused floor under same term must be rejected by holds"
    );
    let mut out = Vec::new();
    assert_eq!(log.read(at(2, 3), 8, &mut out), Ok(()));
    assert!(out.is_empty());

    apply(&log, at(3, 3), 3);
    assert!(!log.holds(at(2, 3)), "reused floor stays ambiguous");
    assert!(
        !log.holds(at(3, 3)),
        "later writes under a reused term must also be rejected by holds"
    );
    assert_eq!(log.read(at(2, 3), 8, &mut out), Ok(()));
    assert_eq!(places(&out), [at(3, 3)]);

    // A later non-reused term holds its own writes while the reused term stays unheld.
    apply(&log, at(4, 4), 4);
    assert!(
        !log.holds(at(3, 3)),
        "reused term stays unheld after a later term starts"
    );
    assert!(log.holds(at(4, 4)), "writes under a later term hold");

    // A restart under a higher term does not collide with prior-term positions.
    log.restart(at(4, 5)).expect("higher-term restart");
    assert!(log.holds(at(4, 5)));
}

#[cfg(feature = "controller")]
#[test]
fn a_same_term_restart_excludes_reused_term_positions_from_behind() {
    let log = Log::new(16);
    apply(&log, at(1, 3), 1);
    apply(&log, at(2, 3), 2);
    apply(&log, at(3, 3), 3);
    assert!(log.behind(at(4, 3), None));

    log.restart(at(2, 3)).expect("same-term rollback");
    assert!(
        !log.behind(at(3, 3), None),
        "rolled-back position under reused term must not count as behind"
    );
    assert!(
        !log.behind(at(4, 3), None),
        "higher position under reused term must not count as behind"
    );
    assert!(
        log.behind(at(3, 4), None),
        "higher non-reused term ahead of head still counts as behind"
    );
}

#[cfg(feature = "controller")]
#[test]
fn a_same_writer_forward_restart_preserves_holds_and_behind_while_rollback_and_other_take_mark_reused(
) {
    let take_a = Take {
        holder: "leader-a".to_owned(),
        stamp: 11,
    };
    let take_b = Take {
        holder: "leader-b".to_owned(),
        stamp: 22,
    };

    // Same-writer forward (and same-position) restarts keep `holds`, `behind`, and recorded take,
    // including across promotion to a later term.
    let log = Log::new(16);
    apply(&log, at(1, 3), 1);
    log.note_take(3, None, true, take_a.clone());
    apply(&log, at(2, 3), 2);
    log.restoring_as(Some(&(take_a.clone(), 3)), || log.restart(at(4, 3)))
        .expect("same-writer forward restart");
    assert!(log.holds(at(4, 3)), "same-writer floor stays held");
    assert!(
        log.behind(at(5, 3), None),
        "same-writer behind cursor still waits"
    );
    assert_eq!(log.place_with_take(), (at(4, 3), Some(take_a.clone())));

    // Same-position restart from the same writer also preserves holds/behind.
    log.restoring_as(Some(&(take_a.clone(), 3)), || log.restart(at(4, 3)))
        .expect("same-writer same-position restart");
    assert!(log.holds(at(4, 3)));
    assert!(log.behind(at(5, 3), None));
    apply(&log, at(5, 3), 5);
    assert!(log.holds(at(5, 3)));
    Journal::term_rose(&log, 4);
    assert!(
        log.holds(at(4, 3)) && log.holds(at(5, 3)),
        "retained term-3 cursors remain valid in holds after promotion to term 4"
    );

    // Same-writer rollback (at.seq < head.seq) still marks term 3 reused.
    let rollback = Log::new(16);
    apply(&rollback, at(1, 3), 1);
    rollback.note_take(3, None, true, take_a.clone());
    apply(&rollback, at(2, 3), 2);
    apply(&rollback, at(3, 3), 3);
    rollback
        .restoring_as(Some(&(take_a.clone(), 3)), || rollback.restart(at(2, 3)))
        .expect("same-writer rollback");
    assert!(!rollback.holds(at(2, 3)), "rollback must mark term reused");
    assert!(
        !rollback.behind(at(3, 3), None),
        "rollback must exclude term from behind"
    );

    // Different take under the same term marks term 3 reused, and a later same-writer forward
    // restart from take_b must preserve that mark.
    let diverged = Log::new(16);
    apply(&diverged, at(1, 3), 1);
    diverged.note_take(3, None, true, take_a.clone());
    diverged
        .restoring_as(Some(&(take_b.clone(), 3)), || diverged.restart(at(3, 3)))
        .expect("other-take forward restart");
    assert!(!diverged.holds(at(3, 3)));
    assert!(!diverged.behind(at(4, 3), None));
    assert_eq!(diverged.place_with_take(), (at(3, 3), Some(take_b.clone())));
    diverged
        .restoring_as(Some(&(take_b.clone(), 3)), || diverged.restart(at(5, 3)))
        .expect("follow-up same-writer restart after reuse");
    assert!(
        !diverged.holds(at(5, 3)),
        "subsequent same-writer restart must not clear earlier reused mark"
    );
    assert!(!diverged.behind(at(6, 3), None));

    // Unverified (no take) or retired-lead restarts still mark term 3 reused.
    let retired = Log::new(16);
    Journal::term_rose(&retired, 3);
    retired.note_take(3, None, false, take_a.clone());
    assert!(retired.retire_lead(3, || true));
    retired
        .restoring_as(Some(&(take_a, 3)), || retired.restart(at(3, 3)))
        .expect("retired-lead restart");
    assert!(
        !retired.holds(at(3, 3)),
        "retired lead must mark term reused"
    );
    assert!(!retired.behind(at(4, 3), None));
}

#[cfg(feature = "controller")]
#[test]
fn writer_reports_lost_after_restart_or_term_eviction() {
    use std::sync::{Mutex, Weak};

    let take_a = Take {
        holder: "leader-a@10.0.0.1:30100".to_owned(),
        stamp: 11,
    };
    let take_b = Take {
        holder: "leader-b@10.0.0.2:30100".to_owned(),
        stamp: 22,
    };
    let log = Log::new(2);
    apply(&log, at(1, 1), 1);
    log.note_take(1, None, true, take_a.clone());
    let restarts = log.head_and_restarts().1;
    assert_eq!(log.writer(restarts, 1), Some(Some(take_a.clone())));
    let same_holder_other_stamp = Take {
        holder: take_a.holder.clone(),
        stamp: 99,
    };
    assert!(log.holds_of(at(1, 1), Some(&take_a)));
    assert!(log.holds_of(at(1, 1), None));
    assert!(!log.holds_of(at(1, 1), Some(&take_b)));
    assert!(!log.holds_of(at(1, 1), Some(&same_holder_other_stamp)));
    assert!(log.behind(at(2, 1), Some(&take_a)));
    assert!(log.behind(at(2, 1), None));
    assert!(!log.behind(at(2, 1), Some(&take_b)));
    assert!(!log.behind(at(2, 1), Some(&same_holder_other_stamp)));

    // Evicting term 1 removes its take and must report None.
    apply(&log, at(2, 2), 2);
    log.note_take(2, None, true, take_b.clone());
    apply(&log, at(3, 2), 3);
    apply(&log, at(4, 2), 4);
    assert_eq!(log.floor().term, 2);
    assert_eq!(log.writer(restarts, 1), None);
    assert_eq!(log.writer(restarts, 2), Some(Some(take_b.clone())));

    // A restart invalidates the pinned restart counter even for the same term.
    log.restoring_as(Some(&(take_b.clone(), 2)), || log.restart(at(5, 2)))
        .expect("restarted");
    assert_eq!(log.writer(restarts, 2), None);
    assert_eq!(
        log.writer(log.head_and_restarts().1, 2),
        Some(Some(take_b.clone()))
    );

    // Scoped term_rose notes its take atomically before on_watched wakes watchers.
    let seen = Arc::new(Mutex::new(Vec::<(Position, Option<Take>)>::new()));
    let slot: Arc<Mutex<Option<Weak<Log>>>> = Arc::new(Mutex::new(None));
    let (seen_cb, slot_cb) = (Arc::clone(&seen), Arc::clone(&slot));
    let promoted = Arc::new(Log::new(8).on_watched(move || {
        let log = slot_cb
            .lock()
            .expect("slot")
            .as_ref()
            .and_then(Weak::upgrade);
        if let Some(log) = log {
            let head = log.head();
            seen_cb
                .lock()
                .expect("seen")
                .push((head, log.writer(0, head.term).flatten()));
        }
    }));
    *slot.lock().expect("slot") = Some(Arc::downgrade(&promoted));
    promoted.restoring_as(Some(&(take_a.clone(), 1)), || {
        Journal::term_rose(&*promoted, 1);
        Journal::released(&*promoted);
    });
    assert_eq!(
        seen.lock().expect("seen").as_slice(),
        &[(Position { seq: 1, term: 1 }, Some(take_a))]
    );
}
