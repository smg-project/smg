//! Queue the words before startup to keep the test independent of thread scheduling.

use std::io;

use super::*;

#[test]
fn an_election_dropped_without_a_stop_gives_the_lease_up_and_ends() {
    let mut lease = MemoryLease::new();
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(50),
        renew_deadline: Duration::from_millis(400),
    };
    let candidate = Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", settings)
        .expect("the settings are in order");
    let fence = candidate.fence();
    let (standing, _stood) = watch::channel(ElectionObservation::default());
    let mut running = start(candidate, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the take", || fence.leader_term(Instant::now()) == Some(1));

    let mut end = running.end.take().expect("the end was not seen yet");
    drop(running);
    until("the thread's end", || end.try_recv().is_ok());
    assert_eq!(fence.leader_term(Instant::now()), None);
    let stored = lease.read().expect("a read");
    assert!(
        stored.is_some_and(|record| record.holder.is_empty()),
        "the lease is free"
    );
}

struct PanicsAfterTake {
    lease: MemoryLease,
    armed: Arc<AtomicBool>,
    took: bool,
}

impl LeaseBackend for PanicsAfterTake {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        assert!(
            !self.took || !self.armed.load(Ordering::SeqCst),
            "the read after the take panics"
        );
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        let written = self.lease.write(expected, record)?;
        if written == ConditionalWriteOutcome::Done && !record.holder.is_empty() {
            self.took = true;
        }
        Ok(written)
    }

    fn place(&self) -> String {
        self.lease.place()
    }
}

#[test]
fn a_panicking_step_closes_its_fence_and_releases_before_the_thread_ends() {
    let mut lease = MemoryLease::new();
    let armed = Arc::new(AtomicBool::new(false));
    let released = LeaseRecord {
        term: 1,
        ..LeaseRecord::default()
    };
    assert_eq!(
        lease.write(None, &released).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(50),
        renew_deadline: Duration::from_millis(400),
    };
    let candidate = Elector::new(
        Box::new(PanicsAfterTake {
            lease: lease.clone(),
            armed: armed.clone(),
            took: false,
        }),
        "a@127.0.0.1:1",
        settings,
    )
    .expect("the settings are in order");
    let fence = candidate.fence();
    let (standing, _stood) = watch::channel(ElectionObservation::default());
    let running = start(candidate, Arc::new(MemoryStore::new()), standing).expect("a thread");
    thread::sleep(Duration::from_millis(100));
    until("the take", || fence.leader_term(Instant::now()) == Some(2));
    armed.store(true, Ordering::SeqCst);

    ended(running);
    assert_eq!(fence.leader_term(Instant::now()), None);
    let stored = lease.read().expect("a read");
    assert!(
        stored.is_some_and(|record| record.holder.is_empty()),
        "the lease is free"
    );
}

#[test]
fn an_election_dropped_while_a_door_is_held_gives_the_lease_up_and_ends() {
    let mut lease = MemoryLease::new();
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(50),
        renew_deadline: Duration::from_millis(400),
    };
    let candidate = Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", settings)
        .expect("the settings are in order");
    let fence = candidate.fence();
    let (standing, _stood) = watch::channel(ElectionObservation::default());
    let mut running = start(candidate, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the take", || fence.leader_term(Instant::now()) == Some(1));

    let door = running.door();
    let mut end = running.end.take().expect("the end was not seen yet");
    drop(running);
    until("the thread's end", || end.try_recv().is_ok());
    assert_eq!(fence.leader_term(Instant::now()), None);
    let stored = lease.read().expect("a read");
    assert!(
        stored.is_some_and(|record| record.holder.is_empty()),
        "the lease is free"
    );
    door.saw(7).expect("a term that leaves one to take");
    let refused = door
        .saw(TERM_CEILING - 1)
        .expect_err("no term is left to take");
    assert!(
        matches!(refused, ElectError::Term(next) if next == TERM_CEILING),
        "{refused}"
    );
}

struct Stop {
    releases: Vec<Duration>,
    took: Duration,
    free: bool,
}

#[test]
fn a_stop_queued_behind_the_logs_leave_ends_the_loop_with_no_further_take() {
    let name = "a@127.0.0.1:1";
    let store = followed(5);
    let elector = Elector::alone(name, unhurried()).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping_behind(elector, Arc::clone(&store), standing, vec![Word::Stop]);
    let text = looping.ended();
    assert_eq!(store.term(), 1, "{text}");
    assert_eq!(store.followed(), Some(5), "{text}");
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 5,
            looked: true,
            takeovers: [0; 2],
        }
    );
    assert_eq!(lines_with(&text, "started no term"), 1, "{text}");
    assert_eq!(lines_with(&text, RETAKES), 1, "{text}");
    assert_eq!(lines_with(&text, ": leading"), 0, "{text}");
}

#[test]
fn a_stop_queued_behind_a_words_leave_ends_the_loop_with_no_further_take() {
    let name = "a@127.0.0.1:1";
    let store = Arc::new(MemoryStore::new());
    let elector = Elector::alone(name, unhurried()).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let ahead = vec![Word::StepDown(None), Word::Stop, Word::StepDown(Some(7))];
    let looping = looping_behind(elector, Arc::clone(&store), standing, ahead);
    let text = looping.ended();
    assert_eq!(store.term(), 1, "{text}");
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 1,
            looked: true,
            takeovers: [0; 2],
        }
    );
    assert_eq!(lines_with(&text, RETAKES), 1, "{text}");
    assert_eq!(lines_with(&text, ": leading"), 1, "{text}");
}

#[test]
fn a_stop_queued_behind_a_said_terms_leave_ends_the_loop_with_no_further_take() {
    let name = "a@127.0.0.1:1";
    let store = Arc::new(MemoryStore::new());
    let elector = Elector::alone(name, unhurried()).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let ahead = vec![Word::StepDown(Some(7)), Word::Stop];
    let looping = looping_behind(elector, Arc::clone(&store), standing, ahead);
    let text = looping.ended();
    assert_eq!(store.term(), 1, "{text}");
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 7,
            looked: true,
            takeovers: [0; 2],
        }
    );
    assert_eq!(lines_with(&text, RETAKES), 1, "{text}");
    assert_eq!(lines_with(&text, ": leading"), 1, "{text}");
}

#[test]
fn a_stop_queued_behind_a_hand_over_and_a_said_term_ends_the_loop_with_no_further_take() {
    let name = "a@127.0.0.1:1";
    let store = Arc::new(MemoryStore::new());
    let elector = Elector::alone(name, unhurried()).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let ahead = vec![Word::HandOver(1, None), Word::StepDown(Some(7)), Word::Stop];
    let looping = looping_behind(elector, Arc::clone(&store), standing, ahead);
    let text = looping.ended();
    assert_eq!(store.term(), 1, "{text}");
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 7,
            looked: true,
            takeovers: [0; 2],
        }
    );
    assert_eq!(lines_with(&text, RETAKES), 1, "{text}");
    assert_eq!(left_under(&text), [None], "{text}");
    assert_eq!(lines_with(&text, ": leading"), 1, "{text}");
}

#[test]
fn a_channel_closed_behind_a_hand_over_ends_the_loop_with_no_further_take() {
    let name = "a@127.0.0.1:1";
    let store = Arc::new(MemoryStore::new());
    let elector = Elector::alone(name, unhurried()).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let ahead = vec![Word::HandOver(1, None)];
    let looping = looping_on(elector, Arc::clone(&store), standing, ahead, true);
    let text = looping.ended();
    assert_eq!(store.term(), 1, "{text}");
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 1,
            looked: true,
            takeovers: [0; 2],
        }
    );
    assert_eq!(left_under(&text), [None], "{text}");
    assert_eq!(lines_with(&text, ": leading"), 1, "{text}");
}

#[test]
fn a_stop_queued_behind_a_named_successor_ends_the_loop_with_no_take() {
    let leader = "x@127.0.0.1:9";
    let held = LeaseRecord {
        holder: leader.to_owned(),
        term: 1,
        acquired_at_micros: 1,
        renewed_at_micros: 1,
        duration_ms: 60_000,
        ..LeaseRecord::default()
    };
    let released = LeaseRecord {
        holder: String::new(),
        term: 1,
        acquired_at_micros: 1,
        renewed_at_micros: 2,
        duration_ms: 30_000,
        released_by: Some((leader.to_owned(), 1)),
    };
    let take = held.take();
    for closed in [false, true] {
        let lease = Losable::default();
        lease.put(&held);
        lease.ahead([Ahead::Read(None), Ahead::Read(Some(released.clone()))]);
        let store = Arc::new(MemoryStore::new());
        let elector = Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", unhurried())
            .expect("the settings are in order");
        let (standing, stood) = watch::channel(ElectionObservation::default());
        let mut ahead = vec![Word::Named(true, 1, take.clone())];
        if !closed {
            ahead.push(Word::Stop);
        }
        let looping = looping_on(elector, Arc::clone(&store), standing, ahead, closed);
        let text = looping.ended();
        assert_eq!(store.term(), 0, "closed={closed}: {text}");
        assert_eq!(lease.landed(), 0, "closed={closed}: {text}");
        assert_eq!(
            *stood.borrow(),
            ElectionObservation {
                holder: String::new(),
                term: 1,
                looked: true,
                takeovers: [0; 2],
            },
            "closed={closed}: {text}"
        );
    }
}

struct LandsAcquireThenErrors {
    lease: MemoryLease,
    errored: bool,
}

impl LeaseBackend for LandsAcquireThenErrors {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        let outcome = self.lease.write(expected, record)?;
        if !self.errored && outcome == ConditionalWriteOutcome::Done && !record.is_released() {
            self.errored = true;
            return Err(ElectError::Io {
                place: self.place(),
                source: io::Error::other("reply lost after commit"),
            });
        }
        Ok(outcome)
    }

    fn place(&self) -> String {
        self.lease.place()
    }
}

#[test]
fn a_stop_behind_a_delayed_nomination_releases_a_landed_pending_take() {
    let leader = "x@127.0.0.1:9";
    let take = Take {
        holder: leader.to_owned(),
        stamp: 1,
    };
    for (waits_required, expected_term, expected_wait_ms) in
        [(false, 2_u64, 0_u64), (true, 1, 120_000)]
    {
        let mut lease = MemoryLease::new();
        if !waits_required {
            let released = LeaseRecord {
                holder: String::new(),
                term: 1,
                acquired_at_micros: 1,
                renewed_at_micros: 2,
                duration_ms: 0,
                released_by: Some((leader.to_owned(), 1)),
            };
            assert_eq!(
                lease.write(None, &released).expect("seed"),
                ConditionalWriteOutcome::Done
            );
        }
        let store = Arc::new(MemoryStore::new());
        let elector = Elector::new(
            Box::new(LandsAcquireThenErrors {
                lease: lease.clone(),
                errored: false,
            }),
            "a@127.0.0.1:1",
            unhurried(),
        )
        .expect("the settings are in order");
        let fence = elector.fence();
        let (standing, _stood) = watch::channel(ElectionObservation::default());
        let ahead = vec![Word::Named(true, 1, take.clone()), Word::Stop];
        let looping = looping_behind(elector, Arc::clone(&store), standing, ahead);
        let text = looping.ended();
        assert_eq!(store.term(), 0, "waits={waits_required}: {text}");
        assert_eq!(
            fence.leader_term(Instant::now()),
            None,
            "waits={waits_required}: {text}"
        );
        let record = lease.read().expect("read").expect("record");
        assert!(record.is_released(), "waits={waits_required}: {record:?}");
        assert_eq!(
            record.term, expected_term,
            "waits={waits_required}: {record:?}"
        );
        assert_eq!(
            record.released_by,
            Some(("a@127.0.0.1:1".to_owned(), expected_term)),
            "waits={waits_required}: {record:?}"
        );
        if waits_required {
            assert!(
                (expected_wait_ms.saturating_sub(1_000)..=expected_wait_ms)
                    .contains(&record.duration_ms),
                "waits={waits_required}: {record:?}"
            );
        } else {
            assert_eq!(record.duration_ms, 0, "waits={waits_required}: {record:?}");
        }
    }
}

#[test]
fn a_stop_that_finds_the_lease_moved_says_so_and_releases_nothing() {
    const MOVED: &str = "the lease moved; the fence is closed";
    let settings = ElectionSettings {
        duration: Duration::from_secs(60),
        renew_period: Duration::from_secs(20),
        renew_deadline: Duration::from_secs(40),
    };
    let store = Losable::default();
    let holder = Elector::new(Box::new(store.clone()), "a@127.0.0.1:1", settings)
        .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let leading = looping(holder, standing);
    until("the take", || stood.borrow().holder == "a@127.0.0.1:1");
    let theirs = LeaseRecord {
        holder: "b@127.0.0.1:2".to_owned(),
        term: 2,
        duration_ms: 60_000,
        ..LeaseRecord::default()
    };
    store.put(&theirs);
    let (moved, text) = leading.stopped_with(MOVED);
    assert_eq!(moved, 1, "{text}");
    let line = text
        .lines()
        .find(|line| line.contains(MOVED))
        .expect("the line");
    assert!(
        line.split_whitespace().any(|field| field == "term=1"),
        "{line}"
    );
    assert!(!text.contains("the lease is released"), "{text}");
    let mut lease = store.clone();
    assert_eq!(lease.read().expect("a read"), Some(theirs));

    let follower = Elector::new(Box::new(store.clone()), "c@127.0.0.1:3", settings)
        .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let following = looping(follower, standing);
    until("the first look", || stood.borrow().looked);
    let (moved, text) = following.stopped_with(MOVED);
    assert_eq!(moved, 0, "{text}");

    let quiet = Elector::new(Box::new(MemoryLease::new()), "d@127.0.0.1:4", settings)
        .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let released = looping(quiet, standing);
    until("the take", || stood.borrow().holder == "d@127.0.0.1:4");
    let (moved, text) = released.stopped_with(MOVED);
    assert_eq!(moved, 0, "{text}");
    assert!(text.contains("the lease is released"), "{text}");
}

#[test]
fn a_release_read_again_at_a_stop_is_counted_by_the_last_standing() {
    let store = Losable::default();
    let holder = Elector::new(Box::new(store.clone()), "a@127.0.0.1:1", unhurried())
        .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let leading = looping(holder, standing);
    until("the take", || stood.borrow().holder == "a@127.0.0.1:1");
    assert_eq!(stood.borrow().term, 1);
    store.ahead([Ahead::Write(LeaseRecord {
        term: 9,
        ..LeaseRecord::default()
    })]);
    let (released, text) = leading.stopped_with("the lease is released");
    assert_eq!(released, 1, "{text}");
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 9,
            looked: true,
            takeovers: [0; 2],
        },
        "{text}"
    );
}

fn stopped_over(failing: u32, stalled: Duration, renew_period: Duration) -> Stop {
    let mut lease = MemoryLease::new();
    let releases = Arc::new(Mutex::new(Vec::new()));
    let store = FailsReleases {
        lease: lease.clone(),
        failing,
        stalled,
        releases: Arc::clone(&releases),
    };
    let settings = ElectionSettings {
        duration: renew_period * 6,
        renew_period,
        renew_deadline: renew_period * 4,
    };
    let candidate = Elector::new(Box::new(store), "a@127.0.0.1:1", settings)
        .expect("the settings are in order");
    let fence = candidate.fence();
    let (standing, _stood) = watch::channel(ElectionObservation::default());
    let running = start(candidate, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the take", || fence.leader_term(Instant::now()) == Some(1));
    let stopped = Instant::now();
    running.stop();
    ended(running);
    let took = stopped.elapsed();
    let free = lease
        .read()
        .expect("a read")
        .is_some_and(|record| record.holder.is_empty());
    let releases = releases
        .lock()
        .iter()
        .map(|began| began.duration_since(stopped))
        .collect();
    Stop {
        releases,
        took,
        free,
    }
}

#[test]
fn a_release_that_fails_is_tried_again_a_renew_period_after_it_began() {
    unheld(
        "a release that fails",
        Duration::from_secs(1),
        failed_releases_tried_again,
    );
}

fn failed_releases_tried_again() {
    let period = Duration::from_secs(2);
    let stop = stopped_over(u32::MAX, period, period);
    assert_eq!(stop.releases.len(), 3);
    assert!(!stop.free);
    assert!(
        stop.releases[1] >= period && stop.releases[2] >= period * 2,
        "the releases began {:?} after the stop",
        stop.releases
    );
    // The first stall consumes the whole period. Neither it nor the final attempt should
    // incur another pause. The upper bounds allow one second of slack.
    bound!(
        stop.releases[1] < period + period / 2,
        "the second release began {:?} after the stop",
        stop.releases[1]
    );
    bound!(
        stop.took < period * 2 + period / 2,
        "the thread ended {:?} after its stop",
        stop.took
    );

    let stop = stopped_over(2, Duration::ZERO, Duration::from_millis(20));
    assert_eq!(stop.releases.len(), 3);
    assert!(stop.free, "the third write releases");

    let stop = stopped_over(0, Duration::ZERO, period);
    assert_eq!(stop.releases.len(), 1);
    assert!(stop.free);
    bound!(
        stop.took < period,
        "the thread ended {:?} after its stop",
        stop.took
    );
}

#[test]
fn two_candidates_over_one_lease_lead_follow_and_hand_over_at_a_stop() {
    unheld(
        "two candidates over one lease",
        Duration::from_millis(600),
        two_candidates_hand_over_at_a_stop,
    );
}

fn two_candidates_hand_over_at_a_stop() {
    let lease = MemoryLease::new();
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(50),
        renew_deadline: Duration::from_millis(400),
    };
    let candidate = |identity: &str| {
        Elector::new(Box::new(lease.clone()), identity, settings)
            .expect("the settings are in order")
    };
    let (first, second) = (candidate("a@127.0.0.1:1"), candidate("b@127.0.0.1:2"));
    let (first_fence, second_fence) = (first.fence(), second.fence());
    let fences = [&*first_fence, &*second_fence];
    let (first_store, second_store) = (Arc::new(MemoryStore::new()), Arc::new(MemoryStore::new()));
    let (first_standing, first_stood) = watch::channel(ElectionObservation::default());
    let (second_standing, second_stood) = watch::channel(ElectionObservation::default());

    let first_running = start(first, Arc::clone(&first_store), first_standing).expect("a thread");
    wait_for("the first take", fences, || {
        first_stood.borrow().looked && first_fence.leader_term(Instant::now()) == Some(1)
    });
    assert_eq!(first_store.term(), 1);
    assert_eq!(first_stood.borrow().holder, "a@127.0.0.1:1");

    let second_running =
        start(second, Arc::clone(&second_store), second_standing).expect("a thread");
    wait_for("the second's first look", fences, || {
        second_stood.borrow().looked
    });
    let (holder, term) = {
        let look = second_stood.borrow();
        (look.holder.clone(), look.term)
    };
    bound!(
        holder == "a@127.0.0.1:1" && term == 1,
        "the second's first look names {holder:?} under term {term}"
    );
    assert_eq!(second_store.term(), 0, "a follower holds no term");

    first_running.stop();
    // The take raises the store term before stamping the fence, so both read 2 once it opens.
    wait_for("the hand-over", fences, || {
        second_fence.leader_term(Instant::now()) == Some(2) && second_store.term() == 2
    });
    ended(first_running);
    assert_eq!(first_fence.leader_term(Instant::now()), None);
    assert_eq!(
        *first_stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 1,
            looked: true,
            takeovers: [0; 2],
        },
        "a stopped replica names nobody"
    );

    second_running.stop();
    ended(second_running);
    assert_eq!(second_fence.leader_term(Instant::now()), None);
    let mut reader = candidate("c@127.0.0.1:3");
    reader.tick(Instant::now()).expect("a look");
    assert_eq!(
        reader.observed().map(|record| record.term),
        Some(3),
        "the free lease is taken at once under the next term"
    );
}
