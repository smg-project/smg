//! What the loop's reports tell the store of the list a take leads: that
//! it is unproven where the replica's first take finds no row and proven
//! where it finds one, that a later take turns nothing, and that its bound
//! counts once, from the step that first finds the lead open.

use super::*;
use crate::store::WorkerFacts;

/// One step of the store's clock.
const MICRO: Duration = Duration::from_micros(1);

/// A candidate alone over its lease, and its take of term 1.
fn taken() -> (Elector, TickOutcome) {
    let mut taker =
        Elector::alone("a@127.0.0.1:1", unhurried()).expect("the settings are in order");
    let tick = taker.tick(Instant::now()).expect("the take");
    assert_eq!(tick, TickOutcome::Acquired { term: 1 });
    (taker, tick)
}

/// The report of `taker`'s `tick` over `store`, as the loop makes it.
fn reported(taker: &Elector, tick: &TickOutcome, store: &MemoryStore) {
    if let TickOutcome::Acquired { term } = tick {
        super::super::taken(store, *term, taker.took_over() != Some(false));
    }
    super::super::report(
        taker,
        tick,
        store,
        &mut String::new(),
        &mut super::super::Streak::default(),
        &mut false,
    );
}

#[test]
fn a_first_take_bears_the_list_by_the_rows_it_finds_and_a_later_take_turns_nothing() {
    // A fresh run: its store holds no row. A candidate alone leads at its
    // take, so the take's own step dates the bound.
    let (taker, tick) = taken();
    let fresh = MemoryStore::new();
    reported(&taker, &tick, &fresh);
    let now = Instant::now();
    let bound = MemoryStore::UNPROVEN_FOR;
    assert_eq!((fresh.term(), fresh.list_unproven(now)), (1, true));
    assert!(
        !fresh.list_unproven(now + bound),
        "the take's step dated no bound"
    );
    // The replica's next take, over no row still: a lead given up and
    // taken again proved nothing, and its opening dates nothing anew.
    reported(&taker, &tick, &fresh);
    assert!(fresh.list_unproven(now));
    assert!(
        !fresh.list_unproven(now + bound),
        "a later opening moved the bound"
    );

    // A standby's store holds its leader's row at its first take.
    let (taker, tick) = taken();
    let standby = MemoryStore::new();
    standby.upsert(WorkerFacts {
        key: "http://w0:8000".to_owned(),
        engine: "http://w0:8000".to_owned(),
        incarnation: 1,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    });
    reported(&taker, &tick, &standby);
    let now = Instant::now();
    assert_eq!((standby.term(), standby.list_unproven(now)), (1, false));
}

#[test]
fn a_list_is_unproven_for_its_whole_bound_from_where_the_lead_opens() {
    // A take of a lease that holds no record waits to lead: its lead opens
    // one renew deadline after the take's write.
    let settings = brisk();
    let mut taker = Elector::new(Box::new(MemoryLease::new()), "a@127.0.0.1:1", settings)
        .expect("the settings are in order");
    let store = MemoryStore::new();
    let (mut following, mut streak, mut leading) =
        (String::new(), super::super::Streak::default(), false);
    let bound = MemoryStore::UNPROVEN_FOR;
    let took = Instant::now();
    let tick = taker
        .tick_taking(took, |term, synced| {
            super::super::taken(&store, term, synced)
        })
        .expect("the take");
    assert_eq!(tick, TickOutcome::Acquired { term: 1 });
    super::super::report(
        &taker,
        &tick,
        &store,
        &mut following,
        &mut streak,
        &mut leading,
    );
    assert!(taker.waits_to_lead() && !leading);
    // The loop's steps, a renew period apart, to the first that finds the
    // fence open: the lead opens there, between the two instants kept.
    // Until then the word bears no bound: no clock reads it passed.
    let (before, after) = loop {
        assert!(
            store.list_unproven(took + 2 * bound),
            "the word bears a bound ahead of the lead's opening"
        );
        thread::sleep(settings.renew_period);
        let tick = taker.tick(Instant::now()).expect("a renewal");
        let before = Instant::now();
        super::super::report(
            &taker,
            &tick,
            &store,
            &mut following,
            &mut streak,
            &mut leading,
        );
        if leading {
            break (before, Instant::now());
        }
        assert!(
            took.elapsed() < Duration::from_secs(20),
            "the lead did not open in 20 s"
        );
    };
    let waited = after.duration_since(took);
    assert!(
        waited >= settings.renew_deadline,
        "the lead opened {waited:?} behind its take"
    );
    // No probe runs and no row is written before the lead opens. The list
    // stays unproven for its whole bound from there, and no longer.
    assert!(
        store.list_unproven(before + bound - MICRO),
        "the lead opened {waited:?} behind its take, and the list reads proven inside {bound:?} \
         from there"
    );
    assert!(
        !store.list_unproven(after + bound),
        "the list reads unproven {bound:?} behind the step that opened the lead"
    );
}

#[test]
fn a_take_that_opens_no_lead_keeps_the_list_unproven_with_no_bound() {
    // A holder's release is taken at once and waits for nobody. Each step
    // here began half a second before its report, as over a store that
    // answers slowly: past the renew deadline and inside the duration. The
    // fence reads closed at every report, so the replica holds the lease
    // and leads nobody.
    let settings = brisk();
    let slow = Duration::from_millis(500);
    assert!(settings.renew_deadline < slow && slow < settings.duration);
    let mut lease = MemoryLease::new();
    let released = LeaseRecord {
        term: 1,
        ..LeaseRecord::default()
    };
    assert_eq!(
        lease.write(None, &released).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut taker = Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", settings)
        .expect("the settings are in order");
    let store = MemoryStore::new();
    let (mut following, mut streak, mut leading) =
        (String::new(), super::super::Streak::default(), false);
    let bound = MemoryStore::UNPROVEN_FOR;
    for step in 0..4 {
        let began = Instant::now()
            .checked_sub(slow)
            .expect("the clock is past its first second");
        let tick = taker
            .tick_taking(began, |term, synced| {
                super::super::taken(&store, term, synced)
            })
            .expect("a step");
        let made = if step == 0 {
            TickOutcome::Acquired { term: 2 }
        } else {
            TickOutcome::Renewed { term: 2 }
        };
        assert_eq!(tick, made, "step {step}");
        super::super::report(
            &taker,
            &tick,
            &store,
            &mut following,
            &mut streak,
            &mut leading,
        );
        let now = Instant::now();
        assert!(
            !leading && taker.fence().leader_term(now).is_none(),
            "step {step} leads"
        );
        // Nothing can prove the list while nobody leads: the word bears no
        // bound, and no clock reads it passed.
        assert!(
            store.list_unproven(now + 100 * bound),
            "step {step} left the word a bound"
        );
    }
    // A renewal that lands under its deadline opens the lead. Its step
    // dates the word: the bound counts from there.
    let before = Instant::now();
    let tick = taker.tick(before).expect("a renewal");
    assert_eq!(tick, TickOutcome::Renewed { term: 2 });
    super::super::report(
        &taker,
        &tick,
        &store,
        &mut following,
        &mut streak,
        &mut leading,
    );
    let after = Instant::now();
    assert!(leading && taker.fence().leader_term(after).is_some());
    assert!(store.list_unproven(before + bound - MICRO));
    assert!(!store.list_unproven(after + bound));
}

#[test]
fn an_unsynced_standby_starts_unproven_over_a_row_and_a_synced_one_starts_proven() {
    let settings = ElectionSettings::default();
    let t0 = Instant::now() + Duration::from_secs(3_600);
    for (unsynced, expected_unproven) in [(Some(false), false), (Some(true), true), (None, true)] {
        let lease = MemoryLease::new();
        let mut leader =
            Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", settings).expect("settings");
        assert_eq!(
            leader.tick(t0).expect("leader takes"),
            TickOutcome::Acquired { term: 1 }
        );
        let opened = t0 + settings.renew_deadline;
        assert_eq!(
            leader.tick(opened).expect("leader opens"),
            TickOutcome::Renewed { term: 1 }
        );
        assert!(leader.release().expect("leader releases"));
        let mut standby =
            Elector::new(Box::new(lease.clone()), "b@127.0.0.1:2", settings).expect("settings");
        standby.unsynced_at(move |_| unsynced);
        let store = MemoryStore::new();
        store.upsert(WorkerFacts {
            key: "http://w0:8000".to_owned(),
            engine: "http://w0:8000".to_owned(),
            incarnation: 1,
            models: vec!["model-a".to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        });
        let saw = opened + settings.renew_period;
        let first = standby
            .tick_taking(saw, |term, synced| {
                super::super::taken(&store, term, synced)
            })
            .expect("first look");
        let tick = if matches!(first, TickOutcome::Acquired { .. }) {
            first
        } else {
            standby
                .tick_taking(saw + 2 * settings.renew_period, |term, synced| {
                    super::super::taken(&store, term, synced)
                })
                .expect("standby takes")
        };
        assert_eq!(tick, TickOutcome::Acquired { term: 2 });
        assert_eq!(
            store.list_unproven(Instant::now()),
            expected_unproven,
            "unsynced: {unsynced:?}"
        );
    }
}

#[test]
fn a_rejected_unsynced_takeover_keeps_the_list_unproven_on_retry() {
    let settings = ElectionSettings::default();
    let t0 = Instant::now() + Duration::from_secs(3_600);
    for proven_before in [false, true] {
        let lease = MemoryLease::new();
        let mut leader =
            Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", settings).expect("settings");
        assert_eq!(
            leader.tick(t0).expect("leader takes"),
            TickOutcome::Acquired { term: 1 }
        );
        let opened = t0 + settings.renew_deadline;
        assert_eq!(
            leader.tick(opened).expect("leader opens"),
            TickOutcome::Renewed { term: 1 }
        );
        assert!(leader.release().expect("leader releases"));

        let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
        let source = MemoryStore::new();
        let change = source.upsert(WorkerFacts {
            key: "http://w0:8000".to_owned(),
            engine: "http://w0:8000".to_owned(),
            incarnation: 1,
            models: vec!["model-a".to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        });
        let (epoch, row) = (MemoryStore::epoch(&source), source.row(change.id()));
        if proven_before {
            store.lead_taken(1, true);
            store.lead_opened(Instant::now());
            store.list_proven();
        }
        let start = Position { seq: 1, term: 5 };
        {
            let _place = log.adopt(start).expect("followed term");
            store.follow_term(start);
        }
        let next = Position { seq: 2, term: 5 };
        {
            let _place = log.adopt(next).expect("followed row");
            store.follow(next, epoch, change, row);
        }
        assert_eq!(store.followed(), Some(5));

        let mut standby =
            Elector::new(Box::new(lease.clone()), "b@127.0.0.1:2", settings).expect("settings");
        standby.unsynced_at(|_| Some(true));
        let saw = opened + settings.renew_period;
        let _ = standby
            .tick_taking(saw, |term, synced| {
                super::super::taken(&store, term, synced)
            })
            .expect("first look");
        let rejected = standby
            .tick_taking(saw + 2 * settings.renew_period, |term, synced| {
                super::super::taken(&store, term, synced)
            })
            .expect("rejected take");
        assert_eq!(rejected, TickOutcome::Acquired { term: 2 });
        assert_eq!(standby.took_over(), Some(false));
        assert_eq!(store.followed(), Some(5));

        // Step down above the followed term, as run_loop does on a rejected take (releases too).
        let left_at = saw + 3 * settings.renew_period;
        assert!(standby
            .step_down(Some(5), left_at)
            .expect("floor above followed"));
        let retake_at = left_at + settings.duration + 3 * settings.renew_period;
        let retaken = standby
            .tick_taking(retake_at, |term, synced| {
                super::super::taken(&store, term, synced)
            })
            .expect("retake above followed");
        assert_eq!(retaken, TickOutcome::Acquired { term: 6 });
        assert_eq!(
            standby.took_over(),
            None,
            "retaking own release must not recount takeover (proven_before: {proven_before})"
        );
        assert_eq!(store.followed(), None);
        assert!(
            store.list_unproven(Instant::now()),
            "retry lost unsynced verdict (proven_before: {proven_before})"
        );
    }

    // Re-establishing sync with another leader after a rejected unsynced take proves the list.
    let lease = MemoryLease::new();
    let mut leader =
        Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", settings).expect("settings");
    assert_eq!(
        leader.tick(t0).expect("leader takes"),
        TickOutcome::Acquired { term: 1 }
    );
    let opened = t0 + settings.renew_deadline;
    assert_eq!(
        leader.tick(opened).expect("leader opens"),
        TickOutcome::Renewed { term: 1 }
    );
    assert!(leader.release().expect("leader releases"));
    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    let source = MemoryStore::new();
    let change = source.upsert(WorkerFacts {
        key: "http://w0:8000".to_owned(),
        engine: "http://w0:8000".to_owned(),
        incarnation: 1,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    });
    let (epoch, row) = (MemoryStore::epoch(&source), source.row(change.id()));
    let start = Position { seq: 1, term: 5 };
    {
        let _place = log.adopt(start).expect("followed term");
        store.follow_term(start);
    }
    let next = Position { seq: 2, term: 5 };
    {
        let _place = log.adopt(next).expect("followed row");
        store.follow(next, epoch, change, row);
    }
    let unsynced = Arc::new(AtomicBool::new(true));
    let flag = Arc::clone(&unsynced);
    let mut standby =
        Elector::new(Box::new(lease.clone()), "b@127.0.0.1:2", settings).expect("settings");
    standby.unsynced_at(move |_| Some(flag.load(Ordering::Relaxed)));
    let saw = opened + settings.renew_period;
    let _ = standby
        .tick_taking(saw, |term, synced| {
            super::super::taken(&store, term, synced)
        })
        .expect("first look");
    assert_eq!(
        standby
            .tick_taking(saw + 2 * settings.renew_period, |term, synced| {
                super::super::taken(&store, term, synced)
            })
            .expect("rejected take"),
        TickOutcome::Acquired { term: 2 }
    );
    let left_at = saw + 3 * settings.renew_period;
    assert!(standby.step_down(Some(5), left_at).expect("step down"));

    // Another replica takes term 6 and releases; standby syncs with it and takes term 7 synced.
    let mut next_leader =
        Elector::new(Box::new(lease.clone()), "c@127.0.0.1:3", settings).expect("settings");
    let c_took = left_at + settings.duration + settings.renew_period;
    assert_eq!(
        next_leader.tick(c_took).expect("c takes"),
        TickOutcome::Acquired { term: 6 }
    );
    assert_eq!(
        next_leader
            .tick(c_took + settings.renew_deadline)
            .expect("c opens"),
        TickOutcome::Renewed { term: 6 }
    );
    unsynced.store(false, Ordering::Relaxed);
    assert!(matches!(
        standby
            .tick(c_took + settings.renew_deadline)
            .expect("standby follows c"),
        TickOutcome::Following { term: 6, .. }
    ));
    assert!(next_leader.release().expect("c releases"));
    let saw_c = c_took + settings.renew_deadline + settings.renew_period;
    assert_eq!(
        standby
            .tick_taking(saw_c, |term, synced| {
                super::super::taken(&store, term, synced)
            })
            .expect("synced takeover from c"),
        TickOutcome::Acquired { term: 7 }
    );
    assert!(!store.list_unproven(Instant::now()));
}

#[test]
fn a_rejected_unsynced_takeover_counts_one_takeover_across_retry() {
    let mut lease = MemoryLease::new();
    let released = LeaseRecord {
        term: 1,
        released_by: Some(("a@127.0.0.1:1".to_owned(), 1)),
        ..LeaseRecord::default()
    };
    assert_eq!(
        lease.write(None, &released).expect("write release"),
        ConditionalWriteOutcome::Done
    );

    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    let source = MemoryStore::new();
    let change = source.upsert(WorkerFacts {
        key: "http://w0:8000".to_owned(),
        engine: "http://w0:8000".to_owned(),
        incarnation: 1,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    });
    let (epoch, row) = (MemoryStore::epoch(&source), source.row(change.id()));
    let start = Position { seq: 1, term: 5 };
    {
        let _place = log.adopt(start).expect("followed term");
        store.follow_term(start);
    }
    let next = Position { seq: 2, term: 5 };
    {
        let _place = log.adopt(next).expect("followed row");
        store.follow(next, epoch, change, row);
    }

    let name = "b@127.0.0.1:2";
    let mut standby =
        Elector::new(Box::new(lease), name, brisk()).expect("the settings are in order");
    standby.unsynced_at(|_| Some(true));
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let looping = looping_over(standby, Arc::clone(&store), standing);
    until("retake above followed term", || {
        store.term() == 6 && stood.borrow().holder == name
    });
    looks(&mut stood, 3);
    assert_eq!(stood.borrow().takeovers, [1, 0]);
    assert!(store.list_unproven(Instant::now()));
    looping.stopped_with("leading");
}

#[test]
fn an_uncertain_unsynced_takeover_released_below_floor_keeps_the_list_unproven_on_retry() {
    struct ErrorsAfterFirstWrite {
        lease: MemoryLease,
        failed: bool,
    }
    impl LeaseBackend for ErrorsAfterFirstWrite {
        fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
            self.lease.read()
        }
        fn write(
            &mut self,
            expected: Option<&LeaseRecord>,
            record: &LeaseRecord,
        ) -> Result<ConditionalWriteOutcome, ElectError> {
            let outcome = self.lease.write(expected, record)?;
            if !self.failed {
                self.failed = true;
                return Err(ElectError::Io {
                    place: self.lease.place(),
                    source: std::io::Error::other("write timed out after landing"),
                });
            }
            Ok(outcome)
        }
        fn place(&self) -> String {
            self.lease.place()
        }
    }

    let settings = ElectionSettings::default();
    let t0 = Instant::now() + Duration::from_secs(3_600);
    let lease = MemoryLease::new();
    let mut leader =
        Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", settings).expect("settings");
    assert_eq!(
        leader.tick(t0).expect("leader takes"),
        TickOutcome::Acquired { term: 1 }
    );
    let opened = t0 + settings.renew_deadline;
    assert_eq!(
        leader.tick(opened).expect("leader opens"),
        TickOutcome::Renewed { term: 1 }
    );
    assert!(leader.release().expect("leader releases"));

    let store = MemoryStore::new();
    store.upsert(WorkerFacts {
        key: "http://w0:8000".to_owned(),
        engine: "http://w0:8000".to_owned(),
        incarnation: 1,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    });
    let backend = ErrorsAfterFirstWrite {
        lease: lease.clone(),
        failed: false,
    };
    let mut standby = Elector::new(Box::new(backend), "b@127.0.0.1:2", settings).expect("settings");
    standby.unsynced_at(|_| Some(true));

    let saw = opened + settings.renew_period;
    assert!(!matches!(
        standby
            .tick_with_readiness(saw, false, |term, synced| {
                super::super::taken(&store, term, synced)
            })
            .expect("first look"),
        TickOutcome::Acquired { .. }
    ));

    // Unsynced take lands on the backend but returns Err.
    let attempt_at = saw + 2 * settings.renew_period;
    assert!(standby
        .tick_taking(attempt_at, |term, synced| {
            super::super::taken(&store, term, synced)
        })
        .is_err());

    // A floor report arrives before the next tick; next tick releases the landed below-floor take.
    let floor_at = attempt_at + settings.renew_period;
    assert!(!standby.step_down(Some(5), floor_at).expect("floor report"));
    assert_eq!(
        standby
            .tick_taking(floor_at + settings.renew_period, |term, synced| {
                super::super::taken(&store, term, synced)
            })
            .expect("below-floor release"),
        TickOutcome::Waiting { term: 5 }
    );

    // Retake above the floor over this replica's own release must keep the list unproven.
    let retake_at = floor_at + settings.duration + 3 * settings.renew_period;
    assert_eq!(
        standby
            .tick_taking(retake_at, |term, synced| {
                super::super::taken(&store, term, synced)
            })
            .expect("retake above floor"),
        TickOutcome::Acquired { term: 6 }
    );
    assert!(store.list_unproven(Instant::now()));
}
