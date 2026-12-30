use super::*;
use crate::store::WorkerFacts;

const MICRO: Duration = Duration::from_micros(1);

fn taken() -> (Elector, TickOutcome) {
    let mut taker =
        Elector::alone("a@127.0.0.1:1", unhurried()).expect("the settings are in order");
    let tick = taker.tick(Instant::now()).expect("the take");
    assert_eq!(tick, TickOutcome::Acquired { term: 1 });
    (taker, tick)
}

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
    reported(&taker, &tick, &fresh);
    assert!(fresh.list_unproven(now));
    assert!(
        !fresh.list_unproven(now + bound),
        "a later opening moved the bound"
    );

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
    // Each step began half a second before its report, past the renew deadline and inside the
    // duration, so the fence reads closed at every report.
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
        assert!(
            store.list_unproven(now + 100 * bound),
            "step {step} left the word a bound"
        );
    }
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
            .tick_with_readiness(saw, false, |term, _, synced| {
                super::super::taken(&store, term, synced)
            })
            .expect("first look"),
        TickOutcome::Acquired { .. }
    ));

    let attempt_at = saw + 2 * settings.renew_period;
    assert!(standby
        .tick_taking(attempt_at, |term, synced| {
            super::super::taken(&store, term, synced)
        })
        .is_err());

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
