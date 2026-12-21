use super::*;

struct Stalled {
    lease: MemoryLease,
    between: Option<Box<dyn FnOnce() + Send>>,
}

impl LeaseBackend for Stalled {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        if let Some(between) = self.between.take() {
            between();
        }
        self.lease.write(expected, record)
    }

    fn place(&self) -> String {
        "stalled".to_string()
    }
}

#[test]
fn a_take_that_lands_after_a_later_holders_record_went_opens_after_that_holders_fence() {
    let settings = ElectionSettings {
        duration: Duration::from_millis(60),
        renew_period: Duration::from_millis(10),
        renew_deadline: Duration::from_millis(40),
    };
    let lease = MemoryLease::new();
    let mut c = Elector::new(Box::new(lease.clone()), "c@host:3", settings).expect("settings");
    let c_fence = c.fence();
    let removed = lease.clone();
    let (last, renewed) = mpsc::channel();
    let between = move || {
        let take = c.tick(Instant::now()).expect("take");
        assert_eq!(take, TickOutcome::Acquired { term: 1 });
        let mut rounds = 0;
        let led = loop {
            thread::sleep(settings.renew_period);
            let now = Instant::now();
            assert_eq!(
                c.tick(now).expect("renew"),
                TickOutcome::Renewed { term: 1 }
            );
            if c.fence().leader_term(now).is_some() {
                break now;
            }
            rounds += 1;
            assert!(rounds < 100, "the other holder never led");
        };
        last.send(led).expect("the case waits");
        removed.lose();
    };
    let backend = Stalled {
        lease: lease.clone(),
        between: Some(Box::new(between)),
    };
    let mut b = Elector::new(Box::new(backend), "b@host:2", settings).expect("settings");
    let take = b.tick(Instant::now()).expect("take");
    let returned = Instant::now();
    assert_eq!(take, TickOutcome::Acquired { term: 1 });
    let renewed = renewed.recv().expect("the other holder's last renewal");
    let within = renewed + settings.renew_deadline / 2;
    assert_eq!(
        b.tick(within).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(c_fence.leader_term(within), Some(1));
    assert_eq!(b.fence().leader_term(within), None);
    let closes = renewed + settings.renew_deadline;
    assert_eq!(c_fence.leader_term(closes), Some(1));
    assert_eq!(b.fence().leader_term(closes), None);
    let opens = returned + settings.renew_deadline;
    assert!(opens > closes);
    assert_eq!(
        b.tick(opens).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(b.fence().leader_term(opens), Some(1));
    assert_eq!(c_fence.leader_term(opens), None);
}

pub(super) struct Interposed {
    pub(super) lease: MemoryLease,
    pub(super) rival: Arc<Mutex<Option<LeaseRecord>>>,
}

impl LeaseBackend for Interposed {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        if let Some(rival) = self.rival.lock().take() {
            assert_eq!(
                self.lease
                    .write(expected, &rival)
                    .expect("the rival's write"),
                ConditionalWriteOutcome::Done
            );
        }
        self.lease.write(expected, record)
    }

    fn place(&self) -> String {
        "interposed".to_string()
    }
}

#[test]
fn a_take_the_rival_won_is_a_race_and_the_next_tick_follows() {
    let lease = MemoryLease::new();
    let rival = LeaseRecord {
        holder: "r@host:9".to_string(),
        term: 1,
        acquired_at_micros: 7,
        renewed_at_micros: 7,
        duration_ms: 3_000,
        ..LeaseRecord::default()
    };
    let backend = Interposed {
        lease: lease.clone(),
        rival: Arc::new(Mutex::new(Some(rival.clone()))),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(a.tick(t0).expect("tick"), TickOutcome::Raced);
    assert!(!a.is_holder());
    assert!(!a.waits_to_lead(), "a take a rival won waits for no lead");
    assert_eq!(a.fence().leader_term(t0), None);
    assert_eq!(
        a.tick(t0 + S).expect("tick"),
        TickOutcome::Following {
            holder: "r@host:9".to_string(),
            term: 1
        }
    );
    assert_eq!(lease.clone().read().expect("read"), Some(rival));
}

fn led_before_a_rivals_write(
    t0: Instant,
    theirs: impl FnOnce(LeaseRecord) -> LeaseRecord,
) -> Elector {
    let lease = MemoryLease::new();
    let rival = Arc::new(Mutex::new(None));
    let backend = Interposed {
        lease: lease.clone(),
        rival: Arc::clone(&rival),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    a.lead_at(t0);
    let mine = lease.clone().read().expect("read").expect("the record");
    *rival.lock() = Some(LeaseRecord {
        renewed_at_micros: mine.renewed_at_micros + 1,
        ..theirs(mine)
    });
    a
}

fn led_before_a_rivals_release(t0: Instant) -> Elector {
    led_before_a_rivals_write(t0, |mine| LeaseRecord {
        holder: String::new(),
        term: 9,
        duration_ms: 0,
        ..mine
    })
}

#[test]
fn a_release_that_lands_under_a_renewals_write_is_observed_at_the_read_after_it() {
    let t0 = Instant::now() + AHEAD;
    let mut a = led_before_a_rivals_release(t0);
    assert_eq!(
        a.tick(t0 + S).expect("the look that loses the lease"),
        TickOutcome::Lost {
            term: 1,
            holder: String::new()
        }
    );
    assert_eq!(a.observed().map(|record| record.term), Some(9));
    assert_eq!(a.highest_term(), 9);
    assert_eq!(
        a.tick(t0 + 2 * S).expect("take"),
        TickOutcome::Acquired { term: 10 }
    );
}

#[test]
fn a_release_that_lands_under_a_stops_write_is_observed_at_the_read_after_it() {
    let t0 = Instant::now() + AHEAD;
    let mut a = led_before_a_rivals_release(t0);
    assert!(a.release().expect("the release"));
    assert!(!a.is_holder());
    assert_eq!(a.observed().map(|record| record.term), Some(9));
    assert_eq!(a.highest_term(), 9);
}

#[test]
fn a_take_that_lands_under_a_renewals_write_is_observed_at_the_read_after_it() {
    let t0 = Instant::now() + AHEAD;
    let mut a = led_before_a_rivals_write(t0, |mine| LeaseRecord {
        holder: "b@host:2".to_owned(),
        term: 2,
        ..mine
    });
    assert_eq!(
        a.tick(t0 + S).expect("the look that loses the lease"),
        TickOutcome::Lost {
            term: 1,
            holder: "b@host:2".to_owned()
        }
    );
    assert_eq!(
        a.observed()
            .map(|record| (record.holder.as_str(), record.term)),
        Some(("b@host:2", 2))
    );
    assert_eq!(a.highest_term(), 2);
    assert_eq!(
        a.tick(t0 + 4 * S - Duration::from_micros(1))
            .expect("a look inside the wait"),
        TickOutcome::Following {
            holder: "b@host:2".to_owned(),
            term: 2
        }
    );
    assert_eq!(
        a.tick(t0 + 4 * S).expect("the take after the wait"),
        TickOutcome::Acquired { term: 3 }
    );
}

pub(super) struct Failing {
    pub(super) lease: MemoryLease,
    pub(super) fails: Arc<AtomicU32>,
}

impl LeaseBackend for Failing {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        if self.fails.load(Ordering::Relaxed) > 0 {
            self.fails.fetch_sub(1, Ordering::Relaxed);
            return Err(ElectError::Io {
                place: self.place(),
                source: std::io::Error::other("the backend is away"),
            });
        }
        self.lease.write(expected, record)
    }

    fn place(&self) -> String {
        "failing".to_string()
    }
}

#[test]
fn a_failed_renewal_leaves_the_holder_its_record_and_the_fence_to_its_deadline() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(0));
    let backend = Failing {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    fails.store(1, Ordering::Relaxed);
    let err = a.tick(t0 + S).expect_err("the backend is away");
    assert_eq!(err.to_string(), "the lease at failing: the backend is away");
    assert!(a.is_holder(), "an error changes nothing");
    assert_eq!(a.observed().expect("the record").holder, "a@host:1");
    let fence = a.fence();
    assert_eq!(
        fence.leader_term(t0 + S),
        Some(1),
        "the fence runs to its deadline"
    );
    assert_eq!(
        fence.leader_term(t0 + 2 * S + Duration::from_micros(1)),
        None,
        "and closes on its own past it"
    );
    assert_eq!(
        a.tick(t0 + 2 * S).expect("the backend is back"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(
        fence.leader_term(t0 + 4 * S),
        Some(1),
        "reopened by the renewal"
    );
    assert_eq!(
        lease
            .clone()
            .read()
            .expect("read")
            .expect("the record")
            .holder,
        "a@host:1"
    );
}

#[test]
fn a_take_whose_renewals_do_not_land_never_leads() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(0));
    let backend = Failing {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(a.tick(t0).expect("take"), TickOutcome::Acquired { term: 1 });
    fails.store(2, Ordering::Relaxed);
    a.tick(t0 + S).expect_err("the backend is away");
    a.tick(t0 + 2 * S).expect_err("the backend is away");
    let fence = a.fence();
    for after in [0, 2_000_000, 2_000_001, 5_000_000] {
        let at = t0 + Duration::from_micros(after);
        assert_eq!(fence.leader_term(at), None, "{after} us after the take");
    }
    assert!(!a.waits_to_lead(), "the wait ended at its instant");
    let late = t0 + 2 * S + Duration::from_millis(500);
    assert_eq!(
        a.tick(late).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(fence.leader_term(late - Duration::from_micros(1)), None);
    assert_eq!(fence.leader_term(late), Some(1));
    assert_eq!(fence.leader_term(late + 2 * S), Some(1), "at the deadline");
}

#[test]
fn a_take_whose_write_failed_waits_for_nothing_while_it_follows_a_rival() {
    let lease = MemoryLease::new();
    let backend = Failing {
        lease: lease.clone(),
        fails: Arc::new(AtomicU32::new(1)),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let mut b = candidate(&lease, "b@host:2");
    let t0 = Instant::now() + AHEAD;
    a.tick(t0).expect_err("the backend is away");
    assert!(!a.waits_to_lead(), "an attempt in doubt is no take");
    assert_eq!(b.tick(t0).expect("take"), TickOutcome::Acquired { term: 1 });
    assert!(b.waits_to_lead());
    assert!(matches!(
        a.tick(t0 + S).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    assert!(!a.waits_to_lead(), "a follower waits for no lead");
}

#[test]
fn a_failed_release_keeps_the_record_for_a_retry_and_the_fence_closed() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(0));
    let backend = Failing {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.tick(t0).expect("acquire");
    fails.store(1, Ordering::Relaxed);
    a.release().expect_err("the backend is away");
    assert!(a.is_holder(), "kept for the retry");
    assert_eq!(a.fence().leader_term(t0), None, "closed by the first call");
    assert!(a.release().expect("the retry"), "released");
    assert!(!a.is_holder());
    assert!(lease
        .clone()
        .read()
        .expect("read")
        .expect("the record")
        .is_released());
    assert!(a.observed().expect("the last write").is_released());
}

#[test]
fn a_term_whose_write_failed_goes_into_the_release_at_the_next_word() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(0));
    let backend = Failing {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    let mut b = candidate(&lease, "b@host:2");
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    let word = t0 + S / 2;
    assert!(a.step_down(Some(5), word).expect("the release"));
    fails.store(1, Ordering::Relaxed);
    a.step_down(Some(9), word).expect_err("the backend is away");
    let stored = lease.clone().read().expect("read").expect("the record");
    assert_eq!((stored.term, a.highest_term()), (5, 9));
    assert!(!a.step_down(Some(7), word).expect("the highest is written"));
    let stored = lease.clone().read().expect("read").expect("the record");
    assert_eq!(
        (stored.holder.as_str(), stored.term, stored.duration_ms),
        ("", 9, 0)
    );
    assert_eq!(
        b.tick(word).expect("take"),
        TickOutcome::Acquired { term: 10 }
    );
}

#[test]
fn a_term_said_over_an_empty_record_writes_nothing() {
    // An empty record, released under term zero, is no holder's release; written under the told
    // term it would read as a release and the next take would lead at once.
    let mut lease = MemoryLease::new();
    let empty = LeaseRecord::default();
    assert_eq!(
        lease.write(None, &empty).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let fails = Arc::new(AtomicU32::new(1));
    let backend = Failing {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut c = Elector::new(Box::new(backend), "c@host:3", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    c.tick(t0).expect_err("the backend is away");
    assert!(!c.step_down(Some(5), t0).expect("the word"));
    assert_eq!(lease.clone().read().expect("read"), Some(empty));
    assert_eq!(c.highest_term(), 5);
    let mut d = candidate(&lease, "d@host:4");
    assert_eq!(d.tick(t0).expect("take"), TickOutcome::Acquired { term: 1 });
    let fence = d.fence();
    assert_eq!(fence.leader_term(t0), None);
    assert_eq!(
        d.tick(t0 + S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(fence.leader_term(t0 + S), None, "inside the renew deadline");
    assert_eq!(
        d.tick(t0 + 2 * S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(fence.leader_term(t0 + 2 * S), Some(1));
}

#[test]
fn a_term_told_while_a_take_is_in_doubt_stands_over_the_take_that_landed() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(1));
    let backend = LandsThenErrors {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.tick(t0).expect_err("the answer was lost");
    assert!(!a.step_down(Some(7), t0).expect("no holder is known"));
    a.took_unsynced = true;
    assert_eq!(
        a.tick(t0 + S).expect("the landed take is left"),
        TickOutcome::Waiting { term: 7 }
    );
    assert!(!a.is_holder());
    assert!(!a.took_unsynced(), "the take left is no take out of sync");
    assert_eq!(a.fence().leader_term(t0 + S), None);
    let left = lease.clone().read().expect("read").expect("the record");
    assert!(left.is_released());
    assert_eq!((left.term, left.duration_ms), (7, 2_000));
    assert_eq!(
        a.tick(t0 + 4 * S - Duration::from_micros(1))
            .expect("inside the hold"),
        TickOutcome::Waiting { term: 7 }
    );
    assert_eq!(
        a.tick(t0 + 4 * S).expect("the take above"),
        TickOutcome::Acquired { term: 8 }
    );
    assert_eq!(a.fence().leader_term(t0 + 4 * S), Some(8));
}

#[test]
fn a_release_that_fails_at_the_word_is_tried_again_at_every_step_and_never_renewed_over() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(0));
    let backend = Failing {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    fails.store(2, Ordering::Relaxed);
    let word = t0 + S / 2;
    a.step_down(Some(7), word).expect_err("the backend is away");
    assert!(a.is_holder(), "kept for the retry");
    assert_eq!(a.fence().leader_term(word), None, "closed at the word");
    a.tick(t0 + S).expect_err("the backend is still away");
    assert_eq!(a.fence().leader_term(t0 + S), None);
    let stored = lease.clone().read().expect("read").expect("the record");
    assert_eq!(
        stored.renewed_at_micros,
        a.observed().expect("its record").renewed_at_micros
    );
    assert_eq!(
        a.tick(t0 + 2 * S).expect("the release lands"),
        TickOutcome::Waiting { term: 7 }
    );
    let stored = lease.clone().read().expect("read").expect("the record");
    assert_eq!((stored.holder.as_str(), stored.term), ("", 7));
    // The hold counts from the word, not from the release that landed.
    assert_eq!(
        a.tick(word + 3 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Waiting { term: 7 }
    );
    assert_eq!(
        a.tick(word + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 8 }
    );
}

#[test]
fn a_release_under_a_told_term_that_landed_but_errored_reads_as_released_at_the_next_step() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(0));
    let backend = LandsThenErrors {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    fails.store(1, Ordering::Relaxed);
    let word = t0 + S / 2;
    a.step_down(Some(7), word).expect_err("the answer was lost");
    assert!(a.is_holder(), "kept for the retry");
    let stored = lease.clone().read().expect("read").expect("the record");
    assert_eq!(
        (stored.holder.as_str(), stored.term),
        ("", 7),
        "the release landed"
    );
    assert_eq!(
        a.tick(t0 + S).expect("look"),
        TickOutcome::Waiting { term: 7 }
    );
    assert!(!a.is_holder());
    assert_eq!(
        a.tick(word + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 8 }
    );
}

#[test]
fn a_leaving_holder_whose_lease_was_taken_before_its_release_landed_has_lost_it() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(0));
    let backend = Failing {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    let mut b = candidate(&lease, "b@host:2");
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    fails.store(1, Ordering::Relaxed);
    let word = t0 + S / 2;
    a.step_down(None, word).expect_err("the backend is away");
    assert_eq!(
        b.tick(t0 + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(
        a.tick(t0 + 3 * S).expect("the loss"),
        TickOutcome::Lost {
            term: 1,
            holder: "b@host:2".to_string()
        }
    );
    assert!(!a.is_holder());
    assert!(b.release().expect("the taker's stop"));
    assert_eq!(
        a.tick(word + 3 * S - Duration::from_micros(1))
            .expect("look"),
        TickOutcome::Waiting { term: 2 }
    );
    assert_eq!(
        a.tick(word + 3 * S).expect("take"),
        TickOutcome::Acquired { term: 3 }
    );
}

struct LandsThenErrors {
    lease: MemoryLease,
    fails: Arc<AtomicU32>,
}

impl LeaseBackend for LandsThenErrors {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        let written = self.lease.write(expected, record)?;
        if self.fails.load(Ordering::Relaxed) > 0 {
            self.fails.fetch_sub(1, Ordering::Relaxed);
            return Err(ElectError::Io {
                place: self.place(),
                source: std::io::Error::other("the answer was lost"),
            });
        }
        Ok(written)
    }

    fn place(&self) -> String {
        "lands-then-errors".to_string()
    }
}

#[test]
fn a_write_that_landed_but_reported_an_error_is_this_runs_own() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(1));
    let backend = LandsThenErrors {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.tick(t0).expect_err("the answer was lost");
    assert!(!a.is_holder());
    assert_eq!(
        a.fence().leader_term(t0),
        None,
        "no fence on an unanswered take"
    );
    assert_eq!(
        lease
            .clone()
            .read()
            .expect("read")
            .expect("the record")
            .holder,
        "a@host:1"
    );
    assert_eq!(
        a.tick(t0 + S).expect("own"),
        TickOutcome::Acquired { term: 1 }
    );
    assert_eq!(a.fence().leader_term(t0 + S), None);
    fails.store(1, Ordering::Relaxed);
    a.tick(t0 + 2 * S).expect_err("the answer was lost");
    assert!(a.is_holder());
    assert_eq!(
        a.tick(t0 + 3 * S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(a.fence().leader_term(t0 + 3 * S), Some(1));
    let mut b = candidate(&lease, "b@host:2");
    assert!(matches!(
        b.tick(t0 + 3 * S).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
}

#[test]
fn a_release_that_landed_but_errored_reads_as_released_on_the_retry() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(0));
    let backend = LandsThenErrors {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.tick(t0).expect("acquire");
    fails.store(1, Ordering::Relaxed);
    a.release().expect_err("the answer was lost");
    assert!(a.is_holder(), "kept for the retry");
    assert!(
        lease
            .clone()
            .read()
            .expect("read")
            .expect("the record")
            .is_released(),
        "the release landed"
    );
    assert!(a.release().expect("the retry"), "released after all");
    assert!(!a.is_holder());
    assert_eq!(a.fence().leader_term(t0), None);
}

#[test]
fn a_release_that_landed_but_errored_is_not_renewed_by_the_next_tick() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(0));
    let backend = LandsThenErrors {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    fails.store(1, Ordering::Relaxed);
    a.release().expect_err("the answer was lost");
    assert_eq!(
        a.tick(t0 + S).expect("look"),
        TickOutcome::Lost {
            term: 1,
            holder: String::new()
        }
    );
    assert!(!a.is_holder());
    assert_eq!(a.fence().leader_term(t0 + S), None);
    assert!(
        lease
            .clone()
            .read()
            .expect("read")
            .expect("the record")
            .is_released(),
        "still released"
    );
    let mut b = candidate(&lease, "b@host:2");
    assert_eq!(
        b.tick(t0 + S + S / 2).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert!(matches!(
        a.tick(t0 + 2 * S).expect("look"),
        TickOutcome::Following { term: 2, .. }
    ));
}

#[test]
fn a_release_after_a_renewal_that_landed_but_errored_gives_up_the_landed_record() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(0));
    let backend = LandsThenErrors {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    fails.store(1, Ordering::Relaxed);
    a.tick(t0 + S).expect_err("the answer was lost");
    assert!(a.release().expect("release"), "released");
    assert!(!a.is_holder());
    assert_eq!(a.fence().leader_term(t0 + S), None);
    let stored = lease.clone().read().expect("read").expect("the record");
    assert!(stored.is_released());
    assert_eq!(stored.term, 1);
    let mut b = candidate(&lease, "b@host:2");
    assert_eq!(
        b.tick(t0 + S + S / 2).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
}

#[test]
fn a_release_inside_the_wait_over_a_renewal_that_landed_hands_the_wait_on() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(0));
    let backend = LandsThenErrors {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(a.tick(t0).expect("take"), TickOutcome::Acquired { term: 1 });
    fails.store(1, Ordering::Relaxed);
    a.tick(t0 + S).expect_err("the answer was lost");
    assert!(a.waits_to_lead());
    assert!(a.release().expect("release"));
    assert!(!a.waits_to_lead(), "a release ends the wait");
    let stored = lease.clone().read().expect("read").expect("the record");
    assert!(stored.is_released());
    assert_eq!(stored.duration_ms, 1_000);
}

struct Blips {
    lease: MemoryLease,
    read_fails: Arc<AtomicU32>,
    lost_answers: Arc<AtomicU32>,
    write_fails: Arc<AtomicU32>,
}

impl LeaseBackend for Blips {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        if self.read_fails.load(Ordering::Relaxed) > 0 {
            self.read_fails.fetch_sub(1, Ordering::Relaxed);
            return Err(ElectError::Io {
                place: self.place(),
                source: std::io::Error::other("the read was lost"),
            });
        }
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        if self.write_fails.load(Ordering::Relaxed) > 0 {
            self.write_fails.fetch_sub(1, Ordering::Relaxed);
            return Err(ElectError::Io {
                place: self.place(),
                source: std::io::Error::other("the write was refused"),
            });
        }
        let written = self.lease.write(expected, record)?;
        if self.lost_answers.load(Ordering::Relaxed) > 0 {
            self.lost_answers.fetch_sub(1, Ordering::Relaxed);
            return Err(ElectError::Io {
                place: self.place(),
                source: std::io::Error::other("the answer was lost"),
            });
        }
        Ok(written)
    }

    fn place(&self) -> String {
        "blips".to_string()
    }
}

#[test]
fn a_release_whose_re_read_failed_keeps_the_record_for_the_retry() {
    let lease = MemoryLease::new();
    let read_fails = Arc::new(AtomicU32::new(0));
    let lost_answers = Arc::new(AtomicU32::new(0));
    let backend = Blips {
        lease: lease.clone(),
        read_fails: Arc::clone(&read_fails),
        lost_answers: Arc::clone(&lost_answers),
        write_fails: Arc::new(AtomicU32::new(0)),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.tick(t0).expect("acquire");
    lost_answers.store(1, Ordering::Relaxed);
    a.tick(t0 + S).expect_err("the answer was lost");
    read_fails.store(1, Ordering::Relaxed);
    a.release().expect_err("the read was lost");
    assert!(a.is_holder(), "kept for the retry");
    assert_eq!(a.fence().leader_term(t0 + S), None);
    assert!(a.release().expect("the retry"), "released after all");
    assert!(!a.is_holder());
    let stored = lease.clone().read().expect("read").expect("the record");
    assert!(stored.is_released());
    assert_eq!(stored.term, 1);
}

#[test]
fn a_release_write_that_fails_after_a_landed_renewal_keeps_that_renewal_for_the_retry() {
    let lease = MemoryLease::new();
    let lost_answers = Arc::new(AtomicU32::new(0));
    let write_fails = Arc::new(AtomicU32::new(0));
    let backend = Blips {
        lease: lease.clone(),
        read_fails: Arc::new(AtomicU32::new(0)),
        lost_answers: Arc::clone(&lost_answers),
        write_fails: Arc::clone(&write_fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    lost_answers.store(1, Ordering::Relaxed);
    a.tick(t0 + S).expect_err("the answer was lost");
    write_fails.store(1, Ordering::Relaxed);
    a.release().expect_err("the write was refused");
    assert!(a.is_holder(), "kept for the retry");
    assert!(a.release().expect("the retry"), "released after all");
    assert!(!a.is_holder());
    let stored = lease.clone().read().expect("read").expect("the record");
    assert!(stored.is_released());
    assert_eq!(stored.term, 1);
    let mut b = candidate(&lease, "b@host:2");
    assert_eq!(
        b.tick(t0 + 2 * S).expect("take"),
        TickOutcome::Acquired { term: 2 }
    );
}

struct LandsLate {
    lease: MemoryLease,
    delay: Arc<AtomicBool>,
    pending: Option<(Option<LeaseRecord>, LeaseRecord)>,
}

impl LeaseBackend for LandsLate {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        if let Some((expected, record)) = self.pending.take() {
            self.lease.write(expected.as_ref(), &record)?;
        }
        if self.delay.swap(false, Ordering::Relaxed) {
            self.pending = Some((expected.cloned(), record.clone()));
            return Err(ElectError::Io {
                place: self.place(),
                source: std::io::Error::other("the answer was lost"),
            });
        }
        self.lease.write(expected, record)
    }

    fn place(&self) -> String {
        "lands-late".to_string()
    }
}

#[test]
fn an_initial_take_that_landed_late_is_this_runs_own_on_the_next_tick() {
    let lease = MemoryLease::new();
    let delay = Arc::new(AtomicBool::new(true));
    let backend = LandsLate {
        lease: lease.clone(),
        delay: Arc::clone(&delay),
        pending: None,
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.tick(t0).expect_err("the answer was lost");
    assert_eq!(a.tick(t0 + S).expect("retry"), TickOutcome::Raced);
    assert_eq!(
        a.tick(t0 + 2 * S).expect("own"),
        TickOutcome::Acquired { term: 1 }
    );
    assert!(a.is_holder());
    assert_eq!(a.fence().leader_term(t0 + 2 * S), None);
    assert_eq!(
        a.tick(t0 + 3 * S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(a.fence().leader_term(t0 + 3 * S), None);
    assert_eq!(a.fence().leader_term(t0 + 4 * S), Some(1));
    assert_eq!(
        lease
            .clone()
            .read()
            .expect("read")
            .expect("the record")
            .holder,
        "a@host:1"
    );
}

#[test]
fn a_renewal_that_landed_late_is_renewed_over_not_lost() {
    let lease = MemoryLease::new();
    let delay = Arc::new(AtomicBool::new(false));
    let backend = LandsLate {
        lease: lease.clone(),
        delay: Arc::clone(&delay),
        pending: None,
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    assert_eq!(
        a.tick(t0).expect("acquire"),
        TickOutcome::Acquired { term: 1 }
    );
    delay.store(true, Ordering::Relaxed);
    a.tick(t0 + S).expect_err("the answer was lost");
    assert!(a.is_holder());
    assert_eq!(
        a.tick(t0 + 2 * S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    assert!(a.is_holder());
    assert_eq!(a.fence().leader_term(t0 + 2 * S), Some(1));
    assert_eq!(
        lease
            .clone()
            .read()
            .expect("read")
            .expect("the record")
            .holder,
        "a@host:1"
    );
    assert_eq!(
        a.tick(t0 + 3 * S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    let mut b = candidate(&lease, "b@host:2");
    assert!(matches!(
        b.tick(t0 + 3 * S).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
}

fn led_with_a_late_renewal(t0: Instant) -> (Elector, MemoryLease) {
    let lease = MemoryLease::new();
    let delay = Arc::new(AtomicBool::new(false));
    let backend = LandsLate {
        lease: lease.clone(),
        delay: Arc::clone(&delay),
        pending: None,
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    assert_eq!(
        a.tick(t0).expect("acquire"),
        TickOutcome::Acquired { term: 1 }
    );
    delay.store(true, Ordering::Relaxed);
    a.tick(t0 + S).expect_err("the answer was lost");
    (a, lease)
}

#[test]
fn a_renewal_adopted_at_the_read_after_a_moved_write_is_no_stranger() {
    let t0 = Instant::now() + AHEAD;
    let (mut a, lease) = led_with_a_late_renewal(t0);
    assert_eq!(
        a.tick(t0 + 2 * S).expect("renew"),
        TickOutcome::Renewed { term: 1 }
    );
    let mine = lease.clone().read().expect("read").expect("the record");
    let theirs = LeaseRecord {
        renewed_at_micros: mine.renewed_at_micros + 1,
        ..mine.clone()
    };
    assert_eq!(
        lease.clone().write(Some(&mine), &theirs).expect("write"),
        ConditionalWriteOutcome::Done
    );
    assert_eq!(
        a.tick(t0 + 3 * S).expect("the look that loses the lease"),
        TickOutcome::Lost {
            term: 1,
            holder: "a@host:1".to_owned()
        }
    );
    assert_eq!(
        a.tick(t0 + 4 * S).expect("the first stranger"),
        TickOutcome::Following {
            holder: "a@host:1".to_owned(),
            term: 1
        }
    );
}

#[test]
fn a_renewal_adopted_at_a_releases_read_after_a_moved_write_is_no_stranger() {
    let t0 = Instant::now() + AHEAD;
    let (mut a, lease) = led_with_a_late_renewal(t0);
    assert!(a.step_down(None, t0 + S).expect("the release"));
    let released = lease.clone().read().expect("read").expect("the record");
    assert!(released.is_released());
    let theirs = LeaseRecord {
        holder: "a@host:1".to_owned(),
        term: 2,
        duration_ms: 3_000,
        renewed_at_micros: released.renewed_at_micros + 1,
        ..released.clone()
    };
    assert_eq!(
        lease
            .clone()
            .write(Some(&released), &theirs)
            .expect("write"),
        ConditionalWriteOutcome::Done
    );
    assert_eq!(
        a.tick(t0 + 2 * S).expect("the first stranger"),
        TickOutcome::Following {
            holder: "a@host:1".to_owned(),
            term: 2
        }
    );
}

#[test]
fn a_take_out_of_sync_that_landed_in_doubt_still_says_it_waited() {
    let lease = MemoryLease::new();
    let fails = Arc::new(AtomicU32::new(0));
    let backend = LandsThenErrors {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut b = Elector::new(Box::new(backend), "b@host:2", settings()).expect("settings");
    b.unsynced_at(|_| Some(true));
    let t0 = Instant::now() + AHEAD;
    candidate(&lease, "a@host:1").lead_at(t0);
    let saw = t0 + S / 2;
    assert!(matches!(
        b.tick(saw).expect("a look"),
        TickOutcome::Following { .. }
    ));
    fails.store(1, Ordering::Relaxed);
    b.tick(saw + 5 * S).expect_err("the answer was lost");
    assert_eq!(
        b.tick(saw + 6 * S).expect("the landed take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert!(b.took_unsynced());
}

#[test]
fn a_take_that_landed_late_keeps_its_own_sync_and_not_the_refused_retrys() {
    let lease = MemoryLease::new();
    let delay = Arc::new(AtomicBool::new(false));
    let backend = LandsLate {
        lease: lease.clone(),
        delay: Arc::clone(&delay),
        pending: None,
    };
    let mut b = Elector::new(Box::new(backend), "b@host:2", settings()).expect("settings");
    let unsynced = Arc::new(AtomicBool::new(false));
    let read = Arc::clone(&unsynced);
    b.unsynced_at(move |_| Some(read.load(Ordering::Relaxed)));
    let t0 = Instant::now() + AHEAD;
    candidate(&lease, "a@host:1").lead_at(t0);
    let saw = t0 + S / 2;
    assert!(matches!(
        b.tick(saw).expect("a look"),
        TickOutcome::Following { .. }
    ));
    delay.store(true, Ordering::Relaxed);
    b.tick(saw + 4 * S).expect_err("the answer was lost");
    unsynced.store(true, Ordering::Relaxed);
    assert_eq!(b.tick(saw + 6 * S).expect("the retry"), TickOutcome::Raced);
    assert_eq!(
        b.tick(saw + 7 * S).expect("the landed take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!((b.took_unsynced(), b.took_over()), (false, Some(true)));
}

#[test]
fn a_take_past_a_lost_take_in_doubt_stamps_above_it() {
    let mut lease = MemoryLease::new();
    let ahead = u64::MAX / 2;
    let held = LeaseRecord {
        acquired_at_micros: ahead,
        renewed_at_micros: ahead,
        ..held_by("x@host:8", 1, 3_000)
    };
    assert_eq!(
        lease.write(None, &held).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let fails = Arc::new(AtomicU32::new(0));
    let backend = LandsThenErrors {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut b = Elector::new(Box::new(backend), "b@host:2", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    lease.lose();
    assert_eq!(b.tick(t0 + S).expect("look"), TickOutcome::Gone { term: 1 });
    fails.store(1, Ordering::Relaxed);
    b.tick(t0 + 4 * S).expect_err("the answer was lost");
    let in_doubt = lease
        .clone()
        .read()
        .expect("a read")
        .expect("the take landed")
        .acquired_at_micros;
    lease.lose();
    assert_eq!(in_doubt, ahead + 1);
    let next = b.tick(t0 + 5 * S).expect("a step");
    assert!(matches!(next, TickOutcome::Acquired { .. }), "{next:?}");
    let took = b.observed().expect("the next take").acquired_at_micros;
    assert!(took > in_doubt, "{took} not above {in_doubt}");
}

struct DelayedRetry {
    lease: MemoryLease,
    step: u32,
    pending: Option<(Option<LeaseRecord>, LeaseRecord)>,
}

impl LeaseBackend for DelayedRetry {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        use std::io;

        if let Some((expected, record)) = self.pending.take() {
            assert_eq!(
                self.lease.write(expected.as_ref(), &record)?,
                ConditionalWriteOutcome::Done
            );
        }
        self.step += 1;
        match self.step {
            1 => {
                self.lease.write(expected, record)?;
                Err(ElectError::Io {
                    place: self.place(),
                    source: io::Error::other("first take reply lost"),
                })
            }
            2 => {
                self.pending = Some((expected.cloned(), record.clone()));
                Err(ElectError::Io {
                    place: self.place(),
                    source: io::Error::other("retry timed out before landing"),
                })
            }
            _ => self.lease.write(expected, record),
        }
    }

    fn place(&self) -> String {
        "delayed-retry".to_owned()
    }
}

#[test]
fn a_release_of_a_pending_take_releases_a_retry_that_lands_during_release() {
    let lease = MemoryLease::new();
    let backend = DelayedRetry {
        lease: lease.clone(),
        step: 0,
        pending: None,
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.tick(t0).expect_err("first take reply lost");
    a.tick(t0 + S).expect_err("retry timed out before landing");
    assert!(!a.is_holder());
    assert!(a.release().expect("release"));
    assert_eq!(a.fence().leader_term(t0 + S), None);
    let stored = lease.clone().read().expect("read").expect("record");
    assert!(stored.is_released(), "{stored:?}");
    assert_eq!(stored.term, 1);
    assert_eq!(stored.released_by, Some(("a@host:1".to_owned(), 1)));
    assert_eq!(stored.duration_ms, 2_000);
}

#[test]
fn a_failed_release_of_a_pending_take_leaves_on_the_next_tick_instead_of_renewing_unled() {
    let lease = MemoryLease::new();
    let lost_answers = Arc::new(AtomicU32::new(1));
    let write_fails = Arc::new(AtomicU32::new(0));
    let backend = Blips {
        lease: lease.clone(),
        read_fails: Arc::new(AtomicU32::new(0)),
        lost_answers: Arc::clone(&lost_answers),
        write_fails: Arc::clone(&write_fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.tick(t0).expect_err("take reply lost");
    write_fails.store(1, Ordering::Relaxed);
    a.release().expect_err("release write refused");
    assert_eq!(
        a.tick(t0 + S).expect("tick retries leave"),
        TickOutcome::Waiting { term: 1 }
    );
    assert_eq!(a.fence().leader_term(t0 + S), None);
    let stored = lease.clone().read().expect("read").expect("record");
    assert!(stored.is_released(), "{stored:?}");
    assert_eq!(stored.term, 1);
    assert_eq!(stored.duration_ms, 1_000);
    let before = t0 + 2 * S - Duration::from_millis(1);
    assert_eq!(
        a.tick(before).expect("wait holds before boundary"),
        TickOutcome::Gone { term: 1 }
    );
    assert_eq!(a.fence().leader_term(before), None);
    assert_eq!(
        a.tick(t0 + 2 * S).expect("fresh take after remaining wait"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(a.fence().leader_term(t0 + 2 * S), Some(2));
}

#[test]
fn a_leaving_tick_loses_to_a_rival_even_when_writes_fail() {
    let lease = MemoryLease::new();
    let lost_answers = Arc::new(AtomicU32::new(1));
    let write_fails = Arc::new(AtomicU32::new(0));
    let backend = Blips {
        lease: lease.clone(),
        read_fails: Arc::new(AtomicU32::new(0)),
        lost_answers: Arc::clone(&lost_answers),
        write_fails: Arc::clone(&write_fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.tick(t0).expect_err("take reply lost");
    write_fails.store(1, Ordering::Relaxed);
    a.release().expect_err("release write refused");
    assert!(a.is_holder());
    let mut b = candidate(&lease, "b@host:2");
    assert!(matches!(
        b.tick(t0).expect("follow"),
        TickOutcome::Following { term: 1, .. }
    ));
    assert_eq!(
        b.tick(t0 + 3 * S).expect("rival takes"),
        TickOutcome::Acquired { term: 2 }
    );
    write_fails.store(5, Ordering::Relaxed);
    assert_eq!(
        a.tick(t0 + 3 * S)
            .expect("reconciles rival without writing"),
        TickOutcome::Lost {
            term: 1,
            holder: "b@host:2".to_owned(),
        }
    );
    assert!(!a.is_holder());
    assert_eq!(a.fence().leader_term(t0 + 3 * S), None);
}

struct FailsThenInterposes {
    lease: MemoryLease,
    fail_write: Arc<AtomicBool>,
    rival: Arc<Mutex<Option<LeaseRecord>>>,
}

impl LeaseBackend for FailsThenInterposes {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        use std::io;

        if self.fail_write.swap(false, Ordering::Relaxed) {
            return Err(ElectError::Io {
                place: self.place(),
                source: io::Error::other("release write refused"),
            });
        }
        if let Some(rival) = self.rival.lock().take() {
            assert_eq!(
                self.lease.write(expected, &rival)?,
                ConditionalWriteOutcome::Done
            );
        }
        self.lease.write(expected, record)
    }

    fn place(&self) -> String {
        "fails-then-interposes".to_owned()
    }
}

#[test]
fn a_leaving_tick_reports_a_rival_that_wins_before_the_release_write() {
    let lease = MemoryLease::new();
    let fail_write = Arc::new(AtomicBool::new(false));
    let rival = Arc::new(Mutex::new(None));
    let backend = FailsThenInterposes {
        lease: lease.clone(),
        fail_write: Arc::clone(&fail_write),
        rival: Arc::clone(&rival),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    fail_write.store(true, Ordering::Relaxed);
    a.step_down(None, t0 + S)
        .expect_err("initial release write refused");
    *rival.lock() = Some(held_by("b@host:2", 2, 3_000));
    assert_eq!(
        a.tick(t0 + 2 * S).expect("rival takeover reported"),
        TickOutcome::Lost {
            term: 1,
            holder: "b@host:2".to_owned(),
        }
    );
    assert!(!a.is_holder());
}

#[test]
fn a_leaving_tick_releases_a_renewal_that_landed_with_its_answer_lost() {
    let lease = MemoryLease::new();
    let lost_answers = Arc::new(AtomicU32::new(0));
    let write_fails = Arc::new(AtomicU32::new(0));
    let backend = Blips {
        lease: lease.clone(),
        read_fails: Arc::new(AtomicU32::new(0)),
        lost_answers: Arc::clone(&lost_answers),
        write_fails: Arc::clone(&write_fails),
    };
    let mut a = Elector::new(Box::new(backend), "a@host:1", settings()).expect("settings");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    let before = lease.clone().read().expect("read").expect("initial record");
    lost_answers.store(1, Ordering::Relaxed);
    a.tick(t0 + S).expect_err("the answer was lost");
    let renewed = lease.clone().read().expect("read").expect("renewed record");
    assert!(
        renewed.renewed_at_micros > before.renewed_at_micros,
        "renewal did not land: before={before:?} renewed={renewed:?}"
    );
    write_fails.store(1, Ordering::Relaxed);
    a.step_down(None, t0 + S)
        .expect_err("the write was refused");
    assert_eq!(
        a.tick(t0 + 2 * S).expect("the landed renewal is released"),
        TickOutcome::Waiting { term: 1 }
    );
    assert!(!a.is_holder());
    let stored = lease.clone().read().expect("read").expect("the record");
    assert!(stored.is_released(), "{stored:?}");
    assert_eq!(stored.released_by, Some(("a@host:1".to_owned(), 1)));
}
