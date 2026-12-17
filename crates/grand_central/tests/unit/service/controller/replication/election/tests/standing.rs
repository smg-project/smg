//! The standing keeps the highest term read, written or accepted from a report. Reads count
//! even on failed steps and after a moved write. Failed looks and lower terms name nobody.

use super::*;

struct Away {
    lease: MemoryLease,
    away: Arc<AtomicBool>,
}

impl LeaseBackend for Away {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        if self.away.load(Ordering::SeqCst) {
            return Err(ElectError::Io {
                place: self.place(),
                source: std::io::Error::other("the store is away"),
            });
        }
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        self.lease.write(expected, record)
    }

    fn place(&self) -> String {
        self.lease.place()
    }
}

#[test]
fn a_look_that_fails_names_nobody_until_one_lands() {
    unheld(
        "a look that fails",
        Duration::from_millis(600),
        a_failed_look_names_nobody,
    );
}

fn a_failed_look_names_nobody() {
    let lease = MemoryLease::new();
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(50),
        renew_deadline: Duration::from_millis(400),
    };
    let away = Arc::new(AtomicBool::new(false));
    let leader = Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", settings)
        .expect("the settings are in order");
    let follower = Elector::new(
        Box::new(Away {
            lease: lease.clone(),
            away: Arc::clone(&away),
        }),
        "b@127.0.0.1:2",
        settings,
    )
    .expect("the settings are in order");
    let (leader_fence, follower_fence) = (leader.fence(), follower.fence());
    let fences = [&*leader_fence, &*follower_fence];
    let (leader_standing, _led) = watch::channel(ElectionObservation::default());
    let (follower_standing, mut followed) = watch::channel(ElectionObservation::default());
    let leading = start(leader, Arc::new(MemoryStore::new()), leader_standing).expect("a thread");
    wait_for("the take", fences, || {
        leader_fence.leader_term(Instant::now()) == Some(1)
    });
    let following =
        start(follower, Arc::new(MemoryStore::new()), follower_standing).expect("a thread");
    // If the leader pauses for longer than the lease, the follower may take over.
    // Let a higher term end either wait so the timing check can catch that case.
    wait_for("the follower's look", fences, || {
        followed.borrow().holder == "a@127.0.0.1:1" || followed.borrow().term > 1
    });
    bound!(
        followed.borrow().term == 1,
        "the follower took the lease before its first look landed"
    );

    // The first publication may be in flight. The second look starts with reads disabled.
    away.store(true, Ordering::SeqCst);
    for _ in 0..2 {
        followed.mark_unchanged();
        wait_for("a publish", fences, || {
            followed.has_changed().expect("the thread lives")
        });
    }
    assert_eq!(
        *followed.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 1,
            looked: true,
            takeovers: [0; 2],
        }
    );

    away.store(false, Ordering::SeqCst);
    wait_for("a look that lands", fences, || {
        followed.borrow().holder == "a@127.0.0.1:1" || followed.borrow().term > 1
    });
    bound!(
        followed.borrow().term == 1,
        "the follower took the lease before a look landed"
    );
    following.stop();
    ended(following);
    leading.stop();
    ended(leading);
}

#[test]
fn a_lease_whose_term_fell_names_nobody_under_the_highest_term_seen() {
    // Electors do not write a lower term. Deleting or replacing a Lease or restoring a file
    // can roll it back. Here the new holder first appears at term 3 alone.
    let held = |holder: &str, term: u64| LeaseRecord {
        holder: holder.to_owned(),
        term,
        duration_ms: 60_000,
        ..LeaseRecord::default()
    };
    let mut lease = MemoryLease::new();
    let first = held("x@127.0.0.1:8", 5);
    let (fallen, back) = (held("y@127.0.0.1:9", 3), held("y@127.0.0.1:9", 5));
    assert_eq!(
        lease.write(None, &first).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    };
    let follower = Elector::new(Box::new(lease.clone()), "b@127.0.0.1:2", settings)
        .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let running = start(follower, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the first look", || stood.borrow().holder == first.holder);
    assert_eq!(stood.borrow().term, 5);

    assert_eq!(
        lease.write(Some(&first), &fallen).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    until("the look at the fallen term", || {
        stood.borrow().holder.is_empty()
    });
    assert_eq!(stood.borrow().term, 5);

    assert_eq!(
        lease.write(Some(&fallen), &back).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    until("the look at the term come back", || {
        stood.borrow().holder == back.holder
    });
    assert_eq!(stood.borrow().term, 5);
    running.stop();
    ended(running);
}

/// Only a loss to an empty holder reads as no record. It may mean release or erasure.
#[test]
fn a_lease_lost_to_another_holder_names_that_holder_at_the_look_at_the_loss() {
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    };
    let store = Losable::default();
    let holder = Elector::new(Box::new(store.clone()), "a@127.0.0.1:1", settings)
        .expect("the settings are in order");
    let fence = holder.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping(holder, standing);
    until("the fence's opening", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    store.put(&LeaseRecord {
        holder: "b@127.0.0.1:2".to_owned(),
        term: 2,
        duration_ms: 60_000,
        ..LeaseRecord::default()
    });
    until("the look at the loss", || {
        stood.borrow().holder != "a@127.0.0.1:1"
    });
    let at_the_loss = stood.borrow().clone();
    let (_, text) = looping.stopped_with("the lease");
    assert_eq!(at_the_loss.holder, "b@127.0.0.1:2", "{text}");
    assert_eq!(at_the_loss.term, 2, "{text}");
}

/// The loss tick reports our old term. The release between looks supplies the higher floor.
#[test]
fn a_term_read_at_the_look_that_loses_the_lease_stands_over_a_holder_restored_under_it() {
    let store = Losable::default();
    let holder = Elector::new(Box::new(store.clone()), "a@127.0.0.1:1", brisk())
        .expect("the settings are in order");
    let fence = holder.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping(holder, standing);
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    store.put_before_the_next_looks([
        LeaseRecord {
            term: 9,
            ..LeaseRecord::default()
        },
        LeaseRecord {
            holder: "x@127.0.0.1:9".to_owned(),
            term: 7,
            duration_ms: 60_000,
            ..LeaseRecord::default()
        },
    ]);
    until("the look at the restored holder", || {
        stood.borrow().holder == "x@127.0.0.1:9"
            || looping.said("the lease's term is under the highest")
    });
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 9,
            looked: true,
            takeovers: [0; 2],
        }
    );
    let (fallen, text) = looping.stopped_with("the lease's term is under the highest");
    assert_eq!(fallen, 1, "{text}");
}

/// The release lands between the renewal's read and write. Only the reread sees its term.
#[test]
fn a_release_read_again_after_a_moved_write_stands_over_a_holder_restored_under_it() {
    let store = Losable::default();
    let holder = Elector::new(Box::new(store.clone()), "a@127.0.0.1:1", brisk())
        .expect("the settings are in order");
    let fence = holder.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping(holder, standing);
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    store.ahead([
        Ahead::Write(LeaseRecord {
            term: 9,
            ..LeaseRecord::default()
        }),
        Ahead::Read(None),
        Ahead::Read(Some(LeaseRecord {
            holder: "x@127.0.0.1:9".to_owned(),
            term: 7,
            duration_ms: 60_000,
            ..LeaseRecord::default()
        })),
    ]);
    until("the look at the restored holder", || {
        stood.borrow().holder == "x@127.0.0.1:9"
            || looping.said("the lease's term is under the highest")
    });
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 9,
            looked: true,
            takeovers: [0; 2],
        }
    );
    let (fallen, text) = looping.stopped_with("the lease's term is under the highest");
    assert_eq!(fallen, 1, "{text}");
}

/// Here the write fails after the follower reads the release on each take attempt.
#[test]
fn a_term_read_at_a_step_that_then_failed_is_counted_while_the_steps_fail() {
    let store = Losable::default();
    store.put(&LeaseRecord {
        holder: "x@127.0.0.1:9".to_owned(),
        term: 3,
        duration_ms: 60_000,
        ..LeaseRecord::default()
    });
    let follower = Elector::new(Box::new(store.clone()), "b@127.0.0.1:2", brisk())
        .expect("the settings are in order");
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let looping = looping(follower, standing);
    until("the holder is followed", || stood.borrow().term == 3);
    store.fail_writes(true);
    store.put_before_the_next_looks([LeaseRecord {
        term: 9,
        ..LeaseRecord::default()
    }]);
    until("the failing streak", || {
        looping.said("an election step failed")
    });
    looks(&mut stood, 2);
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 9,
            looked: true,
            takeovers: [0; 2],
        }
    );
    let (failed, text) = looping.stopped_with("an election step failed");
    assert_eq!(failed, 1, "{text}");
}

/// The first read sets the term floor before the same step can name a holder on reread.
#[test]
fn a_step_that_reads_a_term_and_then_a_holder_restored_under_it_names_nobody() {
    const FALLEN: &str = "the lease's term is under the highest";
    let held = |holder: &str, term: u64| LeaseRecord {
        holder: holder.to_owned(),
        term,
        duration_ms: 60_000,
        ..LeaseRecord::default()
    };
    let store = Losable::default();
    let holder = Elector::new(Box::new(store.clone()), "a@127.0.0.1:1", brisk())
        .expect("the settings are in order");
    let fence = holder.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping(holder, standing);
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    // While this release is pending, each step that reads the lease retries instead of renewing.
    store.fail_writes(true);
    looping
        .stop
        .send(Word::StepDown(None))
        .expect("the loop runs");
    until("the failed release", || {
        looping.said("the release failed and is tried again")
    });
    // Queue both changes together so the retry that reads term 9 gets the scripted write.
    // It bypasses failure mode and forces a reread of the restored holder at term 7.
    store.ahead([
        Ahead::Read(Some(held("z@127.0.0.1:9", 9))),
        Ahead::Write(held("y@127.0.0.1:7", 7)),
    ]);
    until("the step that read both", || stood.borrow().term == 9);
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 9,
            looked: true,
            takeovers: [0; 2],
        }
    );
    until("the line of the fallen term", || looping.said(FALLEN));
    let (fallen, text) = looping.stopped_with(FALLEN);
    assert_eq!(fallen, 1, "{text}");
}

/// Erasure can leave the old fence open until the next successful look or the renew deadline.
#[test]
fn a_record_lost_under_a_live_holder_is_taken_only_after_its_duration() {
    unheld(
        "a lost record",
        Duration::from_millis(400),
        a_lost_record_is_waited_out,
    );
}

/// Both replicas saw the record held. From first noticing the loss, each waits the record's
/// duration and names nobody. The stagger favors the standby unless it is delayed.
fn a_lost_record_is_waited_out() {
    let store = Losable::default();
    let settings = ElectionSettings {
        duration: Duration::from_millis(800),
        renew_period: Duration::from_millis(200),
        renew_deadline: Duration::from_millis(400),
    };
    let (holder, standby) = ("a@127.0.0.1:1", "b@127.0.0.1:2");
    let leader =
        Elector::new(Box::new(store.clone()), holder, settings).expect("the settings are in order");
    let follower = Elector::new(Box::new(store.clone()), standby, settings)
        .expect("the settings are in order");
    let (leader_fence, follower_fence) = (leader.fence(), follower.fence());
    let (leader_standing, led) = watch::channel(ElectionObservation::default());
    let (follower_standing, followed) = watch::channel(ElectionObservation::default());
    let leading = start(leader, Arc::new(MemoryStore::new()), leader_standing).expect("a thread");
    until("the take", || {
        leader_fence.leader_term(Instant::now()) == Some(1)
    });
    let renewals = store.landed();
    until("a renewal", || store.landed() > renewals);
    thread::sleep(settings.renew_period / 2);
    let following =
        start(follower, Arc::new(MemoryStore::new()), follower_standing).expect("a thread");
    until("the standby's look", || followed.borrow().holder == holder);

    let renewals = store.landed();
    until("a renewal", || store.landed() > renewals);
    // One renew deadline is enough to close the fence. A pause past the lease duration
    // can also change the term before the loss.
    bound!(
        leader_fence.leader_term(Instant::now()) == Some(1),
        "the holder did not lead under term 1 at the loss"
    );
    let lost = Instant::now();
    store.lose();
    // Bracket the standby read as in `wait_for`. Watch for another renew deadline after
    // the first observed take so the old fence has time to expire.
    let (mut samples, mut both, mut unnamed) = (0_u32, 0_u32, (false, false));
    // The fence answers only for instants in its window. Date the take at the query so a
    // pause after the read cannot inflate the wait and hide an early take.
    let mut taken: Option<(Duration, u64, bool, Instant)> = None;
    while taken.is_none_or(|(_, _, _, seen)| seen.elapsed() < settings.renew_deadline) {
        let asked_before = Instant::now();
        let before = leader_fence.leader_term(asked_before);
        let asked_between = Instant::now();
        let between = follower_fence.leader_term(asked_between);
        let asked_after = Instant::now();
        let after = leader_fence.leader_term(asked_after);
        samples += 1;
        both += u32::from(before.is_some() && between.is_some() && before == after);
        unnamed.0 |= before.is_none() && led.borrow().holder.is_empty();
        unnamed.1 |= between.is_none() && followed.borrow().holder.is_empty();
        let later = [
            (before, asked_before),
            (between, asked_between),
            (after, asked_after),
        ]
        .into_iter()
        .find_map(|(term, asked)| term.filter(|term| *term > 1).map(|term| (term, asked)));
        if let (None, Some((term, asked))) = (taken, later) {
            taken = Some((
                asked.duration_since(lost),
                term,
                between == Some(term),
                asked,
            ));
        }
        assert!(
            lost.elapsed() < Duration::from_secs(20),
            "neither replica took the lost record in 20 s"
        );
        thread::sleep(Duration::from_micros(200));
    }
    let (took, term, by_standby, _) = taken.expect("a replica leads under a later term");
    let (taker, named_nobody, other) = if by_standby {
        (standby, unnamed.1, &led)
    } else {
        (holder, unnamed.0, &followed)
    };
    // Check both before the term bound. No pause excuses two open fences or an early take.
    assert_eq!(
        both, 0,
        "two open fences in {both} of {samples} samples after the loss"
    );
    assert!(
        took >= settings.duration,
        "{taker} led {took:?} after the loss, sooner than the lost record's duration"
    );
    // A pause longer than the lease can hide term 2 behind a later take.
    bound!(
        term == 2,
        "the first take read after the loss leads under term {term}"
    );
    // The page's row reads this line.
    writeln!(
        std::io::stdout(),
        "LOST_RECORD samples={samples} both_open={both} took_ms={} by={taker}",
        took.as_millis()
    )
    .expect("stdout");
    assert!(named_nobody, "{taker} named a holder through its wait");
    // The old holder may retake. Require term 2 to rule out a stale look at term 1,
    // and end the wait on a later term too if the lease has changed hands again.
    until("the other replica follows the taker", || {
        let look = other.borrow();
        (look.holder == taker && look.term == 2) || look.term > 2
    });
    let read = other.borrow().term;
    bound!(
        read == 2,
        "the other replica reads term {read}, past the taker's"
    );
    following.stop();
    ended(following);
    leading.stop();
    ended(leading);
}
