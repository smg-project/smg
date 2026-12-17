//! A standby synced with its leader takes the lease ahead of one out of sync.

use super::*;

/// A candidate whose replica reads `unsynced` at every instant.
fn standby(
    lease: &MemoryLease,
    identity: &str,
    unsynced: bool,
    settings: ElectionSettings,
) -> Elector {
    let mut elector =
        Elector::new(Box::new(lease.clone()), identity, settings).expect("valid settings");
    elector.unsynced_at(move |_| Some(unsynced));
    elector
}

fn following(tick: TickOutcome) -> bool {
    matches!(tick, TickOutcome::Following { .. })
}

#[test]
fn a_synced_standby_takes_a_silent_leaders_lease_first_in_every_order() {
    let tenth = S / 10;
    for synced_phase in 1..=10u32 {
        for unsynced_phase in 1..=10u32 {
            for unsynced_first in [false, true] {
                let lease = MemoryLease::new();
                let t0 = Instant::now() + AHEAD;
                candidate(&lease, "a@host:1").lead_at(t0);
                let mut b = standby(&lease, "b@host:2", false, settings());
                let mut c = standby(&lease, "c@host:3", true, settings());
                // Each standby looks once a renew period, at its own phase
                // past the leader's last renewal at `t0`.
                let mut steps: Vec<(Instant, bool)> = (0..8u32)
                    .flat_map(|k| {
                        [
                            (t0 + tenth * synced_phase + S * k, false),
                            (t0 + tenth * unsynced_phase + S * k, true),
                        ]
                    })
                    .collect();
                steps.sort_by_key(|&(at, out_of_sync)| (at, out_of_sync != unsynced_first));
                let taker = steps.into_iter().find_map(|(at, out_of_sync)| {
                    let elector = if out_of_sync { &mut c } else { &mut b };
                    let tick = elector.tick(at).expect("a step");
                    matches!(tick, TickOutcome::Acquired { .. }).then_some((out_of_sync, at - t0))
                });
                assert_eq!(
                    taker,
                    Some((false, tenth * synced_phase + 3 * S)),
                    "phases {synced_phase}/{unsynced_phase} tenths, out of sync first: {unsynced_first}"
                );
            }
        }
    }
}

#[test]
fn failover_from_the_last_renewal_takes_at_most_four_seconds_synced_and_six_unsynced() {
    for (unsynced, bound) in [(false, 4 * S), (true, 6 * S)] {
        let lease = MemoryLease::new();
        let died = Instant::now() + AHEAD;
        candidate(&lease, "a@host:1").lead_at(died);
        let mut b = standby(&lease, "b@host:2", unsynced, settings());
        let first = died + settings().renew_period;
        assert!(following(
            b.tick(first).expect("first sight of the last renewal")
        ));
        let before = died + bound - Duration::from_micros(1);
        assert!(following(b.tick(before).expect("still waiting")));
        assert_eq!(
            b.tick(died + bound).expect("take at the bound"),
            TickOutcome::Acquired { term: 2 }
        );
        assert_eq!(b.fence().leader_term(died + bound), Some(2));
        assert_eq!(b.took_unsynced(), unsynced);
    }
}

#[test]
fn with_no_synced_standby_the_lease_is_taken_two_renew_periods_late() {
    let long = ElectionSettings {
        duration: Duration::from_secs(15),
        renew_period: Duration::from_secs(2),
        renew_deadline: Duration::from_secs(10),
    };
    for settings in [settings(), long] {
        let lease = MemoryLease::new();
        let t0 = Instant::now() + AHEAD;
        Elector::new(Box::new(lease.clone()), "a@host:1", settings)
            .expect("valid settings")
            .lead_at(t0);
        let mut c = standby(&lease, "c@host:3", true, settings);
        let saw = t0 + S / 2;
        assert!(following(c.tick(saw).expect("a look")));
        let late = saw + settings.duration + 2 * settings.renew_period;
        let before = late - Duration::from_micros(1);
        assert!(following(c.tick(before).expect("a look")), "{settings:?}");
        assert_eq!(
            c.tick(late).expect("the take"),
            TickOutcome::Acquired { term: 2 }
        );
        assert!(c.took_unsynced());
    }
}

#[test]
fn an_unsynced_standby_takes_a_holders_release_two_renew_periods_after_its_first_sight() {
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    let t0 = Instant::now() + AHEAD;
    a.lead_at(t0);
    let mut c = standby(&lease, "c@host:3", true, settings());
    assert!(following(c.tick(t0).expect("a look")));
    assert!(a.release().expect("the release"));
    let saw = t0 + Duration::from_millis(1);
    assert_eq!(c.tick(saw).expect("a look"), TickOutcome::Gone { term: 1 });
    let late = saw + 2 * S;
    assert_eq!(
        c.tick(late - Duration::from_micros(1)).expect("a look"),
        TickOutcome::Gone { term: 1 }
    );
    assert_eq!(
        c.tick(late).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
}

#[test]
fn an_old_leader_back_under_its_identity_waits_behind_a_synced_standby() {
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    candidate(&lease, "a@host:1").lead_at(t0);
    let mut back = standby(&lease, "a@host:1", true, settings());
    let mut b = standby(&lease, "b@host:2", false, settings());
    assert!(following(back.tick(t0 + S / 2).expect("a look")));
    assert!(following(b.tick(t0 + S * 9 / 10).expect("a look")));
    assert!(following(back.tick(t0 + S * 7 / 2).expect("a look")));
    assert_eq!(
        b.tick(t0 + S * 39 / 10).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert!(!b.took_unsynced());
}

#[test]
fn the_sync_is_read_at_the_first_sight_of_the_record_and_not_at_the_take() {
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    candidate(&lease, "a@host:1").lead_at(t0);
    let saw = t0 + S / 2;
    let mut c = candidate(&lease, "c@host:3");
    c.unsynced_at(move |at| Some(at > saw));
    assert!(following(c.tick(saw).expect("a look")));
    assert_eq!(
        c.tick(saw + 3 * S).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert!(!c.took_unsynced());
}

#[test]
fn a_candidate_that_reads_synced_or_nothing_takes_at_the_records_duration() {
    for read in [false, true] {
        let lease = MemoryLease::new();
        let t0 = Instant::now() + AHEAD;
        candidate(&lease, "a@host:1").lead_at(t0);
        let mut c = candidate(&lease, "c@host:3");
        if read {
            c.unsynced_at(|_| Some(false));
        }
        let saw = t0 + S / 2;
        assert!(following(c.tick(saw).expect("a look")));
        assert!(following(
            c.tick(saw + 3 * S - Duration::from_micros(1))
                .expect("a look")
        ));
        assert_eq!(
            c.tick(saw + 3 * S).expect("the take"),
            TickOutcome::Acquired { term: 2 }
        );
    }
}

#[test]
fn a_standby_that_read_another_ones_name_still_waits_for_its_sync() {
    // The leader names a standby that never steps; c and d read the name.
    let lease = MemoryLease::new();
    let t0 = Instant::now() + AHEAD;
    let mut a = candidate(&lease, "a@host:1");
    a.lead_at(t0);
    let mut c = standby(&lease, "c@host:3", false, settings());
    let mut d = standby(&lease, "d@host:4", true, settings());
    assert!(following(c.tick(t0).expect("a look")));
    assert!(following(d.tick(t0).expect("a look")));
    let word = t0 + S / 2;
    assert!(a.names_a_successor());
    assert!(a.step_down(None, word).expect("the leave"));
    named_held(&mut c, 1);
    named_held(&mut d, 1);
    let later = word + S;
    assert_eq!(
        d.tick(later).expect("a look"),
        TickOutcome::Gone { term: 1 }
    );
    assert_eq!(
        c.tick(later).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
}

/// A backend whose every read takes `delay`.
struct SlowRead {
    lease: MemoryLease,
    delay: Duration,
}

impl LeaseBackend for SlowRead {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        thread::sleep(self.delay);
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
        "slow-read".to_string()
    }
}

#[test]
fn the_wait_runs_from_one_reads_end_to_another_and_is_two_renew_periods_not_three() {
    let delay = Duration::from_millis(20);
    let settings = ElectionSettings {
        duration: Duration::from_millis(300),
        renew_period: Duration::from_millis(100),
        renew_deadline: Duration::from_millis(200),
    };
    let lease = MemoryLease::new();
    let mut a = candidate(&lease, "a@host:1");
    a.lead_at(Instant::now() + AHEAD);
    assert!(a.release().expect("the release"));
    let backend = SlowRead {
        lease: lease.clone(),
        delay,
    };
    let mut b = Elector::new(Box::new(backend), "b@host:2", settings).expect("valid settings");
    b.unsynced_at(|_| Some(true));
    let first = b.tick(Instant::now()).expect("a look");
    assert_eq!(first, TickOutcome::Gone { term: 1 });
    let since = b.observed.as_ref().expect("the release").since;
    // A step whose read ends two renew periods after the first sight's.
    let step = since + 2 * settings.renew_period - delay;
    while Instant::now() < step {
        thread::sleep(step.saturating_duration_since(Instant::now()));
    }
    assert_eq!(
        b.tick(step).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
}
