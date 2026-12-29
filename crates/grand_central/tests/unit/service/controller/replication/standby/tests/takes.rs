use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::{
    lag::{standby_reading, take},
    *,
};
use crate::service::elector::{
    ConditionalWriteOutcome, ElectError, LeaseBackend, LeaseRecord, MemoryLease,
};

#[derive(Clone, Copy, Debug)]
enum LagHolds {
    ThisHolder,
    EarlierHolder,
    Never,
    Off,
}

#[derive(Clone, Copy, Debug)]
enum Change {
    ReleaseNamingMe,
    ReleaseNamingAnother,
    ReleaseNamingNone,
    ReleaseUnderHigherTerm,
    SilentExpiry,
    CameAndWent,
    RecordLost,
    ReconnectToReacquired,
    ReusedTerm,
}

fn counts(lag: &Lag, at: Instant) -> bool {
    lag.read(at).is_some_and(|(_, lapse)| lapse.synced())
}

#[test]
fn a_frame_of_a_holders_last_take_counts_for_no_read_of_its_next() {
    let p = Duration::from_secs(1);
    let lease = MemoryLease::new();
    let settings = ElectionSettings::default();
    let mut a = Elector::new(Box::new(lease.clone()), "a@host:1", settings).expect("valid");
    let t0 = Instant::now() + Duration::from_secs(3_600);
    a.lead_at(t0);
    let (writer, lag) = Lag::new(synced_within(Duration::from_secs(10)));
    writer.follow();
    let mut b = standby_reading(&lease, &lag);
    let look = |b: &mut Elector, at, term| {
        let seen = b.tick(at).expect("a look");
        assert!(matches!(seen, TickOutcome::Following { term: t, .. } if t == term));
    };
    let retake = |a: &mut Elector, at, term| {
        assert!(a.release().expect("the release"));
        assert_eq!(
            a.tick(at).expect("the take"),
            TickOutcome::Acquired { term }
        );
        take_of(&lease).1
    };
    writer.follow_take(&take_of(&lease).1, 1);
    writer.applied(t0);
    look(&mut b, t0, 1);
    assert!(counts(&lag, t0), "a frame of the take the lease records");
    let second = retake(&mut a, t0 + p, 2);
    let at = t0 + p + p / 10;
    look(&mut b, at, 2);
    assert!(
        !counts(&lag, at),
        "the first take's frame, read at the second"
    );
    writer.follow_take(&second, 2);
    writer.applied(at);
    assert!(counts(&lag, at), "the second take's frame");
    let third = retake(&mut a, t0 + 2 * p, 3);
    let at = t0 + 2 * p;
    writer.follow_take(&third, 3);
    assert!(lag.age(at).is_none(), "no frame of the third take yet");
    writer.applied(at);
    assert!(!counts(&lag, at), "the lease still read at the second take");
    let at = t0 + 2 * p + p / 10;
    look(&mut b, at, 3);
    assert!(
        counts(&lag, at),
        "a frame that came before the read of its take"
    );
}

#[test]
fn a_take_of_a_lost_record_ends_the_last_leaders_frames_count_at_its_write() {
    let p = Duration::from_secs(1);
    let lease = MemoryLease::new();
    let settings = ElectionSettings::default();
    let mut a = Elector::new(Box::new(lease.clone()), "a@host:1", settings).expect("valid");
    let t0 = Instant::now() + Duration::from_secs(3_600);
    a.lead_at(t0);
    let (writer, lag) = Lag::new(synced_within(Duration::from_secs(10)));
    writer.follow();
    let mut b = standby_reading(&lease, &lag);
    writer.follow_take(&take_of(&lease).1, 1);
    writer.applied(t0);
    assert!(matches!(
        b.tick(t0).expect("a look"),
        TickOutcome::Following { .. }
    ));
    lease.lose();
    let took = (1..10)
        .map(|k| t0 + p * k)
        .find(|&at| matches!(b.tick(at).expect("a step"), TickOutcome::Acquired { .. }));
    let at = took.expect("a take within ten periods");
    assert!(!counts(&lag, at), "a's frame, read at b's own take");
}

#[test]
fn an_older_builds_frame_stops_counting_when_its_holder_takes_again() {
    let p = Duration::from_secs(1);
    let stamp = 1_000_000;
    let lease = MemoryLease::new();
    let (writer, lag) = Lag::new(synced_within(Duration::from_secs(10)));
    writer.follow();
    let mut b = standby_reading(&lease, &lag);
    let t0 = Instant::now() + Duration::from_secs(3_600);
    write(&lease, "a@host:1", 1, stamp);
    assert!(matches!(
        b.tick(t0).expect("a look"),
        TickOutcome::Following { .. }
    ));
    writer.follow_take(&take("a@host:1", 0), 1);
    writer.applied(t0);
    assert!(counts(&lag, t0));
    write(&lease, "", 1, stamp);
    write(&lease, "a@host:1", 2, stamp + 1);
    let at = t0 + p;
    assert!(matches!(
        b.tick(at).expect("a look"),
        TickOutcome::Following { term: 2, .. }
    ));
    assert!(
        !counts(&lag, at),
        "the first take's frame, read at the second"
    );
}

#[test]
fn a_new_held_term_ends_sync_even_if_the_holder_and_stamp_repeat() {
    let lease = MemoryLease::new();
    let (writer, lag) = Lag::new(Duration::from_secs(10));
    writer.follow();
    let mut b = standby_reading(&lease, &lag);
    let at = lag.origin + Duration::from_secs(3_600);
    write(&lease, "a@host:1", 1, 7);
    b.tick(at).expect("the first term");
    writer.follow_take(&take("a@host:1", 7), 1);
    writer.applied(at);
    assert!(counts(&lag, at));
    write(&lease, "a@host:1", 2, 7);
    b.tick(at).expect("the new term");
    assert!(!counts(&lag, at));
}

#[test]
fn restoring_an_old_lease_cannot_restore_sync_with_its_holder() {
    let lease = MemoryLease::new();
    let (writer, lag) = Lag::new(Duration::from_secs(10));
    writer.follow();
    let mut b = standby_reading(&lease, &lag);
    let at = Instant::now() + Duration::from_secs(3_600);
    write(&lease, "a@host:1", 1, 7);
    b.tick(at).expect("first leader");
    writer.follow_take(&take("a@host:1", 7), 1);
    writer.applied(at);
    assert!(counts(&lag, at));
    write(&lease, "c@host:3", 2, 8);
    b.tick(at).expect("another leader");
    assert!(!counts(&lag, at));
    write(&lease, "a@host:1", 1, 7);
    b.tick(at).expect("old lease");
    assert!(!counts(&lag, at), "the old frame");
    writer.follow_take(&take("a@host:1", 7), 1);
    writer.applied(at);
    assert!(!counts(&lag, at), "a frame under a regressed term");
}

struct FailsReads {
    lease: MemoryLease,
    fails: Arc<AtomicBool>,
}

impl LeaseBackend for FailsReads {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        if self.fails.load(Relaxed) {
            return Err(ElectError::Io {
                place: self.place(),
                source: io::Error::other("the lease is away"),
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
        "fails-reads".to_owned()
    }
}

#[derive(Clone, Copy, Debug)]
enum Since {
    Nothing,
    AFailedRead,
    AnotherTakesRelease,
}

#[derive(Clone, Copy, Debug)]
enum Reads {
    ThatTakesRelease,
    LegacyRelease,
    NoRecord,
    AnEmptiedRecord,
}

fn takes_behind(since: Since, reads: Reads) -> (Option<u32>, bool) {
    let p = Duration::from_secs(1);
    let lease = MemoryLease::new();
    let settings = ElectionSettings::default();
    let mut a = Elector::new(Box::new(lease.clone()), "a@host:1", settings).expect("valid");
    let t0 = Instant::now() + Duration::from_secs(3_600);
    a.lead_at(t0);
    let held = take_of(&lease).1;
    let (writer, lag) = Lag::new(synced_within(Duration::from_secs(10)));
    writer.follow();
    let fails = Arc::new(AtomicBool::new(false));
    let backend = FailsReads {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut b = Elector::new(Box::new(backend), "b@host:2", settings).expect("valid");
    elect_synced_first(&mut b, &lag);
    writer.follow_take(&held, 1);
    writer.applied(t0);
    assert!(matches!(
        b.tick(t0).expect("a look"),
        TickOutcome::Following { .. }
    ));
    assert!(counts(&lag, t0));
    assert!(a.step_down(Some(2), t0 + p / 2).expect("the release"));
    match since {
        Since::Nothing => {}
        Since::AFailedRead => {
            fails.store(true, Relaxed);
            assert!(b.tick(t0 + p).is_err(), "the read fails");
            assert!(!counts(&lag, t0 + p), "before the next successful read");
            fails.store(false, Relaxed);
        }
        Since::AnotherTakesRelease => {
            let released = a.observed().expect("the release");
            let other = LeaseRecord {
                acquired_at_micros: held.stamp + 1,
                ..released.clone()
            };
            let mut backend = lease.clone();
            backend.write(Some(released), &other).expect("replace");
            let waits = b.tick(t0 + p).expect("a look");
            assert!(!matches!(waits, TickOutcome::Acquired { .. }), "{waits:?}");
            backend.write(Some(&other), released).expect("restore");
        }
    }
    match reads {
        Reads::ThatTakesRelease => {}
        Reads::LegacyRelease => write(&lease, "", 1, held.stamp),
        Reads::NoRecord => lease.lose(),
        Reads::AnEmptiedRecord => write(&lease, "", 0, 0),
    }
    let sight = t0 + 2 * p;
    let took = (0..10).find(|&k| {
        matches!(
            b.tick(sight + p * k).expect("a step"),
            TickOutcome::Acquired { .. }
        )
    });
    (took, b.took_unsynced())
}

#[test]
fn a_record_with_no_holder_counts_a_frame_while_nothing_doubts_the_take_read_held() {
    use Reads::*;
    use Since::*;
    let (on_time, late) = (false, true);
    let table = [
        (Nothing, ThatTakesRelease, (Some(0), on_time)),
        (Nothing, LegacyRelease, (Some(2), late)),
        (Nothing, NoRecord, (Some(3), on_time)),
        (Nothing, AnEmptiedRecord, (Some(3), on_time)),
        (AFailedRead, ThatTakesRelease, (Some(2), late)),
        (AFailedRead, NoRecord, (Some(5), late)),
        (AFailedRead, AnEmptiedRecord, (Some(5), late)),
        (AnotherTakesRelease, ThatTakesRelease, (Some(2), late)),
        (AnotherTakesRelease, NoRecord, (Some(5), late)),
        (AnotherTakesRelease, AnEmptiedRecord, (Some(5), late)),
    ];
    let mut wrong = Vec::new();
    for (since, reads, want) in table {
        let got = takes_behind(since, reads);
        if got != want {
            wrong.push(format!("{since:?}, {reads:?}: {got:?}, want {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "(periods, waited): {wrong:#?}");
}

fn write(lease: &MemoryLease, holder: &str, term: u64, stamp: u64) {
    let mut backend = lease.clone();
    let current = backend.read().expect("read");
    let record = LeaseRecord {
        holder: holder.to_owned(),
        term,
        acquired_at_micros: stamp,
        renewed_at_micros: stamp + term,
        duration_ms: if holder.is_empty() { 0 } else { 3_000 },
        ..LeaseRecord::default()
    };
    backend.write(current.as_ref(), &record).expect("the write");
}

fn takes_after_equal_stamps(
    holder: &str,
    sees_next: bool,
    a_floor: u64,
    above: Option<u64>,
) -> (u32, bool) {
    let p = Duration::from_secs(1);
    let lease = MemoryLease::new();
    let (writer, lag) = Lag::new(synced_within(Duration::from_secs(10)));
    writer.follow();
    let mut b = standby_reading(&lease, &lag);
    let t0 = lag.origin + Duration::from_secs(3_600);
    let settings = ElectionSettings::default();
    let mut a = Elector::new(Box::new(lease.clone()), "a@host:1", settings).expect("valid");
    let mut next = Elector::new(Box::new(lease.clone()), holder, settings).expect("valid");
    a.step_down(Some(a_floor), t0).expect("a's term floor");
    // Both candidates see the same timestamp ahead of their clocks.
    write(&lease, "", 1, u64::MAX / 2);
    next.tick_with_readiness(t0, false, |_, _, _| true)
        .expect("a look");
    a.tick(t0).expect("a takes the lease");
    let (term, first) = take_of(&lease);
    assert_eq!(term, a_floor + 1);
    assert!(matches!(
        b.tick(t0).expect("a look"),
        TickOutcome::Following { .. }
    ));
    writer.follow_take(&first, term);
    writer.applied(t0 + p / 2);
    assert!(counts(&lag, t0 + p));
    lease.lose();
    let sight = t0 + 3 * p;
    next.lead_at(sight);
    assert_eq!(take_of(&lease), (2, take(holder, first.stamp)));
    if sees_next {
        let seen = b.tick(sight).expect("a look");
        assert!(matches!(seen, TickOutcome::Following { term: 2, .. }));
    }
    assert!(next.step_down(above, sight).expect("the release"));
    for k in 0..10 {
        if let TickOutcome::Acquired { .. } = b.tick(sight + p * k).expect("a step") {
            return (k, b.took_unsynced());
        }
    }
    panic!("no take in ten periods");
}

#[test]
fn a_take_read_held_since_the_frames_take_ends_its_count_for_a_release() {
    assert_eq!(
        takes_after_equal_stamps("c@host:3", true, 1, None),
        (2, true)
    );
}

#[test]
fn an_unseen_holders_release_cannot_give_an_old_frame_priority() {
    for (holder, floor, above, periods) in [
        ("c@host:3", 1, None, 2),
        ("c@host:3", 1, Some(3), 2),
        ("c@host:3", 2, None, 5),
        ("a@host:1", 2, Some(3), 2),
    ] {
        assert_eq!(
            takes_after_equal_stamps(holder, false, floor, above),
            (periods, true),
            "{holder}, floor {floor}, raised to {above:?}"
        );
    }
}

pub(super) fn take_of(lease: &MemoryLease) -> (u64, Take) {
    let record = lease.clone().read().expect("read").expect("a record");
    (record.term, take(&record.holder, record.acquired_at_micros))
}

fn ahead_an_hour(lease: &MemoryLease) {
    let mut backend = lease.clone();
    let record = backend.read().expect("read").expect("a record");
    let hour = 3_600_000_000;
    let ahead = LeaseRecord {
        acquired_at_micros: record.acquired_at_micros + hour,
        renewed_at_micros: record.renewed_at_micros + hour,
        ..record.clone()
    };
    backend.write(Some(&record), &ahead).expect("the write");
}

fn takes(held: LagHolds, event: Change) -> (u32, bool) {
    let p = Duration::from_secs(1);
    let lease = MemoryLease::new();
    let leader = |id: &str| {
        Elector::new(Box::new(lease.clone()), id, ElectionSettings::default())
            .expect("valid settings")
    };
    let t0 = Instant::now() + Duration::from_secs(3_600);
    let mut z = leader("z@host:9");
    z.lead_at(t0);
    let zs = take_of(&lease);
    assert!(z.release().expect("the release"));
    // z's clock ran an hour ahead: a seeds its stamp above z's, d never saw
    // either, so the reused term's two takes differ with the clock still.
    ahead_an_hour(&lease);
    let t1 = t0 + 10 * p;
    let mut a = leader("a@host:1");
    let took = a.tick(t1).expect("the take");
    assert_eq!(took, TickOutcome::Acquired { term: 2 });
    let first = take_of(&lease);
    let (writer, lag) = Lag::new(synced_within(Duration::from_secs(10)));
    let mut b = standby_reading(&lease, &lag);
    let looked = t1 + p / 10;
    assert!(matches!(
        b.tick(looked).expect("a look"),
        TickOutcome::Following { term: 2, .. }
    ));
    let word = t1 + p / 2;
    let (sight, this, before, framed) = match event {
        Change::ReleaseNamingMe | Change::ReleaseNamingAnother => {
            assert!(a.names_a_successor());
            assert!(a.step_down(None, word).expect("the leave"));
            if matches!(event, Change::ReleaseNamingMe) {
                b.named_successor_under(2, &first.1);
                (word, first, zs, looked)
            } else {
                b.named_under(2, &first.1);
                (word + p, first, zs, looked)
            }
        }
        Change::ReleaseNamingNone => {
            assert!(a.release().expect("the release"));
            (word, first, zs, looked)
        }
        Change::ReleaseUnderHigherTerm => {
            assert!(a.step_down(Some(7), word).expect("the leave"));
            let (term, released) = take_of(&lease);
            assert_eq!(
                (term, released.stamp),
                (7, first.1.stamp),
                "the take's stamp"
            );
            (word, first, zs, looked)
        }
        Change::SilentExpiry => (looked, first, zs, looked),
        Change::CameAndWent => {
            assert!(a.release().expect("the release"));
            let mut c = leader("c@host:3");
            let took = c.tick(word + p).expect("the take");
            assert_eq!(took, TickOutcome::Acquired { term: 3 });
            let cs = take_of(&lease);
            assert!(c.release().expect("the release"));
            (word + 2 * p + p / 10, cs, first, word + p)
        }
        Change::ReconnectToReacquired => {
            assert!(a.release().expect("the release"));
            let took = a.tick(word + p).expect("the take again");
            assert_eq!(took, TickOutcome::Acquired { term: 3 });
            let second = take_of(&lease);
            let seen = b.tick(word + p + p / 2).expect("a look");
            assert!(matches!(seen, TickOutcome::Following { term: 3, .. }));
            assert!(a.release().expect("the release"));
            (word + 2 * p + p / 10, second, first, word + p)
        }
        Change::RecordLost => {
            lease.lose();
            (word, first, zs, looked)
        }
        Change::ReusedTerm => {
            let mut d = leader("d@host:4");
            assert!(!d.step_down(Some(1), t0).expect("no holder is known"));
            lease.lose();
            d.lead_at(word + 2 * p);
            let ds = take_of(&lease);
            assert_eq!(ds.0, first.0, "the term taken again");
            let seen = b.tick(word + 2 * p + p / 20).expect("a look");
            assert!(matches!(seen, TickOutcome::Following { term: 2, .. }));
            assert!(d.release().expect("the release"));
            (word + 2 * p + p / 10, ds, first, word + 2 * p)
        }
    };
    if !matches!(held, LagHolds::Off) {
        writer.follow();
    }
    match held {
        LagHolds::ThisHolder => writer.follow_take(&this.1, this.0),
        LagHolds::EarlierHolder => writer.follow_take(&before.1, before.0),
        LagHolds::Never | LagHolds::Off => {}
    }
    if matches!(held, LagHolds::ThisHolder | LagHolds::EarlierHolder) {
        writer.applied(framed);
    }
    let start = u32::from(matches!(event, Change::SilentExpiry));
    for k in start..10 {
        let tick = b.tick(sight + p * k).expect("a step");
        if matches!(tick, TickOutcome::Acquired { .. }) {
            return (k, b.took_unsynced());
        }
    }
    panic!("{held:?} x {event:?}: no take in ten periods");
}

#[test]
fn when_a_standby_takes_by_what_its_lag_holds_and_how_the_record_changed() {
    use Change::*;
    use LagHolds::*;
    let late = [(0, false), (2, true), (2, true), (0, false)];
    let cells = [
        (ReleaseNamingMe, [(0, false); 4]),
        (ReleaseNamingAnother, late),
        (ReleaseNamingNone, late),
        (ReleaseUnderHigherTerm, late),
        (SilentExpiry, [(3, false), (5, true), (5, true), (3, false)]),
        (CameAndWent, [(2, true), (2, true), (2, true), (0, false)]),
        (RecordLost, [(3, false), (5, true), (5, true), (3, false)]),
        (ReconnectToReacquired, late),
        (ReusedTerm, late),
    ];
    let mut wrong = Vec::new();
    for (event, row) in cells {
        for (held, want) in [ThisHolder, EarlierHolder, Never, Off].into_iter().zip(row) {
            let got = takes(held, event);
            if got != want {
                wrong.push(format!("{held:?} x {event:?}: {got:?}, want {want:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_replica_that_runs_no_standby_takes_over_unsynced_when_an_elector_with_no_sync_would() {
    let took = [true, false].map(|reads_lag| {
        let p = Duration::from_secs(1);
        let lease = MemoryLease::new();
        let settings = ElectionSettings::default();
        let mut a = Elector::new(Box::new(lease.clone()), "a@host:1", settings).expect("valid");
        let t0 = Instant::now() + Duration::from_secs(3_600);
        a.lead_at(t0);
        let (_, lag) = Lag::new(synced_within(Duration::from_secs(10)));
        let mut b = if reads_lag {
            standby_reading(&lease, &lag)
        } else {
            Elector::new(Box::new(lease.clone()), "b@host:2", settings).expect("valid")
        };
        assert!(matches!(
            b.tick(t0).expect("a look"),
            TickOutcome::Following { .. }
        ));
        let at = (1..60)
            .map(|k| t0 + p * k)
            .find(|&at| matches!(b.tick(at).expect("a step"), TickOutcome::Acquired { .. }));
        (at.expect("a take within a minute") - t0, b.took_over())
    });
    assert_eq!(took[1].1, Some(false));
    assert_eq!(took[0], took[1]);
}
