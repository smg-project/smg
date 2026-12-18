//! Use the stored frame time for lapse checks. Lag keeps whole microseconds from its origin.

use super::{takes::take_of, *};
use crate::service::elector::MemoryLease;

#[test]
fn the_lag_is_the_age_of_the_last_applied_frame() {
    let (writer, lag) = Lag::new(Duration::from_secs(1));
    writer.of_one_take();
    let at = Instant::now();
    let millis = |now| lag.age(now).map(|age| age.as_millis());
    assert_eq!(millis(at), None);
    writer.applied(at);
    assert_eq!(millis(at), Some(0));
    assert_eq!(millis(at + Duration::from_millis(250)), Some(250));
    writer.applied(at + Duration::from_millis(200));
    assert_eq!(millis(at + Duration::from_millis(250)), Some(50));
}

pub(super) fn take(holder: &str, stamp: u64) -> Take {
    Take {
        holder: holder.to_owned(),
        stamp,
    }
}

/// Within one term, a frame needs a matching holder, a matching stamp if stated, and a recent head.
#[test]
fn a_kept_frame_counts_only_for_its_own_take_and_inside_the_bound() {
    let within = Duration::from_secs(10);
    let (a1, a2, c1) = (take("a", 11), take("a", 22), take("c", 11));
    let frames = [Some(a1.clone()), Some(take("a", 0)), None];
    let leases = [Some(a1.clone()), Some(a2), Some(c1), None];
    for (f, frame) in frames.iter().enumerate() {
        for (l, lease) in leases.iter().enumerate() {
            for (age, fresh) in [(9, true), (30, false)] {
                let (writer, lag) = Lag::new(within);
                let at = Instant::now();
                writer.follow();
                if let Some(frame) = frame {
                    writer.follow_take(frame, 1);
                    writer.applied(at);
                }
                lag.tell(lease.as_ref().map(|take| (take, 1)));
                let read = lag.read(at + Duration::from_secs(age));
                let synced = read.is_some_and(|(_, lapse)| lapse.synced());
                let counts = fresh && matches!((f, l), (0, 0) | (1, 0 | 1));
                assert_eq!(synced, counts, "frame {f}, lease {l}, {age} s");
                assert_eq!(lag.unsynced_at(at + Duration::from_secs(age)), !counts);
            }
        }
    }
    let (_, lag) = Lag::new(within);
    assert!(!lag.unsynced_at(Instant::now()), "no standby runs");
}

pub(super) fn standby_reading(lease: &MemoryLease, lag: &Arc<Lag>) -> Elector {
    let settings = ElectionSettings::default();
    let mut standby =
        Elector::new(Box::new(lease.clone()), "b@host:2", settings).expect("valid settings");
    elect_synced_first(&mut standby, lag);
    standby
}

/// Run lease reads an hour ahead of the host, translating their instants back to the live stream.
pub(super) fn standby_reading_stream(lease: &MemoryLease, lag: &Arc<Lag>) -> (Elector, Instant) {
    let ahead = Duration::from_secs(3_600);
    let mut standby = standby_reading(lease, lag);
    let (read, told) = (Arc::clone(lag), Arc::clone(lag));
    standby.unsynced_at(move |at| read.follows().then(|| read.unsynced_at(at - ahead)));
    standby.tells_take(move |lease, at| told.tell_at(lease, at.map(|at| at - ahead)));
    (standby, lag.origin + ahead)
}

#[test]
fn a_standby_at_its_leaders_head_takes_a_release_at_its_next_look_and_a_named_one_at_once() {
    let settings = ElectionSettings::default();
    let t0 = Instant::now() + Duration::from_secs(3_600);
    let word = t0 + Duration::from_millis(500);
    let look = word + Duration::from_millis(1);
    // Here a matching nomination lets the successor skip even the wait for sync.
    for (synced, named) in [(true, false), (true, true), (false, true)] {
        let lease = MemoryLease::new();
        let mut a =
            Elector::new(Box::new(lease.clone()), "a@host:1", settings).expect("valid settings");
        a.lead_at(t0);
        let (writer, lag) = Lag::new(synced_within(Duration::from_secs(10)));
        writer.follow();
        let leads = take_of(&lease).1;
        writer.follow_take(&leads, 1);
        let mut b = standby_reading(&lease, &lag);
        let following = b.tick(t0).expect("a look");
        assert!(matches!(following, TickOutcome::Following { term: 1, .. }));
        if synced {
            writer.applied(word);
        }
        assert_eq!(lag.unsynced_at(look), !synced);
        if named {
            assert!(a.names_a_successor());
            assert!(a.step_down(None, word).expect("the leave"));
            b.named_successor_under(1, &leads);
        } else {
            assert!(a.release().expect("the release"));
        }
        assert_eq!(
            b.tick(look).expect("the take"),
            TickOutcome::Acquired { term: 2 },
            "synced: {synced}, named: {named}"
        );
        assert!(!b.took_unsynced());
    }
}

#[test]
fn the_sync_holds_under_the_bound_and_turns_by_the_clock_of_the_write() {
    let bound = Duration::from_secs(1);
    let (writer, lag) = Lag::new(bound);
    writer.of_one_take();
    assert_eq!(lag.within(), bound);
    let turns = lag.turns();
    let turned = || *turns.borrow();
    let write = |at, wrote| writer.applied_with(at, || wrote);
    let start = Instant::now();
    assert!(!lag.synced(start));
    assert_eq!((lag.read(start), turned()), (None, 0));

    write(start, start);
    let frame = start - lag.age(start).expect("a frame applied");
    assert_eq!(turned(), 1);
    let under = bound - Duration::from_micros(1);
    assert!(lag.synced(frame + under));
    assert_eq!(
        lag.read(frame + under),
        Some((under, Lapse::At(frame + bound)))
    );
    assert!(!lag.synced(frame + bound));
    assert_eq!(lag.read(frame + bound), Some((bound, Lapse::Lapsed)));

    let last = frame + under;
    write(last, last);
    assert_eq!(turned(), 1);
    write(last + under, last + bound);
    assert_eq!(turned(), 2);
    assert!(lag.synced(last + bound));

    // Building the standby marks it as following independently of frame delivery.
    assert!(!lag.follows());
    writer.follow();
    assert!(lag.follows());
}

#[test]
fn a_bound_the_clock_cannot_add_to_a_frame_never_lapses() {
    let (writer, lag) = Lag::new(Duration::MAX);
    writer.of_one_take();
    let turns = lag.turns();
    let at = Instant::now();
    writer.applied(at);
    let (age, lapse) = lag.read(at).expect("a frame applied");
    assert_eq!(lapse, Lapse::Never);
    let frame = at - age;
    let day = Duration::from_secs(86_400);
    assert_eq!(lag.read(frame + day), Some((day, Lapse::Never)));
    assert!(lag.synced(frame + day));
    writer.applied_with(frame + day, || frame + day);
    assert_eq!(*turns.borrow(), 1);
}

#[test]
fn a_bound_the_clock_adds_to_the_lags_origin_and_not_to_its_frame_never_lapses() {
    // The largest whole-second bound that fits at the origin overflows one second later.
    let (_, made) = Lag::new(Duration::ZERO);
    let origin = made.origin;
    let adds = |secs| origin.checked_add(Duration::from_secs(secs)).is_some();
    let (mut most, mut over) = (1, u64::MAX);
    assert!(adds(most) && !adds(over));
    while over - most > 1 {
        let half = most + (over - most) / 2;
        if adds(half) {
            most = half;
        } else {
            over = half;
        }
    }
    let lag = Arc::new(Lag {
        within: Duration::from_secs(most),
        ..Arc::into_inner(made).expect("its writer is dropped")
    });
    let writer = LagWriter {
        lag: Arc::clone(&lag),
    };
    writer.of_one_take();
    let at = origin + Duration::from_secs(1);
    writer.applied(at);
    assert_eq!(lag.read(at), Some((Duration::ZERO, Lapse::Never)));
}

#[test]
fn a_frame_at_or_past_the_most_microseconds_the_lag_counts_is_kept_at_them() {
    let bound = Duration::from_secs(1);
    // One microsecond past the storage limit reaches u64::MAX. A millisecond exceeds it.
    for past in [0, 1, 1_000].map(Duration::from_micros) {
        let (writer, lag) = Lag::new(bound);
        writer.of_one_take();
        // Lag adds one to the microsecond count to reserve zero for no frame.
        let kept = lag.origin + Duration::from_micros(u64::MAX - 1);
        let at = kept + past;
        writer.applied(at);
        assert_eq!(
            lag.read(at),
            Some((past, Lapse::At(kept + bound))),
            "{past:?}"
        );
    }
}

#[test]
fn an_applied_frame_dated_before_the_lapse_and_written_after_it_tells_a_turn() {
    // The loop dates the frame before applying the batch. The write clock determines
    // whether a reader could have seen the previous sync lapse.
    let bound = Duration::from_millis(50);
    let (writer, lag) = Lag::new(bound);
    writer.of_one_take();
    let turns = lag.turns();
    let first = lag.origin;
    writer.applied_with(first, || first);
    assert_eq!(*turns.borrow(), 1);
    let dated = first + bound - Duration::from_millis(1);
    writer.applied_with(dated, || first + bound + Duration::from_millis(10));
    assert_eq!(*turns.borrow(), 2);
}

#[test]
fn a_forgotten_frame_reads_as_none_and_tells_a_turn() {
    let (writer, lag) = Lag::new(Duration::from_secs(1));
    writer.of_one_take();
    let turns = lag.turns();
    let now = Instant::now();
    writer.forget();
    assert_eq!(*turns.borrow(), 0);
    writer.applied(now);
    assert!(lag.synced(now));
    // Readers that saw the frame need a turn to check again.
    writer.forget();
    assert_eq!((lag.read(now), *turns.borrow()), (None, 2));
    writer.forget();
    assert_eq!(*turns.borrow(), 2);
    writer.applied(now);
    assert_eq!(*turns.borrow(), 3);
}

/// At a take, only probe seeding needs the last frame time even if `forget` ran first.
#[test]
fn a_forgotten_frame_still_says_when_a_leader_was_last_heard() {
    let (writer, lag) = Lag::new(Duration::from_secs(1));
    writer.of_one_take();
    assert_eq!(lag.heard(), None, "no frame yet");
    let first = lag.origin + Duration::from_secs(5);
    writer.applied(first);
    assert_eq!(lag.heard(), Some(first), "ahead of the forget");
    writer.forget();
    assert_eq!(
        (lag.read(first), lag.heard()),
        (None, Some(first)),
        "behind the forget the sync reads no frame, and the seed reads its instant"
    );
    let next = first + Duration::from_secs(2);
    writer.applied(next);
    assert_eq!(lag.heard(), Some(next));
    writer.forget();
    writer.forget();
    assert_eq!(lag.heard(), Some(next));
}
