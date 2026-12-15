//! The lag a standby writes: its age, its bound and its turns, the take
//! its frame counts for, and the look of a standby that reads it.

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

/// The take of `holder` stamped `stamp`.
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
                // One holder, and its stamp or none: a's frame of stamp 11
                // counts for a1 alone, a's frame of no stamp for a1 and a2.
                let counts = fresh && matches!((f, l), (0, 0) | (1, 0 | 1));
                assert_eq!(synced, counts, "frame {f}, lease {l}, {age} s");
                assert_eq!(lag.unsynced_at(at + Duration::from_secs(age)), !counts);
            }
        }
    }
    let (_, lag) = Lag::new(within);
    assert!(!lag.unsynced_at(Instant::now()), "no standby runs");
}

/// A standby over `lease` that reads its sync from `lag`, as the bind hands it.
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
    let read = Arc::clone(lag);
    standby.unsynced_at(move |at| read.follows().then(|| read.unsynced_at(at - ahead)));
    (standby, lag.origin + ahead)
}

#[test]
fn a_standby_at_its_leaders_head_takes_a_release_at_its_next_look_and_a_named_one_at_once() {
    let settings = ElectionSettings::default();
    let t0 = Instant::now() + Duration::from_secs(3_600);
    let word = t0 + Duration::from_millis(500);
    let look = word + Duration::from_millis(1);
    // Synced: the leader's last frame reached the head as it left.
    // Unsynced: no frame ever did, and only a named standby takes at once.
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
    // A frame dated `at`, written when the clock reads `wrote`.
    let write = |at, wrote| writer.applied_with(at, || wrote);
    let start = Instant::now();
    // Before any frame: not synced, nothing to lapse, no turn told.
    assert!(!lag.synced(start));
    assert_eq!((lag.read(start), turned()), (None, 0));

    // The first frame turns the sync.
    write(start, start);
    // The lag holds the frame's instant at a whole microsecond.
    let frame = start - lag.age(start).expect("a frame applied");
    assert_eq!(turned(), 1);
    let under = bound - Duration::from_micros(1);
    assert!(lag.synced(frame + under));
    assert_eq!(
        lag.read(frame + under),
        Some((under, Lapse::At(frame + bound)))
    );
    // At the bound it is gone, and there is nothing left to lapse.
    assert!(!lag.synced(frame + bound));
    assert_eq!(lag.read(frame + bound), Some((bound, Lapse::Lapsed)));

    // A frame written inside the bound keeps the sync and tells no
    // turn.
    let last = frame + under;
    write(last, last);
    assert_eq!(turned(), 1);
    // An apply that straddles the lapse: its frame is dated inside the
    // bound and written at it, after a reader read the sync gone.
    write(last + under, last + bound);
    assert_eq!(turned(), 2);
    assert!(lag.synced(last + bound));

    // A replica follows from the word of its standby's build alone.
    assert!(!lag.follows());
    writer.follow();
    assert!(lag.follows());
}

#[test]
fn a_bound_the_clock_cannot_add_to_a_frame_never_lapses() {
    // The longest bound there is: no clock holds a frame's instant plus
    // it.
    let (writer, lag) = Lag::new(Duration::MAX);
    writer.of_one_take();
    let turns = lag.turns();
    let at = Instant::now();
    writer.applied(at);
    // The read says the frame's age, and that the sync does not lapse.
    let (age, lapse) = lag.read(at).expect("a frame applied");
    assert_eq!(lapse, Lapse::Never);
    // The lag holds the frame's instant at a whole microsecond.
    let frame = at - age;
    // A day on with no further frame it says the same, and reads synced.
    let day = Duration::from_secs(86_400);
    assert_eq!(lag.read(frame + day), Some((day, Lapse::Never)));
    assert!(lag.synced(frame + day));
    // No reader read such a sync gone: the next frame tells no turn.
    writer.applied_with(frame + day, || frame + day);
    assert_eq!(*turns.borrow(), 1);
}

#[test]
fn a_bound_the_clock_adds_to_the_lags_origin_and_not_to_its_frame_never_lapses() {
    // The most whole seconds the clock adds to a lag's own origin. It adds
    // one and not every count of them: halving finds the last it adds, and
    // a second more is past what it holds.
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
    // The same lag under that bound, and a frame one second past its
    // origin. The clock adds the bound to the origin and not to the
    // frame's instant: the sum the read checks is the frame's.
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
    // A frame at the most microseconds the lag counts, one a microsecond
    // on, whose count is the most 64 bits hold, and one a millisecond on,
    // whose count they do not hold: each on a lag that holds no frame.
    for past in [0, 1, 1_000].map(Duration::from_micros) {
        let (writer, lag) = Lag::new(bound);
        writer.of_one_take();
        // The frame's word is its count of microseconds past the origin,
        // plus one: the most the lag counts is one under the most the word
        // holds.
        let kept = lag.origin + Duration::from_micros(u64::MAX - 1);
        let at = kept + past;
        writer.applied(at);
        // The lag keeps the frame at that count, and its age is the rest.
        assert_eq!(
            lag.read(at),
            Some((past, Lapse::At(kept + bound))),
            "{past:?}"
        );
    }
}

#[test]
fn an_applied_frame_dated_before_the_lapse_and_written_after_it_tells_a_turn() {
    // The loop reads its instant, applies the batch, then writes the
    // lag: the clock of that write says whether a reader saw the sync
    // gone, not the instant the frame carries.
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
    // Nothing to forget: no turn told.
    writer.forget();
    assert_eq!(*turns.borrow(), 0);
    writer.applied(now);
    assert!(lag.synced(now));
    // The frame is gone, and a reader that read it looks again.
    writer.forget();
    assert_eq!((lag.read(now), *turns.borrow()), (None, 2));
    writer.forget();
    assert_eq!(*turns.borrow(), 2);
    // The next frame is a first frame.
    writer.applied(now);
    assert_eq!(*turns.borrow(), 3);
}

/// A forget keeps the instant it takes for its one reader: the seed of this
/// replica's probes at a take, which runs ahead of that take's forget or
/// behind it. The sync reads none of it.
#[test]
fn a_forgotten_frame_still_says_when_a_leader_was_last_heard() {
    let (writer, lag) = Lag::new(Duration::from_secs(1));
    writer.of_one_take();
    assert_eq!(lag.heard(), None, "no frame yet");
    // Whole microseconds past the lag's origin: the lag keeps no less.
    let first = lag.origin + Duration::from_secs(5);
    writer.applied(first);
    assert_eq!(lag.heard(), Some(first), "ahead of the forget");
    writer.forget();
    assert_eq!(
        (lag.read(first), lag.heard()),
        (None, Some(first)),
        "behind the forget the sync reads no frame, and the seed reads its instant"
    );
    // The next leader's frame is the later word, and stays it behind its
    // own forget. A forget of nothing takes nothing.
    let next = first + Duration::from_secs(2);
    writer.applied(next);
    assert_eq!(lag.heard(), Some(next));
    writer.forget();
    writer.forget();
    assert_eq!(lag.heard(), Some(next));
}
