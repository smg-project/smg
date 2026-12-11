//! What a stream leaves of a standby's sync: the first batch that shows the
//! standby holds less than its leader ends it, and a frame at the head starts it again.

use std::sync::atomic::AtomicBool;

use super::{
    lag::{standby_reading, take},
    stream::{heartbeat, resync, standing_by, worded, Bed, FIVE},
    *,
};
use crate::service::elector::MemoryLease;

/// What a leader's stream says behind a frame that left its standby at the head.
#[derive(Clone, Copy, Debug)]
enum Says {
    NothingMore,
    EventPastAGap,
    UnreadEvent,
    EventsBesideTheWord,
    PartBesideTheWord,
    TheWord,
    /// The word, then a heartbeat where a part is owed.
    NoPartBehindTheWord,
    /// The word and the first of its snapshot's two parts.
    TheWordAndOnePart,
    /// The same, then the word again.
    TheWordAgain,
    /// The word and a snapshot of an older term: the word ends the sync, not the refusal (#11909).
    ASnapshotItsLogRefuses,
    /// The word and its snapshot whole, which leaves the standby at the head.
    TheWholeSnapshot,
}

/// What the stream's end does next, and whether the standby holds a frame that counts behind it.
async fn left_by(says: Says) -> (Next, bool) {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let leader = led();
    if matches!(says, Says::ASnapshotItsLogRefuses) {
        leader.0.set_term(9);
    }
    let now = Instant::now();
    follow(&standby.follower, &leader.1, now);
    let place = standby.follower.place();
    // The leader writes on: its last event is past a gap, its snapshot two parts.
    a_page_and_one(&leader.0);
    let past = batch(&entries(&leader.1, place).pop().expect("the leader wrote"));
    let unread = proto::ReplicationBatch {
        events: vec![proto::ReplicationEvent::default()],
        ..heartbeat(place)
    };
    let part = proto::ReplicationBatch {
        snapshot: Some(proto::ReplicationSnapshot::default()),
        ..resync()
    };
    let word_and = |parts: Vec<proto::ReplicationBatch>| [vec![resync()], parts].concat();
    // The batches, and whether the stream stands behind them: the case breaks one that does.
    let (batches, stands) = match says {
        Says::NothingMore => (Vec::new(), true),
        Says::EventPastAGap => (vec![past], false),
        Says::UnreadEvent => (vec![unread], false),
        Says::EventsBesideTheWord => (vec![worded(&past)], false),
        Says::PartBesideTheWord => (vec![part], false),
        Says::TheWord => (vec![resync()], true),
        Says::NoPartBehindTheWord => (vec![resync(), heartbeat(place)], false),
        Says::TheWordAndOnePart => (word_and(vec![snapshot(&leader, now).remove(0)]), true),
        Says::TheWordAgain => {
            let first = snapshot(&leader, now).remove(0);
            (word_and(vec![first, resync()]), true)
        }
        Says::ASnapshotItsLogRefuses => (word_and(snapshot(&led(), now)), false),
        Says::TheWholeSnapshot => (word_and(snapshot(&leader, now)), true),
    };
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    let applied = AtomicBool::new(false);
    let mut turns = standby.lag.lag().turns();
    let held = || standby.shared.sync(Instant::now()).is_some();
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        // A heartbeat that states no head: the standby reads synced.
        let _ = turns.borrow_and_update();
        opened.says(proto::ReplicationBatch::default()).await;
        let turned = timeout(FIVE, turns.changed()).await;
        assert!(matches!(turned, Ok(Ok(()))), "the heartbeat's turn");
        assert!(held(), "at the heartbeat");
        for batch in batches {
            opened.says(batch).await;
        }
        if stands {
            opened.refuses(Status::unavailable("gone")).await;
        }
        opened
    };
    let (ended, _opened) = tokio::join!(standby.stream(&named, &applied), script);
    (ended.next, held())
}

/// The rule, every case: the leader's word, an event that does not land and an unread value end it.
#[tokio::test]
async fn a_sync_ends_at_the_first_batch_that_shows_the_standby_holds_less_than_its_leader() {
    use Says::*;
    let table = [
        (NothingMore, Next::Wait, true),
        (EventPastAGap, Next::Join, false),
        (UnreadEvent, Next::Wait, false),
        (EventsBesideTheWord, Next::Wait, false),
        (PartBesideTheWord, Next::Wait, false),
        (TheWord, Next::Wait, false),
        (NoPartBehindTheWord, Next::Wait, false),
        (TheWordAndOnePart, Next::Wait, false),
        (TheWordAgain, Next::Wait, false),
        (ASnapshotItsLogRefuses, Next::Lease, false),
        (TheWholeSnapshot, Next::Wait, true),
    ];
    let mut wrong = Vec::new();
    for (says, next, synced) in table {
        let got = left_by(says).await;
        if got != (next, synced) {
            wrong.push(format!("{says:?}: {got:?}, want {:?}", (next, synced)));
        }
    }
    assert!(wrong.is_empty(), "(the next step, synced): {wrong:#?}");
}

/// Whether a stream's first frame, at the head, states its take's holder, stamp and term.
type States = (bool, bool, bool);

/// Whether that frame counts for the take it states, and for another take of the dialled holder.
async fn counted(states: States) -> (bool, bool) {
    let mut bed = Bed::new().await;
    // A stream left standing ends inside the sync bound: its frame is read while it would count.
    let (_elector, standing, standby) = standing_by(&bed, Duration::from_secs(1));
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    let holder = format!("leader-1@{}", bed.addr);
    let (by, at, under) = states;
    let frame = proto::ReplicationBatch {
        acquired_by: if by { holder.clone() } else { String::new() },
        acquired_at_micros: if at { 7 } else { 0 },
        acquired_term: u64::from(under),
        ..proto::ReplicationBatch::default()
    };
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened.says(frame).await;
        // A part of a take ends the stream there: the case breaks one that stands.
        if by == at && at == under {
            opened.refuses(Status::unavailable("gone")).await;
        }
        opened
    };
    let (ended, _opened) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!(ended.next, Next::Wait);
    let lag = standby.lag.lag();
    let counts = |stamp| {
        lag.tell(Some(&take(&holder, stamp)));
        !lag.unsynced_at(Instant::now())
    };
    (counts(7), counts(8))
}

/// A take is read off a frame whole, or as none stated: a part of one counts for no take.
#[tokio::test]
async fn a_frame_counts_for_the_take_it_states_whole_or_as_dialled_where_it_states_none() {
    let (yes, no) = (true, false);
    let table = [
        // An older build's leader: every take of the dialled holder.
        ((no, no, no), (yes, yes)),
        ((yes, yes, yes), (yes, no)),
        ((no, yes, yes), (no, no)),
        ((yes, no, yes), (no, no)),
        ((yes, yes, no), (no, no)),
        ((yes, no, no), (no, no)),
        ((no, yes, no), (no, no)),
        ((no, no, yes), (no, no)),
    ];
    let mut wrong = Vec::new();
    for (states, want) in table {
        let got = counted(states).await;
        if got != want {
            wrong.push(format!("{states:?}: {got:?}, want {want:?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "(holder, stamp, term): (its take, another): {wrong:#?}"
    );
}

/// A stream's first frame, short of its head, ends the sync only where another take sends it.
#[tokio::test]
async fn a_first_frame_of_another_take_ends_the_sync_kept_from_the_take_before() {
    let mut kept = Vec::new();
    for stamp in [7, 8] {
        let mut bed = Bed::new().await;
        let (_elector, standing, standby) = standing_by(&bed, FIVE);
        standing.send_replace(bed.holds("leader-1", 1));
        let named = standby.shared.leader_elsewhere();
        let holder = format!("leader-1@{}", bed.addr);
        let lag = Arc::clone(standby.lag.lag());
        lag.tell(Some(&take(&holder, 7)));
        let applied = AtomicBool::new(false);
        // Take 7's frame at the head; then a stream of `stamp`'s take, inside a replay.
        for (stamp, head_seq) in [(7, 0), (stamp, 9)] {
            let script = async {
                let mut opened = bed.opened().await;
                assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
                let frame = proto::ReplicationBatch {
                    acquired_by: holder.clone(),
                    acquired_at_micros: stamp,
                    acquired_term: 1,
                    head_seq,
                    ..proto::ReplicationBatch::default()
                };
                opened.says(frame).await;
                opened.refuses(Status::unavailable("gone")).await;
                opened
            };
            let (ended, _opened) = tokio::join!(standby.stream(&named, &applied), script);
            assert_eq!(ended.next, Next::Wait);
        }
        kept.push(!lag.unsynced_at(Instant::now()));
    }
    assert_eq!(kept, [true, false], "the same take, then another");
}

/// A standby told to restore, its leader gone before a part, takes the lease as one out of sync.
#[tokio::test]
async fn a_standby_inside_a_restore_waits_two_renew_periods_more_for_a_silent_leaders_lease() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let lag = Arc::clone(standby.lag.lag());
    let lease = MemoryLease::new();
    let holds = bed.holds("leader-1", 1);
    let settings = ElectionSettings::default();
    let mut a =
        Elector::new(Box::new(lease.clone()), &holds.holder, settings).expect("valid settings");
    a.lead_at(Instant::now() + Duration::from_secs(3));
    let mut b = standby_reading(&lease, &lag);
    standing.send_replace(holds);
    let named = standby.shared.leader_elsewhere();
    let applied = AtomicBool::new(false);
    // A frame at the head on one stream; on the next the word, a stream's first batch.
    for batch in [proto::ReplicationBatch::default(), resync()] {
        let script = async {
            let mut opened = bed.opened().await;
            assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
            opened.says(batch).await;
            opened.refuses(Status::unavailable("gone")).await;
            opened
        };
        let (ended, _opened) = tokio::join!(standby.stream(&named, &applied), script);
        assert_eq!(ended.next, Next::Wait);
    }
    // b's first sight of a's record, which a renews no more.
    let saw = Instant::now();
    let held = b.tick(saw).expect("a look");
    assert!(matches!(held, TickOutcome::Following { term: 1, .. }));
    let late = saw + settings.duration + 2 * settings.renew_period;
    let early = b.tick(late - Duration::from_micros(1)).expect("a look");
    assert!(
        matches!(early, TickOutcome::Following { term: 1, .. }),
        "before two renew periods more: {early:?}"
    );
    let took = b.tick(late + settings.renew_period).expect("the take");
    assert_eq!(
        (took, b.took_unsynced()),
        (TickOutcome::Acquired { term: 2 }, true)
    );
}
