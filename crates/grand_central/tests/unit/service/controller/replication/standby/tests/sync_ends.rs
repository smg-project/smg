//! A standby loses its sync as soon as something shows it behind its leader
//! or the lease names another take; a stream that only ends keeps it.

use std::{
    future::Future,
    pin::pin,
    sync::atomic::AtomicBool,
    task::{Context, Poll, Waker},
};

use super::{
    lag::{standby_reading_stream, take},
    stream::{heartbeat, nobody, resync, standing_by, standing_by_over, worded, Bed, FIVE},
    takes::take_of,
    *,
};
use crate::service::{
    controller::replication::{election::taken, MESSAGE_BYTES},
    elector::{ConditionalWriteOutcome, ElectError, LeaseBackend, LeaseRecord, MemoryLease},
};

#[derive(Clone, Copy, Debug)]
enum End {
    Eof,
    Transport,
    Deposed,
    UnreadMessage,
    Oversized,
    EventPastAGap,
    UnreadEvent,
    EventsBesideTheWord,
    PartBesideTheWord,
    TheWord,
    NoPartBehindTheWord,
    TheWordAndOnePart,
    TheWordAgain,
    RefusedSnapshot,
    WholeSnapshot,
}

async fn next_after(end: End) -> Next {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, 3 * FIVE);
    let leader = led();
    if matches!(end, End::RefusedSnapshot) {
        leader.0.set_term(9);
    }
    let lag = standby.lag.lag();
    let now = lag.origin;
    follow(&standby.follower, &leader.1, now);
    let place = standby.follower.place();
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
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    let applied = AtomicBool::new(false);
    let mut turns = lag.turns();
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened.says(heartbeat(place)).await;
        timeout(FIVE, turns.changed())
            .await
            .expect("heartbeat")
            .expect("live lag");
        assert!(lag.synced(now), "{end:?} starts synced");
        match end {
            End::Eof => {}
            End::Transport => opened.refuses(Status::unavailable("gone")).await,
            End::Deposed => opened.refuses(Status::aborted("deposed")).await,
            End::UnreadMessage => opened.refuses(Status::internal("decode error")).await,
            End::Oversized => {
                opened
                    .says(proto::ReplicationBatch {
                        acquired_by: "x".repeat(MESSAGE_BYTES),
                        acquired_at_micros: 7,
                        acquired_term: 1,
                        ..heartbeat(place)
                    })
                    .await;
            }
            End::EventPastAGap => opened.says(past).await,
            End::UnreadEvent => opened.says(unread).await,
            End::EventsBesideTheWord => opened.says(worded(&past)).await,
            End::PartBesideTheWord => opened.says(part).await,
            End::TheWord
            | End::NoPartBehindTheWord
            | End::TheWordAndOnePart
            | End::TheWordAgain
            | End::RefusedSnapshot
            | End::WholeSnapshot => {
                opened.says(resync()).await;
                timeout(FIVE, turns.changed())
                    .await
                    .expect("the word alone ends sync")
                    .expect("live lag");
                assert!(lag.unsynced_at(now), "{end:?} before the first part");
                let parts = match end {
                    End::TheWord => Vec::new(),
                    End::NoPartBehindTheWord => vec![heartbeat(place)],
                    End::TheWordAndOnePart => vec![snapshot(&leader, now).remove(0)],
                    End::TheWordAgain => vec![snapshot(&leader, now).remove(0), resync()],
                    End::RefusedSnapshot => snapshot(&led(), now),
                    End::WholeSnapshot => snapshot(&leader, now),
                    _ => panic!("no restore for {end:?}"),
                };
                for part in parts {
                    opened.says(part).await;
                }
                if matches!(end, End::WholeSnapshot) {
                    assert!(matches!(opened.frame().await, Some(Frame::Ack(_))));
                    assert!(lag.synced(now), "restored at the head on the live stream");
                }
            }
        }
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    let status = match end {
        End::Transport => Some(Code::Unavailable),
        End::Deposed => Some(Code::Aborted),
        End::UnreadMessage => Some(Code::Internal),
        End::Oversized => Some(Code::OutOfRange),
        _ => None,
    };
    if let Some(code) = status {
        let why = ended.why.as_deref().expect("stream status");
        assert!(why.starts_with(&format!("{code:?}: ")), "{end:?}: {why}");
    }
    let starts = 1 + u64::from(matches!(end, End::WholeSnapshot));
    assert_eq!(*lag.syncs().borrow(), starts, "{end:?} started a sync");
    let kept = matches!(
        end,
        End::Eof | End::Transport | End::Deposed | End::WholeSnapshot
    );
    assert_eq!(
        standby.shared.sync(now).is_some(),
        kept,
        "{end:?}: the frame"
    );
    assert_eq!(lag.unsynced_at(now), !kept, "{end:?}: election priority");
    assert!(lag.heard().is_some(), "{end:?} lost the probe seed");
    let asks = matches!(end, End::EventPastAGap);
    assert_eq!(
        standby.asks.load(Ordering::Relaxed),
        asks,
        "{end:?}: the next hello asks"
    );
    ended.next
}

#[tokio::test]
async fn a_sync_ends_where_the_standby_is_shown_behind_and_outlives_a_plain_stream_end() {
    use End::*;
    for (end, next) in [
        (Eof, Next::Wait),
        (Transport, Next::Wait),
        (Deposed, Next::Lease),
        (UnreadMessage, Next::Wait),
        (Oversized, Next::Wait),
        (EventPastAGap, Next::Join),
        (UnreadEvent, Next::Wait),
        (EventsBesideTheWord, Next::Wait),
        (PartBesideTheWord, Next::Wait),
        (TheWord, Next::Wait),
        (NoPartBehindTheWord, Next::Wait),
        (TheWordAndOnePart, Next::Wait),
        (TheWordAgain, Next::Wait),
        (RefusedSnapshot, Next::Lease),
        (WholeSnapshot, Next::Wait),
    ] {
        assert_eq!(next_after(end).await, next, "{end:?}");
    }
}

#[tokio::test]
async fn a_cancelled_stream_keeps_its_frame_until_the_lease_names_another_take() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    let lag = standby.lag.lag();
    let mut turns = lag.turns();
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened.says(proto::ReplicationBatch::default()).await;
        timeout(FIVE, turns.changed())
            .await
            .expect("heartbeat")
            .expect("live lag");
        assert!(lag.synced(lag.origin));
        opened
    };
    let mut opened = tokio::select! {
        opened = script => opened,
        _ = standby.stream(&named, &applied) => panic!("the stream ended before cancellation"),
    };
    assert!(lag.synced(lag.origin), "the cancel alone ended the sync");
    assert_eq!(opened.frame().await, None);
    standing.send_replace(bed.holds("leader-2", 2));
    assert!(lag.unsynced_at(lag.origin));
    standby.lag.applied(lag.origin);
    assert!(lag.unsynced_at(lag.origin), "a withdrawn take published");
}

#[test]
fn a_change_of_leader_ends_sync_even_if_the_old_lease_returns_before_the_stream_turns() {
    let a = take("a", 7);
    for next in [take("b", 7), take("a", 8)] {
        for frame in [a.clone(), take("a", 0)] {
            let (writer, lag) = Lag::new(FIVE);
            writer.follow();
            lag.tell(Some((&a, 1)));
            writer.follow_take(&frame, 1);
            writer.applied(lag.origin);
            assert!(lag.synced(lag.origin));
            lag.tell(Some((&next, 1)));
            assert!(lag.unsynced_at(lag.origin), "{frame:?} to {next:?}");
            lag.tell(Some((&a, 1)));
            assert!(
                lag.unsynced_at(lag.origin),
                "the lease alone revived {frame:?}"
            );
            let late = lag.origin + Duration::from_secs(1);
            writer.applied(late);
            assert!(lag.unsynced_at(late), "a late frame revived {frame:?}");
            assert_eq!(lag.heard(), Some(lag.origin), "the last valid frame");
        }
    }
}

#[tokio::test]
async fn a_first_frame_delayed_past_a_retake_must_identify_the_new_acquisition() {
    let mut bed = Bed::new().await;
    for (term, stamp) in [(2, 7), (1, 8)] {
        for stated in [None, Some((1, 7)), Some((term, stamp))] {
            let current = stated == Some((term, stamp));
            let (_elector, standing, standby) = standing_by(&bed, FIVE);
            let first = bed.holds("leader-1", 1);
            let held = take(&first.holder, 7);
            standing.send_replace(first);
            let dialed = standby.shared.leader_elsewhere();
            let lag = standby.lag.lag();
            lag.tell(Some((&held, 1)));
            let leader = led();
            follow(&standby.follower, &leader.1, lag.origin);
            let place = standby.follower.place();
            leader.0.upsert(facts("http://b:8000", 1));
            let mut frame = batch(&entries(&leader.1, place)[0]);
            if let Some((under, at)) = stated {
                frame.acquired_by.clone_from(&held.holder);
                frame.acquired_at_micros = at;
                frame.acquired_term = under;
            }
            let applied = AtomicBool::new(false);
            let script = async {
                let mut opened = bed.opened().await;
                assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
                lag.tell(Some((&take(&held.holder, stamp), term)));
                opened.says(frame).await;
                let ack = opened.frame().await;
                // A revoked take's batch is neither written nor acknowledged.
                assert_eq!(
                    matches!(ack, Some(Frame::Ack(_))),
                    current,
                    "{term}/{stamp}, {stated:?}: {ack:?}"
                );
                assert_eq!(
                    lag.synced(lag.origin),
                    current,
                    "{term}/{stamp}, {stated:?}"
                );
            };
            let (ended, ()) = tokio::join!(standby.stream(&dialed, &applied), script);
            assert_eq!(*lag.syncs().borrow(), u64::from(current));
            if !current {
                assert_eq!(ended.next, Next::Turn, "{term}/{stamp}, {stated:?}");
                assert_eq!(
                    standby.follower.place(),
                    place,
                    "{term}/{stamp}, {stated:?}"
                );
            }
        }
    }
}

#[tokio::test]
async fn a_failed_lease_read_keeps_the_stream_and_the_same_take_counts_its_frame_again() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let lag = standby.lag.lag();
    let holds = bed.holds("leader-1", 1);
    standing.send_replace(holds.clone());
    let named = standby.shared.leader_elsewhere();
    let mut turns = lag.turns();
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened.says(proto::ReplicationBatch::default()).await;
        timeout(FIVE, turns.changed())
            .await
            .expect("heartbeat")
            .expect("live lag");
        assert!(lag.synced(lag.origin));
        lag.tell(None);
        assert!(
            lag.unsynced_at(lag.origin),
            "an unknown lease counts no frame"
        );
        opened.says(proto::ReplicationBatch::default()).await;
        standing.send_replace(holds);
        assert!(
            lag.synced(lag.origin),
            "the same take counts the frame again"
        );
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!(ended.next, Next::Wait, "the leader ended the stream");
    assert_eq!(*lag.syncs().borrow(), 2);
    assert!(
        !standby.asks.load(Ordering::Relaxed),
        "the next stream resumes"
    );
}

#[tokio::test]
async fn a_lease_read_of_the_take_a_stream_states_keeps_the_stream_dialed_under_an_older_term() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let older = bed.holds("leader-1", 2);
    let holder = older.holder.clone();
    standing.send_replace(older);
    let dialed = standby.shared.leader_elsewhere();
    let lag = standby.lag.lag();
    let mut steps = standby.shared.steps();
    let mut turns = lag.turns();
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened
            .says(proto::ReplicationBatch {
                acquired_by: holder.clone(),
                acquired_at_micros: 7,
                acquired_term: 3,
                ..proto::ReplicationBatch::default()
            })
            .await;
        timeout(FIVE, turns.changed())
            .await
            .expect("the frame at the head")
            .expect("live lag");
        steps.borrow_and_update();
        standing.send_take(bed.holds("leader-1", 3), &take(&holder, 7));
        assert!(lag.synced(lag.origin));
        let mut cx = Context::from_waker(Waker::noop());
        let kept = Future::poll(pin!(standby.turned(&mut steps, &dialed)), &mut cx);
        assert!(
            kept.is_pending(),
            "the read of the stream's own take left it"
        );
        standing.send_replace(nobody(3));
        let kept = Future::poll(pin!(standby.turned(&mut steps, &dialed)), &mut cx);
        assert!(
            kept.is_pending(),
            "a failed read under the stated term left it"
        );
        standing.send_take(bed.holds("leader-1", 4), &take(&holder, 9));
        let left = Future::poll(pin!(standby.turned(&mut steps, &dialed)), &mut cx);
        assert_eq!(left, Poll::Ready(Next::Turn));
    };
    tokio::select! {
        () = script => {}
        _ = standby.stream(&dialed, &applied) => panic!("the stream ended"),
    }
}

#[test]
fn a_failed_read_between_two_stamps_of_one_term_ends_an_older_builds_frame() {
    let (writer, lag) = Lag::new(FIVE);
    writer.follow();
    writer.follow_take(&take("a", 0), 1);
    lag.tell(Some((&take("a", 7), 1)));
    writer.applied(lag.origin);
    assert!(lag.synced(lag.origin));
    lag.tell(None);
    assert!(
        lag.unsynced_at(lag.origin),
        "an unknown lease counts no frame"
    );
    lag.tell(Some((&take("a", 7), 1)));
    assert!(lag.synced(lag.origin), "the same take read again");
    lag.tell(None);
    lag.tell(Some((&take("a", 8), 1)));
    assert!(
        lag.unsynced_at(lag.origin),
        "another stamp revived the frame"
    );
    writer.applied(lag.origin);
    assert!(lag.unsynced_at(lag.origin), "a withdrawn take published");
}

#[tokio::test]
async fn a_new_streams_first_batch_behind_the_head_ends_the_kept_frame() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let leader = led();
    let lag = Arc::clone(standby.lag.lag());
    follow(&standby.follower, &leader.1, lag.origin);
    let place = standby.follower.place();
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    let mut turns = lag.turns();
    let applied = AtomicBool::new(false);
    let script = async {
        let opened = bed.opened().await;
        opened.says(heartbeat(place)).await;
        timeout(FIVE, turns.changed())
            .await
            .expect("the frame at the head")
            .expect("live lag");
        assert!(lag.synced(lag.origin));
    };
    let _ = tokio::join!(standby.stream(&named, &applied), script);
    assert!(lag.synced(lag.origin), "the end kept the frame");
    let applied = AtomicBool::new(false);
    let script = async {
        let opened = bed.opened().await;
        let behind = proto::ReplicationBatch {
            head_seq: place.seq + 5,
            ..heartbeat(place)
        };
        opened.says(behind).await;
        timeout(FIVE, turns.changed())
            .await
            .expect("the frame forgotten")
            .expect("live lag");
    };
    let _ = tokio::join!(standby.stream(&named, &applied), script);
    assert!(lag.unsynced_at(lag.origin), "the replay is not at the head");
    assert!(lag.heard().is_some());
}

/// The three fields of a take can be absent together only on an older stream.
#[tokio::test]
async fn a_frame_states_one_whole_take_or_none_for_the_entire_stream() {
    for mask in 0..8 {
        for first in [true, false] {
            let mut bed = Bed::new().await;
            let (_elector, standing, standby) = standing_by(&bed, FIVE);
            let holds = bed.holds("leader-1", 1);
            let holder = holds.holder.clone();
            standing.send_replace(holds);
            let named = standby.shared.leader_elsewhere();
            let lag = standby.lag.lag();
            lag.tell(Some((&take(&holder, 7), 1)));
            let leader = led();
            follow(&standby.follower, &leader.1, lag.origin);
            let place = standby.follower.place();
            leader.0.upsert(facts("http://b:8000", 1));
            let entry = entries(&leader.1, place).remove(0);
            let batch = proto::ReplicationBatch {
                acquired_by: if mask & 1 == 0 {
                    String::new()
                } else {
                    holder.clone()
                },
                acquired_at_micros: if mask & 2 == 0 { 0 } else { 7 },
                acquired_term: if mask & 4 == 0 { 0 } else { 1 },
                ..batch(&entry)
            };
            let valid = mask == 7 || (first && mask == 0);
            let applied = AtomicBool::new(false);
            let script = async {
                let mut opened = bed.opened().await;
                assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
                if !first {
                    opened
                        .says(proto::ReplicationBatch {
                            acquired_by: holder,
                            acquired_at_micros: 7,
                            acquired_term: 1,
                            ..heartbeat(place)
                        })
                        .await;
                }
                opened.says(batch).await;
                let ack = opened.frame().await;
                assert_eq!(
                    matches!(ack, Some(Frame::Ack(_))),
                    valid,
                    "mask {mask}, first {first}"
                );
                assert_eq!(lag.synced(lag.origin), valid, "mask {mask}, first {first}");
            };
            let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
            assert_eq!(ended.next, Next::Wait);
            assert_eq!(
                standby.follower.place(),
                if valid { entry.at } else { place }
            );
        }
    }
}

#[tokio::test]
async fn a_batch_that_changes_the_holder_stamp_or_term_cannot_write_under_the_first_take() {
    let mut bed = Bed::new().await;
    for changed in ["holder", "stamp", "term", "legacy"] {
        let (_elector, standing, standby) = standing_by(&bed, FIVE);
        let holds = bed.holds("leader-1", 1);
        let holder = holds.holder.clone();
        standing.send_replace(holds);
        let named = standby.shared.leader_elsewhere();
        let lag = standby.lag.lag();
        lag.tell(Some((&take(&holder, 7), 1)));
        let mut turns = lag.turns();
        let leader = led();
        follow(&standby.follower, &leader.1, lag.origin);
        let place = standby.follower.place();
        leader.0.upsert(facts("http://b:8000", 1));
        let entry = entries(&leader.1, place).remove(0);
        let applied = AtomicBool::new(false);
        let script = async {
            let mut opened = bed.opened().await;
            assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
            let beat = if changed == "legacy" {
                heartbeat(place)
            } else {
                proto::ReplicationBatch {
                    acquired_by: holder.clone(),
                    acquired_at_micros: 7,
                    acquired_term: 1,
                    ..heartbeat(place)
                }
            };
            opened.says(beat).await;
            timeout(FIVE, turns.changed())
                .await
                .expect("heartbeat")
                .expect("live lag");
            assert!(lag.synced(lag.origin));
            opened
                .says(proto::ReplicationBatch {
                    acquired_by: if changed == "holder" {
                        "other".to_owned()
                    } else {
                        holder
                    },
                    acquired_at_micros: if changed == "stamp" { 8 } else { 7 },
                    acquired_term: if changed == "term" { 2 } else { 1 },
                    ..batch(&entry)
                })
                .await;
        };
        let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
        assert_eq!(ended.next, Next::Wait);
        assert_eq!(standby.follower.place(), place, "{changed}");
        assert!(lag.unsynced_at(lag.origin));
    }
}

#[tokio::test]
async fn a_standby_inside_a_restore_waits_two_renew_periods_more_for_a_silent_leaders_lease() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, 3 * FIVE);
    let lag = standby.lag.lag();
    let lease = MemoryLease::new();
    let holds = bed.holds("leader-1", 1);
    let settings = ElectionSettings::default();
    let mut a =
        Elector::new(Box::new(lease.clone()), &holds.holder, settings).expect("valid settings");
    let (mut b, saw) = standby_reading_stream(&lease, lag);
    a.lead_at(saw);
    standing.send_replace(holds);
    let named = standby.shared.leader_elsewhere();
    let (term, held) = take_of(&lease);
    lag.tell(Some((&held, term)));
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        let mut turns = lag.turns();
        let frame = proto::ReplicationBatch {
            acquired_by: held.holder,
            acquired_at_micros: held.stamp,
            acquired_term: term,
            ..proto::ReplicationBatch::default()
        };
        opened.says(frame.clone()).await;
        timeout(FIVE, turns.changed())
            .await
            .expect("heartbeat")
            .expect("live lag");
        assert!(lag.synced(lag.origin));
        let tick = b.tick(saw).expect("a look");
        assert!(matches!(tick, TickOutcome::Following { term: 1, .. }));
        opened
            .says(proto::ReplicationBatch {
                resync_required: true,
                ..frame
            })
            .await;
        timeout(FIVE, turns.changed())
            .await
            .expect("the restore starts")
            .expect("live lag");
        let late = saw + settings.duration + 2 * settings.renew_period;
        let early = b.tick(late - Duration::from_micros(1)).expect("a look");
        assert!(
            matches!(early, TickOutcome::Following { term: 1, .. }),
            "{early:?}"
        );
        let took = b.tick(late).expect("the take");
        assert_eq!(
            (took, b.took_unsynced(), b.took_over()),
            (TickOutcome::Acquired { term: 2 }, true, Some(false))
        );
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!(ended.next, Next::Wait);
}

/// Taking over synced over a leader's row proves the list; halting on an unread event leaves it unproven.
#[tokio::test]
async fn a_standby_halted_on_an_unread_event_takes_the_lead_with_an_unproven_list() {
    for unread in [false, true] {
        let mut bed = Bed::new().await;
        let (_elector, standing, standby, (store, _log)) = standing_by_over(&bed, 3 * FIVE);
        let lag = standby.lag.lag();
        let leader = led();
        let id = leader.0.upsert(facts("http://w0:8000", 1)).id();
        follow(&standby.follower, &leader.1, lag.origin);
        assert!(store.snapshot().lists(id));
        let place = standby.follower.place();

        let lease = MemoryLease::new();
        let holds = bed.holds("leader-1", 1);
        let settings = ElectionSettings::default();
        let mut a =
            Elector::new(Box::new(lease.clone()), &holds.holder, settings).expect("valid settings");
        let (mut b, saw) = standby_reading_stream(&lease, lag);
        a.lead_at(saw);
        standing.send_replace(holds);
        let named = standby.shared.leader_elsewhere();
        let (term, held) = take_of(&lease);
        lag.tell(Some((&held, term)));
        let applied = AtomicBool::new(false);
        let script = async {
            let mut opened = bed.opened().await;
            assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
            let mut turns = lag.turns();
            let frame = proto::ReplicationBatch {
                acquired_by: held.holder,
                acquired_at_micros: held.stamp,
                acquired_term: term,
                ..heartbeat(place)
            };
            opened.says(frame.clone()).await;
            timeout(FIVE, turns.changed())
                .await
                .expect("heartbeat")
                .expect("live lag");
            assert!(lag.synced(lag.origin));
            let tick = b.tick(saw).expect("a look");
            assert!(matches!(tick, TickOutcome::Following { term: 1, .. }));
            if unread {
                opened
                    .says(proto::ReplicationBatch {
                        events: vec![proto::ReplicationEvent::default()],
                        ..frame
                    })
                    .await;
                timeout(FIVE, turns.changed())
                    .await
                    .expect("the unread event ends sync")
                    .expect("live lag");
            }
            let wait = if unread {
                settings.duration + 2 * settings.renew_period
            } else {
                settings.duration
            };
            let took = b
                .tick_taking(saw + wait, |term, synced| taken(&store, term, synced))
                .expect("the take");
            assert_eq!(took, TickOutcome::Acquired { term: 2 });
            let at = Instant::now();
            assert_eq!(store.list_unproven(at), unread, "unread: {unread}");
            assert_eq!(store.holds_watch(at), unread, "unread: {unread}");
            assert_eq!(store.decides_nothing(at), unread, "unread: {unread}");
        };
        let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
        assert_eq!(ended.next, Next::Wait);
    }
}

#[test]
fn a_standby_that_forgets_sync_during_the_lease_write_takes_with_an_unproven_list() {
    struct ForgetsOnWrite {
        lease: MemoryLease,
        writer: LagWriter,
    }
    impl LeaseBackend for ForgetsOnWrite {
        fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
            self.lease.read()
        }
        fn write(
            &mut self,
            expected: Option<&LeaseRecord>,
            record: &LeaseRecord,
        ) -> Result<ConditionalWriteOutcome, ElectError> {
            self.writer.forget();
            self.lease.write(expected, record)
        }
        fn place(&self) -> String {
            self.lease.place()
        }
    }

    let settings = ElectionSettings::default();
    let lease = MemoryLease::new();
    let (writer, lag) = Lag::new(3 * FIVE);
    writer.follow();
    let mut a =
        Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", settings).expect("valid settings");
    let t0 = lag.origin;
    assert_eq!(
        a.tick(t0).expect("leader takes"),
        TickOutcome::Acquired { term: 1 }
    );
    let opened = t0 + settings.renew_deadline;
    assert_eq!(
        a.tick(opened).expect("leader opens"),
        TickOutcome::Renewed { term: 1 }
    );
    let (term, held) = take_of(&lease);
    writer.follow_take(&held, term);
    writer.applied(opened);

    let store = MemoryStore::new();
    store.upsert(facts("http://w0:8000", 1));
    let backend = ForgetsOnWrite {
        lease: lease.clone(),
        writer,
    };
    let mut b = Elector::new(Box::new(backend), "b@127.0.0.1:2", settings).expect("valid settings");
    elect_synced_first(&mut b, &lag);

    // Observe the leader holding the lease so lag records its take, then the leader releases.
    assert!(matches!(
        b.tick(opened).expect("follow leader"),
        TickOutcome::Following { term: 1, .. }
    ));
    assert!(lag.synced(opened));
    assert!(a.release().expect("leader releases"));

    // First look observes the leader's release while the standby is still synced.
    let saw = opened + Duration::from_secs(1);
    let first = b
        .tick_with_readiness(saw, false, |term, synced| taken(&store, term, synced))
        .expect("first look");
    assert!(!matches!(first, TickOutcome::Acquired { .. }));
    assert!(lag.synced(saw));

    // During the lease write, ForgetsOnWrite clears the frame as a concurrent resync/halt would.
    let took = b
        .tick_taking(saw + settings.duration, |term, synced| {
            taken(&store, term, synced)
        })
        .expect("take after release wait");
    assert_eq!(took, TickOutcome::Acquired { term: 2 });
    assert_eq!(b.took_over(), Some(false));
    assert!(
        store.list_unproven(Instant::now()),
        "frame withdrawal during lease write still proved the list"
    );
}

#[test]
fn a_standby_that_forgets_sync_after_an_uncertain_lease_write_takes_with_an_unproven_list() {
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
                    source: io::Error::other("write timed out after landing"),
                });
            }
            Ok(outcome)
        }
        fn place(&self) -> String {
            self.lease.place()
        }
    }

    let settings = ElectionSettings::default();
    let lease = MemoryLease::new();
    let (writer, lag) = Lag::new(3 * FIVE);
    writer.follow();
    let mut a =
        Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", settings).expect("valid settings");
    let t0 = lag.origin;
    assert_eq!(
        a.tick(t0).expect("leader takes"),
        TickOutcome::Acquired { term: 1 }
    );
    let opened = t0 + settings.renew_deadline;
    assert_eq!(
        a.tick(opened).expect("leader opens"),
        TickOutcome::Renewed { term: 1 }
    );
    let (term, held) = take_of(&lease);
    writer.follow_take(&held, term);
    writer.applied(opened);

    let store = MemoryStore::new();
    store.upsert(facts("http://w0:8000", 1));
    let backend = ErrorsAfterFirstWrite {
        lease: lease.clone(),
        failed: false,
    };
    let mut b = Elector::new(Box::new(backend), "b@127.0.0.1:2", settings).expect("valid settings");
    elect_synced_first(&mut b, &lag);

    assert!(matches!(
        b.tick(opened).expect("follow leader"),
        TickOutcome::Following { term: 1, .. }
    ));
    assert!(lag.synced(opened));
    assert!(a.release().expect("leader releases"));

    let saw = opened + Duration::from_secs(1);
    let first = b
        .tick_with_readiness(saw, false, |term, synced| taken(&store, term, synced))
        .expect("first look");
    assert!(!matches!(first, TickOutcome::Acquired { .. }));
    assert!(lag.synced(saw));

    // Write lands on the lease backend while synced, but returns an uncertain error.
    let attempt_at = saw + settings.duration;
    assert!(b
        .tick_taking(attempt_at, |term, synced| taken(&store, term, synced))
        .is_err());

    // Frame is withdrawn before the next tick reads back the landed record.
    writer.forget();

    let took = b
        .tick_taking(attempt_at + settings.renew_period, |term, synced| {
            taken(&store, term, synced)
        })
        .expect("adopt landed take");
    assert_eq!(took, TickOutcome::Acquired { term: 2 });
    assert_eq!(b.took_over(), Some(false));
    assert!(
        store.list_unproven(Instant::now()),
        "frame withdrawal before pending take readback still proved the list"
    );
}

#[test]
fn a_reset_stream_keeps_the_frame_and_an_unread_message_does_not() {
    let mut reset = Status::internal("h2 protocol error: stream reset");
    reset.set_source(Arc::new(io::Error::other("RST_STREAM")));
    assert!(!unread_message(&reset), "a reset carries its HTTP/2 error");
    assert!(unread_message(&Status::internal("decode error")));
    assert!(unread_message(&Status::out_of_range("message too large")));
    assert!(!unread_message(&Status::unavailable("gone")));
}

/// Copies are judged once they land ([`Follower::at_head`]), never as their batch arrives.
#[test]
fn a_batch_of_copies_keeps_the_frame_and_a_batch_of_another_take_ends_it() {
    let (ours, other) = (take("leader", 11), take("other", 11));
    let copy = |source_seq| proto::ReplicationEvent {
        event: Some(Sent::RateLimits(proto::RateLimitCopy {
            source_seq,
            last_page: true,
            ..proto::RateLimitCopy::default()
        })),
    };
    for (events, head, stated, kept) in [
        (vec![], 12, &ours, true),
        (vec![copy(10)], 10, &ours, true),
        (vec![copy(10), copy(11)], 11, &ours, true),
        (vec![copy(10), copy(11)], 12, &ours, true),
        (vec![copy(10)], 10, &other, false),
    ] {
        for started in [false, true] {
            let (writer, lag) = Lag::new(BEAT);
            writer.follow();
            lag.tell(Some((&ours, 1)));
            writer.follow_take(&ours, 1);
            writer.applied(lag.origin);
            let mut turns = lag.turns();
            let _ = turns.borrow_and_update();
            let mut sync = StreamSync {
                writer: &writer,
                dialed: (ours.clone(), 1),
                since: writer.withdrawals(),
                started,
            };
            let mut batch = proto::ReplicationBatch {
                first_seq: 10,
                term: 1,
                events: events.clone(),
                head_seq: head,
                acquired_by: stated.holder.clone(),
                acquired_at_micros: stated.stamp,
                acquired_term: 1,
                ..proto::ReplicationBatch::default()
            };
            let accepted = sync.accept(&mut batch, started).is_ok();
            assert_eq!(accepted, kept || !started, "{batch:?}");
            assert_eq!(lag.unsynced_at(lag.origin), !kept, "{batch:?}");
            assert_eq!(turns.has_changed().ok(), Some(!kept), "{batch:?}");
        }
    }
}
