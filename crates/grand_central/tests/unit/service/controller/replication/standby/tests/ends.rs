//! The name a stream's end says, and the take it binds to: the one the
//! leader states it left, whatever the frames before it said, or the
//! holder dialed for a leader of an older build; the line a streak of
//! ended streams says; and the rate-limit copies a stream reports, holds
//! back or refuses.

use std::sync::atomic::AtomicBool;

use super::{
    stream::{resync, standing_by, standing_by_over, Bed, FIVE},
    *,
};
use crate::service::{
    controller::{
        replication::election::tests::Said,
        service::{names_successor, not_leader},
    },
    elector::{
        ConditionalWriteOutcome, ElectionSettings, LeaseBackend, LeaseRecord, MemoryLease,
        TickOutcome,
    },
};

/// The end of an older build's stream: a name, and no `TakeLeft`.
fn named_by_older(ended: &Status, successor: &str) -> Status {
    names_successor(ended, successor.to_owned(), None)
}

#[test]
fn a_blocked_stream_delivers_the_last_ack_even_if_the_leader_goes_idle() {
    use std::{
        pin::Pin,
        task::{Context, Poll, Waker},
    };

    let hello = proto::ReplicaHello::default();
    let (acknowledge, mut frames) = replica_frames(hello.clone());
    let mut cx = Context::from_waker(Waker::noop());
    let mut poll = || {
        Pin::new(&mut frames)
            .poll_next(&mut cx)
            .map(|next| next.and_then(|sent| sent.frame))
    };
    assert_eq!(poll(), Poll::Ready(Some(Frame::Hello(hello))));
    let ack = |seq| Some(Frame::Ack(proto::ReplicationAck { seq }));
    let mut last = 0;
    for count in [1, 8, 9, 100] {
        assert!(poll().is_pending());
        for _ in 0..count {
            last += 1;
            acknowledge(last);
        }
        let mut sent = None;
        while let Poll::Ready(Some(frame)) = poll() {
            sent = Some(frame);
        }
        assert_eq!(sent, ack(last), "{count} acknowledgements");
    }
    acknowledge(last + 1);
    acknowledge(last);
    assert_eq!(poll(), Poll::Ready(ack(last + 1)));
    assert!(poll().is_pending());
}

#[tokio::test]
async fn a_reconnect_reports_the_spending_installed_with_its_snapshot() {
    use crate::service::controller::replication::tests::successor_snapshot;

    let mut bed = Bed::new().await;
    bed.confirm_copies();
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let parts = successor_snapshot();
    let term = parts[0].term;
    let cut = parts[0].first_seq - 1;
    let generation = parts[1]
        .snapshot
        .as_ref()
        .expect("a part")
        .rate_limits
        .as_ref()
        .expect("a copy")
        .generation;
    standing.send_replace(bed.holds("leader-1", term));
    let leader = standby.shared.leader_elsewhere();
    let applied = AtomicBool::new(false);
    let first = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        assert!(opened.spending().is_none());
        opened.says(resync()).await;
        for part in parts {
            opened.says(part).await;
        }
        opened.frame().await
    };
    let (ended, ack) = tokio::join!(standby.stream(&leader, &applied), first);
    assert!(ended.applied, "{:?}", ended.why);
    assert_eq!(ack, Some(Frame::Ack(proto::ReplicationAck { seq: cut })));
    let redial = async {
        let mut opened = bed.opened().await;
        let Some(Frame::Hello(hello)) = opened.frame().await else {
            panic!("a reconnect");
        };
        assert_eq!(
            (hello.last_applied_term, hello.last_applied_seq),
            (term, cut)
        );
        let raw = opened
            .spending()
            .expect("the installed limits")
            .to_bytes()
            .expect("binary metadata");
        let expected = [generation, cut, cut].map(u64::to_be_bytes);
        assert_eq!(raw.as_ref(), expected.as_flattened());
    };
    tokio::join!(standby.stream(&leader, &applied), redial);
}

#[tokio::test]
async fn a_cut_whose_rows_landed_without_its_spending_is_never_acknowledged() {
    use crate::{
        service::controller::{
            gateways::tests::lease,
            replication::tests::{standby_policies, successor_snapshot},
        },
        store::{GatewayId, LookOutcome},
    };

    let mut bed = Bed::new().await;
    bed.confirm_copies();
    let (_elector, standing, mut standby) = standing_by(&bed, FIVE);
    let (store, log) = replica();
    store.set_term(1);
    standby.follower = Follower::new(Arc::clone(&store), log, holder(&store))
        .through(standby_policies(&store, None));
    let mut record = lease(GatewayId(1), 1, standby.lag.lag().origin);
    record.term = 1;
    store.issue_decided(record, |_| ()).expect("the old lease");
    let mut busy = store.at_work();
    assert_eq!(busy.look(), LookOutcome::Quiet);

    let parts = successor_snapshot();
    let at = Position {
        seq: parts[0].first_seq - 1,
        term: parts[0].term,
    };
    standing.send_replace(bed.holds("leader-1", at.term));
    let leader = standby.shared.leader_elsewhere();
    let applied = AtomicBool::new(false);
    let first = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened.says(resync()).await;
        for part in parts {
            opened.says(part).await;
        }
        assert_eq!(opened.frame().await, None, "no acknowledgement");
    };
    let (ended, ()) = tokio::join!(standby.stream(&leader, &applied), first);
    assert_eq!(ended.next, Next::Join);
    assert_eq!(standby.follower.place(), at);
    assert_eq!(held_by(&standby.follower).2.len(), 1);
    assert!(store.longest_on_file(0, None).1);

    let redial = async {
        let mut opened = bed.opened().await;
        let Some(Frame::Hello(hello)) = opened.frame().await else {
            panic!("the next hello");
        };
        assert_eq!(
            (hello.last_applied_seq, hello.last_applied_term),
            (at.seq, 0)
        );
        assert!(opened.spending().is_none());
        opened.refuses(Status::aborted("the term ended")).await;
    };
    tokio::join!(standby.stream(&leader, &applied), redial);
    busy.apply();
}

#[tokio::test]
async fn a_standby_that_takes_copies_refuses_a_copy_page_its_snapshot_cannot_hold() {
    use crate::service::controller::replication::tests::{standby_policies, successor_snapshot};

    fn part(batch: &mut proto::ReplicationBatch) -> &mut proto::ReplicationSnapshot {
        batch.snapshot.as_mut().expect("a part")
    }

    let mut bed = Bed::new().await;
    bed.confirm_copies();
    let mut whole = successor_snapshot();
    let seq = whole[0].first_seq - 1;
    let policy = part(&mut whole[0]).generation.take().expect("the policy");
    let page = part(&mut whole[1]).rate_limits.take().expect("a page");
    let workers = std::mem::take(&mut part(&mut whole[3]).workers);
    assert_eq!(workers.len(), 1);
    for (at, mixed, matching) in [
        (1, false, true),
        (0, false, true),
        (1, true, true),
        (0, true, true),
        (1, false, false),
    ] {
        let (_elector, standing, mut standby, (store, _)) = standing_by_over(&bed, FIVE);
        let door = standby_policies(&store, matching.then_some(policy.as_ref()));
        standby.follower = standby.follower.through(door);
        let before = held_by(&standby.follower);
        standing.send_replace(bed.holds("leader-1", whole[0].term));
        let named = standby.shared.leader_elsewhere();
        let mut parts = whole.clone();
        part(&mut parts[at]).rate_limits = Some(page.clone());
        let rows = if mixed { at } else { 3 };
        part(&mut parts[rows]).workers.clone_from(&workers);
        let valid = at == 1 && !mixed && matching;
        let applied = AtomicBool::new(false);
        let script = async {
            let mut opened = bed.opened().await;
            assert!(matches!(opened.frame().await, Some(Frame::Hello(h)) if h.rate_limit_copies));
            opened.says(resync()).await;
            for batch in parts {
                opened.says(batch).await;
            }
            let ack = Frame::Ack(proto::ReplicationAck { seq });
            assert_eq!(opened.frame().await, valid.then_some(ack));
            if valid {
                opened.refuses(Status::aborted("deposed")).await;
            }
        };
        let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
        if valid {
            assert_eq!((ended.next, ended.applied), (Next::Lease, true));
            assert_eq!(standby.follower.place().seq, seq);
            continue;
        }
        assert_eq!((ended.next, ended.applied), (Next::Wait, false));
        let why = ended.why.expect("the standby refused the copy");
        let page = "rate_limits is an invalid or incomplete copy of the snapshot's rate limits";
        assert!(why.contains(page), "{why}");
        assert_eq!(held_by(&standby.follower), before);
        let lag = standby.lag.lag();
        assert!(lag.unsynced_at(lag.origin));
    }
}

/// Another holder serves the address the lease named under term 4, and
/// leads term 5: the standby follows under the term the frames state, and
/// the successor named at the end goes with the take that holder left.
#[tokio::test]
async fn a_stream_is_followed_under_the_term_its_frames_state_not_the_one_dialed() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let (door, said) = Said::door();
    standby.shared.told_through(door);
    standing.send_replace(bed.holds("leader-1", 4));
    let leader = standby.shared.leader_elsewhere();
    let served = Take {
        holder: format!("leader-2@{}", bed.addr),
        stamp: 33,
    };
    let frame = proto::ReplicationBatch {
        acquired_at_micros: served.stamp,
        acquired_by: served.holder.clone(),
        acquired_term: 5,
        ..proto::ReplicationBatch::default()
    };
    let left = Status::aborted("this replica no longer leads term 5");
    let end = names_successor(&left, "standby-0".to_owned(), Some((&served, 5)));
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened.says(frame).await;
        opened.refuses(end).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&leader, &applied), script);
    assert_eq!(ended.next, Next::Lease);
    let synced = standby.shared.generations.synced_term();
    assert_eq!(synced, 5, "the frame's term");
    assert_eq!(said.named(), vec![(true, 5, served)], "the take it left");
}

/// A leader that left for a named successor says the name at the end of a
/// stream that stood. The standby tells its election whether the name is
/// its own. An end with no detail says nothing, as the end a leader of an
/// earlier build sends, and neither does a detail that names nobody.
#[tokio::test]
async fn a_stream_that_ends_with_a_successors_name_says_it_to_the_election() {
    let mut bed = Bed::new().await;
    // An older leader states no take: the name goes with the holder
    // dialed, no stamp, and the term dialed.
    let dialed = Take {
        holder: format!("leader-1@{}", bed.addr),
        stamp: 0,
    };
    let words = "this replica no longer leads term 7";
    let left = Status::aborted(words);
    for (end, says) in [
        (
            named_by_older(&left, "standby-0"),
            vec![(true, 7, dialed.clone())],
        ),
        (
            named_by_older(&left, "standby-1"),
            vec![(false, 7, dialed.clone())],
        ),
        (left.clone(), Vec::new()),
        (not_leader(Code::Aborted, words, String::new()), Vec::new()),
    ] {
        let (_elector, standing, standby) = standing_by(&bed, FIVE);
        let (door, said) = Said::door();
        standby.shared.told_through(door);
        standing.send_replace(bed.holds("leader-1", 7));
        let leader = standby.shared.leader_elsewhere();
        let applied = AtomicBool::new(false);
        let script = async {
            let mut opened = bed.opened().await;
            assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
            opened.says(proto::ReplicationBatch::default()).await;
            opened.refuses(end).await;
        };
        let (ended, ()) = tokio::join!(standby.stream(&leader, &applied), script);
        assert_eq!(ended.next, Next::Lease);
        let why = format!("Aborted: {words}");
        assert_eq!(ended.why.as_deref(), Some(why.as_str()));
        assert_eq!(said.named(), says);
        assert_eq!(standby.shared.generations.synced_term(), 7);
    }
}

/// Who names the successor: a leader of this build, which states the take
/// it left (leader-1's under term 1, stamp 7), or an older one.
#[derive(Clone, Copy, Debug)]
enum Namer {
    New,
    Older,
}

/// Where the name comes on the stream.
#[derive(Clone, Copy, Debug)]
enum When {
    BeforeAnyFrame,
    AfterAFrame,
    /// On a second stream, before its first frame: the first brought a
    /// frame and ended with no name.
    AfterAReconnect,
}

/// What the standby's elector last read held when the name comes.
#[derive(Clone, Copy, Debug)]
enum Held {
    /// leader-1's take under term 1: the one the name is of.
    TheNamedTake,
    /// leader-1's next take, under term 2.
    ItsRetake,
    /// leader-2's take under term 1, after a lost record.
    AnotherHoldersTake,
    /// Nothing: the elector's first look is at the release.
    Nothing,
}

/// Whether the name a stream ends with waives the wait of the release of
/// what the standby's elector last read held: the release is taken at the
/// standby's next look, not waited out.
async fn waives(namer: Namer, when: When, held: Held) -> bool {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let (door, said) = Said::door();
    standby.shared.told_through(door);
    standing.send_replace(bed.holds("leader-1", 1));
    let leader = standby.shared.leader_elsewhere();
    let (one, two) = (
        format!("leader-1@{}", bed.addr),
        format!("leader-2@{}", bed.addr),
    );
    let named = Take {
        holder: one.clone(),
        stamp: 7,
    };
    let (frame, end) = match namer {
        Namer::New => {
            let frame = proto::ReplicationBatch {
                acquired_at_micros: 7,
                acquired_by: one.clone(),
                acquired_term: 1,
                ..proto::ReplicationBatch::default()
            };
            let left = Status::aborted("this replica no longer leads term 1");
            (
                frame,
                names_successor(&left, "standby-1".to_owned(), Some((&named, 1))),
            )
        }
        Namer::Older => {
            let left = Status::aborted("this replica no longer leads term 1");
            let end = named_by_older(&left, "standby-1");
            (proto::ReplicationBatch::default(), end)
        }
    };
    let applied = AtomicBool::new(false);
    if matches!(when, When::AfterAReconnect) {
        let script = async {
            let mut opened = bed.opened().await;
            assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
            opened.says(frame.clone()).await;
            opened
                .refuses(Status::unavailable("the stream broke"))
                .await;
        };
        let _ = tokio::join!(standby.stream(&leader, &applied), script);
    }
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        if matches!(when, When::AfterAFrame) {
            opened.says(frame).await;
        }
        opened.refuses(end).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&leader, &applied), script);
    assert_eq!(ended.next, Next::Lease);
    // The standby's elector reads the lease, is handed the word, then
    // reads the release of what it last read held.
    let lease = MemoryLease::new();
    let write = |holder: &str, term, stamp, duration_ms| {
        let record = LeaseRecord {
            holder: holder.to_owned(),
            term,
            acquired_at_micros: stamp,
            renewed_at_micros: stamp,
            duration_ms,
            ..LeaseRecord::default()
        };
        let mut backend = lease.clone();
        let current = backend.read().expect("read");
        let written = backend.write(current.as_ref(), &record).expect("write");
        assert_eq!(written, ConditionalWriteOutcome::Done);
    };
    let settings = ElectionSettings::default();
    let own = "standby-0@127.0.0.1:1";
    let mut elector = Elector::new(Box::new(lease.clone()), own, settings).expect("valid settings");
    let (t0, step) = (
        Instant::now() + Duration::from_secs(3_600),
        settings.renew_period,
    );
    let mut look = |at| {
        let seen = elector.tick(at).expect("a look");
        assert!(matches!(seen, TickOutcome::Following { .. }), "{seen:?}");
    };
    let (term, stamp) = match held {
        Held::TheNamedTake => {
            write(&one, 1, 7, 3_000);
            look(t0);
            (1, 7)
        }
        Held::ItsRetake => {
            write(&one, 1, 7, 3_000);
            look(t0);
            write(&one, 2, 9, 3_000);
            look(t0 + step);
            (2, 9)
        }
        Held::AnotherHoldersTake => {
            write(&two, 1, 8, 3_000);
            look(t0);
            (1, 8)
        }
        Held::Nothing => (1, 7),
    };
    // A name passed on to nobody waives nothing.
    let words = said.named();
    assert!(words.len() <= 1, "one name at most: {words:?}");
    for (own, under, take) in &words {
        assert!(!own, "the name is another replica's");
        elector.named_under(*under, take);
    }
    // A release that states a wait of half a renew period.
    write("", term, stamp, 500);
    match elector.tick(t0 + 2 * step).expect("a look") {
        TickOutcome::Acquired { .. } => true,
        TickOutcome::Gone { .. } | TickOutcome::Following { .. } => false,
        other => panic!("{other:?}"),
    }
}

/// A name binds to the take its leader states it left, compared whole
/// with the take the standby last read held, wherever on the stream it
/// comes. A leader of an older build states none: its name binds to a
/// take of the holder and term dialed.
#[tokio::test]
async fn a_name_binds_to_the_take_its_leader_left_wherever_it_comes_on_the_stream() {
    // Every cell of the cross, with its answer. What holds each column
    // that binds nothing, found by removing one guard at a time:
    // - AnotherHoldersTake: `Take::counts_for` in `named_under`, alone.
    // - ItsRetake: twice, by `named_under`'s term check and by the
    //   release's (term, stamp) match in `named_leave`; three times for a
    //   new leader, whose stamp `counts_for` also refuses. Each is pinned
    //   alone in `elector/tests/named_leave.rs`: the term check by
    //   `a_word_under_a_term_the_standby_did_not_see_held_last_binds_nothing`,
    //   the match by
    //   `another_runs_release_under_the_same_term_number_is_waited_out_by_the_named_standby`.
    // - Nothing: no guard; with no take read held there is none to bind.
    let table = [
        (Namer::New, When::BeforeAnyFrame, Held::TheNamedTake, true),
        (Namer::New, When::BeforeAnyFrame, Held::ItsRetake, false),
        (
            Namer::New,
            When::BeforeAnyFrame,
            Held::AnotherHoldersTake,
            false,
        ),
        (Namer::New, When::BeforeAnyFrame, Held::Nothing, false),
        (Namer::New, When::AfterAFrame, Held::TheNamedTake, true),
        (Namer::New, When::AfterAFrame, Held::ItsRetake, false),
        (
            Namer::New,
            When::AfterAFrame,
            Held::AnotherHoldersTake,
            false,
        ),
        (Namer::New, When::AfterAFrame, Held::Nothing, false),
        (Namer::New, When::AfterAReconnect, Held::TheNamedTake, true),
        (Namer::New, When::AfterAReconnect, Held::ItsRetake, false),
        (
            Namer::New,
            When::AfterAReconnect,
            Held::AnotherHoldersTake,
            false,
        ),
        (Namer::New, When::AfterAReconnect, Held::Nothing, false),
        (Namer::Older, When::BeforeAnyFrame, Held::TheNamedTake, true),
        (Namer::Older, When::BeforeAnyFrame, Held::ItsRetake, false),
        (
            Namer::Older,
            When::BeforeAnyFrame,
            Held::AnotherHoldersTake,
            false,
        ),
        (Namer::Older, When::BeforeAnyFrame, Held::Nothing, false),
        (Namer::Older, When::AfterAFrame, Held::TheNamedTake, true),
        (Namer::Older, When::AfterAFrame, Held::ItsRetake, false),
        (
            Namer::Older,
            When::AfterAFrame,
            Held::AnotherHoldersTake,
            false,
        ),
        (Namer::Older, When::AfterAFrame, Held::Nothing, false),
        (
            Namer::Older,
            When::AfterAReconnect,
            Held::TheNamedTake,
            true,
        ),
        (Namer::Older, When::AfterAReconnect, Held::ItsRetake, false),
        (
            Namer::Older,
            When::AfterAReconnect,
            Held::AnotherHoldersTake,
            false,
        ),
        (Namer::Older, When::AfterAReconnect, Held::Nothing, false),
    ];
    let mut wrong = Vec::new();
    for (namer, when, held, expected) in table {
        if waives(namer, when, held).await != expected {
            wrong.push((namer, when, held, expected));
        }
    }
    assert!(
        wrong.is_empty(),
        "cells that differ (expected shown): {wrong:?}"
    );
}

/// The lines a case's subscriber kept.
#[derive(Clone, Default)]
struct Logged(Arc<Mutex<Vec<u8>>>);

impl io::Write for Logged {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn a_streak_of_streams_that_applied_nothing_is_said_once_and_again_after_one_that_did() {
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    // A second subscriber stays registered beside it: with one alone a
    // line is on or off by the thread that reaches it first.
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _kept = tracing::subscriber::set_default(subscriber);
    // The message between the mark that ends the line's head and the name
    // of its first field: a word more behind its last is no match.
    let line = ": this standby does not follow its leader: it lost its stream controller_id=";
    let said = || {
        let kept = lines.0.lock();
        let text = String::from_utf8_lossy(&kept);
        text.matches(line).count()
    };
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let (stop, stopped) = watch::channel(false);
    standing.send_replace(bed.holds("leader-1", 1));
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    // Three streams the leader refuses: one line.
    for _ in 0..3 {
        let opened = bed.opened().await;
        opened.refuses(Status::unavailable("not yet")).await;
    }
    // A stream that applies a frame ends the streak: the reason of the
    // next one is said anew.
    let opened = bed.opened().await;
    assert_eq!(said(), 1);
    opened.says(proto::ReplicationBatch::default()).await;
    opened.refuses(Status::unavailable("not yet")).await;
    let _next = bed.opened().await;
    assert_eq!(said(), 2);
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
}
