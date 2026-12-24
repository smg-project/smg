use std::task::{Wake, Waker};

use axum::body::Bytes;
use http_body_util::StreamBody;
use tokio::sync::mpsc;
use tonic::{
    codec::Codec as _, codegen::tokio_stream::wrappers::ReceiverStream, metadata::MetadataMap,
};
use tonic_prost::ProstCodec;

use super::*;

#[derive(Default)]
struct Counted(AtomicUsize);

impl Wake for Counted {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

struct Driven {
    _frames: mpsc::Sender<Result<http_body::Frame<Bytes>, Status>>,
    batches: Batches,
    wakes: Arc<Counted>,
}

impl Driven {
    async fn open(leader: &Leader, source: &Replication, place: Position, copies: bool) -> Self {
        Self::dial(leader, source, place, copies, None).await
    }

    async fn dial(
        leader: &Leader,
        source: &Replication,
        place: Position,
        copies: bool,
        follower: Option<&standby::Follower>,
    ) -> Self {
        Self::dial_with(leader, source, place, copies, follower, |headers| {
            if let Some(follower) = follower {
                follower.report_spending(place, headers);
            }
        })
        .await
    }

    async fn dial_with(
        leader: &Leader,
        source: &Replication,
        place: Position,
        copies: bool,
        follower: Option<&standby::Follower>,
        configure: impl FnOnce(&mut MetadataMap),
    ) -> Self {
        let (frames, sent) = mpsc::channel(1);
        let take = follower.map(|f| f.place_with_take().1).unwrap_or_else(|| {
            (place != START)
                .then(|| leader.elector.observed().map(|r| r.take()))
                .flatten()
        });
        let (last_applied_acquired_at_micros, last_applied_acquired_by) =
            take.map_or((0, String::new()), |t| (t.stamp, t.holder));
        let hello = proto::ReplicaFrame {
            frame: Some(Frame::Hello(proto::ReplicaHello {
                replica_id: STANDBY.to_owned(),
                last_applied_seq: place.seq,
                term_seen: leader.term,
                last_applied_term: place.term,
                rate_limit_copies: copies,
                last_applied_acquired_at_micros,
                last_applied_acquired_by,
                ..Default::default()
            })),
        };
        let size = u32::try_from(hello.encoded_len()).expect("a small frame");
        let mut bytes = vec![0];
        bytes.extend_from_slice(&size.to_be_bytes());
        hello.encode(&mut bytes).expect("a vector takes it");
        frames
            .try_send(Ok(http_body::Frame::data(Bytes::from(bytes))))
            .expect("the stream takes the hello");
        let inbound = Streaming::new_request(
            ProstCodec::<proto::ReplicationBatch, proto::ReplicaFrame>::default().decoder(),
            StreamBody::new(ReceiverStream::new(sent)),
            None,
            None,
        );
        let mut request = Request::new(inbound);
        configure(request.metadata_mut());
        let asked_deltas = request
            .metadata()
            .get(RATE_LIMIT_DELTAS)
            .is_some_and(|value| value == "1");
        leader
            .feed
            .start(leader.role.subscribe(), Arc::clone(&leader.store));
        tokio::task::yield_now().await;
        let batches = source
            .replicate(
                &Floors::default(),
                leader.term,
                &standby_identity(),
                request,
                |_| None,
            )
            .await
            .expect("the stream opens");
        assert_eq!(batches.metadata().contains_key(RATE_LIMIT_COPIES), copies);
        assert_eq!(
            batches.metadata().contains_key(RATE_LIMIT_DELTAS),
            copies && asked_deltas
        );
        Self {
            _frames: frames,
            batches: batches.into_inner(),
            wakes: Arc::default(),
        }
    }

    fn woken(&self) -> usize {
        self.wakes.0.load(Ordering::Relaxed)
    }

    fn poll(&mut self) -> Poll<Option<Item>> {
        let waker = Waker::from(Arc::clone(&self.wakes));
        Pin::new(&mut self.batches).poll_next(&mut Context::from_waker(&waker))
    }

    async fn idle_for(&mut self, span: Duration) -> usize {
        let step = Duration::from_millis(10);
        let begun = self.woken();
        let mut seen = begun;
        let mut gone = Duration::ZERO;
        while gone < span {
            tokio::time::advance(step).await;
            gone += step;
            if self.woken() > seen {
                seen = self.woken();
                assert!(self.poll().is_pending(), "a batch at {gone:?}");
            }
        }
        self.woken() - begun
    }
}

async fn to_the_take(leader: &Leader) {
    let gap = leader
        .at
        .saturating_duration_since(tokio::time::Instant::now().into_std());
    let whole = Duration::from_secs(gap.as_secs())
        + Duration::from_millis(u64::from(gap.subsec_millis()) + 1);
    tokio::time::advance(whole).await;
}

#[tokio::test(start_paused = true)]
async fn an_idle_stream_is_woken_by_a_write_and_its_beat_alone() {
    let leader = Leader::leading();
    leader.writes(1);
    to_the_take(&leader).await;
    let head = leader.log.head();
    let mut stream = Driven::open(&leader, &leader.replication(), head, true).await;
    assert!(
        stream.poll().is_pending(),
        "a standby at the head is sent nothing"
    );

    let woken = stream.idle_for(Duration::from_millis(500)).await;
    assert_eq!(woken, 0, "an idle stream was woken");

    let mut told = leader.feed.moved();
    for n in 0..3 {
        let key = format!("http://b{n}:8000");
        leader.registers(WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            models: vec!["m".to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        });
    }
    assert_eq!(stream.woken(), 0, "the writer woke the stream itself");
    tokio::time::timeout(BEAT, told.changed())
        .await
        .expect("the feed's task tells the burst")
        .expect("the feed lives");
    assert_eq!(stream.woken(), 1, "a burst is one wake");
    let sent = match stream.poll() {
        Poll::Ready(Some(Ok(batch))) => batch,
        other => panic!("the burst's batch, not {other:?}"),
    };
    let after = leader.log.head();
    assert_eq!(sent.first_seq, head.seq + 1);
    assert_eq!(
        sent.first_seq + sent.events.len() as u64 - 1,
        after.seq,
        "one batch holds the burst"
    );
    assert!(stream.poll().is_pending(), "nothing follows the burst");

    let woken = stream.idle_for(BEAT - Duration::from_millis(10)).await;
    assert_eq!(woken, 0, "a wake ahead of the heartbeat");
    tokio::time::advance(Duration::from_millis(10)).await;
    assert_eq!(stream.woken(), 2, "the heartbeat's wake");
    match stream.poll() {
        Poll::Ready(Some(Ok(beat))) => {
            assert!(beat.events.is_empty());
            assert_eq!((beat.first_seq, beat.head_seq), (after.seq + 1, after.seq));
        }
        other => panic!("the heartbeat, not {other:?}"),
    }
}

#[tokio::test(start_paused = true)]
async fn a_named_hand_off_counts_each_copy_the_standby_held_before_the_redial_sample() {
    use super::rate_limits::{follows_from, passes, redial, source, standby};

    for (missing, tokens, met) in [
        (0, 0, true),
        (0, 1, true),
        (1, 0, true),
        (1, 1, false),
        (2, 0, false),
        (2, 1, false),
    ] {
        for other_streams in [0, 1, 3] {
            let leader = Leader::leading();
            let source = source(&leader);
            let (_, follower) = standby();
            let mut first = follows_from(&source, &leader, START, true);
            let target = leader.log.head();
            first.backlog = target.seq - missing;
            follower
                .apply(&batch(first.look(leader.at)), leader.at)
                .expect("the first stream");
            assert_eq!(follower.place().seq, target.seq - missing);
            drop(first);

            let replay = |feed: &mut Feed| {
                let sent = batch(feed.look(leader.at));
                assert_eq!(sent.events.len(), 1);
                follower.apply(&sent, leader.at).expect("one event");
                feed.ack(follower.place().seq);
            };
            let (result, mut feed) = tokio::join!(
                biased;
                source.synced_standby(leader.term, STANDBY, 2 * RECHECK),
                async {
                    assert!(passes(&leader.store, 7, tokens, leader.at));
                    for n in 0..other_streams {
                        assert!(passes(&leader.store, 8 + n, tokens, leader.at));
                        drop(follows_from(&source, &leader, START, true));
                    }
                    let mut feed = redial(&source, &leader, &follower);
                    feed.backlog = 1;
                    for _ in 0..missing {
                        assert_eq!(feed.said.load(Ordering::Relaxed), 0);
                        replay(&mut feed);
                    }
                    feed
                }
            );
            assert_eq!(follower.place(), target);
            assert!(leader.log.head().seq > target.seq);
            let expected = if met { Ok(()) } else { Err(Unsynced::Behind) };
            assert_eq!(
                result, expected,
                "missing {missing}, tokens {tokens}, streams {other_streams}"
            );

            let next = || source.synced_standby(leader.term, STANDBY, Duration::ZERO);
            for _ in target.seq..leader.log.head().seq {
                assert_eq!(next().await, Err(Unsynced::Behind));
                replay(&mut feed);
            }
            assert_eq!(next().await, Ok(()));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_redial_at_the_same_position_distinguishes_a_copy_from_a_pointer() {
    use super::rate_limits::{follows_from, passes, receive_baseline, redial, source, standby};

    for (baseline, pointer) in [
        (None, false),
        (None, true),
        (Some(false), false),
        (Some(false), true),
        (Some(true), false),
        (Some(true), true),
    ] {
        let leader = Leader::leading();
        let source = source(&leader);
        let (_, follower) = standby();
        to_the_take(&leader).await;
        if let Some(snapshot) = baseline {
            assert_eq!(
                receive_baseline(&source, &leader, &follower, snapshot, stream_now()),
                Ok(true)
            );
            assert!(passes(&leader.store, 6, 0, leader.at));
        }
        let prior = follower.place().seq;
        let mut feed = redial(&source, &leader, &follower);
        let target = leader.log.head();
        feed.backlog = target.seq - prior;
        let (result, mut resumed) = tokio::join!(
            biased;
            source.synced_standby(leader.term, STANDBY, 2 * RECHECK),
            async {
                let publish = |tenant| {
                    assert!(passes(&leader.store, tenant, 0, leader.at));
                    drop(follows_from(&source, &leader, START, true));
                };
                if pointer {
                    publish(7);
                }
                let sent = batch(feed.look(leader.at));
                follower.apply(&sent, stream_now()).expect("the same log prefix");
                assert_eq!(follower.place(), target);
                drop(feed);
                if pointer && baseline.is_some() {
                    let mut chain = redial(&source, &leader, &follower);
                    chain.backlog = 1;
                    publish(8);
                    let next = batch(chain.look(leader.at));
                    follower.apply(&next, stream_now()).expect("another pointer");
                } else if !pointer {
                    publish(7);
                }
                Driven::dial(&leader, &source, follower.place(), true, Some(&follower)).await
            }
        );
        assert_eq!(leader.log.head().seq, follower.place().seq + 1);
        let expected = if pointer {
            Err(Unsynced::Behind)
        } else {
            Ok(())
        };
        assert_eq!(result, expected, "baseline {baseline:?}, pointer {pointer}");
        let mark = if pointer { prior } else { target.seq };
        assert_eq!(resumed.batches.feed.said.load(Ordering::Relaxed), mark);
        let Poll::Ready(Some(Ok(next))) = resumed.poll() else {
            panic!("the newer copy");
        };
        follower
            .apply(&next, stream_now())
            .expect("the replacement");
        resumed.batches.feed.ack(follower.place().seq);
        assert_eq!(
            source
                .synced_standby(leader.term, STANDBY, Duration::ZERO)
                .await,
            Ok(())
        );
    }
}

#[test]
fn a_batch_puts_the_heartbeat_off_a_second() {
    let leader = Leader::leading();
    let mut feed = leader.feed(START, RING);
    let sent = leader.at + Duration::from_millis(600);
    assert!(!batch(feed.look(sent)).events.is_empty());
    assert!(matches!(
        feed.look(leader.at + Duration::from_millis(1_200)),
        Step::Idle
    ));
    assert!(batch(feed.look(sent + BEAT)).events.is_empty());
}

#[tokio::test(start_paused = true)]
async fn the_beat_sends_changed_spending_without_a_worker_write() {
    let leader = Leader::leading();
    let source = rate_limits::source(&leader);
    to_the_take(&leader).await;
    let mut stream = Driven::open(&leader, &source, leader.log.head(), true).await;
    let Poll::Ready(Some(Ok(first))) = stream.poll() else {
        panic!("the baseline");
    };
    assert_eq!(first.events.len(), 2);
    assert!(stream.poll().is_pending());
    assert!(rate_limits::passes(&leader.store, 7, 0, leader.at));
    assert_eq!(leader.log.head().seq, first.head_seq);
    tokio::time::advance(BEAT).await;
    let Poll::Ready(Some(Ok(next))) = stream.poll() else {
        panic!("the changed limit");
    };
    assert_eq!(next.events.len(), 1);
    let Some(Sent::RateLimits(copy)) = &next.events[0].event else {
        panic!("the tenant copy");
    };
    assert_eq!(copy.tenant_fingerprints, [7]);
}

#[tokio::test(start_paused = true)]
async fn a_failed_sample_is_taken_again_on_its_clock_not_at_a_write() {
    let mut leader = Leader::leading();
    let source = rate_limits::source(&leader);
    to_the_take(&leader).await;
    let mut stream = Driven::open(&leader, &source, leader.log.head(), true).await;
    let Poll::Ready(Some(Ok(baseline))) = stream.poll() else {
        panic!("the baseline");
    };
    assert_eq!(baseline.events.len(), 2);
    assert!(stream.poll().is_pending());
    stream.batches.feed.source = source.clone().telling(restores::door_ahead());
    assert!(rate_limits::passes(&leader.store, 7, 0, leader.at));
    tokio::time::advance(BEAT).await;
    assert!(stream.poll().is_pending(), "a failed sample sends nothing");
    let renewed = leader.elector.tick(stream_now());
    assert!(
        matches!(renewed, Ok(TickOutcome::Renewed { .. })),
        "{renewed:?}"
    );
    stream.batches.feed.source = source;
    tokio::time::advance(BEAT / 2).await;
    let woken = stream.woken();
    let mut told = leader.feed.moved();
    leader.writes(0);
    tokio::time::timeout(BEAT, told.changed())
        .await
        .expect("the feed's task tells the write")
        .expect("the feed lives");
    assert_eq!(stream.woken(), woken + 1, "the write's wake");
    assert!(stream.poll().is_pending(), "the write's look took a sample");
    tokio::time::advance(BEAT / 2).await;
    let Poll::Ready(Some(Ok(retried))) = stream.poll() else {
        panic!("the retry's batch");
    };
    assert_eq!(retried.events.len(), 2, "the write and the changed limit");
    let Some(Sent::RateLimits(copy)) = &retried.events[1].event else {
        panic!("the tenant copy");
    };
    assert_eq!(copy.tenant_fingerprints, [7]);
}

#[tokio::test(start_paused = true)]
async fn an_idle_stream_ends_at_the_roles_word_where_the_lead_ends() {
    let mut leader = Leader::leading();
    to_the_take(&leader).await;
    let head = leader.log.head();
    let mut stream = Driven::open(&leader, &leader.replication(), head, false).await;
    assert!(
        stream.poll().is_pending(),
        "a standby at the head is sent nothing"
    );
    let released = leader.elector.step_down(None, Instant::now());
    assert!(released.expect("the release"));
    leader.role.send_replace(None);
    assert_eq!(stream.woken(), 1, "the role's word wakes the stream");
    match stream.poll() {
        Poll::Ready(Some(Err(ended))) => assert_eq!(ended.code(), Code::Aborted),
        other => panic!("the stream's end, not {other:?}"),
    }
}

#[tokio::test(start_paused = true)]
async fn a_stream_waiting_for_restore_room_is_woken_when_a_restore_ends() {
    let leader = Leader::leading();
    leader.writes(3);
    to_the_take(&leader).await;
    let source = leader.replication();
    let mut held: Vec<_> = (0..4)
        .map(|_| {
            source
                .restore(leader.term, || leader.at, false)
                .expect("the term is served")
        })
        .collect();
    assert!(held.iter().all(Option::is_some));
    let mut stream = Driven::open(&leader, &source, past_the_head(&leader), false).await;
    match stream.poll() {
        Poll::Ready(Some(Ok(word))) => assert!(word.resync_required),
        other => panic!("the word to re-sync, not {other:?}"),
    }
    assert!(stream.poll().is_pending(), "no room for the cut");
    drop(held.pop());
    assert_eq!(stream.woken(), 1, "a restore's end wakes the stream");
    match stream.poll() {
        Poll::Ready(Some(Ok(part))) => assert!(part.snapshot.is_some()),
        other => panic!("the snapshot's first part, not {other:?}"),
    }
}

#[tokio::test(start_paused = true)]
async fn a_restores_end_leaves_a_caught_up_stream_asleep() {
    let leader = Leader::leading();
    leader.writes(1);
    to_the_take(&leader).await;
    let source = leader.replication();
    let held = source
        .restore(leader.term, || leader.at, false)
        .expect("the term is served")
        .expect("a restore holds a slot");
    let mut stream = Driven::open(&leader, &source, leader.log.head(), false).await;
    assert!(
        stream.poll().is_pending(),
        "a caught-up standby is sent nothing"
    );
    drop(held);
    assert_eq!(stream.woken(), 0, "a restore's end woke a caught-up stream");
}

#[tokio::test]
async fn a_leader_negotiates_fallback_rows_with_old_and_new_standbys() {
    use super::rate_limits::{passes, source, standby};
    use crate::{engine::framework::limits::TENANTS, service::proto::rate_limit_copy::By};

    for snapshot in [false, true] {
        let leader = Leader::leading();
        let source = source(&leader);
        assert!(passes(&leader.store, 0, 5, leader.at));
        assert!(!passes(&leader.store, 0, 0, leader.at));
        let place = if snapshot {
            past_the_head(&leader)
        } else {
            START
        };

        // Older copy-capable standby omits `x-smg-rate-limit-fallbacks`.
        let mut old_stream = Driven::open(&leader, &source, place, true).await;
        let mut tenant_copies = 0usize;
        let mut admission_copies = 0usize;
        let check_old_copy = |copy: &proto::RateLimitCopy| -> (usize, usize) {
            let width = copy.amount_mask.count_ones() as usize;
            match copy.by() {
                By::Tenant => {
                    assert_eq!(
                        copy.spent.len(),
                        copy.tenant_fingerprints.len() * width,
                        "old standby requires exact keys * width (snapshot {snapshot})"
                    );
                    (1, 0)
                }
                By::Admission => {
                    assert_eq!(
                        copy.spent.len(),
                        width,
                        "admission row must not be stripped (snapshot {snapshot})"
                    );
                    (0, 1)
                }
                By::Unspecified => panic!("unexpected grouping"),
            }
        };
        if snapshot {
            let first = match old_stream.poll() {
                Poll::Ready(Some(Ok(batch))) => batch,
                other => panic!("expected resync_required, got {other:?}"),
            };
            assert!(first.resync_required);
            let (_, old_follower) = standby();
            let mut staged = old_follower.staging();
            let (cut, told, spending) = loop {
                let batch = match old_stream.poll() {
                    Poll::Ready(Some(Ok(batch))) => batch,
                    other => panic!("expected snapshot part, got {other:?}"),
                };
                if let Some(copy) = batch
                    .snapshot
                    .as_ref()
                    .and_then(|part| part.rate_limits.as_deref())
                {
                    let (t, a) = check_old_copy(copy);
                    tenant_copies += t;
                    admission_copies += a;
                }
                if let Some(done) = staged.take(&batch, leader.at).expect("snapshot part") {
                    break done;
                }
            };
            assert!(old_follower
                .restore(cut, told.as_ref(), spending)
                .expect("old standby restores"));
        } else {
            let live = match old_stream.poll() {
                Poll::Ready(Some(Ok(batch))) => batch,
                other => panic!("expected live batch, got {other:?}"),
            };
            for event in &live.events {
                if let Some(Sent::RateLimits(copy)) = &event.event {
                    let (t, a) = check_old_copy(copy);
                    tenant_copies += t;
                    admission_copies += a;
                }
            }
            let (_, old_follower) = standby();
            old_follower
                .apply(&live, leader.at)
                .expect("old standby applies");
        }
        assert_eq!((tenant_copies, admission_copies), (1, 1));

        // Fill tracked tenants + overflow on leader, then replicate to new standby sending header.
        for n in 1..=TENANTS as u64 {
            assert!(passes(
                &leader.store,
                n.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                0,
                leader.at
            ));
        }
        let overflow_a = (TENANTS as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let overflow_b = (TENANTS as u64 + 2).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        assert!(passes(&leader.store, overflow_a, 0, leader.at));
        assert!(!passes(&leader.store, overflow_b, 0, leader.at));

        let (new_store, new_follower) = standby();
        let new_place = if snapshot {
            past_the_head(&leader)
        } else {
            START
        };
        let mut new_stream =
            Driven::dial(&leader, &source, new_place, true, Some(&new_follower)).await;
        if snapshot {
            let first = match new_stream.poll() {
                Poll::Ready(Some(Ok(batch))) => batch,
                other => panic!("expected resync_required, got {other:?}"),
            };
            assert!(first.resync_required);
            let mut staged = new_follower.staging();
            let (cut, told, spending) = loop {
                let batch = match new_stream.poll() {
                    Poll::Ready(Some(Ok(batch))) => batch,
                    other => panic!("expected snapshot part, got {other:?}"),
                };
                if let Some(done) = staged.take(&batch, leader.at).expect("snapshot part") {
                    break done;
                }
            };
            assert!(new_follower
                .restore(cut, told.as_ref(), spending)
                .expect("new standby restores"));
        } else {
            let live = match new_stream.poll() {
                Poll::Ready(Some(Ok(batch))) => batch,
                other => panic!("expected live batch, got {other:?}"),
            };
            new_follower
                .apply(&live, leader.at)
                .expect("new standby applies");
        }
        assert!(election::taken(&new_store, leader.term + 1, true));
        assert!(
            !passes(&new_store, 0, 0, leader.at),
            "new standby enforces no-tenant fallback (snapshot {snapshot})"
        );
        assert!(
            !passes(&new_store, overflow_b, 0, leader.at),
            "new standby enforces overflow fallback (snapshot {snapshot})"
        );
    }
}

#[tokio::test]
async fn a_leader_gates_documentless_snapshot_generations_on_standby_header() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        service::controller::Controller,
        stages::registry::StageRegistry,
    };

    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let apply_unheld = |store: &MemoryStore| {
        let mut spec: PolicySpec = serde_yaml::from_str(rate_limits::POLICY).expect("valid policy");
        spec.generation = 1;
        store
            .apply(AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validated"))
            .expect("direct store apply");
    };

    for (copies, prior_caps) in [(false, false), (true, false), (true, true)] {
        for applied in [0_u64, 1] {
            let leader = Leader::leading();
            if applied == 1 {
                apply_unheld(&leader.store);
            }
            let documents = door(&leader);
            let source = leader.replication().telling(documents);
            let lost = past_the_head(&leader);

            let (old_store, old_follower) = rate_limits::standby();
            old_follower.expect_copies(copies);
            old_follower.expect_deltas(copies && prior_caps);
            if applied == 1 {
                apply_unheld(&old_store);
            }
            let mut old_stream =
                Driven::dial_with(&leader, &source, lost, copies, None, |headers| {
                    if prior_caps {
                        headers.insert(RATE_LIMIT_DELTAS, AsciiMetadataValue::from_static("1"));
                        headers.insert(RATE_LIMIT_FALLBACKS, AsciiMetadataValue::from_static("1"));
                    }
                })
                .await;
            assert_eq!(
                old_stream.batches.feed.deltas.is_some(),
                copies && prior_caps
            );
            assert_eq!(
                old_stream.batches.feed.rate_limit_fallbacks,
                copies && prior_caps
            );
            let first = match old_stream.poll() {
                Poll::Ready(Some(Ok(batch))) => batch,
                other => panic!("expected resync_required, got {other:?}"),
            };
            assert!(first.resync_required);
            let mut staged = old_follower.staging();
            let (cut, told, spending) = loop {
                let batch = match old_stream.poll() {
                    Poll::Ready(Some(Ok(batch))) => batch,
                    other => panic!("expected snapshot part, got {other:?}"),
                };
                if let Some(part) = batch.snapshot.as_ref().filter(|part| part.part == 0) {
                    assert!(
                        part.generation.is_none(),
                        "pre-PR standby omitting header must get no documentless generation (copies={copies}, prior_caps={prior_caps}, applied={applied}): {:?}",
                        part.generation
                    );
                }
                if let Some(done) = staged.take(&batch, leader.at).expect("snapshot part") {
                    break done;
                }
            };
            assert!(told.is_none());
            assert_eq!(old_follower.restore(cut, told.as_ref(), spending), Ok(true));

            let (new_store, new_follower) = rate_limits::standby();
            new_follower.expect_copies(copies);
            new_follower.expect_deltas(copies && prior_caps);
            if applied == 1 {
                apply_unheld(&new_store);
            }
            let mut new_stream =
                Driven::dial_with(&leader, &source, lost, copies, None, |headers| {
                    if prior_caps {
                        headers.insert(RATE_LIMIT_DELTAS, AsciiMetadataValue::from_static("1"));
                    }
                    new_follower.report_spending(lost, headers);
                })
                .await;
            assert_eq!(
                new_stream.batches.feed.deltas.is_some(),
                copies && prior_caps
            );
            assert_eq!(new_stream.batches.feed.rate_limit_fallbacks, copies);
            let first = match new_stream.poll() {
                Poll::Ready(Some(Ok(batch))) => batch,
                other => panic!("expected resync_required, got {other:?}"),
            };
            assert!(first.resync_required);
            let part0 = match new_stream.poll() {
                Poll::Ready(Some(Ok(batch))) => batch,
                other => panic!("expected snapshot part 0, got {other:?}"),
            };
            let part = part0.snapshot.as_ref().expect("part zero");
            assert_eq!(part.part, 0);
            assert_eq!(
                part.generation.as_deref(),
                Some(&worker_wire::generation_told(applied)),
                "current standby sending header receives explicit generation (copies={copies}, prior_caps={prior_caps}, applied={applied})"
            );
        }
    }
}
