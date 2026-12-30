use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    thread::JoinHandle,
    time::Duration,
};

use bytes::Bytes;
use futures::StreamExt;
use tokio::{
    sync::{mpsc, oneshot},
    time::timeout,
};
use zeromq::{
    prelude::{Socket, SocketRecv, SocketSend},
    DealerSocket, SubSocket, ZmqMessage,
};

use super::*;
use crate::engine::{
    locked, take_replay_action, Engine, EngineParams, FaultStatus, GenEvent, NewRequest,
    TimingModel,
};

fn sample_batch() -> common::KvEventBatch {
    common::KvEventBatch {
        sequence_number: 1,
        timestamp: 1.0,
        dp_rank: Some(0),
        events: vec![common::KvCacheEvent {
            event_id: 1,
            data: Some(common::kv_cache_event::Data::Stored(
                common::KvBlocksStored {
                    blocks: vec![common::KvBlock {
                        block_hash: 42,
                        token_ids: vec![1, 2, 3, 4],
                        block_size: 4,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            )),
        }],
        ..Default::default()
    }
}

fn fast_engine() -> Engine {
    Engine::spawn(EngineParams {
        block_size: 16,
        kv_capacity_tokens: 16 * 1024,
        prefix_cache: true,
        timing: TimingModel::Linear {
            prefill_tps: 1e9,
            decode_base_ms: 0.0,
            decode_per_req_ms: 0.0,
        },
        ..EngineParams::default()
    })
}

async fn run_request(engine: &Engine, id: &str, base_tok: u32) {
    let (tx, mut rx) = mpsc::unbounded_channel();
    engine.submit(NewRequest {
        request_id: id.to_string(),
        prompt_token_ids: (base_tok..base_tok + 64).collect(),
        max_new: 1,
        choice: 0,
        events: tx,
    });
    while let Some(ev) = timeout(Duration::from_secs(5), rx.recv())
        .await
        .expect("request progresses")
    {
        if matches!(ev, GenEvent::Done { .. }) {
            break;
        }
    }
}

fn seq_of(message: &ZmqMessage, frame: usize) -> u64 {
    let seq = message.get(frame).expect("seq");
    u64::from_be_bytes(seq.as_ref().try_into().expect("8 bytes"))
}

fn sent(messages: &[ZmqMessage]) -> Vec<u64> {
    messages.iter().map(|m| seq_of(m, 1)).collect()
}

fn replay_request(start: u64) -> ZmqMessage {
    let mut request = ZmqMessage::from(b"peer".to_vec());
    request.push_back(Vec::new().into());
    request.push_back(start.to_be_bytes().to_vec().into());
    request
}

fn replies(publisher: &Publisher, start: u64, page_cap: Option<usize>) -> Vec<ZmqMessage> {
    let (routing, start) = parse_replay(&replay_request(start)).expect("a request");
    publisher.replay(&routing, start, page_cap)
}

fn replayed(publisher: &Publisher, start: u64, page_cap: Option<usize>) -> (Vec<u64>, bool) {
    let replies = replies(publisher, start, page_cap);
    let seq_frame = if publisher.wire == Wire::Vllm { 3 } else { 2 };
    let mut seqs = Vec::new();
    let mut has_end = false;
    for reply in replies {
        let raw = reply.get(seq_frame).expect("seq");
        if raw.as_ref() == END_SEQ {
            has_end = true;
        } else {
            seqs.push(u64::from_be_bytes(
                raw.as_ref().try_into().expect("8 bytes"),
            ));
        }
    }
    (seqs, has_end)
}

fn published_item(
    at: f64,
    place: Place,
    dropped: bool,
    unreplayable: bool,
    generation: u64,
) -> Published {
    Published {
        batch: Arc::new(common::KvEventBatch {
            timestamp: at,
            ..sample_batch()
        }),
        spans: Vec::new(),
        dropped,
        unreplayable,
        generation,
        place,
    }
}

fn numbered(engine_seq: u64, place: Place) -> Published {
    let mut item = published_item(1.0, place, false, false, 0);
    Arc::make_mut(&mut item.batch).sequence_number = engine_seq;
    item
}

async fn dealer_replay(dealer: &mut DealerSocket, start: u64) -> Vec<u64> {
    let batches = dealer_batches(dealer, start, 4).await;
    batches.into_iter().map(|(seq, _)| seq).collect()
}

async fn dealer_batches(
    dealer: &mut DealerSocket,
    start: u64,
    reply_frames: usize,
) -> Vec<(u64, Bytes)> {
    let mut req = ZmqMessage::from(Vec::new());
    req.push_back(start.to_be_bytes().to_vec().into());
    dealer.send(req).await.expect("send replay req");
    let mut batches = Vec::new();
    loop {
        let reply = timeout(Duration::from_secs(5), dealer.recv())
            .await
            .expect("replay reply")
            .expect("reply ok");
        assert_eq!(reply.len(), reply_frames);
        let raw = reply.get(reply_frames - 2).expect("seq");
        if raw.as_ref() == END_SEQ {
            break;
        }
        let payload = reply.get(reply_frames - 1).expect("payload").clone();
        batches.push((seq_of(&reply, reply_frames - 2), payload));
    }
    batches
}

fn is_clear(payload: &Bytes) -> bool {
    let name = b"AllBlocksCleared";
    payload.windows(name.len()).any(|bytes| bytes == name)
}

async fn wait_sub_ready(engine: &Engine, sub: &mut SubSocket, dealer: &mut DealerSocket) -> u64 {
    let mut submitted = 0u64;
    for i in 0..200u32 {
        run_request(engine, &format!("warm-{i}"), i * 64).await;
        submitted += 1;
        if let Ok(Ok(msg)) = timeout(Duration::from_millis(50), sub.recv()).await {
            let mut last_seen = seq_of(&msg, 1);
            let target = submitted - 1;
            timeout(Duration::from_secs(5), async {
                while dealer_replay(dealer, 0).await.last() < Some(&target) {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("warmup buffered");
            while last_seen < target {
                let extra = timeout(Duration::from_secs(2), sub.recv())
                    .await
                    .expect("drain sub")
                    .expect("sub ok");
                last_seen = seq_of(&extra, 1);
            }
            return last_seen;
        }
    }
    panic!("SUB socket did not receive warmup frame");
}

#[test]
fn replay_answers_from_the_start_sequence_and_ends_with_the_marker() {
    let mut publisher = Publisher::new(b"kv".to_vec(), 3, None, Wire::Vllm);
    for _ in 0..5 {
        let message = publisher.publish(&sample_batch()).expect("a sequence");
        assert_eq!(message.len(), 3);
        assert_eq!(message.get(0).map(|t| t.as_ref()), Some(&b"kv"[..]));
    }
    assert_eq!(publisher.next_seq(), 5);

    let kept = replies(&publisher, 1, None);
    // The buffer keeps the last three (2, 3, 4); 1 is gone.
    let seqs: Vec<u64> = kept[..kept.len() - 1]
        .iter()
        .map(|m| {
            assert_eq!(m.len(), 5, "[peer, empty, topic, seq, payload]");
            assert_eq!(m.get(2).map(|t| t.as_ref()), Some(&b"kv"[..]));
            seq_of(m, 3)
        })
        .collect();
    assert_eq!(seqs, [2, 3, 4]);
    let end = kept.last().expect("end marker");
    assert_eq!(end.len(), 5, "[peer, empty, empty, END, empty]");
    assert_eq!(end.get(0).map(|t| t.as_ref()), Some(&b"peer"[..]));
    assert!(end.get(2).is_some_and(|f| f.is_empty()));
    assert_eq!(end.get(3).map(|t| t.as_ref()), Some(&END_SEQ[..]));
    assert!(end.get(4).is_some_and(|f| f.is_empty()));

    assert_eq!(
        replies(&publisher, 99, None).len(),
        1,
        "only the end marker"
    );

    publisher.restart_at(0);
    assert_eq!(publisher.next_seq(), 0);
    assert_eq!(
        replies(&publisher, 1, None).len(),
        1,
        "the buffer is gone after a restart"
    );
}

#[test]
fn a_replay_request_needs_a_routing_frame_and_an_eight_byte_start() {
    let (routing, start) = parse_replay(&replay_request(7)).expect("a request");
    assert_eq!((routing, start), (vec![b"peer".to_vec(), Vec::new()], 7));

    let unrouted = ZmqMessage::from(7u64.to_be_bytes().to_vec());
    assert_eq!(parse_replay(&unrouted), None);
    for len in [0, 4, 7, 9] {
        let mut bad = ZmqMessage::from(b"peer".to_vec());
        bad.push_back(vec![1; len].into());
        assert_eq!(parse_replay(&bad), None, "{len} bytes");
    }
}

#[test]
fn replay_answers_the_kept_batches_in_order_from_any_start() {
    let mut publisher = Publisher::new(b"kv".to_vec(), 4, None, Wire::Vllm);
    let seq_of_bytes =
        |frame: &Bytes| u64::from_be_bytes(frame.as_ref().try_into().expect("8 bytes"));
    let sent: Vec<(u64, Vec<u8>)> = (0..7u8)
        .map(|i| {
            let message = publisher.keep(vec![i; 3], false).expect("a sequence");
            let seq = seq_of_bytes(message.get(1).expect("seq"));
            (seq, message.get(2).expect("payload").to_vec())
        })
        .collect();
    let replayed = |start: u64| -> Vec<(u64, Vec<u8>)> {
        let replies = replies(&publisher, start, None);
        replies[..replies.len() - 1]
            .iter()
            .map(|m| {
                let seq = seq_of_bytes(m.get(3).expect("seq"));
                (seq, m.get(4).expect("payload").to_vec())
            })
            .collect()
    };
    assert_eq!(replayed(0), sent[3..]);
    assert_eq!(replayed(5), sent[5..]);
    assert!(
        replayed(7).is_empty(),
        "a caught-up peer reads the end marker alone"
    );
}

#[test]
fn a_copy_repeats_its_sequence_and_a_swapped_pair_keeps_its_turns() {
    fn replayed_payloads(publisher: &Publisher) -> Vec<(u64, Vec<u8>)> {
        let replies = replies(publisher, 0, None);
        replies[..replies.len() - 1]
            .iter()
            .map(|m| (seq_of(m, 3), m.get(4).expect("payload").to_vec()))
            .collect()
    }
    fn kept(times: &[f64]) -> Vec<(u64, Vec<u8>)> {
        times
            .iter()
            .zip(0..)
            .map(|(at, seq)| {
                let batch = common::KvEventBatch {
                    timestamp: *at,
                    ..sample_batch()
                };
                (seq, encode_batch(&batch, None, Wire::Vllm, &[]))
            })
            .collect()
    }

    let mut publisher = Publisher::new(b"kv".to_vec(), 8, None, Wire::Vllm);
    let once = publisher.released(&published_item(1.0, Place::InTurn, false, false, 0));
    let again = publisher.released(&published_item(1.0, Place::Again, false, false, 0));
    assert_eq!((sent(&once), sent(&again)), (vec![0], vec![0]));
    assert_eq!(replayed_payloads(&publisher), kept(&[1.0]));

    let ahead = publisher.released(&published_item(3.0, Place::Ahead, false, false, 0));
    assert!(ahead.is_empty());
    assert_eq!(replayed_payloads(&publisher), kept(&[1.0]));
    let pair = publisher.released(&published_item(2.0, Place::Behind, false, false, 0));
    assert_eq!(sent(&pair), [2, 1]);
    assert_eq!(replayed_payloads(&publisher), kept(&[1.0, 2.0, 3.0]));

    assert!(publisher
        .released(&published_item(5.0, Place::Ahead, true, false, 0))
        .is_empty());
    let first_alone = publisher.released(&published_item(4.0, Place::Behind, false, false, 0));
    assert_eq!(sent(&first_alone), [3]);
    assert!(publisher
        .released(&published_item(6.0, Place::Ahead, false, false, 0))
        .is_empty());
    let in_turn = publisher.released(&published_item(7.0, Place::InTurn, false, false, 0));
    assert_eq!(sent(&in_turn), [5, 6]);
    assert_eq!(publisher.next_seq(), 7);
    assert_eq!(
        replayed_payloads(&publisher),
        kept(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    );
}

#[test]
fn a_copy_whose_original_never_came_is_numbered_as_the_original() {
    let mut publisher = Publisher::new(b"kv".to_vec(), 16, None, Wire::Vllm);
    publisher.released(&numbered(1, Place::InTurn));
    publisher.restart_at(50);
    let orphan = publisher.released(&numbered(1, Place::Again));
    assert_eq!(sent(&orphan), [50]);
    assert_eq!(replayed(&publisher, 0, None), (vec![50], true));

    assert_eq!(sent(&publisher.released(&numbered(2, Place::InTurn))), [51]);
    assert_eq!(sent(&publisher.released(&numbered(2, Place::Again))), [51]);
    let same_generation = publisher.released(&numbered(4, Place::Again));
    assert_eq!(sent(&same_generation), [52]);

    assert!(publisher.released(&numbered(6, Place::Ahead)).is_empty());
    let behind_a_stray = publisher.released(&numbered(7, Place::Again));
    assert_eq!(sent(&behind_a_stray), [53, 54]);
    assert_eq!(
        replayed(&publisher, 0, None),
        (vec![50, 51, 52, 53, 54], true)
    );
}

#[test]
fn a_spent_sequence_never_reaches_the_end_marker() {
    let last = u64::MAX - 1;
    let mut publisher = Publisher::new(b"kv".to_vec(), 16, None, Wire::Vllm);
    publisher.restart_at(last);
    assert_eq!(
        sent(&publisher.released(&numbered(1, Place::InTurn))),
        [last]
    );
    assert_eq!(
        sent(&publisher.released(&numbered(1, Place::Again))),
        [last]
    );
    for place in [Place::InTurn, Place::Again, Place::Ahead, Place::Behind] {
        let spent = publisher.released(&numbered(2, place));
        assert!(spent.is_empty(), "{place:?}");
    }
    assert!(publisher.publish(&sample_batch()).is_none());
    assert_eq!(publisher.next_seq(), u64::MAX);
    assert_eq!(replayed(&publisher, 0, None), (vec![last], true));

    publisher.restart_at(3);
    assert_eq!(sent(&publisher.released(&numbered(1, Place::InTurn))), [3]);
}

#[test]
fn unreplayable_drop_advances_seq_without_buffering_and_handles_swap_ahead() {
    let mut publisher = Publisher::new(b"kv".to_vec(), 16, None, Wire::Vllm);
    let m0 = publisher.released(&published_item(1.0, Place::InTurn, false, false, 0));
    assert_eq!(sent(&m0), [0]);

    let m1 = publisher.released(&published_item(2.0, Place::InTurn, true, true, 0));
    assert!(m1.is_empty());
    assert_eq!(publisher.next_seq(), 2);

    let m2 = publisher.released(&published_item(3.0, Place::InTurn, true, false, 0));
    assert!(m2.is_empty());
    assert_eq!(publisher.next_seq(), 3);

    assert!(publisher
        .released(&published_item(5.0, Place::Ahead, true, true, 0))
        .is_empty());
    let pair = publisher.released(&published_item(4.0, Place::Behind, false, false, 0));
    assert_eq!(sent(&pair), [3]);

    assert!(publisher
        .released(&published_item(7.0, Place::Ahead, false, false, 0))
        .is_empty());
    let behind_unrep = publisher.released(&published_item(6.0, Place::Behind, true, true, 0));
    assert_eq!(sent(&behind_unrep), [6]);

    assert!(publisher
        .released(&published_item(8.0, Place::Ahead, true, true, 0))
        .is_empty());
    let after_stray = publisher.released(&published_item(9.0, Place::InTurn, false, false, 0));
    assert_eq!(sent(&after_stray), [8]);

    assert_eq!(publisher.next_seq(), 9);
    assert_eq!(replayed(&publisher, 0, None), (vec![0, 2, 3, 6, 8], true));
}

#[test]
fn replay_page_cap_omits_end_marker_only_when_more_batches_remain() {
    for wire in [Wire::Vllm, Wire::Sglang] {
        let mut publisher = Publisher::new(b"kv".to_vec(), 16, None, wire);
        for _ in 0..5 {
            publisher.publish(&sample_batch());
        }
        assert_eq!(replayed(&publisher, 0, None), (vec![0, 1, 2, 3, 4], true));
        assert_eq!(replayed(&publisher, 0, Some(2)), (vec![0, 1], false));
        assert_eq!(replayed(&publisher, 2, Some(2)), (vec![2, 3], false));
        assert_eq!(replayed(&publisher, 3, Some(2)), (vec![3, 4], true));
        assert_eq!(replayed(&publisher, 4, Some(2)), (vec![4], true));
        assert_eq!(replayed(&publisher, 5, Some(2)), (vec![], true));
        assert_eq!(
            replayed(&publisher, 0, Some(5)),
            (vec![0, 1, 2, 3, 4], true)
        );
        assert_eq!(
            replayed(&publisher, 0, Some(8)),
            (vec![0, 1, 2, 3, 4], true)
        );
    }
}

#[test]
fn restart_at_sets_counter_clears_ahead_and_buffer_and_sync_generation() {
    let mut publisher = Publisher::new(b"kv".to_vec(), 16, None, Wire::Vllm);
    publisher.publish(&sample_batch());
    assert!(publisher
        .released(&published_item(2.0, Place::Ahead, false, false, 0))
        .is_empty());
    publisher.restart_at(50);
    assert_eq!(publisher.next_seq(), 50);
    assert_eq!(replayed(&publisher, 0, None), (vec![], true));
    let next = publisher.released(&published_item(3.0, Place::InTurn, false, false, 1));
    assert_eq!(sent(&next), [50]);

    let mut gen = 0;
    sync_generation((0, 0), &mut publisher, &mut gen);
    assert_eq!(gen, 0);
    assert_eq!(publisher.next_seq(), 51);
    assert_eq!(replayed(&publisher, 0, None), (vec![50], true));
}

#[tokio::test]
async fn engine_unreplayable_drop_and_precedence_over_replayable_drop() {
    let engine = fast_engine();
    let mut stream = engine.subscribe_kv(0);

    run_request(&engine, "r0", 1_000).await;
    let b1 = timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("b1")
        .expect("stream open")
        .expect("ok");
    assert_eq!(b1.sequence_number, 1);

    engine.fault_drop_unreplayable(2);
    engine.fault_drop(1);
    let armed = engine.fault_status();
    assert_eq!(armed.drop_unreplayable_pending, 2);
    assert_eq!(armed.drop_pending, 1);
    assert_eq!(armed.dropped_unreplayable_total, 0);

    run_request(&engine, "r1", 2_000).await;
    run_request(&engine, "r2", 3_000).await;
    run_request(&engine, "r3", 4_000).await;
    run_request(&engine, "r4", 5_000).await;

    let b5 = timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("b5")
        .expect("stream open")
        .expect("ok");
    assert_eq!(b5.sequence_number, 5);

    let after = engine.fault_status();
    assert_eq!(after.drop_unreplayable_pending, 0);
    assert_eq!(after.drop_pending, 0);
    assert_eq!(after.dropped_unreplayable_total, 2);
    assert_eq!(after.dropped_total, 3);

    let mut replay = engine.subscribe_kv(0);
    let mut seen = Vec::new();
    for _ in 0..3 {
        let batch = timeout(Duration::from_secs(2), replay.next())
            .await
            .expect("replayed batch")
            .expect("open")
            .expect("ok");
        seen.push(batch.sequence_number);
    }
    assert_eq!(seen, vec![1, 4, 5]);

    engine.restart_publisher().await.expect("applied");
    engine.fault_drop_unreplayable(1);
    run_request(&engine, "r5", 6_000).await;
    assert_eq!(engine.fault_status().dropped_unreplayable_total, 3);
    let mut between = engine.subscribe_kv(0);
    run_request(&engine, "r6", 7_000).await;
    let mut joined = Vec::new();
    for _ in 0..2 {
        let batch = timeout(Duration::from_secs(2), between.next())
            .await
            .expect("the restart notice, then the live batch")
            .expect("open")
            .expect("ok");
        joined.push((batch.sequence_number, batch.publisher_incarnation));
    }
    let incarnation = joined[1].1;
    assert_ne!(incarnation, b1.publisher_incarnation);
    assert_eq!(joined, [(0, incarnation), (2, incarnation)]);

    let mut resumed = engine.subscribe_kv(0);
    let post = timeout(Duration::from_secs(2), resumed.next())
        .await
        .expect("post restart batch")
        .expect("open")
        .expect("ok");
    assert_eq!(post.sequence_number, 2);
}

#[tokio::test]
async fn dropped_total_is_the_sum_of_replayable_and_unreplayable_drops() {
    let engine = fast_engine();
    let (mut requests, mut replayable, mut unreplayable) = (0, 0, 0);
    for (drops, unreplayable_drops) in [(2, 0), (0, 3), (1, 2)] {
        engine.fault_drop(drops);
        engine.fault_drop_unreplayable(unreplayable_drops);
        for _ in 0..=drops + unreplayable_drops {
            run_request(&engine, &format!("drop-{requests}"), requests * 64).await;
            requests += 1;
        }
        replayable += u64::from(drops);
        unreplayable += u64::from(unreplayable_drops);
        let status = engine.fault_status();
        assert_eq!(status.dropped_unreplayable_total, unreplayable);
        assert_eq!(status.dropped_total, replayable + unreplayable);
    }
}

/// Reads the fault status on its own thread until it is stopped or, where the test panics, dropped.
struct StatusReader {
    stop: Arc<AtomicBool>,
    /// The newest count read.
    seen: Arc<AtomicU64>,
    thread: Option<JoinHandle<Reads>>,
}

#[derive(Debug, Default, PartialEq)]
struct Reads {
    increases: u64,
    /// Reads whose values do not belong to one moment.
    torn: u64,
}

impl StatusReader {
    /// `check` gives a status's count and whether its values belong to one moment.
    fn start(engine: Engine, check: impl Fn(&FaultStatus) -> (u64, bool) + Send + 'static) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let seen = Arc::new(AtomicU64::new(0));
        let (stopped, newest) = (Arc::clone(&stop), Arc::clone(&seen));
        let thread = std::thread::spawn(move || {
            let (mut read, mut last) = (Reads::default(), 0);
            while !stopped.load(Ordering::Relaxed) {
                let (count, whole) = check(&engine.fault_status());
                read.torn += u64::from(!whole);
                read.increases += u64::from(count > last);
                last = count;
                newest.store(count, Ordering::Relaxed);
            }
            read
        });
        Self {
            stop,
            seen,
            thread: Some(thread),
        }
    }

    async fn until_seen(&self, count: u64) {
        timeout(Duration::from_secs(5), async {
            while self.seen.load(Ordering::Relaxed) < count {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{count} is read within 5 s"));
    }

    fn stop(&mut self) -> Option<std::thread::Result<Reads>> {
        self.stop.store(true, Ordering::Relaxed);
        self.thread.take().map(JoinHandle::join)
    }
}

impl Drop for StatusReader {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

#[tokio::test]
async fn every_read_beside_the_engine_sees_drop_counters_that_add_up() {
    const DROPS: u32 = 2_000;
    let engine = fast_engine();
    engine.fault_drop_unreplayable(DROPS);
    let mut reader = StatusReader::start(engine.clone(), |status| {
        let all = status.dropped_total;
        let pending = u64::from(status.drop_unreplayable_pending);
        let adds_up = all + pending == u64::from(DROPS);
        (all, adds_up && all == status.dropped_unreplayable_total)
    });
    for i in 0..DROPS {
        run_request(&engine, &format!("drop-{i}"), i * 64).await;
        reader.until_seen(u64::from(i) + 1).await;
    }
    let read = reader.stop().expect("not yet stopped").expect("no panic");
    let every_drop = Reads {
        increases: u64::from(DROPS),
        torn: 0,
    };
    assert_eq!(read, every_drop);
}

#[tokio::test]
async fn every_read_beside_restarts_sees_one_generation_a_restart() {
    const RESTARTS: u64 = 2_000;
    let engine = fast_engine();
    let mut reader = StatusReader::start(engine.clone(), |status| {
        (status.restarts, status.restarts == status.generation)
    });
    for restart in 1..=RESTARTS {
        engine.restart_publisher().await.expect("applied");
        reader.until_seen(restart).await;
    }
    let read = reader.stop().expect("not yet stopped").expect("no panic");
    let every_restart = Reads {
        increases: RESTARTS,
        torn: 0,
    };
    assert_eq!(read, every_restart);
}

/// Set by a thread that panics, for the one that waits on it.
struct AbortOnPanic<'a>(&'a AtomicBool);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Release);
        }
    }
}

#[tokio::test]
async fn a_replay_request_reads_the_controls_of_one_moment() {
    const ROUNDS: usize = 10_000;
    let engine = fast_engine();
    let controls = engine.publisher_controls();
    let (written, met) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let aborted = AtomicBool::new(false);
    let peer_lives = || assert!(!aborted.load(Ordering::Acquire), "the peer panicked");
    let torn = std::thread::scope(|scope| {
        scope.spawn(|| {
            let _abort = AbortOnPanic(&aborted);
            for round in 1..=ROUNDS {
                locked(&controls).generation = (round as u64, 0);
                engine.fault_replay_drop(1);
                engine.fault_replay_page_cap(Some(round));
                written.store(round, Ordering::Release);
                while met.load(Ordering::Acquire) < round {
                    peer_lives();
                    std::thread::yield_now();
                }
            }
        });
        let _abort = AbortOnPanic(&aborted);
        // The cap is set last: a request that reads it has the generation, and one before it took
        // the drop.
        let mut torn = 0;
        for round in 1..=ROUNDS {
            let (mut dropped, mut generation, mut tries) = (false, None, 0);
            // Once the round is written, one request takes the drop and the next reads the cap.
            while generation.is_none() && tries < 2 {
                peer_lives();
                tries += usize::from(written.load(Ordering::Acquire) == round);
                match take_replay_action(&controls) {
                    None => dropped = true,
                    Some(now) if now.replay_page_cap == Some(round) => {
                        generation = Some(now.generation.0);
                    }
                    Some(_) => std::thread::yield_now(),
                }
            }
            torn += usize::from(!dropped || generation != Some(round as u64));
            met.store(round, Ordering::Release);
        }
        torn
    });
    assert_eq!(torn, 0, "of {ROUNDS} rounds");
    assert_eq!(engine.fault_status().replay_dropped_total, ROUNDS as u64);
}

#[tokio::test]
async fn engine_restart_publisher_at_and_idle_zmq_replay_sees_empty_buffer() {
    let engine = fast_engine();
    let cfg = KvZmqConfig {
        topic: "kv".to_string(),
        buffer_steps: 32,
        ..KvZmqConfig::default()
    };
    let bound = bind_ephemeral(true).await.expect("bind");
    let pub_ep = bound.endpoint().to_string();
    let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test stops and joins task")]
    let task = tokio::spawn(run_until(engine.clone(), cfg, bound, async move {
        let _ = stop_rx.await;
    }));

    let mut sub = SubSocket::new();
    sub.subscribe("kv").await.expect("subscribe");
    sub.connect(&pub_ep).await.expect("connect sub");
    let mut dealer = DealerSocket::new();
    dealer.connect(&rep_ep).await.expect("connect dealer");
    let _warm = wait_sub_ready(&engine, &mut sub, &mut dealer).await;

    let pre = dealer_replay(&mut dealer, 0).await;
    assert!(!pre.is_empty());

    engine.restart_publisher_at(50).await.expect("applied");
    let status = engine.fault_status();
    assert_eq!((status.generation, status.restarts), (1, 1));
    assert_eq!(dealer_replay(&mut dealer, 0).await, Vec::<u64>::new());

    let mut grpc_stream = engine.subscribe_kv(0);
    let notice = timeout(Duration::from_secs(2), grpc_stream.next())
        .await
        .expect("notice")
        .expect("open")
        .expect("ok");
    assert_eq!(notice.sequence_number, 0);

    run_request(&engine, "post-50", 90_000).await;
    let grpc_post = timeout(Duration::from_secs(5), grpc_stream.next())
        .await
        .expect("grpc post")
        .expect("open")
        .expect("ok");
    assert_eq!(grpc_post.sequence_number, 50);

    let msg = timeout(Duration::from_secs(5), sub.recv())
        .await
        .expect("zmq post")
        .expect("ok");
    assert_eq!(seq_of(&msg, 1), 50);
    assert_eq!(dealer_replay(&mut dealer, 0).await, vec![50]);

    engine.restart_publisher_at(100).await.expect("applied");
    assert_eq!(engine.fault_status().generation, 2);
    run_request(&engine, "post-100", 100_000).await;
    let msg2 = timeout(Duration::from_secs(5), sub.recv())
        .await
        .expect("zmq post 100")
        .expect("ok");
    assert_eq!(seq_of(&msg2, 1), 100);
    assert_eq!(dealer_replay(&mut dealer, 0).await, vec![100]);

    engine.restart_publisher().await.expect("applied");
    assert_eq!(engine.fault_status().generation, 3);
    assert_eq!(dealer_replay(&mut dealer, 0).await, Vec::<u64>::new());

    let last = u64::MAX - 1;
    engine.restart_publisher_at(last).await.expect("applied");
    for i in 0..3u32 {
        run_request(&engine, &format!("last-{i}"), 110_000 + i * 64).await;
    }
    let msg3 = timeout(Duration::from_secs(5), sub.recv())
        .await
        .expect("zmq post last")
        .expect("ok");
    assert_eq!(seq_of(&msg3, 1), last);
    assert_eq!(dealer_replay(&mut dealer, 0).await, vec![last]);

    engine.restart_publisher_at(7).await.expect("applied");
    run_request(&engine, "post-7", 120_000).await;
    let msg4 = timeout(Duration::from_secs(5), sub.recv())
        .await
        .expect("zmq post 7")
        .expect("ok");
    assert_eq!(seq_of(&msg4, 1), 7);
    assert_eq!(dealer_replay(&mut dealer, 0).await, vec![7]);

    let _ = stop_tx.send(());
    task.await.expect("join").expect("clean exit");
}

#[tokio::test]
async fn kv_publisher_guard_clears_replay_on_idle_restart() {
    let engine = fast_engine();
    let cfg = KvZmqConfig {
        topic: "kv".to_string(),
        buffer_steps: 16,
        ..KvZmqConfig::default()
    };
    let bound = bind_ephemeral(true).await.expect("bind");
    let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
    let guard = KvPublisherGuard::spawn(vec![(engine.clone(), (cfg, bound))]);

    run_request(&engine, "before-restart", 12_000).await;
    let mut dealer = DealerSocket::new();
    dealer.connect(&rep_ep).await.expect("connect");
    let pre = timeout(Duration::from_secs(5), async {
        loop {
            let s = dealer_replay(&mut dealer, 0).await;
            if !s.is_empty() {
                break s;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("batch buffered");
    assert_eq!(pre, vec![0]);

    engine.restart_publisher().await.expect("applied");
    assert_eq!(dealer_replay(&mut dealer, 0).await, Vec::<u64>::new());
    guard.stop().await;
}

#[tokio::test]
async fn restart_publisher_at_before_kv_zmq_start_sets_initial_seq() {
    let engine = fast_engine();
    engine.restart_publisher_at(50).await.expect("applied");

    let cfg = KvZmqConfig {
        topic: "kv".to_string(),
        buffer_steps: 16,
        ..KvZmqConfig::default()
    };
    let bound = bind_ephemeral(true).await.expect("bind");
    let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test stops and joins task")]
    let task = tokio::spawn(run_until(engine.clone(), cfg, bound, async move {
        let _ = stop_rx.await;
    }));

    run_request(&engine, "first", 10_000).await;
    let mut dealer = DealerSocket::new();
    dealer.connect(&rep_ep).await.expect("connect");
    let seqs = timeout(Duration::from_secs(5), async {
        loop {
            let s = dealer_replay(&mut dealer, 0).await;
            if !s.is_empty() {
                break s;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("batch buffered");
    assert_eq!(seqs, vec![50]);

    let _ = stop_tx.send(());
    task.await.expect("join").expect("clean exit");
}

#[tokio::test]
async fn an_sglang_publisher_that_subscribes_after_a_restart_sends_no_clear() {
    for start_seq in [50, u64::MAX - 1] {
        let engine = fast_engine();
        let applied = engine.restart_publisher_at(start_seq).await;
        applied.expect("applied");
        let cfg = KvZmqConfig {
            topic: "kv".to_string(),
            buffer_steps: 16,
            wire: Wire::Sglang,
            ..KvZmqConfig::default()
        };
        let bound = bind_ephemeral(true).await.expect("bind");
        let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "test stops and joins task")]
        let task = tokio::spawn(run_until(engine.clone(), cfg, bound, async move {
            let _ = stop_rx.await;
        }));

        run_request(&engine, "first", 10_000).await;
        let mut dealer = DealerSocket::new();
        dealer.connect(&rep_ep).await.expect("connect");
        let replayed = timeout(Duration::from_secs(5), async {
            loop {
                let replayed = dealer_batches(&mut dealer, 0, 3).await;
                if replayed.iter().any(|(_, payload)| !is_clear(payload)) {
                    break replayed;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the first batch is buffered");
        let kept: Vec<_> = replayed
            .iter()
            .map(|(seq, payload)| (*seq, is_clear(payload)))
            .collect();
        assert_eq!(kept, [(start_seq, false)], "the first batch and no clear");

        let _ = stop_tx.send(());
        task.await.expect("join").expect("clean exit");
    }
}

#[tokio::test]
async fn an_sglang_publisher_clears_at_startup_but_not_after_a_restart_before_its_first_poll() {
    for (restart_at, first_batch, cleared_at) in [(Some(50), 50, vec![]), (None, 1, vec![0])] {
        let engine = fast_engine();
        let cfg = KvZmqConfig {
            topic: "kv".to_string(),
            buffer_steps: 256,
            wire: Wire::Sglang,
            ..KvZmqConfig::default()
        };
        let bound = bind_ephemeral(true).await.expect("bind");
        let pub_ep = bound.endpoint().to_string();
        let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
        let events = subscribe(&engine);
        if let Some(start_seq) = restart_at {
            let applied = engine.restart_publisher_at(start_seq).await;
            applied.expect("applied");
        }
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "test stops and joins task")]
        let task = tokio::spawn(run_sub(engine.clone(), events, (cfg, bound), async move {
            let _ = stop_rx.await;
        }));

        let mut sub = SubSocket::new();
        sub.subscribe("kv").await.expect("subscribe");
        sub.connect(&pub_ep).await.expect("connect sub");
        let mut dealer = DealerSocket::new();
        dealer.connect(&rep_ep).await.expect("connect dealer");
        let mut submitted = 0;
        let live = loop {
            assert!(submitted < 200, "no batch read live");
            let base_tok = submitted as u32 * 64;
            run_request(&engine, &format!("live-{submitted}"), base_tok).await;
            submitted += 1;
            if let Ok(message) = timeout(Duration::from_millis(50), sub.recv()).await {
                break message.expect("sub ok");
            }
        };

        let batches = first_batch..first_batch + submitted;
        let replayed = timeout(Duration::from_secs(5), async {
            loop {
                let replayed = dealer_batches(&mut dealer, 0, 3).await;
                if replayed
                    .last()
                    .is_some_and(|(seq, _)| seq + 1 >= batches.end)
                {
                    break replayed;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("batches buffered");
        let (cleared, stored): (Vec<_>, Vec<_>) =
            replayed.iter().partition(|(_, payload)| is_clear(payload));
        let seqs = |kept: Vec<&(u64, Bytes)>| kept.iter().map(|(seq, _)| *seq).collect::<Vec<_>>();
        assert_eq!(seqs(cleared), cleared_at, "restart at {restart_at:?}");
        assert_eq!(seqs(stored), batches.clone().collect::<Vec<_>>());
        assert!(batches.contains(&seq_of(&live, 1)), "live as replayed");

        let _ = stop_tx.send(());
        task.await.expect("join").expect("clean exit");
    }
}

#[tokio::test]
async fn delayed_pre_restart_batch_is_discarded_by_zmq_publisher() {
    let engine = fast_engine();
    let cfg = KvZmqConfig {
        topic: "kv".to_string(),
        buffer_steps: 16,
        ..KvZmqConfig::default()
    };
    let bound = bind_ephemeral(true).await.expect("bind");
    let pub_ep = bound.endpoint().to_string();
    let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test stops and joins task")]
    let task = tokio::spawn(run_until(engine.clone(), cfg, bound, async move {
        let _ = stop_rx.await;
    }));

    let mut sub = SubSocket::new();
    sub.subscribe("kv").await.expect("subscribe");
    sub.connect(&pub_ep).await.expect("connect");
    let mut dealer = DealerSocket::new();
    dealer.connect(&rep_ep).await.expect("connect");
    let _warm = wait_sub_ready(&engine, &mut sub, &mut dealer).await;

    engine.fault_delay_ms(120);
    run_request(&engine, "stale-gen0", 50_000).await;
    engine.restart_publisher_at(50).await.expect("applied");
    engine.fault_delay_ms(0);
    run_request(&engine, "fresh-gen1", 60_000).await;

    let first_after = timeout(Duration::from_secs(5), sub.recv())
        .await
        .expect("fresh frame")
        .expect("ok");
    assert_eq!(seq_of(&first_after, 1), 50);

    assert_eq!(dealer_replay(&mut dealer, 0).await, vec![50]);

    let _ = stop_tx.send(());
    task.await.expect("join").expect("clean exit");
}

#[tokio::test]
async fn live_zmq_replay_page_cap_and_replay_drop_controls() {
    let engine = fast_engine();
    assert_eq!(engine.fault_status().replay_page_cap, None);
    assert_eq!(engine.fault_status().replay_drop_pending, 0);
    assert_eq!(engine.fault_status().replay_dropped_total, 0);

    let cfg = KvZmqConfig {
        topic: "kv".to_string(),
        buffer_steps: 32,
        ..KvZmqConfig::default()
    };
    let bound = bind_ephemeral(true).await.expect("bind");
    let rep_ep = bound.replay_endpoint().expect("replay ep").to_string();
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test stops and joins task")]
    let task = tokio::spawn(run_until(engine.clone(), cfg, bound, async move {
        let _ = stop_rx.await;
    }));

    for i in 0..5u32 {
        run_request(&engine, &format!("b{i}"), 70_000 + i * 64).await;
    }

    let mut dealer = DealerSocket::new();
    dealer.connect(&rep_ep).await.expect("connect");
    timeout(Duration::from_secs(5), async {
        loop {
            if dealer_replay(&mut dealer, 0).await.len() == 5 {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("5 batches buffered");

    engine.fault_replay_drop(2);
    assert_eq!(engine.fault_status().replay_drop_pending, 2);
    for _ in 0..2 {
        let mut req = ZmqMessage::from(Vec::new());
        req.push_back(0u64.to_be_bytes().to_vec().into());
        dealer.send(req).await.expect("send dropped req");
    }
    assert_eq!(
        dealer_replay(&mut dealer, 3).await,
        vec![3, 4],
        "the ROUTER, which answers in order, dropped both requests from 0"
    );
    let after_drop = engine.fault_status();
    assert_eq!(after_drop.replay_drop_pending, 0);
    assert_eq!(after_drop.replay_dropped_total, 2);

    engine.fault_replay_drop(1);
    let from_the_first = 0u64.to_be_bytes().to_vec();
    for start in [vec![1; 4], Vec::new(), vec![1; 9], from_the_first] {
        let mut req = ZmqMessage::from(Vec::new());
        req.push_back(start.into());
        dealer.send(req).await.expect("send req");
    }
    assert_eq!(
        dealer_replay(&mut dealer, 3).await,
        vec![3, 4],
        "the drop took the well-formed request from 0, not a malformed one"
    );
    let after_malformed = engine.fault_status();
    assert_eq!(after_malformed.replay_drop_pending, 0);
    assert_eq!(after_malformed.replay_dropped_total, 3);

    engine.fault_replay_page_cap(Some(2));
    assert_eq!(engine.fault_status().replay_page_cap, Some(2));
    let mut req = ZmqMessage::from(Vec::new());
    req.push_back(0u64.to_be_bytes().to_vec().into());
    dealer.send(req).await.expect("send page 1");
    let p1_a = timeout(Duration::from_secs(2), dealer.recv())
        .await
        .expect("p1_a")
        .expect("ok");
    let p1_b = timeout(Duration::from_secs(2), dealer.recv())
        .await
        .expect("p1_b")
        .expect("ok");
    assert_eq!((seq_of(&p1_a, 2), seq_of(&p1_b, 2)), (0, 1));
    assert_eq!(
        dealer_replay(&mut dealer, 3).await,
        vec![3, 4],
        "the capped page ended without a third batch or the marker"
    );

    engine.fault_replay_page_cap(None);
    assert_eq!(engine.fault_status().replay_page_cap, None);
    engine.fault_replay_page_cap(Some(1));
    engine.fault_replay_page_cap(Some(0));
    assert_eq!(engine.fault_status().replay_page_cap, None);
    assert_eq!(dealer_replay(&mut dealer, 0).await, vec![0, 1, 2, 3, 4]);

    let _ = stop_tx.send(());
    task.await.expect("join").expect("clean exit");
}

#[tokio::test]
async fn drop_unregistered_engine_still_exits_kv_zmq_run_until() {
    let engine = fast_engine();
    let cfg = KvZmqConfig::default();
    let bound = bind_ephemeral(true).await.expect("bind");
    #[expect(clippy::disallowed_methods, reason = "test joins task on drop")]
    let task = tokio::spawn(run_until(
        engine.clone(),
        cfg,
        bound,
        std::future::pending(),
    ));
    drop(engine);
    timeout(Duration::from_secs(5), task)
        .await
        .expect("kv_zmq exits when engine drops")
        .expect("join ok")
        .expect("clean ok");
}
