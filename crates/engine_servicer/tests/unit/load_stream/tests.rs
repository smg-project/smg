use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Mutex, PoisonError,
};

use engine_zmq_client::LoadSignal;
use futures::StreamExt;

use super::*;

struct Ranks {
    count: AtomicUsize,
    records: Mutex<Vec<Option<common::EngineLoad>>>,
    signal: LoadSignal,
    reads: AtomicUsize,
    silent_since: Mutex<Option<Instant>>,
}

fn record(running: u32, waiting: u32) -> common::EngineLoad {
    common::EngineLoad {
        running_requests: running,
        waiting_requests: waiting,
        token_usage: 0.25,
        gen_throughput: 1_000.0,
        max_running_requests: 64,
        cache_hit_rate: Some(0.5),
        ..Default::default()
    }
}

impl Ranks {
    fn new(records: Vec<Option<common::EngineLoad>>) -> Arc<Self> {
        Arc::new(Self {
            count: AtomicUsize::new(records.len()),
            records: Mutex::new(records),
            signal: LoadSignal::default(),
            reads: AtomicUsize::new(0),
            silent_since: Mutex::new(None),
        })
    }

    fn set(&self, rank: usize, record: Option<common::EngineLoad>) {
        self.set_quietly(rank, record);
        self.signal.bump();
    }

    fn set_quietly(&self, rank: usize, record: Option<common::EngineLoad>) {
        self.records.lock().unwrap_or_else(PoisonError::into_inner)[rank] = record;
    }

    fn reads(&self) -> usize {
        self.reads.load(Ordering::Relaxed)
    }

    fn stream(self: &Arc<Self>, cadence: Cadence) -> BoxStream<common::KvEventBatch> {
        load_records(
            Arc::clone(self) as Arc<dyn RankedLoads>,
            Some(self.signal.clone()),
            cadence,
        )
    }
}

impl RankedLoads for Ranks {
    fn rank_ids(&self, ranks: &mut Vec<i32>) {
        ranks.extend(crate::load_report::rank_ids(
            self.count.load(Ordering::Relaxed),
        ));
    }

    fn rank_record(&self, rank: i32) -> Option<common::EngineLoad> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        let records = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let mut record = records
            .get(usize::try_from(rank).ok()?)
            .cloned()
            .flatten()?;
        if rank == 0 {
            if let Some(since) = *self
                .silent_since
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
            {
                let silence = Instant::now().saturating_duration_since(since).as_millis();
                record.engine_silence_ms = Some(u32::try_from(silence).unwrap_or(u32::MAX));
            }
        }
        Some(record)
    }
}

fn cadence() -> Cadence {
    Cadence {
        min_gap: Duration::from_millis(10),
        load_tick: Duration::from_millis(10),
        heartbeat_interval: Duration::from_millis(100),
        heartbeat_backoff: Duration::from_millis(300),
    }
}

fn idle(running: u32) -> common::EngineLoad {
    common::EngineLoad {
        gen_throughput: 0.0,
        ..record(running, 0)
    }
}

async fn read(stream: &mut BoxStream<common::KvEventBatch>) -> common::KvEventBatch {
    tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("a batch in time")
        .expect("the stream is open")
        .expect("a batch")
}

async fn read_for(
    stream: &mut BoxStream<common::KvEventBatch>,
    within: Duration,
) -> Vec<common::KvEventBatch> {
    let mut batches = Vec::new();
    let deadline = tokio::time::sleep(within);
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            item = stream.next() => batches.push(item.expect("open").expect("a batch")),
            () = &mut deadline => return batches,
        }
    }
}

fn rank_of(batch: &common::KvEventBatch) -> i32 {
    batch.dp_rank.expect("a rank")
}

#[tokio::test(start_paused = true)]
async fn every_rank_reports_at_once_then_on_change_and_heartbeat() {
    let ranks = Ranks::new(vec![
        Some(record(1, 0)),
        Some(record(2, 0)),
        Some(record(3, 0)),
    ]);
    let mut stream = ranks.stream(cadence());

    let mut first = Vec::new();
    for _ in 0..3 {
        first.push(read(&mut stream).await);
    }
    let mut seen: Vec<i32> = first.iter().map(rank_of).collect();
    seen.sort_unstable();
    assert_eq!(seen, vec![0, 1, 2]);
    for (index, batch) in first.iter().enumerate() {
        assert_eq!(batch.sequence_number, 0);
        assert!(batch.events.is_empty());
        let load = batch.load.as_ref().expect("a record");
        assert!(load.load_only);
        assert_eq!(load.sample, index as u64 + 1);
        assert_eq!(
            load.cache_hit_rate,
            Some(0.5),
            "telemetry rides every record"
        );
        assert_eq!(
            load.running_requests,
            u32::try_from(rank_of(batch)).expect("rank") + 1,
            "each rank's own figures"
        );
    }

    ranks.set(1, Some(record(2, 5)));
    let change = read(&mut stream).await;
    assert_eq!(rank_of(&change), 1);
    assert_eq!(change.load.as_ref().expect("a record").waiting_requests, 5);
    let quiet = read_for(&mut stream, Duration::from_millis(40)).await;
    assert!(quiet.is_empty(), "nothing else changed: {quiet:?}");

    let beats = read_for(&mut stream, Duration::from_millis(210)).await;
    let mut per_rank = [0_usize; 3];
    for beat in &beats {
        per_rank[usize::try_from(rank_of(beat)).expect("rank")] += 1;
    }
    assert_eq!(per_rank, [2, 2, 2], "two heartbeats per rank: {beats:?}");
    let backed_off = read_for(&mut stream, Duration::from_millis(220)).await;
    assert!(
        backed_off.is_empty(),
        "after two unchanged heartbeats the next waits for the backoff: {backed_off:?}"
    );
    let third = read_for(&mut stream, Duration::from_millis(60)).await;
    assert_eq!(
        third.len(),
        3,
        "the backoff heartbeat of every rank: {third:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_rank_without_a_record_is_skipped_and_the_count_may_grow() {
    let ranks = Ranks::new(vec![Some(record(1, 0)), None]);
    let mut stream = ranks.stream(cadence());
    let first = read(&mut stream).await;
    assert_eq!(rank_of(&first), 0);
    let quiet = read_for(&mut stream, Duration::from_millis(40)).await;
    assert!(quiet.is_empty(), "rank 1 has nothing to report: {quiet:?}");

    ranks.set(1, Some(record(0, 0)));
    let joined = read(&mut stream).await;
    assert_eq!(rank_of(&joined), 1);
    assert_eq!(
        joined.load.as_ref().expect("a record").sample,
        2,
        "samples count the records actually sent"
    );
}

#[tokio::test(start_paused = true)]
async fn the_stream_ends_with_the_servicer() {
    let ranks = Ranks::new(vec![Some(record(1, 0))]);
    let mut stream = ranks.stream(cadence());
    read(&mut stream).await;
    // The state's end bumps the signal (`EngineLink`'s drop): the stream
    // reads at once, finds no ranks and ends.
    let gone_at = Instant::now();
    ranks.count.store(0, Ordering::Relaxed);
    ranks.signal.bump();
    let end = tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("the stream ends in time");
    assert!(end.is_none(), "the stream ends once the state is gone");
    assert!(
        gone_at.elapsed() <= cadence().min_gap,
        "it ends within a gap: {:?}",
        gone_at.elapsed()
    );
}

#[tokio::test(start_paused = true)]
async fn a_source_with_no_signal_is_read_every_load_tick() {
    let ranks = Ranks::new(vec![Some(idle(1))]);
    let mut stream = load_records(
        Arc::clone(&ranks) as Arc<dyn RankedLoads>,
        None,
        production(),
    );
    read(&mut stream).await;
    let start = Instant::now();
    ranks.set_quietly(0, Some(idle(2)));
    let change = read(&mut stream).await;
    assert_eq!(change.load.as_ref().expect("a record").running_requests, 2);
    assert_eq!(start.elapsed(), production().load_tick);
}

#[test]
fn the_default_cadence_is_the_relays() {
    let cadence = Cadence::default();
    assert_eq!(cadence.min_gap, DEFAULT_MIN_GAP);
    assert_eq!(cadence.load_tick, DEFAULT_LOAD_TICK);
    assert_eq!(cadence.heartbeat_interval, DEFAULT_HEARTBEAT_INTERVAL);
    assert_eq!(cadence.heartbeat_backoff, DEFAULT_HEARTBEAT_BACKOFF);
}

fn production() -> Cadence {
    Cadence::default()
}

#[tokio::test(start_paused = true)]
async fn a_change_goes_out_when_it_is_written_not_at_a_tick() {
    let ranks = Ranks::new(vec![Some(idle(1)), Some(idle(1))]);
    let mut stream = ranks.stream(production());
    read(&mut stream).await;
    read(&mut stream).await;
    let quiet = read_for(&mut stream, Duration::from_millis(437)).await;
    assert!(quiet.is_empty(), "nothing moved: {quiet:?}");
    let written_at = Instant::now();
    ranks.set(1, Some(idle(2)));
    let change = read(&mut stream).await;
    assert_eq!(rank_of(&change), 1);
    assert_eq!(change.load.as_ref().expect("a record").running_requests, 2);
    assert_eq!(
        written_at.elapsed(),
        Duration::ZERO,
        "a write after a quiet gap is read at once"
    );
}

#[tokio::test(start_paused = true)]
async fn a_burst_of_writes_is_one_read_per_gap_and_its_last_figures_go_out() {
    let ranks = Ranks::new(vec![Some(idle(0))]);
    let mut stream = ranks.stream(production());
    read(&mut stream).await;
    let reads_before = ranks.reads();
    let writer = {
        let ranks = Arc::clone(&ranks);
        #[expect(
            clippy::disallowed_methods,
            reason = "the writer is joined below, before the test ends"
        )]
        tokio::spawn(async move {
            for running in 1..=100 {
                ranks.set(0, Some(idle(running)));
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
    };
    let sent = read_for(&mut stream, Duration::from_millis(130)).await;
    writer.await.expect("the writer ran");
    let gap = production().min_gap;
    let window = Duration::from_millis(130);
    let most = usize::try_from(window.as_millis() / gap.as_millis()).expect("small") + 1;
    assert!(
        (2..=most).contains(&sent.len()),
        "100 writes, at most one record per {gap:?}: {} records",
        sent.len()
    );
    assert!(
        ranks.reads() - reads_before <= most,
        "one read per gap however many writes it holds: {} reads",
        ranks.reads() - reads_before
    );
    let last = sent
        .last()
        .expect("a record")
        .load
        .as_ref()
        .expect("a record");
    assert_eq!(
        last.running_requests, 100,
        "the burst's last figures go out"
    );
    let samples: Vec<u64> = sent
        .iter()
        .map(|batch| batch.load.as_ref().expect("a record").sample)
        .collect();
    assert!(samples.windows(2).all(|pair| pair[1] == pair[0] + 1));
}

#[tokio::test(start_paused = true)]
async fn an_idle_rank_heartbeats_on_the_same_cadence_and_is_read_only_then() {
    let ranks = Ranks::new(vec![Some(idle(0))]);
    let mut stream = ranks.stream(production());
    let start = Instant::now();
    read(&mut stream).await;
    let reads_before = ranks.reads();
    let mut beats = Vec::new();
    while start.elapsed() < Duration::from_secs(60) {
        let beat = read(&mut stream).await;
        assert_eq!(beat.load.as_ref().expect("a record").running_requests, 0);
        beats.push(start.elapsed());
    }
    let expected: Vec<Duration> = [1, 2]
        .into_iter()
        .chain((1..=12).map(|beat| 2 + 5 * beat))
        .map(Duration::from_secs)
        .collect();
    assert_eq!(beats, expected, "the heartbeat cadence is the tick's");
    assert_eq!(
        ranks.reads() - reads_before,
        beats.len(),
        "a rank at rest is read at its heartbeats alone, never in between"
    );
}

#[tokio::test(start_paused = true)]
async fn a_growing_engine_silence_goes_out_at_each_whole_second_with_no_write() {
    let ranks = Ranks::new(vec![Some(idle(1))]);
    let cadence = Cadence {
        heartbeat_interval: Duration::from_secs(30),
        heartbeat_backoff: Duration::from_secs(30),
        ..production()
    };
    let mut stream = ranks.stream(cadence);
    read(&mut stream).await;
    let quiet = read_for(&mut stream, Duration::from_millis(500)).await;
    assert!(quiet.is_empty(), "nothing moved: {quiet:?}");
    let silent_from = Instant::now();
    *ranks
        .silent_since
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(silent_from);
    ranks.signal.bump();
    let dispatched = read(&mut stream).await;
    assert_eq!(
        dispatched
            .load
            .as_ref()
            .expect("a record")
            .engine_silence_ms,
        Some(0)
    );
    let reads_before = ranks.reads();
    for second in 1..=3_u32 {
        let batch = read(&mut stream).await;
        let silence = batch
            .load
            .as_ref()
            .expect("a record")
            .engine_silence_ms
            .expect("a silence");
        assert_eq!(silence, second * 1_000, "out the instant it is crossed");
        assert_eq!(silent_from.elapsed(), Duration::from_secs(second.into()));
    }
    assert_eq!(
        ranks.reads() - reads_before,
        3,
        "a silence is read at the seconds it crosses, not polled"
    );
}

#[tokio::test(start_paused = true)]
async fn a_throughput_in_its_window_is_read_again_every_load_tick() {
    let ranks = Ranks::new(vec![Some(record(0, 0))]);
    let mut stream = ranks.stream(production());
    read(&mut stream).await;
    let start = Instant::now();
    ranks.set_quietly(
        0,
        Some(common::EngineLoad {
            gen_throughput: 400.0,
            ..record(0, 0)
        }),
    );
    let decayed = read(&mut stream).await;
    assert_eq!(
        decayed.load.as_ref().expect("a record").gen_throughput,
        400.0
    );
    assert_eq!(start.elapsed(), production().load_tick, "read at the tick");
    ranks.set_quietly(0, Some(idle(0)));
    let emptied = read(&mut stream).await;
    assert_eq!(emptied.load.as_ref().expect("a record").gen_throughput, 0.0);
    let reads_before = ranks.reads();
    let heartbeat = read(&mut stream).await;
    assert_eq!(
        heartbeat.load.as_ref().expect("a record").gen_throughput,
        0.0
    );
    assert_eq!(
        ranks.reads() - reads_before,
        1,
        "nothing in motion: the heartbeat is the only read"
    );
}

#[tokio::test(start_paused = true)]
async fn queued_records_include_queue_wait_in_age_ms() {
    let mut r0 = record(1, 0);
    r0.age_ms = 10;
    let mut r1 = record(2, 0);
    r1.age_ms = 25;
    let ranks = Ranks::new(vec![Some(r0), Some(r1)]);
    let mut stream = ranks.stream(cadence());

    let first = read(&mut stream).await;
    assert_eq!(first.dp_rank, Some(0));
    assert_eq!(first.load.as_ref().expect("rank 0 load").age_ms, 10);

    tokio::time::advance(Duration::from_millis(150)).await;
    let second = read(&mut stream).await;
    assert_eq!(second.dp_rank, Some(1));
    assert_eq!(
        second.load.as_ref().expect("rank 1 load").age_ms,
        175,
        "queued rank 1 record must include 150ms queue wait"
    );
}

#[tokio::test]
async fn buffered_rank_age_excludes_earlier_rank_read_time() {
    struct SlowRank0;
    impl RankedLoads for SlowRank0 {
        fn rank_ids(&self, ranks: &mut Vec<i32>) {
            ranks.extend_from_slice(&[0, 1]);
        }

        fn rank_record(&self, rank: i32) -> Option<common::EngineLoad> {
            if rank == 0 {
                std::thread::sleep(Duration::from_millis(100));
            }
            let mut load = record(u32::try_from(rank).ok()? + 1, 0);
            load.age_ms = if rank == 0 { 10 } else { 25 };
            Some(load)
        }
    }

    let mut stream = load_records(Arc::new(SlowRank0), None, cadence());
    let first = read(&mut stream).await;
    assert_eq!(first.dp_rank, Some(0));
    let first_age = first.load.as_ref().expect("rank 0 load").age_ms;
    assert!(
        (10..50).contains(&first_age),
        "rank 0 age should stay near 10ms (got {first_age})"
    );

    let second = read(&mut stream).await;
    assert_eq!(second.dp_rank, Some(1));
    let age_ms = second.load.as_ref().expect("rank 1 load").age_ms;
    assert!(
        age_ms < 75,
        "rank 1 age_ms must not include rank 0's 100ms read delay (got {age_ms})"
    );
}

#[tokio::test]
async fn first_record_includes_post_measurement_delay_in_age_ms() {
    struct SlowRank1;
    impl RankedLoads for SlowRank1 {
        fn rank_ids(&self, ranks: &mut Vec<i32>) {
            ranks.extend_from_slice(&[0, 1]);
        }

        fn rank_record(&self, rank: i32) -> Option<common::EngineLoad> {
            if rank == 1 {
                std::thread::sleep(Duration::from_millis(120));
            }
            let mut load = record(u32::try_from(rank).ok()? + 1, 0);
            load.age_ms = if rank == 0 { 10 } else { 25 };
            Some(load)
        }
    }

    let mut stream = load_records(Arc::new(SlowRank1), None, cadence());
    let first = read(&mut stream).await;
    assert_eq!(first.dp_rank, Some(0));
    let age_ms = first.load.as_ref().expect("rank 0 load").age_ms;
    assert!(
        age_ms >= 110,
        "rank 0 first record must include delay after its measurement (got {age_ms})"
    );
}

#[tokio::test(start_paused = true)]
async fn record_construction_delay_after_measurement_is_included_in_age_ms() {
    struct MeasuredEarlier;
    impl RankedLoads for MeasuredEarlier {
        fn rank_ids(&self, ranks: &mut Vec<i32>) {
            ranks.extend_from_slice(&[0, 1, 2]);
        }

        fn rank_record(&self, rank: i32) -> Option<common::EngineLoad> {
            let mut load = record(u32::try_from(rank).ok()?, 0);
            load.age_ms = match rank {
                0 => 10,
                1 => 25,
                _ => 0,
            };
            Some(load)
        }

        fn rank_sample(&self, rank: i32) -> Option<LoadSample> {
            let measured_at = (rank != 2).then(|| Instant::now() - Duration::from_millis(120));
            self.rank_record(rank).map(|record| LoadSample {
                record,
                sampled_at: None,
                measured_at,
            })
        }
    }

    tokio::time::advance(Duration::from_millis(200)).await;
    let mut stream = load_records(Arc::new(MeasuredEarlier), None, cadence());
    let first = read(&mut stream).await;
    assert_eq!(first.dp_rank, Some(0));
    assert_eq!(
        first.load.as_ref().expect("rank 0 load").age_ms,
        130,
        "first record must include 120ms construction delay after measurement"
    );

    tokio::time::advance(Duration::from_millis(50)).await;
    let second = read(&mut stream).await;
    assert_eq!(second.dp_rank, Some(1));
    assert_eq!(
        second.load.as_ref().expect("rank 1 load").age_ms,
        195,
        "buffered record must include 120ms construction delay plus 50ms queue wait"
    );

    tokio::time::advance(Duration::from_millis(50)).await;
    let placeholder = read(&mut stream).await;
    assert_eq!(placeholder.dp_rank, Some(2));
    assert_eq!(
        placeholder
            .load
            .as_ref()
            .expect("rank 2 placeholder")
            .age_ms,
        0,
        "unreported placeholder without measured_at stays at age_ms=0"
    );
}

/// Grand Central's `has-room` dates a lone rank's estimate by its arrival, for this order.
#[tokio::test(start_paused = true)]
async fn a_lone_ranks_estimate_leaves_on_the_poll_that_reads_it_and_no_other_does() {
    /// Estimates of `ranks` ranks, each with the number of its read as its waiting tokens.
    struct Estimates {
        ranks: usize,
        reads: AtomicUsize,
    }
    impl RankedLoads for Estimates {
        fn rank_ids(&self, ranks: &mut Vec<i32>) {
            ranks.extend(crate::load_report::rank_ids(self.ranks));
        }

        fn rank_record(&self, _: i32) -> Option<common::EngineLoad> {
            let read = self.reads.fetch_add(1, Ordering::Relaxed) + 1;
            Some(common::EngineLoad {
                waiting_uncached_tokens: u32::try_from(read).ok(),
                dp_rank_mask: Some((1 << self.ranks) - 1),
                ..Default::default()
            })
        }

        fn rank_sample(&self, rank: i32) -> Option<LoadSample> {
            self.rank_record(rank).map(LoadSample::unmeasured)
        }
    }

    // The reads ahead of the poll and behind it, and the read whose estimate it hands over.
    for (ranks, polls) in [
        (1, [(0, 1, 1), (1, 2, 2), (2, 3, 3), (3, 4, 4)]),
        (2, [(0, 2, 1), (2, 2, 2), (2, 4, 3), (4, 4, 4)]),
    ] {
        let source = Arc::new(Estimates {
            ranks,
            reads: AtomicUsize::new(0),
        });
        let reads = || source.reads.load(Ordering::Relaxed);
        let mut stream = load_records(Arc::clone(&source) as Arc<dyn RankedLoads>, None, cadence());
        let mut seen = Vec::new();
        for _ in 0..polls.len() {
            tokio::time::advance(Duration::from_millis(20)).await;
            let next = std::future::poll_fn(|cx| {
                let before = reads();
                stream.poll_next_unpin(cx).map(|batch| (before, batch))
            });
            let (before, batch) = next.await;
            let load = batch.expect("open").expect("a batch").load.expect("a load");
            assert_eq!((load.dp_rank_count, load.age_ms), (Some(0), 0));
            let read = load.waiting_uncached_tokens.expect("an estimate");
            seen.push((before, reads(), read));
        }
        assert_eq!(seen, polls, "{ranks} ranks");
    }
}

#[tokio::test(start_paused = true)]
async fn tonic_encode_body_flushes_one_load_batch_per_frame_under_backpressure() {
    use std::{future::poll_fn, pin::Pin};

    use bytes::{Buf as _, Bytes};
    use prost::Message as _;
    use tonic::{
        codec::{EncodeBody, EncodeBuf, Encoder, SingleMessageCompressionOverride},
        codegen::Body as _,
    };

    struct BatchEncoder;
    impl Encoder for BatchEncoder {
        type Item = common::KvEventBatch;
        type Error = Status;

        fn encode(&mut self, item: Self::Item, dst: &mut EncodeBuf<'_>) -> Result<(), Self::Error> {
            item.encode(dst)
                .map_err(|err| Status::internal(err.to_string()))
        }
    }

    fn decode_frame(mut frame: Bytes) -> Vec<common::KvEventBatch> {
        let mut batches = Vec::new();
        while frame.has_remaining() {
            assert_eq!(frame.get_u8(), 0);
            let len = usize::try_from(frame.get_u32()).expect("len fits usize");
            batches.push(common::KvEventBatch::decode(frame.split_to(len)).expect("valid batch"));
        }
        batches
    }

    let mut r0 = record(1, 0);
    r0.age_ms = 10;
    let mut r1 = record(2, 0);
    r1.age_ms = 25;
    let ranks = Ranks::new(vec![Some(r0), Some(r1)]);
    let mut body: Pin<Box<EncodeBody<BatchEncoder, BoxStream<common::KvEventBatch>>>> =
        Box::pin(EncodeBody::new_server(
            BatchEncoder,
            ranks.stream(cadence()),
            None,
            SingleMessageCompressionOverride::default(),
            None,
        ));

    let first_frame = poll_fn(|cx| body.as_mut().poll_frame(cx))
        .await
        .expect("stream open")
        .expect("first frame")
        .into_data()
        .expect("data frame");
    let first = decode_frame(first_frame);
    assert_eq!(
        first.len(),
        1,
        "tonic must flush rank 0 without pre-encoding queued rank 1 into the same buffer"
    );
    assert_eq!(first[0].dp_rank, Some(0));
    assert_eq!(first[0].load.as_ref().expect("rank 0 load").age_ms, 10);

    tokio::time::advance(Duration::from_millis(200)).await;
    let second_frame = poll_fn(|cx| body.as_mut().poll_frame(cx))
        .await
        .expect("stream open")
        .expect("second frame")
        .into_data()
        .expect("data frame");
    let second = decode_frame(second_frame);
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].dp_rank, Some(1));
    assert_eq!(
        second[0].load.as_ref().expect("rank 1 load").age_ms,
        225,
        "rank 1 must be stamped lazily after the 200ms transport backpressure wait"
    );
}

#[tokio::test(start_paused = true)]
async fn terminal_engine_disconnect_ends_load_stream_immediately_without_heartbeats() {
    use std::sync::atomic::AtomicBool;

    use tonic::Code;

    struct LiveRanks {
        inner: Arc<Ranks>,
        alive: AtomicBool,
        closed_tx: watch::Sender<bool>,
    }

    impl RankedLoads for LiveRanks {
        fn rank_ids(&self, ranks: &mut Vec<i32>) {
            self.inner.rank_ids(ranks);
        }

        fn rank_record(&self, rank: i32) -> Option<common::EngineLoad> {
            self.alive
                .load(Ordering::Acquire)
                .then(|| self.inner.rank_record(rank))
                .flatten()
        }

        fn engine_closed(&self) -> Option<watch::Receiver<bool>> {
            Some(self.closed_tx.subscribe())
        }
    }

    let (closed_tx, _) = watch::channel(false);
    let source = Arc::new(LiveRanks {
        inner: Ranks::new(vec![Some(idle(1)), Some(idle(2))]),
        alive: AtomicBool::new(true),
        closed_tx,
    });
    let mut queued = load_records(
        Arc::clone(&source) as Arc<dyn RankedLoads>,
        Some(source.inner.signal.clone()),
        production(),
    );
    let first = read(&mut queued).await;
    assert_eq!(rank_of(&first), 0);

    let (parked_tx, _) = watch::channel(false);
    let parked_source = Arc::new(LiveRanks {
        inner: Ranks::new(vec![Some(idle(3))]),
        alive: AtomicBool::new(true),
        closed_tx: parked_tx,
    });
    let mut parked = load_records(
        Arc::clone(&parked_source) as Arc<dyn RankedLoads>,
        Some(parked_source.inner.signal.clone()),
        production(),
    );
    let _ = read(&mut parked).await;

    source.alive.store(false, Ordering::Release);
    source.closed_tx.send_replace(true);
    let queued_err = queued
        .next()
        .await
        .expect("error item")
        .expect_err("buffered rank 1 must be discarded on terminal disconnect");
    assert_eq!(queued_err.code(), Code::Unavailable);
    assert_eq!(queued_err.message(), "engine is not alive");
    assert!(queued.next().await.is_none());

    let (min_gap_tx, _) = watch::channel(false);
    let min_gap_source = Arc::new(LiveRanks {
        inner: Ranks::new(vec![Some(idle(4))]),
        alive: AtomicBool::new(true),
        closed_tx: min_gap_tx,
    });
    let mut min_gap_parked = load_records(
        Arc::clone(&min_gap_source) as Arc<dyn RankedLoads>,
        Some(min_gap_source.inner.signal.clone()),
        production(),
    );
    let _ = read(&mut min_gap_parked).await;
    {
        let min_gap_next = min_gap_parked.next();
        tokio::pin!(min_gap_next);
        assert!(
            futures::poll!(min_gap_next.as_mut()).is_pending(),
            "stream must yield once before entering min_gap wait"
        );
        assert!(
            futures::poll!(min_gap_next.as_mut()).is_pending(),
            "stream must enter its min_gap wait before disconnect"
        );
        let dead_at = Instant::now();
        min_gap_source.alive.store(false, Ordering::Release);
        min_gap_source.closed_tx.send_replace(true);
        let err = tokio::time::timeout(Duration::from_secs(1), min_gap_next)
            .await
            .expect("min_gap stream resolves immediately")
            .expect("error item")
            .expect_err("min_gap stream ends with Unavailable");
        assert_eq!(err.code(), Code::Unavailable);
        assert_eq!(err.message(), "engine is not alive");
        assert_eq!(dead_at.elapsed(), Duration::ZERO);
    }
    assert!(min_gap_parked.next().await.is_none());

    tokio::time::advance(production().min_gap).await;
    {
        let parked_next = parked.next();
        tokio::pin!(parked_next);
        assert!(
            futures::poll!(parked_next.as_mut()).is_pending(),
            "parked stream must yield once before entering its wait"
        );
        assert!(
            futures::poll!(parked_next.as_mut()).is_pending(),
            "parked stream must enter its wait before disconnect"
        );
        let dead_at = Instant::now();
        parked_source.alive.store(false, Ordering::Release);
        parked_source.closed_tx.send_replace(true);
        let parked_err = tokio::time::timeout(Duration::from_secs(1), parked_next)
            .await
            .expect("parked stream resolves immediately")
            .expect("error item")
            .expect_err("parked stream ends with Unavailable");
        assert_eq!(parked_err.code(), Code::Unavailable);
        assert_eq!(parked_err.message(), "engine is not alive");
        assert_eq!(dead_at.elapsed(), Duration::ZERO);
    }
    assert!(parked.next().await.is_none());
}

#[tokio::test(start_paused = true)]
async fn continuously_stepping_rank_with_stable_load_keeps_heartbeat_interval_without_backing_off()
{
    use std::sync::atomic::AtomicBool;

    struct SteppingRank {
        stepping: AtomicBool,
        running: AtomicUsize,
        last_step: Mutex<std::time::Instant>,
    }

    impl RankedLoads for SteppingRank {
        fn rank_ids(&self, ranks: &mut Vec<i32>) {
            ranks.push(0);
        }

        fn rank_record(&self, _rank: i32) -> Option<common::EngineLoad> {
            Some(common::EngineLoad {
                running_requests: u32::try_from(self.running.load(Ordering::Relaxed)).unwrap_or(0),
                waiting_requests: 32,
                gen_throughput: 0.0,
                dp_rank_count: Some(1),
                engine_silence_ms: Some(37),
                engine_reports_steps: Some(true),
                ..record(0, 32)
            })
        }

        fn rank_sample(&self, rank: i32) -> Option<LoadSample> {
            let now = Instant::now();
            let mut last = self
                .last_step
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if self.stepping.load(Ordering::Relaxed) {
                *last = now.into_std();
            }
            let sampled_at = *last;
            self.rank_record(rank)
                .map(|load| LoadSample::new(load, Some(sampled_at), Some(now)))
        }
    }

    let source = Arc::new(SteppingRank {
        stepping: AtomicBool::new(true),
        running: AtomicUsize::new(160),
        last_step: Mutex::new(Instant::now().into_std()),
    });
    let signal = LoadSignal::default();
    let mut stream = load_records(
        Arc::clone(&source) as Arc<dyn RankedLoads>,
        Some(signal),
        production(),
    );
    let start = Instant::now();
    read(&mut stream).await;
    let mut beats = Vec::new();
    for _ in 0..5 {
        let _ = read(&mut stream).await;
        beats.push(start.elapsed());
    }
    assert_eq!(
        beats,
        (1..=5).map(Duration::from_secs).collect::<Vec<_>>(),
        "actively stepping rank must keep 1 s cadence instead of backing off to 5 s"
    );

    source.stepping.store(false, Ordering::Relaxed);
    let frozen_at = Instant::now();
    let b1 = read(&mut stream).await;
    assert_eq!(b1.dp_rank, Some(0));
    let t1 = frozen_at.elapsed();
    let b2 = read(&mut stream).await;
    assert_eq!(b2.dp_rank, Some(0));
    let t2 = frozen_at.elapsed();
    let b3 = read(&mut stream).await;
    assert_eq!(b3.dp_rank, Some(0));
    let t3 = frozen_at.elapsed();
    assert_eq!(
        (t1, t2, t3),
        (
            Duration::from_secs(1),
            Duration::from_secs(2),
            Duration::from_secs(7),
        ),
        "stopping steps must resume 5 s heartbeat backoff"
    );
}
