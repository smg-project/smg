use std::{
    sync::{atomic::AtomicBool, Arc, Weak},
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use tokio::{
    sync::{mpsc, oneshot},
    task::yield_now,
    time::sleep,
};
use tonic::{codegen::tokio_stream::StreamExt, Code};

use super::*;
use crate::{
    document::{spec::Needs, AppliedSpec, PolicySpec},
    engine::{
        decision::{Decision, Target, Targets},
        decision_slot::DecisionSlot,
        framework::{DecisionScope, Picker, TieBand},
        view::{Candidate, PoolFacts, RequestFacts},
    },
    plugins::shared::{BoundPlugin, Failure, Fallback, Loaded},
    policies::random::Random,
    service::{
        controller::{
            decision_slots::TERM_MARK, gateways::tests::lease as lease_record, lifecycle,
        },
        proto,
    },
    stages::{lifecycle::Lifecycle, StageRegistry},
    store::{GatewayId, Hand},
    tracking::lease::{
        EventSet, Lease, LeaseId, Membership, Outcome as LeaseOutcome, ReleaseReason, Said, Side,
        Signal,
    },
};

type SeenSlots = Arc<Mutex<Vec<(String, Option<DecisionSlot>)>>>;

#[derive(Debug)]
struct RecordingPicker {
    name: &'static str,
    seen: SeenSlots,
}

impl Lifecycle for RecordingPicker {}

impl Picker for RecordingPicker {
    fn name(&self) -> &'static str {
        self.name
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        let current = thread::current().name().unwrap_or_default().to_owned();
        self.seen.lock().push((current, DecisionSlot::acting()));
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

#[derive(Debug)]
struct RecordingPlugin {
    seen: Arc<Mutex<Vec<String>>>,
}

impl DecisionScope for RecordingPlugin {
    fn open(&self, _facts: &RequestFacts<'_>, _candidates: &[Candidate], _pool: &PoolFacts<'_>) {}
    fn close(&self) {}
}

impl BoundPlugin for RecordingPlugin {
    fn name(&self) -> &'static str {
        "plug"
    }

    fn failure(&self) -> Failure {
        Failure::Open
    }

    fn needs(&self) -> Needs {
        Needs::default()
    }

    fn observes(&self) -> EventSet {
        EventSet::NONE
    }

    fn take_observer(&self) -> bool {
        false
    }

    fn retain(&self, _facts: &RequestFacts<'_>, _kept: &mut Vec<u32>) -> Result<(), Fallback> {
        Ok(())
    }

    fn keep(&self, _facts: &RequestFacts<'_>, _position: u32) -> Result<bool, Fallback> {
        Ok(true)
    }

    fn score(
        &self,
        _facts: &RequestFacts<'_>,
        kept: &[u32],
        out: &mut [f32],
    ) -> Result<TieBand, Fallback> {
        let current = thread::current().name().unwrap_or_default().to_owned();
        self.seen.lock().push(current);
        out[..kept.len()].fill(1.0);
        Ok(TieBand::NORMALIZED)
    }

    fn pick(
        &self,
        _facts: &RequestFacts<'_>,
        kept: &[u32],
        _scores: &[f32],
    ) -> Result<u32, Fallback> {
        kept.first().copied().ok_or(Fallback)
    }

    fn observe_issued(&self, _lease: &Lease, _decision: &Decision) {}
    fn observe_dispatched(&self, _lease: &Lease, _target: &Target, _side: Side, _since: u32) {}
    fn observe_completed(&self, _lease: &Lease, _outcome: &LeaseOutcome) {}
    fn observe_released(&self, _lease: &Lease, _reason: ReleaseReason) {}
    fn observe_membership(&self, _change: &Membership<'_>) {}
    fn observe_signal(&self, _signal: &Signal<'_>) {}
}

struct LoadedRecordingPlugin(Arc<RecordingPlugin>);

impl Loaded for LoadedRecordingPlugin {
    type Bound = RecordingPlugin;

    fn name(&self) -> &'static str {
        "plug"
    }

    fn observes(&self) -> EventSet {
        EventSet::NONE
    }

    fn hold(self: &Arc<Self>) -> Box<dyn Fn() -> Arc<RecordingPlugin>> {
        let plugin = Arc::clone(&self.0);
        Box::new(move || Arc::clone(&plugin))
    }
}

fn recording_spec(seen: &SeenSlots, generation: u64, json: &str) -> AppliedSpec {
    let kept = Arc::clone(seen);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("rec", move || {
            Box::new(RecordingPicker {
                name: "rec",
                seen: Arc::clone(&kept),
            })
        })
        .expect("picker registers");
    let mut document: PolicySpec = serde_json::from_str(json).expect("valid recording spec");
    document.generation = generation;
    let digest = document.digest().expect("digest");
    AppliedSpec::validate_digested(&document, digest, &catalog, &[]).expect("validates")
}

fn native_recording_spec(seen: &SeenSlots, generation: u64) -> AppliedSpec {
    recording_spec(
        seen,
        generation,
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"rec"}},"bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
}

fn pair_recording_spec(seen: &SeenSlots, generation: u64) -> AppliedSpec {
    recording_spec(
        seen,
        generation,
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"rec"}},"bindings":[{"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}}]}"#,
    )
}

struct HeldFiles(Vec<(std_mpsc::Sender<()>, thread::JoinHandle<()>)>);

impl HeldFiles {
    fn lock_except(
        store: &Arc<MemoryStore>,
        files: usize,
        skip: usize,
        target: WorkerId,
        now: Instant,
    ) -> Self {
        let mut guards = Vec::with_capacity(files.saturating_sub(1));
        for file in 0..files {
            if file == skip {
                continue;
            }
            let (entered_tx, entered_rx) = std_mpsc::channel();
            let (release_tx, release_rx) = std_mpsc::channel();
            let store = Arc::clone(store);
            let handle = thread::spawn(move || {
                let _acting = DecisionSlot::new(u8::try_from(file).expect("slot fits u8")).enter();
                let mut record = lease_record(GatewayId(0xdead_beef), 0, now);
                record.term = 1;
                record.target = target;
                let _ = store.issue_decided(record, |_| {
                    let _ = entered_tx.send(());
                    let _ = release_rx.recv();
                });
            });
            entered_rx.recv().expect("holder acquired file mutex");
            guards.push((release_tx, handle));
        }
        Self(guards)
    }
}

impl Drop for HeldFiles {
    fn drop(&mut self) {
        for (tx, _) in &self.0 {
            let _ = tx.send(());
        }
        for (_, handle) in self.0.drain(..) {
            let _ = handle.join();
        }
    }
}

fn plugin_recording_spec(seen: &Arc<Mutex<Vec<String>>>, generation: u64) -> AppliedSpec {
    let plugin = Arc::new(LoadedRecordingPlugin(Arc::new(RecordingPlugin {
        seen: Arc::clone(seen),
    })));
    let mut catalog = StageRegistry::builtin();
    catalog.plugin(&plugin).expect("plugin registers");
    let mut document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","plugins":{"plug":{}},"profiles":{"p":{"score":["plug"],"pick":"best"}},"bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid plugin spec");
    document.generation = generation;
    let digest = document.digest().expect("digest");
    AppliedSpec::validate_digested(&document, digest, &catalog, &[]).expect("validates")
}

async fn wait_open_streams(streams: &Streams, want: u32) {
    for _ in 0..400 {
        if streams.open_streams() == want {
            return;
        }
        sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(streams.open_streams(), want);
}

#[tokio::test]
async fn inline_activates_at_four_streams_and_falls_back_below_threshold() {
    let bed = bed_with((4, 16), None, []).await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let spec = native_recording_spec(&seen, 2);
    assert!(!spec.has_plugins());
    bed.store.apply(spec).expect("gen 2");
    let _seat = bed.welcomed(NAME, 1);

    let mut s1 = bed.opened(NAME).await;
    let mut s2 = bed.opened(NAME).await;
    let mut s3 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 3);
    assert_eq!(INLINE_STREAM_THRESHOLD, 4);

    for id in 1..=6 {
        bed.decides(&mut s1, id, 1).await;
    }
    let below = std::mem::take(&mut *seen.lock());
    assert_eq!(below.len(), 6);
    assert!(
        below.iter().all(|(name, _)| name.starts_with("decide-")),
        "below threshold must run on OS deciders: {below:?}"
    );

    let gateway = told(NAME).gateway();
    let mut s4 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 4);
    for (stream, id) in [(&mut s1, 10), (&mut s2, 11), (&mut s3, 12), (&mut s4, 13)] {
        bed.decides(stream, id, 1).await;
    }
    let at_four = std::mem::take(&mut *seen.lock());
    assert_eq!(at_four.len(), 4);
    for ((name, slot), id) in at_four.iter().zip([10_u8, 11, 12, 13]) {
        let want = u8::try_from(bed.shared.deciders.shard_of(gateway, &[id])).expect("slot");
        assert!(
            !name.starts_with("decide-") && *slot == Some(DecisionSlot::new(want)),
            "at >=4 streams native spec must run inline in shard {want}: {at_four:?}"
        );
    }

    drop(s4);
    wait_open_streams(&bed.shared.streams, 3).await;
    for id in 20..=23 {
        bed.decides(&mut s2, id, 1).await;
    }
    let dropped_back = std::mem::take(&mut *seen.lock());
    assert_eq!(dropped_back.len(), 4);
    assert!(
        dropped_back
            .iter()
            .all(|(name, _)| name.starts_with("decide-")),
        "falling back below threshold must return to OS deciders: {dropped_back:?}"
    );
    drop((s1, s2, s3));
    wait_open_streams(&bed.shared.streams, 0).await;

    let wide = bed_with((8, 16), None, []).await;
    let wide_seen = Arc::new(Mutex::new(Vec::new()));
    wide.store
        .apply(native_recording_spec(&wide_seen, 2))
        .expect("gen 2");
    let _wide_seat = wide.welcomed(NAME, 1);
    let mut wide_streams = Vec::new();
    for _ in 0..4 {
        wide_streams.push(wide.opened(NAME).await);
    }
    assert_eq!(wide.shared.streams.open_streams(), 4);
    for id in 30..=33 {
        wide.decides(&mut wide_streams[0], id, 1).await;
    }
    let at_four_of_eight = std::mem::take(&mut *wide_seen.lock());
    assert_eq!(at_four_of_eight.len(), 4);
    assert!(
        at_four_of_eight
            .iter()
            .all(|(name, _)| name.starts_with("decide-")),
        "4 streams on 8 deciders must stay on OS deciders to keep fan-out: {at_four_of_eight:?}"
    );
    for _ in 4..8 {
        wide_streams.push(wide.opened(NAME).await);
    }
    assert_eq!(wide.shared.streams.open_streams(), 8);
    for id in 40..=43 {
        wide.decides(&mut wide_streams[0], id, 1).await;
    }
    let at_eight_of_eight = std::mem::take(&mut *wide_seen.lock());
    assert_eq!(at_eight_of_eight.len(), 4);
    assert!(
        at_eight_of_eight
            .iter()
            .all(|(name, _)| !name.starts_with("decide-")),
        "at >=deciders streams native spec must run inline: {at_eight_of_eight:?}"
    );
    drop(wide_streams);
    wait_open_streams(&wide.shared.streams, 0).await;
}

#[tokio::test]
async fn plugin_spec_falls_back_to_os_deciders_and_live_reload_switches_immediately() {
    assert!(!AppliedSpec::unbound().has_plugins());
    let bed = bed_with((4, 16), None, []).await;
    let native_seen = Arc::new(Mutex::new(Vec::new()));
    let plugin_seen = Arc::new(Mutex::new(Vec::new()));
    let gen2 = native_recording_spec(&native_seen, 2);
    let gen3 = plugin_recording_spec(&plugin_seen, 3);
    let gen4 = native_recording_spec(&native_seen, 4);
    assert!(!gen2.has_plugins());
    assert!(gen3.has_plugins());
    assert!(!gen4.has_plugins());

    bed.store.apply(gen2).expect("gen 2");
    let _seat = bed.welcomed(NAME, 1);
    let mut s1 = bed.opened(NAME).await;
    let _s2 = bed.opened(NAME).await;
    let _s3 = bed.opened(NAME).await;
    let _s4 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 4);

    bed.decides(&mut s1, 1, 1).await;
    let first = std::mem::take(&mut *native_seen.lock());
    assert_eq!(first.len(), 1);
    assert!(!first[0].0.starts_with("decide-"), "{first:?}");

    bed.store.apply(gen3).expect("gen 3 plugin reload");
    for id in 2..=5 {
        bed.decides(&mut s1, id, 1).await;
    }
    let plugged = std::mem::take(&mut *plugin_seen.lock());
    assert_eq!(plugged.len(), 4);
    assert!(
        plugged.iter().all(|name| name.starts_with("decide-")),
        "plugin spec must offload immediately to OS deciders: {plugged:?}"
    );

    bed.store.apply(gen4).expect("gen 4 native reload");
    for id in 6..=8 {
        bed.decides(&mut s1, id, 1).await;
    }
    let resumed = std::mem::take(&mut *native_seen.lock());
    assert_eq!(resumed.len(), 3);
    assert!(
        resumed.iter().all(|(name, _)| !name.starts_with("decide-")),
        "reloading native spec must resume inline fast path: {resumed:?}"
    );
}

#[tokio::test]
async fn open_streams_decrements_cleanly_on_close_drop_error_sweep_and_shutdown() {
    let bed = bed_with((2, 8), Some(4), []).await;
    assert_eq!(bed.shared.streams.open_streams(), 0);
    assert_eq!(bed.refused(NAME).await.0, Code::FailedPrecondition);
    assert_eq!(bed.shared.streams.open_streams(), 0);

    let seat = bed.welcomed(NAME, 1);
    let mut s_eof = bed.opened(NAME).await;
    let s_drop = bed.opened(NAME).await;
    let mut s_err = bed.opened(NAME).await;
    let mut s_sweep = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 4);
    assert_eq!(bed.refused(NAME).await.0, Code::ResourceExhausted);
    assert_eq!(bed.shared.streams.open_streams(), 4);

    s_eof.close();
    assert!(matches!(s_eof.next().await, Ok(None)));
    drop(s_eof);
    wait_open_streams(&bed.shared.streams, 3).await;

    drop(s_drop);
    wait_open_streams(&bed.shared.streams, 2).await;

    let mut invalid = frame(1, 1);
    invalid.facts.as_mut().expect("facts").phase = 99;
    s_err.send(invalid).await;
    assert_eq!(s_err.status().await.0, Code::InvalidArgument);
    drop(s_err);
    wait_open_streams(&bed.shared.streams, 1).await;

    seat.end(bed.now());
    bed.at(GRACE_PERIOD);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    assert_eq!(s_sweep.status().await.0, Code::FailedPrecondition);
    drop(s_sweep);
    wait_open_streams(&bed.shared.streams, 0).await;

    let _seat2 = bed.welcomed(NAME, 1);
    let mut s_stop1 = bed.opened(NAME).await;
    let mut s_stop2 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 2);
    bed.stop.send_replace(true);
    assert_eq!(s_stop1.status().await.0, Code::Unavailable);
    assert_eq!(s_stop2.status().await.0, Code::Unavailable);
    drop((s_stop1, s_stop2));
    wait_open_streams(&bed.shared.streams, 0).await;
}

#[tokio::test]
async fn dynamic_threshold_crossing_preserves_again_retries_and_decode_of() {
    let bed = bed_with((4, 16), None, []).await;
    let gateway = told(NAME).gateway();
    let _seat = bed.welcomed(NAME, 1);

    let mut s1 = bed.opened(NAME).await;
    let mut s2 = bed.opened(NAME).await;
    let mut s3 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 3);

    s1.send(frame(11, 11)).await;
    let first = s1.answer().await;
    let first_lease = LeaseId(lease_of(&first).id);
    assert!(bed.store.get(gateway, first_lease).is_some());

    let mut s4 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 4);

    let mut retry = frame(11, 12);
    retry.again = true;
    s4.send(retry).await;
    let second = s4.answer().await;
    let second_lease = LeaseId(lease_of(&second).id);
    assert_ne!(second_lease, first_lease);
    assert_eq!(bed.store.get(gateway, first_lease), None);
    assert_eq!(bed.count(DecideCounter::AskedAgain(1)), 1);

    let hand = Hand::new(gateway);
    let dispatched = proto::Dispatched {
        lease_id: second_lease.0,
        target_index: 0,
        side: proto::Side::Single as i32,
        ..proto::Dispatched::default()
    };
    lifecycle::dispatched(&bed.store, &hand, &dispatched, Instant::now()).expect("dispatched");
    let mut retry_dispatched = frame(11, 13);
    retry_dispatched.again = true;
    s2.send(retry_dispatched).await;
    let third = s2.answer().await;
    let third_lease = LeaseId(lease_of(&third).id);
    assert!(bed.store.get(gateway, second_lease).is_some());
    assert_eq!(bed.count(DecideCounter::AskedAgain(0)), 1);

    let mut document = PolicySpec::pair_presets("random", "random").expect("pair preset");
    document.generation = 2;
    let digest = document.digest().expect("digest");
    let pair_spec =
        AppliedSpec::validate_digested(&document, digest, &StageRegistry::builtin(), &[])
            .expect("pair spec");
    bed.store.apply(pair_spec).expect("pair gen 2");

    let mut prefill_req = frame(20, 20);
    prefill_req.facts.as_mut().expect("facts").phase = proto::Phase::Prefill as i32;
    prefill_req.decode_later = true;
    s3.send(prefill_req).await;
    let prefill_ans = s3.answer().await;
    let prefill_lease = LeaseId(lease_of(&prefill_ans).id);
    let prefill_file = bed.store.file_of(prefill_lease);
    let prefill_dispatch = proto::Dispatched {
        lease_id: prefill_lease.0,
        target_index: 0,
        side: proto::Side::Prefill as i32,
        ..proto::Dispatched::default()
    };
    lifecycle::dispatched(&bed.store, &hand, &prefill_dispatch, Instant::now())
        .expect("prefill dispatched");

    let mut decode_req = frame(21, 21);
    decode_req.facts.as_mut().expect("facts").phase = proto::Phase::Decode as i32;
    decode_req.decode_of = Some(prefill_lease.0);
    s4.send(decode_req).await;
    let decode_ans = s4.answer().await;
    assert_eq!(lease_of(&decode_ans).id, prefill_lease.0);
    assert_eq!(lease_of(&decode_ans).side, proto::Side::Decode as i32);
    assert_eq!(
        bed.store.file_of(LeaseId(lease_of(&decode_ans).id)),
        prefill_file
    );

    let complete = |id: LeaseId, worker: WorkerId, side: proto::Side| proto::Completed {
        lease_id: id.0,
        served: worker.0,
        class: proto::completed::Class::Ok as i32,
        side: side as i32,
        ..proto::Completed::default()
    };
    lifecycle::tests::completed(
        &bed.store,
        &hand,
        &complete(second_lease, picked(&second), proto::Side::Single),
    )
    .expect("complete second");
    let third_dispatch = proto::Dispatched {
        lease_id: third_lease.0,
        target_index: 0,
        side: proto::Side::Single as i32,
        ..proto::Dispatched::default()
    };
    lifecycle::dispatched(&bed.store, &hand, &third_dispatch, Instant::now()).expect("dispatch 3");
    lifecycle::tests::completed(
        &bed.store,
        &hand,
        &complete(third_lease, picked(&third), proto::Side::Single),
    )
    .expect("complete third");
    let decode_dispatch = proto::Dispatched {
        lease_id: prefill_lease.0,
        target_index: 0,
        side: proto::Side::Decode as i32,
        ..proto::Dispatched::default()
    };
    lifecycle::dispatched(&bed.store, &hand, &decode_dispatch, Instant::now())
        .expect("dispatch decode");
    lifecycle::tests::completed(
        &bed.store,
        &hand,
        &complete(prefill_lease, picked(&prefill_ans), proto::Side::Prefill),
    )
    .expect("complete prefill");
    lifecycle::tests::completed(
        &bed.store,
        &hand,
        &complete(prefill_lease, picked(&decode_ans), proto::Side::Decode),
    )
    .expect("complete decode");
    bed.store.hand_back(hand);
    assert_eq!(bed.store.live(gateway), 0);
}

#[tokio::test]
async fn mixed_mode_decode_of_offloads_when_lease_file_has_active_os_worker() {
    let mut document = PolicySpec::pair_presets("random", "random").expect("pair preset");
    document.generation = 2;
    let digest = document.digest().expect("digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &StageRegistry::builtin(), &[])
        .expect("pair spec");
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 16), None, [step]).await;
    bed.store.apply(spec).expect("pair gen 2");
    let gateway = told(NAME).gateway();
    let _seat = bed.welcomed(NAME, 1);

    let mut s1 = bed.opened(NAME).await;
    let s2 = bed.opened(NAME).await;
    let s3 = bed.opened(NAME).await;
    let mut s4 = bed.opened(NAME).await;

    let mut prefill_req = frame(1, 1);
    prefill_req.facts.as_mut().expect("facts").phase = proto::Phase::Prefill as i32;
    prefill_req.decode_later = true;
    s1.send(prefill_req).await;
    let prefill_ans = s1.answer().await;
    let prefill_lease = LeaseId(lease_of(&prefill_ans).id);

    let (tx, mut rx) = mpsc::channel(1);
    assert!(bed
        .shared
        .deciders
        .submit(Job {
            request: Checked::new(frame(9, 9)).expect("checked"),
            gateway,
            received: bed.now(),
            answers: tx,
        })
        .is_none());
    held(at_read).await;

    let hand = Hand::new(gateway);
    let prefill_dispatch = proto::Dispatched {
        lease_id: prefill_lease.0,
        target_index: 0,
        side: proto::Side::Prefill as i32,
        ..proto::Dispatched::default()
    };
    lifecycle::dispatched(&bed.store, &hand, &prefill_dispatch, Instant::now())
        .expect("dispatched enters ring while os worker holds file 0");

    let mut decode_req = frame(2, 2);
    decode_req.facts.as_mut().expect("facts").phase = proto::Phase::Decode as i32;
    decode_req.decode_of = Some(prefill_lease.0);
    s4.send(decode_req).await;
    sleep(Duration::from_millis(20)).await;
    release.send(()).expect("resume held os decider");

    assert!(rx.recv().await.is_some());
    let decode_ans = s4.answer().await;
    assert_eq!(lease_of(&decode_ans).id, prefill_lease.0);
    assert_eq!(lease_of(&decode_ans).side, proto::Side::Decode as i32);
    bed.store.hand_back(hand);
    drop((s1, s2, s3, s4));
}

#[tokio::test]
async fn inline_fenced_and_budget_expired_decisions_release_leases_and_match_stats() {
    let ticks = Arc::new(AtomicU32::new(0));
    let jump = Arc::new(Mutex::new(DISPATCH_TTL));
    let ticks_clock = Arc::clone(&ticks);
    let jump_clock = Arc::clone(&jump);
    let bed = bed_over(
        |reads| {
            let mut reads = reads.clone();
            let base = (reads.clock)();
            reads.clock = Arc::new(move || {
                if ticks_clock.fetch_add(1, Ordering::Relaxed) >= 3 {
                    base + *jump_clock.lock()
                } else {
                    base
                }
            });
            DecisionSlots::start(2, 16, &reads).expect("deciders start")
        },
        2,
        None,
        [],
    )
    .await;
    let heard = Arc::new(Mutex::new(Vec::new()));
    bed.store.apply(hearing(&heard, 2)).expect("hearing gen 2");
    let gateway = told(NAME).gateway();
    let _seat = bed.welcomed(NAME, 1);

    let (f1, mut s1) = by_hand(&bed);
    let (_f2, _s2) = by_hand(&bed);
    let (_f3, _s3) = by_hand(&bed);
    let (_f4, _s4) = by_hand(&bed);
    assert_eq!(bed.shared.streams.open_streams(), 4);

    ticks.store(0, Ordering::Relaxed);
    f1.send(Ok(frame(1, 1))).await.expect("send spent");
    let first = s1.next().await.expect("item").expect("ok");
    assert_eq!(busy(&first), Reason::BudgetGoneOnArrival);
    assert_eq!(bed.busied(Reason::BudgetGoneOnArrival), 1);
    assert_eq!(bed.count(DecideCounter::BudgetOutlasted), 0);
    assert_eq!(bed.store.live(gateway), 0);
    let first_heard = std::mem::take(&mut *heard.lock());
    assert_eq!(first_heard.len(), 2, "{first_heard:?}");
    assert_eq!(first_heard[0].1, None);
    assert_eq!(
        first_heard[1],
        (first_heard[0].0, Some(ReleaseReason::LateDecision))
    );

    *jump.lock() = PATIENT.renew_deadline + Duration::from_secs(1);
    ticks.store(0, Ordering::Relaxed);
    f1.send(Ok(frame(2, 2))).await.expect("send unfenced");
    let second = s1.next().await.expect("item").expect("ok");
    assert_eq!(busy(&second), Reason::NotLeader);
    assert_eq!(bed.busied(Reason::NotLeader), 1);
    assert_eq!(bed.store.live(gateway), 0);
    let second_heard = std::mem::take(&mut *heard.lock());
    assert_eq!(second_heard.len(), 2, "{second_heard:?}");
    assert_eq!(second_heard[0].1, None);
    assert_eq!(
        second_heard[1],
        (second_heard[0].0, Some(ReleaseReason::Abandoned))
    );
}

#[tokio::test]
async fn inline_tls_retains_no_controller_handles_after_teardown() {
    let (weak_store, weak_objects, weak_tables, weak_world) = {
        let bed = bed_with((2, 16), None, []).await;
        let _seat = bed.welcomed(NAME, 1);
        let (f1, mut s1) = by_hand(&bed);
        let (_f2, s2) = by_hand(&bed);
        let (_f3, s3) = by_hand(&bed);
        let (_f4, s4) = by_hand(&bed);
        assert_eq!(bed.shared.streams.open_streams(), 4);

        f1.send(Ok(frame(1, 1))).await.expect("send frame");
        let answer = s1.next().await.expect("item").expect("ok answer");
        assert_eq!(answer.request_id, [1]);
        assert!(bed.workers.contains(&picked(&answer)));

        let weak_store = Arc::downgrade(&bed.store);
        let weak_objects = Arc::downgrade(&bed.shared.objects);
        let weak_tables = bed.shared.objects.kv_tables().map(|t| Arc::downgrade(&t));
        let weak_world: Weak<_> = Arc::downgrade(&bed.store.snapshot());

        drop((f1, s1, _f2, s2, _f3, s3, _f4, s4));
        let mut bed = bed;
        bed._serving.abort_all();
        while bed._serving.join_next().await.is_some() {}
        drop(bed);
        (weak_store, weak_objects, weak_tables, weak_world)
    };

    for _ in 0..400 {
        if weak_store.upgrade().is_none()
            && weak_objects.upgrade().is_none()
            && weak_tables.as_ref().is_none_or(|t| t.upgrade().is_none())
            && weak_world.upgrade().is_none()
        {
            return;
        }
        yield_now().await;
        sleep(Duration::from_millis(5)).await;
    }
    assert!(weak_store.upgrade().is_none(), "MemoryStore leaked in TLS");
    assert!(weak_objects.upgrade().is_none(), "Objects leaked in TLS");
    assert!(
        weak_tables.as_ref().is_none_or(|t| t.upgrade().is_none()),
        "KvTables leaked in TLS"
    );
    assert!(
        weak_world.upgrade().is_none(),
        "StoreSnapshot leaked in TLS"
    );
}

#[derive(Debug)]
struct CountingPicker(Arc<Mutex<Vec<(String, u32)>>>);

impl Lifecycle for CountingPicker {}

impl Picker for CountingPicker {
    fn name(&self) -> &'static str {
        "counting"
    }

    fn refuses_by_reports(&self) -> bool {
        true
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        let current = thread::current().name().unwrap_or_default().to_owned();
        let total: u32 = candidates.iter().map(|c| c.in_flight).sum();
        self.0.lock().push((current, total));
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

#[tokio::test]
async fn refuses_by_reports_offloads_to_model_decider_and_late_budget_rolls_back() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&seen);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("counting", move || {
            Box::new(CountingPicker(Arc::clone(&kept)))
        })
        .expect("picker registers");
    let mut doc: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"counting"}},"bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid spec");
    doc.generation = 2;
    let digest = doc.digest().expect("digest");
    let spec = AppliedSpec::validate_digested(&doc, digest, &catalog, &[]).expect("validates");

    let bed = bed_with((2, 16), None, []).await;
    bed.store.apply(spec).expect("gen 2");
    let gateway = told(NAME).gateway();
    let _seat = bed.welcomed(NAME, 1);

    let first_req = frame(1, 1);
    let model = first_req.facts.as_ref().expect("facts").model.clone();
    let owner = bed.shared.deciders.of(&model);
    let home = format!("decide-{owner}");
    let other_id = (2..=u8::MAX)
        .find(|&id| bed.shared.deciders.shard_of(gateway, &[id]) != owner)
        .expect("request id hashing to another shard");

    let mut s1 = bed.opened(NAME).await;
    s1.send(first_req).await;
    let first = s1.answer().await;
    let lease = lease_of(&first).id;
    let worker = picked(&first);
    sleep(Duration::from_millis(15)).await;

    let hand = Hand::new(gateway);
    let dispatched = proto::Dispatched {
        lease_id: lease,
        target_index: 0,
        side: proto::Side::Single as i32,
        ..proto::Dispatched::default()
    };
    lifecycle::dispatched(&bed.store, &hand, &dispatched, Instant::now()).expect("dispatched");
    let completed = proto::Completed {
        lease_id: lease,
        served: worker.0,
        class: proto::completed::Class::Ok as i32,
        side: proto::Side::Single as i32,
        ..proto::Completed::default()
    };
    lifecycle::tests::completed(&bed.store, &hand, &completed).expect("completed");

    let _s2 = bed.opened(NAME).await;
    let _s3 = bed.opened(NAME).await;
    let mut s4 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 4);

    s4.send(frame(other_id, u64::from(other_id))).await;
    let second = s4.answer().await;
    assert!(bed.workers.contains(&picked(&second)));
    let recorded = seen.lock().clone();
    assert_eq!(recorded.len(), 2, "{recorded:?}");
    assert!(
        recorded.iter().all(|(name, _)| name == &home),
        "refuses_by_reports must offload to model decider {home} even at >=4 streams: {recorded:?}"
    );
    assert_eq!(
        recorded.last().map(|(_, total)| *total),
        Some(0),
        "watched completion drained: {recorded:?}"
    );

    let second_lease = lease_of(&second).id;
    let second_worker = picked(&second);
    let d2 = proto::Dispatched {
        lease_id: second_lease,
        target_index: 0,
        side: proto::Side::Single as i32,
        ..proto::Dispatched::default()
    };
    lifecycle::dispatched(&bed.store, &hand, &d2, Instant::now()).expect("dispatch 2");
    let c2 = proto::Completed {
        lease_id: second_lease,
        served: second_worker.0,
        class: proto::completed::Class::Ok as i32,
        side: proto::Side::Single as i32,
        ..proto::Completed::default()
    };
    lifecycle::tests::completed(&bed.store, &hand, &c2).expect("complete 2");
    bed.store.hand_back(hand);
    assert_eq!(bed.store.live(gateway), 0);

    let ticks = Arc::new(AtomicU32::new(0));
    let ticks_clock = Arc::clone(&ticks);
    let late_bed = bed_over(
        |reads| {
            let mut reads = reads.clone();
            let base = (reads.clock)();
            reads.clock = Arc::new(move || {
                let n = ticks_clock.fetch_add(1, Ordering::Relaxed);
                if n >= 3 {
                    base + BUDGET + Duration::from_millis(1)
                } else {
                    base
                }
            });
            DecisionSlots::start(2, 16, &reads).expect("deciders start")
        },
        2,
        None,
        [],
    )
    .await;
    let _late_seat = late_bed.welcomed(NAME, 1);
    let (f1, mut l1) = by_hand(&late_bed);
    let (_f2, _l2) = by_hand(&late_bed);
    let (_f3, _l3) = by_hand(&late_bed);
    let (_f4, _l4) = by_hand(&late_bed);
    assert_eq!(late_bed.shared.streams.open_streams(), 4);
    ticks.store(1, Ordering::Relaxed);
    f1.send(Ok(frame(7, 7))).await.expect("send late");
    let answer = l1.next().await.expect("item").expect("ok");
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    assert_eq!(late_bed.count(DecideCounter::BudgetOutlasted), 1);
    assert_eq!(late_bed.store.live(gateway), 0);
}

#[tokio::test]
async fn decode_of_always_offloads_to_lease_file_decider_at_four_streams() {
    let bed = bed_with((4, 16), None, []).await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    bed.store
        .apply(pair_recording_spec(&seen, 2))
        .expect("pair gen 2");
    let gateway = told(NAME).gateway();
    let _seat = bed.welcomed(NAME, 1);

    let mut s1 = bed.opened(NAME).await;
    let _s2 = bed.opened(NAME).await;
    let _s3 = bed.opened(NAME).await;
    let mut s4 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 4);

    let hand = Hand::new(gateway);
    for want in 0..4 {
        let id = (1..=u8::MAX)
            .find(|&id| bed.shared.deciders.shard_of(gateway, &[id]) == want)
            .expect("request id hashing to shard");
        let want_slot = DecisionSlot::new(u8::try_from(want).expect("slot"));

        let mut prefill_req = frame(id, u64::from(id));
        prefill_req.facts.as_mut().expect("facts").phase = proto::Phase::Prefill as i32;
        prefill_req.decode_later = true;
        s1.send(prefill_req).await;
        let prefill_ans = s1.answer().await;
        let prefill_lease = LeaseId(lease_of(&prefill_ans).id);
        assert_eq!(bed.store.file_of(prefill_lease), want);

        let prefill_seen = std::mem::take(&mut *seen.lock());
        assert!(!prefill_seen.is_empty(), "{prefill_seen:?}");
        assert!(
            prefill_seen
                .iter()
                .all(|(name, slot)| !name.starts_with("decide-") && *slot == Some(want_slot)),
            "prefill must run inline in shard {want}: {prefill_seen:?}"
        );

        let prefill_dispatch = proto::Dispatched {
            lease_id: prefill_lease.0,
            target_index: 0,
            side: proto::Side::Prefill as i32,
            ..proto::Dispatched::default()
        };
        lifecycle::dispatched(&bed.store, &hand, &prefill_dispatch, Instant::now())
            .expect("prefill dispatched");

        let mut decode_req = frame(id.wrapping_add(100), u64::from(id) + 100);
        decode_req.facts.as_mut().expect("facts").phase = proto::Phase::Decode as i32;
        decode_req.decode_of = Some(prefill_lease.0);
        s4.send(decode_req).await;
        let decode_ans = s4.answer().await;
        assert_eq!(lease_of(&decode_ans).id, prefill_lease.0);
        assert_eq!(lease_of(&decode_ans).side, proto::Side::Decode as i32);

        let decode_seen = std::mem::take(&mut *seen.lock());
        assert_eq!(decode_seen.len(), 1, "{decode_seen:?}");
        assert_eq!(
            decode_seen[0],
            (format!("decide-{want}"), Some(want_slot)),
            "decode_of must always offload to decide-{want} even at >=4 streams"
        );
    }
    bed.store.hand_back(hand);
}

#[tokio::test]
async fn again_always_offloads_to_shard_decider_and_deduplicates_while_other_files_locked() {
    let bed = bed_with((4, 16), None, []).await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    bed.store
        .apply(native_recording_spec(&seen, 2))
        .expect("native gen 2");
    let gateway = told(NAME).gateway();
    let _seat = bed.welcomed(NAME, 1);

    let mut s1 = bed.opened(NAME).await;
    let _s2 = bed.opened(NAME).await;
    let _s3 = bed.opened(NAME).await;
    let mut s4 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 4);

    for want in 0..4 {
        let id = (1..=u8::MAX)
            .find(|&id| bed.shared.deciders.shard_of(gateway, &[id]) == want)
            .expect("request id hashing to shard");
        let want_slot = DecisionSlot::new(u8::try_from(want).expect("slot"));

        s1.send(frame(id, u64::from(id))).await;
        let first = s1.answer().await;
        let first_lease = LeaseId(lease_of(&first).id);
        assert_eq!(bed.store.file_of(first_lease), want);
        assert!(bed.store.get(gateway, first_lease).is_some());

        let first_seen = std::mem::take(&mut *seen.lock());
        assert_eq!(first_seen.len(), 1, "{first_seen:?}");
        assert!(
            !first_seen[0].0.starts_with("decide-") && first_seen[0].1 == Some(want_slot),
            "initial request must run inline in shard {want}: {first_seen:?}"
        );

        let held = HeldFiles::lock_except(&bed.store, 4, want, bed.workers[0], bed.now());
        let mut retry = frame(id, u64::from(id) + 1);
        retry.again = true;
        s4.send(retry).await;
        let second = s4.answer().await;
        let second_lease = LeaseId(lease_of(&second).id);
        assert_ne!(second_lease, first_lease);
        assert_eq!(bed.store.file_of(second_lease), want);
        assert_eq!(bed.store.get(gateway, first_lease), None);
        assert_eq!(bed.count(DecideCounter::AskedAgain(1)), (want as u64) + 1);

        let retry_seen = std::mem::take(&mut *seen.lock());
        assert_eq!(retry_seen.len(), 1, "{retry_seen:?}");
        assert_eq!(
            retry_seen[0],
            (format!("decide-{want}"), Some(want_slot)),
            "again must always offload to decide-{want} and deduplicate inline lease"
        );
        drop(held);
    }
}

type LeaseEvents = Arc<Mutex<Vec<(u64, Option<ReleaseReason>)>>>;

#[derive(Debug)]
struct PausingPicker {
    entered: Arc<Mutex<Option<std_mpsc::Sender<()>>>>,
    release: Arc<Mutex<Option<std_mpsc::Receiver<()>>>>,
    seen: Arc<Mutex<Vec<String>>>,
    leases: LeaseEvents,
}

impl Lifecycle for PausingPicker {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, lease: &Lease, _decision: &Decision) {
        self.leases.lock().push((lease.id.0, None));
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        self.leases.lock().push((lease.id.0, Some(reason)));
    }
}

impl Picker for PausingPicker {
    fn name(&self) -> &'static str {
        "pause"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        let current = thread::current().name().unwrap_or_default().to_owned();
        self.seen.lock().push(current.clone());
        if !current.starts_with("decide-") {
            if let (Some(tx), Some(rx)) = (self.entered.lock().take(), self.release.lock().take()) {
                let _ = tx.send(());
                let _ = rx.recv();
            }
        }
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

fn pausing_spec(
    generation: u64,
    entered: std_mpsc::Sender<()>,
    release: std_mpsc::Receiver<()>,
    seen: &Arc<Mutex<Vec<String>>>,
    leases: &LeaseEvents,
) -> AppliedSpec {
    let entered = Arc::new(Mutex::new(Some(entered)));
    let release = Arc::new(Mutex::new(Some(release)));
    let seen = Arc::clone(seen);
    let leases = Arc::clone(leases);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("pause", move || {
            Box::new(PausingPicker {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
                seen: Arc::clone(&seen),
                leases: Arc::clone(&leases),
            })
        })
        .expect("picker registers");
    let mut document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"pause"}},"bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid pausing spec");
    document.generation = generation;
    let digest = document.digest().expect("digest");
    AppliedSpec::validate_digested(&document, digest, &catalog, &[]).expect("validates")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn again_retry_while_inline_picker_paused_waits_for_slot_and_leaves_one_lease() {
    let bed = bed_with((4, 16), None, []).await;
    let (entered_tx, entered_rx) = std_mpsc::channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let leases = Arc::new(Mutex::new(Vec::new()));
    bed.store
        .apply(pausing_spec(2, entered_tx, release_rx, &seen, &leases))
        .expect("pausing gen 2");
    let gateway = told(NAME).gateway();
    let _seat = bed.welcomed(NAME, 1);

    let mut s1 = bed.opened(NAME).await;
    let _s2 = bed.opened(NAME).await;
    let _s3 = bed.opened(NAME).await;
    let mut s4 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 4);

    let mut first_task = JoinSet::new();
    first_task.spawn(async move {
        s1.send(frame(17, 17)).await;
        let answer = s1.answer().await;
        (s1, LeaseId(lease_of(&answer).id))
    });
    spawn_blocking(move || entered_rx.recv_timeout(PATIENCE))
        .await
        .expect("join")
        .expect("inline picker paused");
    assert_eq!(bed.store.live(gateway), 0);

    let mut retry_task = JoinSet::new();
    retry_task.spawn(async move {
        let mut retry = frame(17, 18);
        retry.again = true;
        s4.send(retry).await;
        let answer = s4.answer().await;
        (s4, LeaseId(lease_of(&answer).id))
    });
    sleep(Duration::from_millis(25)).await;
    assert!(
        retry_task.try_join_next().is_none(),
        "again retry must serialize behind the paused inline slot before scanning due"
    );
    assert_eq!(bed.store.live(gateway), 0);

    release_tx.send(()).expect("release inline picker");
    let (_s1, first_lease) = first_task
        .join_next()
        .await
        .expect("first task")
        .expect("first join");
    let (_s4, retry_lease) = retry_task
        .join_next()
        .await
        .expect("retry task")
        .expect("retry join");
    assert_ne!(first_lease, retry_lease);
    assert_eq!(bed.store.get(gateway, first_lease), None);
    assert!(bed.store.get(gateway, retry_lease).is_some());
    assert_eq!(bed.store.live(gateway), 1);
    assert_eq!(bed.count(DecideCounter::AskedAgain(1)), 1);
    assert!(leases
        .lock()
        .contains(&(first_lease.0, Some(ReleaseReason::Abandoned))));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inline_decision_abandons_lease_when_session_swept_or_shutdown_during_pick() {
    let bed = bed_with((2, 16), None, []).await;
    let gateway = told(NAME).gateway();

    let (entered_tx, entered_rx) = std_mpsc::channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let leases = Arc::new(Mutex::new(Vec::new()));
    bed.store
        .apply(pausing_spec(2, entered_tx, release_rx, &seen, &leases))
        .expect("pausing gen 2");

    let seat = bed.welcomed(NAME, 1);
    let mut s1 = bed.opened(NAME).await;
    let _s2 = bed.opened(NAME).await;
    let _s3 = bed.opened(NAME).await;
    let _s4 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 4);

    seat.end(bed.now());
    bed.at(GRACE_PERIOD - Duration::from_millis(1));
    let mut swept_task = JoinSet::new();
    swept_task.spawn(async move {
        s1.send(frame(1, 1)).await;
        s1.status().await
    });
    spawn_blocking(move || entered_rx.recv_timeout(PATIENCE))
        .await
        .expect("join")
        .expect("inline picker paused for sweep");

    bed.at(GRACE_PERIOD);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    release_tx.send(()).expect("resume swept picker");

    let (code, _) = swept_task
        .join_next()
        .await
        .expect("swept task")
        .expect("swept join");
    assert_eq!(code, Code::FailedPrecondition);
    assert_eq!(bed.count(DecideCounter::BudgetOutlasted), 0);
    assert_eq!(bed.count(DecideCounter::StreamGone), 1);
    assert_eq!(bed.store.live(gateway), 0);
    let swept_leases = std::mem::take(&mut *leases.lock());
    assert_eq!(swept_leases.len(), 2, "{swept_leases:?}");
    assert_eq!(swept_leases[0].1, None);
    assert_eq!(
        swept_leases[1],
        (swept_leases[0].0, Some(ReleaseReason::Abandoned))
    );
    drop((_s2, _s3, _s4));
    wait_open_streams(&bed.shared.streams, 0).await;

    let (entered_tx, entered_rx) = std_mpsc::channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    bed.store
        .apply(pausing_spec(3, entered_tx, release_rx, &seen, &leases))
        .expect("pausing gen 3");
    let _seat2 = bed.welcomed(NAME, 1);
    let mut t1 = bed.opened(NAME).await;
    let _t2 = bed.opened(NAME).await;
    let _t3 = bed.opened(NAME).await;
    let _t4 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 4);

    let mut stop_task = JoinSet::new();
    stop_task.spawn(async move {
        t1.send(frame(2, 2)).await;
        t1.status().await
    });
    spawn_blocking(move || entered_rx.recv_timeout(PATIENCE))
        .await
        .expect("join")
        .expect("inline picker paused for shutdown");

    bed.stop.send_replace(true);
    release_tx.send(()).expect("resume stopped picker");

    let (code, _) = stop_task
        .join_next()
        .await
        .expect("stop task")
        .expect("stop join");
    assert_eq!(code, Code::Unavailable);
    assert_eq!(bed.count(DecideCounter::StreamGone), 2);
    assert_eq!(bed.store.live(gateway), 0);
    let stop_leases = std::mem::take(&mut *leases.lock());
    assert_eq!(stop_leases.len(), 2, "{stop_leases:?}");
    assert_eq!(stop_leases[0].1, None);
    assert_eq!(
        stop_leases[1],
        (stop_leases[0].0, Some(ReleaseReason::Abandoned))
    );
}

#[tokio::test]
async fn explain_sampling_counts_per_logical_slot_across_queued_and_inline() {
    let bed = bed_with((1, 16), None, []).await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let spec = recording_spec(
        &seen,
        2,
        r#"{"apiVersion":"smg.policy/v1","explain":{"sample":2},"profiles":{"p":{"pick":"rec"}},"bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    );
    bed.store.apply(spec).expect("sampled gen 2");
    let gateway = told(NAME).gateway();
    let _seat = bed.welcomed(NAME, 1);

    let mut s1 = bed.opened(NAME).await;
    let mut s2 = bed.opened(NAME).await;
    let _s3 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 3);

    bed.decides(&mut s1, 1, 1).await;
    assert!(bed.shared.deciders.explain(1, gateway, &[1]).is_none());

    let mut s4 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 4);
    bed.decides(&mut s4, 2, 1).await;
    assert!(
        bed.shared.deciders.explain(1, gateway, &[2]).is_some(),
        "2nd pick in slot 0 (inline after queued 1st) must be retained at sample=2"
    );

    bed.decides(&mut s2, 3, 1).await;
    assert!(bed.shared.deciders.explain(1, gateway, &[3]).is_none());

    drop(s4);
    wait_open_streams(&bed.shared.streams, 3).await;
    bed.decides(&mut s1, 4, 1).await;
    assert!(
        bed.shared.deciders.explain(1, gateway, &[4]).is_some(),
        "4th pick in slot 0 (queued after inline 3rd) must be retained at sample=2"
    );

    let threads: Vec<bool> = seen
        .lock()
        .iter()
        .map(|(name, _)| name.starts_with("decide-"))
        .collect();
    assert_eq!(threads, [true, false, false, true]);
}

#[tokio::test]
async fn lease_dependent_admission_offloads_to_model_decider_at_inline_threshold() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&seen);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("rec", move || {
            Box::new(RecordingPicker {
                name: "rec",
                seen: Arc::clone(&kept),
            })
        })
        .expect("picker registers");
    let mut doc: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"rec"}},"bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid spec");
    doc.generation = 2;
    let lines = serde_json::json!({
        "single": [{ "limit": 64, "metrics": [{ "name": "sent.requests", "multiplier": 1 }] }]
    });
    let spec = holding_with(doc, lines, catalog);

    let bed = bed_with((4, 16), None, []).await;
    bed.store.apply(spec).expect("admission gen 2");
    let gateway = told(NAME).gateway();
    let _seat = bed.welcomed(NAME, 1);

    let probe = frame(1, 1);
    let model = probe.facts.as_ref().expect("facts").model.clone();
    let owner = bed.shared.deciders.of(&model);
    let home = format!("decide-{owner}");
    let other_id = (2..=u8::MAX)
        .find(|&id| bed.shared.deciders.shard_of(gateway, &[id]) != owner)
        .expect("request id hashing to another shard");

    let mut s1 = bed.opened(NAME).await;
    let _s2 = bed.opened(NAME).await;
    let _s3 = bed.opened(NAME).await;
    let mut s4 = bed.opened(NAME).await;
    assert_eq!(bed.shared.streams.open_streams(), 4);

    s1.send(probe).await;
    let _ = s1.answer().await;
    s4.send(frame(other_id, u64::from(other_id))).await;
    let _ = s4.answer().await;

    let recorded = seen.lock().clone();
    assert_eq!(recorded.len(), 2, "{recorded:?}");
    assert!(
        recorded.iter().all(|(name, _)| name == &home),
        "lease-dependent admission must offload to model decider {home} even at >=4 streams: {recorded:?}"
    );
}

#[derive(Debug)]
struct IssuePausingPicker {
    decider_entered: Arc<Mutex<Option<std_mpsc::Sender<()>>>>,
    decider_release: Arc<Mutex<Option<std_mpsc::Receiver<()>>>>,
    inline_entered: Arc<Mutex<Option<std_mpsc::Sender<()>>>>,
    inline_release: Arc<Mutex<Option<std_mpsc::Receiver<()>>>>,
    expire_inline: Arc<AtomicBool>,
}

impl Lifecycle for IssuePausingPicker {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, _lease: &Lease, _decision: &Decision) {
        let on_decider = thread::current()
            .name()
            .is_some_and(|name| name.starts_with("decide-"));
        if on_decider {
            if let (Some(tx), Some(rx)) = (
                self.decider_entered.lock().take(),
                self.decider_release.lock().take(),
            ) {
                let _ = tx.send(());
                let _ = rx.recv();
            }
        } else {
            self.expire_inline.store(true, Ordering::SeqCst);
            if let (Some(tx), Some(rx)) = (
                self.inline_entered.lock().take(),
                self.inline_release.lock().take(),
            ) {
                let _ = tx.send(());
                let _ = rx.recv();
            }
        }
    }
}

impl Picker for IssuePausingPicker {
    fn name(&self) -> &'static str {
        "issue_pause"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

fn issue_pausing_spec(
    generation: u64,
    decider: (std_mpsc::Sender<()>, std_mpsc::Receiver<()>),
    inline: (std_mpsc::Sender<()>, std_mpsc::Receiver<()>),
    expire_inline: &Arc<AtomicBool>,
) -> AppliedSpec {
    let decider_entered = Arc::new(Mutex::new(Some(decider.0)));
    let decider_release = Arc::new(Mutex::new(Some(decider.1)));
    let inline_entered = Arc::new(Mutex::new(Some(inline.0)));
    let inline_release = Arc::new(Mutex::new(Some(inline.1)));
    let expire_inline = Arc::clone(expire_inline);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("issue_pause", move || {
            Box::new(IssuePausingPicker {
                decider_entered: Arc::clone(&decider_entered),
                decider_release: Arc::clone(&decider_release),
                inline_entered: Arc::clone(&inline_entered),
                inline_release: Arc::clone(&inline_release),
                expire_inline: Arc::clone(&expire_inline),
            })
        })
        .expect("picker registers");
    let mut document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"issue_pause"}},"bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid issue pausing spec");
    document.generation = generation;
    let digest = document.digest().expect("digest");
    AppliedSpec::validate_digested(&document, digest, &catalog, &[]).expect("validates")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queued_decider_rests_before_blocking_on_inline_slot_with_full_handover_ring() {
    let expire_inline = Arc::new(AtomicBool::new(false));
    let expire_clock = Arc::clone(&expire_inline);
    let bed = bed_over(
        |reads| {
            let mut reads = reads.clone();
            let base = (reads.clock)();
            reads.clock = Arc::new(move || {
                let on_decider = thread::current()
                    .name()
                    .is_some_and(|name| name.starts_with("decide-"));
                if !on_decider && expire_clock.load(Ordering::SeqCst) {
                    base + BUDGET + Duration::from_millis(1)
                } else {
                    base
                }
            });
            DecisionSlots::start(1, 16, &reads).expect("1 decider starts")
        },
        1,
        None,
        [],
    )
    .await;

    let (decider_entered_tx, decider_entered_rx) = std_mpsc::channel();
    let (decider_release_tx, decider_release_rx) = std_mpsc::channel();
    let (inline_entered_tx, inline_entered_rx) = std_mpsc::channel();
    let (inline_release_tx, inline_release_rx) = std_mpsc::channel();
    bed.store
        .apply(issue_pausing_spec(
            2,
            (decider_entered_tx, decider_release_rx),
            (inline_entered_tx, inline_release_rx),
            &expire_inline,
        ))
        .expect("issue pausing gen 2");

    bed.store.spend_ids(u32::MAX - TERM_MARK + 1);
    let (left_slot_tx, left_slot_rx) = std_mpsc::channel();
    let (allow_job2_tx, allow_job2_rx) = std_mpsc::channel();
    let allow_job2_rx = Mutex::new(allow_job2_rx);
    bed.shared.deciders.leave_through(move |_term| {
        let _ = left_slot_tx.send(());
        let _ = allow_job2_rx.lock().recv();
    });

    let gateway = told(NAME).gateway();
    let now = bed.now();
    let (ans1_tx, mut ans1_rx) = mpsc::channel(1);
    assert!(bed
        .shared
        .deciders
        .submit(Job {
            request: Checked::new(frame(1, 1)).expect("checked job 1"),
            gateway,
            received: now,
            answers: ans1_tx,
        })
        .is_none());
    spawn_blocking(move || decider_entered_rx.recv_timeout(PATIENCE))
        .await
        .expect("join")
        .expect("Job 1 paused in on_decision_issued");

    let (ans2_tx, mut ans2_rx) = mpsc::channel(1);
    assert!(bed
        .shared
        .deciders
        .submit(Job {
            request: Checked::new(frame(2, 2)).expect("checked job 2"),
            gateway,
            received: now,
            answers: ans2_tx,
        })
        .is_none());

    let filler_hand = Hand::new(gateway);
    for seq in 1..=MemoryStore::HANDOVER as u64 {
        bed.store.hand(
            &filler_hand,
            LeaseId((1 << 32) | seq),
            Said::Released(None, ReleaseReason::Abandoned),
        );
    }

    decider_release_tx.send(()).expect("resume Job 1");
    let ans1 = timeout(PATIENCE, ans1_rx.recv())
        .await
        .expect("Job 1 answer within patience")
        .expect("Job 1 answer present");
    let Decided::Decision {
        lease: Some(job1_lease),
        ..
    } = ans1
    else {
        panic!("Job 1 must decide cleanly");
    };
    assert_eq!(
        job1_lease.lease.id.0 & u64::from(u32::MAX),
        u64::from(TERM_MARK)
    );
    spawn_blocking(move || left_slot_rx.recv_timeout(PATIENCE))
        .await
        .expect("join")
        .expect("Job 1 dropped slot 0 while keeping at_work");

    let (inline_done_tx, inline_done_rx) = oneshot::channel();
    let inline_shared = Arc::clone(&bed.shared);
    let inline_thread = thread::Builder::new()
        .name("inline-worker".to_owned())
        .spawn(move || {
            let result = inline_shared.deciders.try_decide_inline(
                Checked::new(frame(3, 3)).expect("checked inline"),
                gateway,
                now,
            );
            let _ = inline_done_tx.send(result);
        })
        .expect("spawn inline worker");
    spawn_blocking(move || inline_entered_rx.recv_timeout(PATIENCE))
        .await
        .expect("join")
        .expect("inline thread holds slot 0 in on_decision_issued");

    allow_job2_tx.send(()).expect("let decide-0 dequeue Job 2");
    inline_release_tx
        .send(())
        .expect("let inline thread hit expired-budget rollback");

    let inline_out = timeout(PATIENCE, inline_done_rx)
        .await
        .expect("inline rollback must not deadlock on full handover ring")
        .expect("inline worker sent result")
        .expect("inline request ran inline rather than bouncing");
    let inline_frame = match inline_out {
        Decided::Frame(frame) => frame,
        Decided::Decision { .. } => panic!("post-issue expired budget must roll back to Busy"),
    };
    assert_eq!(busy(&inline_frame), Reason::BudgetGoneOnArrival);
    inline_thread.join().expect("inline worker exited cleanly");

    let ans2 = timeout(PATIENCE, ans2_rx.recv())
        .await
        .expect("Job 2 must complete promptly without deadlocking on slot 0")
        .expect("Job 2 answer present");
    let Decided::Decision {
        lease: Some(job2_lease),
        ..
    } = ans2
    else {
        panic!("Job 2 must decide cleanly");
    };
    assert_eq!(bed.count(DecideCounter::BudgetOutlasted), 1);
    bed.store.hand_back(filler_hand);
    assert_eq!(bed.store.live(gateway), 2);
    assert!(bed.store.get(gateway, job1_lease.lease.id).is_some());
    assert!(bed.store.get(gateway, job2_lease.lease.id).is_some());
}
