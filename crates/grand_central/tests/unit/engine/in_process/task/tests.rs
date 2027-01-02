use std::{
    cell::RefCell,
    collections::HashMap,
    future::Future,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::Worker,
    load::state::{one_rank_load, LoadReceiver, LoadSnapshot, TestFeed},
    test_support::ready_worker,
    worker::WorkerLoadResponse,
};
use tokio::{
    task::{yield_now, JoinHandle},
    time::{advance, sleep},
};

use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision_engine::{Decides, DecisionEngine, Request, RequestMaker},
        in_process::{
            lists::PublishedList,
            membership::tests::{handed, id, in_id_order, registry, told},
            single::tests::hearing,
            InProcess, LendsLists, WorkerLists,
        },
        view::{Constraints, Identity, RequestFacts, WorkerId},
        PlaceRequest,
    },
    load::SignalCells,
    store::GatewayId,
    tracking::{
        lease::{Outcome, Side, TransportClass},
        DecisionGuard,
    },
};

mod publication_order;

pub(in crate::engine::in_process) const MODEL: &str = "model-a";

thread_local! {
    /// Runs once in `Loads::keep`, right before it borrows the feed's report.
    static AT_THE_BORROW: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

pub(super) fn run_at_the_borrow() {
    if let Some(step) = AT_THE_BORROW.with(RefCell::take) {
        step();
    }
}

fn at_the_borrow(step: impl FnOnce() + 'static) {
    AT_THE_BORROW.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

fn preset(name: &str) -> Arc<InProcess> {
    Arc::new(InProcess::new(stock(name, 1)))
}

pub(in crate::engine::in_process) fn stock(name: &str, number: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = number;
    AppliedSpec::validate(&document).expect("the document validates")
}

pub(in crate::engine::in_process) fn url(at: usize) -> String {
    format!("http://worker-{at}:8000")
}

fn pool(workers: usize) -> Arc<[Arc<dyn Worker>]> {
    (0..workers)
        .map(|at| ready_worker(&url(at), MODEL))
        .collect()
}

pub(in crate::engine::in_process) fn reports(
    workers: usize,
    short: usize,
) -> HashMap<String, WorkerLoadResponse> {
    (0..workers)
        .map(|at| {
            let queued = if at == short { 0 } else { 90_000 };
            (url(at), one_rank_load(queued, 0.1, 1_000.0))
        })
        .collect()
}

pub(in crate::engine::in_process) fn monitor(
    reports: &HashMap<String, WorkerLoadResponse>,
) -> (TestFeed, LoadReceiver) {
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    feed.publish(reports);
    let mut channel = channel.expect("the feed's channel");
    // As if subscribed after the publication: the task must read it when it takes the channel.
    channel.mark_unchanged();
    (feed, channel)
}

pub(in crate::engine::in_process) fn publish_reports(
    engine: &InProcess,
    reports: &HashMap<String, WorkerLoadResponse>,
) {
    let (_feed, mut channel) = monitor(reports);
    take_load_receiver(engine, &mut channel);
}

pub(in crate::engine::in_process) fn publish_reports_with_workers(
    engine: &InProcess,
    workers: &[Arc<dyn Worker>],
    reports: &HashMap<String, WorkerLoadResponse>,
) {
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    feed.publish_with_workers(workers, reports);
    let mut channel = channel.expect("the feed's channel");
    take_load_receiver(engine, &mut channel);
}

pub(in crate::engine::in_process) fn take_load_receiver(
    engine: &InProcess,
    channel: &mut LoadReceiver,
) {
    let feed_gen = engine.loads.feed.lock().1;
    engine.keep_loads(
        &mut None,
        &mut SignalCells::default(),
        feed_gen,
        Some(channel),
    );
}

pub(in crate::engine::in_process) struct Asks<'a> {
    pub(in crate::engine::in_process) request: Request<'a>,
    members: &'a PublishedList,
    loads: Option<Arc<LoadSnapshot>>,
}

impl RequestMaker for Asks<'_> {
    fn model(&self) -> &str {
        self.request.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.request
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.loads.as_ref()
    }
}

impl LendsLists for Asks<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Single(self.members.lent())
    }
}

pub(in crate::engine::in_process) fn asks(
    seed: u64,
    members: &PublishedList,
    loads: Option<Arc<LoadSnapshot>>,
) -> Asks<'_> {
    let facts = RequestFacts {
        model: MODEL,
        seed,
        ..RequestFacts::default()
    };
    Asks {
        request: Request {
            id: b"request",
            facts,
            constraints: Constraints::default(),
        },
        members,
        loads,
    }
}

pub(in crate::engine::in_process) fn picked(engine: &InProcess, asks: &Asks<'_>) -> u32 {
    let decided = engine.decide_under(GatewayId::LOCAL, asks, Instant::now());
    let whole = decided.expect("an answer").whole();
    let decision = whole.expect("a whole decision").0.decision;
    let pick = decision.pick().expect("a pick");
    pick.targets.first().expect("a target").position
}

pub(in crate::engine::in_process) async fn settle() {
    sleep(Duration::from_millis(1)).await;
}

pub(in crate::engine::in_process) async fn spawned(
    task: impl Future<Output = ()> + Send + 'static,
) -> JoinHandle<()> {
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(task);
    settle().await;
    task
}

pub(in crate::engine::in_process) async fn running(engine: &Arc<InProcess>) -> JoinHandle<()> {
    let engine = Arc::clone(engine);
    spawned(async move { engine.run().await }).await
}

/// Between millisecond boundaries, even an immediately due tick waits on the timer.
async fn polled_once(engine: &Arc<InProcess>) -> (JoinHandle<()>, Arc<AtomicU64>) {
    advance(Duration::from_micros(500)).await;
    let runs = Arc::new(AtomicU64::new(0));
    let (step, counted) = (Arc::clone(engine), Arc::clone(&runs));
    let count = move |_: Instant| {
        counted.fetch_add(1, Ordering::Relaxed);
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(async move { step.run_with(count).await });
    yield_now().await;
    (task, runs)
}

#[tokio::test(start_paused = true)]
async fn the_task_tells_the_workers_that_stand_at_its_first_poll() {
    let (engine, heard) = hearing(false);
    let engine = Arc::new(engine);
    let registry = registry(2);
    engine.set_registry(handed(&registry));
    let (task, runs) = polled_once(&engine).await;
    assert_eq!(runs.load(Ordering::Relaxed), 1, "the first upkeep");
    let stand = vec![("joined", id(0)), ("joined", id(1))];
    assert_eq!(in_id_order(told(&heard)), in_id_order(stand));
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn the_task_takes_the_load_channel_at_its_first_poll() {
    let engine = preset("least_load");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (_feed, channel) = monitor(&reports(4, 2));
    engine.set_loads(channel);
    let (task, runs) = polled_once(&engine).await;
    assert_eq!(runs.load(Ordering::Relaxed), 1, "the first upkeep");
    for seed in 0..32 {
        let place = picked(&engine, &asks(seed, &members, None));
        assert_eq!(place, 2, "seed {seed}: the shortest queue handed");
    }
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn the_task_keeps_the_newest_snapshot_for_a_request_that_gives_none() {
    let engine = preset("least_load");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&reports(4, 2));
    engine.set_loads(channel);
    let mut unread = [0_u32; 4];
    for seed in 0..64 {
        unread[picked(&engine, &asks(seed, &members, None)) as usize] += 1;
    }
    assert!(unread.iter().all(|&picks| picks > 0), "{unread:?}");

    let task = running(&engine).await;
    for seed in 0..32 {
        let place = picked(&engine, &asks(seed, &members, None));
        assert_eq!(place, 2, "seed {seed}: the shortest queue published");
    }
    feed.publish(&reports(4, 0));
    settle().await;
    for seed in 0..32 {
        let place = picked(&engine, &asks(seed, &members, None));
        assert_eq!(place, 0, "seed {seed}: the shortest queue published last");
    }
    drop(feed);
    sleep(Duration::from_secs(3)).await;
    for seed in 0..32 {
        let place = picked(&engine, &asks(seed, &members, None));
        assert_eq!(place, 0, "seed {seed}: the monitor's last snapshot stands");
    }
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn the_task_finds_a_channel_handed_after_its_start() {
    let engine = preset("least_load");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let task = running(&engine).await;
    let (_feed, channel) = monitor(&reports(4, 2));
    engine.set_loads(channel);
    sleep(Duration::from_secs(1)).await;
    for seed in 0..32 {
        let place = picked(&engine, &asks(seed, &members, None));
        assert_eq!(place, 2, "seed {seed}: the shortest queue published");
    }
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_later_hand_over_replaces_the_channel() {
    let engine = preset("least_load");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (first, channel) = monitor(&reports(4, 2));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(picked(&engine, &asks(7, &members, None)), 2);
    let (_second, channel) = monitor(&reports(4, 3));
    engine.set_loads(channel);
    sleep(Duration::from_secs(1)).await;
    for seed in 0..32 {
        let place = picked(&engine, &asks(seed, &members, None));
        assert_eq!(place, 3, "seed {seed}: the channel handed last");
    }
    first.publish(&reports(4, 0));
    settle().await;
    let place = picked(&engine, &asks(7, &members, None));
    assert_eq!(place, 3, "the first monitor is heard no more");
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_requests_own_snapshot_is_read_ahead_of_the_engines() {
    let engine = preset("least_load");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (_feed, channel) = monitor(&reports(4, 2));
    engine.set_loads(channel);
    let task = running(&engine).await;
    let given = LoadSnapshot::from_loads_for_test(reports(4, 1).into_iter().collect());
    for seed in 0..32 {
        let own = picked(&engine, &asks(seed, &members, Some(Arc::clone(&given))));
        assert_eq!(own, 1, "seed {seed}: the request's snapshot");
        let kept = picked(&engine, &asks(seed, &members, None));
        assert_eq!(kept, 2, "seed {seed}: the engine's");
    }
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn an_engine_whose_document_reads_no_report_reads_no_snapshot() {
    let engine = preset("random");
    let list = pool(32);
    let members = PublishedList::new(Arc::clone(&list));
    let (_feed, channel) = monitor(&reports(32, 2));
    let newest = Arc::clone(&channel.borrow());
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert!(engine.loads.feed.lock().2.is_some(), "the channel is kept");
    let kept = engine.loads.newest.load_full();
    let kept = kept.expect("and its newest snapshot");
    assert!(Arc::ptr_eq(&kept.1, &newest), "the one its host published");
    for seed in 0..256 {
        let _ = picked(&engine, &asks(seed, &members, None));
    }
    let converted = engine.conversions(members.lent());
    assert_eq!(converted, 0, "no report was looked up");
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_channel_handed_once_serves_each_document_put_in_force_later() {
    let engine = preset("random");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&reports(4, 2));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert!(engine.loads.newest().is_some(), "kept under the first");

    feed.publish(&reports(4, 3));
    settle().await;

    // Do not yield until after the first picks. They must use the last snapshot the task kept.
    feed.publish(&reports(4, 1));
    let applied = engine.apply(stock("least_load", 2));
    applied.expect("a number above the standing one");
    for seed in 0..32 {
        let place = picked(&engine, &asks(seed, &members, None));
        assert_eq!(place, 3, "seed {seed}: the snapshot the task kept last");
    }
    settle().await;
    for seed in 0..32 {
        let place = picked(&engine, &asks(seed, &members, None));
        assert_eq!(place, 1, "seed {seed}: the next one, behind its telling");
    }

    let applied = engine.apply(stock("random", 3));
    applied.expect("a number above the standing one");
    sleep(Duration::from_secs(1)).await;
    assert!(engine.loads.newest().is_some(), "kept under the third");
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn an_engine_with_no_task_reads_no_report_behind_a_document_that_reads_them() {
    let engine = preset("random");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (_feed, channel) = monitor(&reports(4, 2));
    engine.set_loads(channel);

    let applied = engine.apply(stock("least_load", 2));
    applied.expect("a number above the standing one");
    assert!(engine.loads.newest().is_none(), "no snapshot is kept");
    let mut unread = [0_u32; 4];
    for seed in 0..64 {
        unread[picked(&engine, &asks(seed, &members, None)) as usize] += 1;
    }
    assert!(unread.iter().all(|&picks| picks > 0), "{unread:?}");
}

fn by_signals_alone() -> Arc<InProcess> {
    let document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "signals":{"kv_tokens_capacity":{"unit":"tokens"},
                       "kv_tokens_used":{"unit":"tokens"}},
            "profiles":{"p":{"filter":["healthy",{"has-room":{
                "used":{"signal.kv_tokens_used":1},
                "capacity_per_worker":"signal.kv_tokens_capacity"}}],"pick":"random"}}}"#,
    )
    .expect("a well-formed document");
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let needs = spec.needs();
    assert!(needs.signal_cells && !needs.loads, "signals and no report");
    Arc::new(InProcess::new(spec))
}

fn rooms(workers: usize, roomy: usize) -> HashMap<String, WorkerLoadResponse> {
    (0..workers)
        .map(|at| {
            let mut report = one_rank_load(0, 0.1, 1_000.0);
            for rank in &mut report.loads {
                rank.num_used_tokens = if at == roomy { 100 } else { 2_000 };
                rank.max_total_num_tokens = 1_000;
            }
            (url(at), report)
        })
        .collect()
}

#[tokio::test(start_paused = true)]
async fn an_engine_whose_document_reads_a_signal_keeps_the_channel() {
    let engine = by_signals_alone();
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&rooms(4, 2));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert!(engine.loads.newest().is_some(), "the channel is kept");
    for seed in 0..32 {
        let place = picked(&engine, &asks(seed, &members, None));
        assert_eq!(place, 2, "seed {seed}: the one worker with room");
    }
    feed.publish(&rooms(4, 0));
    settle().await;
    let given = LoadSnapshot::from_loads_for_test(rooms(4, 1).into_iter().collect());
    for seed in 0..32 {
        let kept = picked(&engine, &asks(seed, &members, None));
        assert_eq!(kept, 0, "seed {seed}: the one with room published last");
        let own = picked(&engine, &asks(seed, &members, Some(Arc::clone(&given))));
        assert_eq!(own, 1, "seed {seed}: the request's snapshot");
    }
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_request_placed_with_one_call_reads_the_signals_the_task_keeps() {
    let engine: &'static Arc<InProcess> = Box::leak(Box::new(by_signals_alone()));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&rooms(4, 2));
    engine.set_loads(channel);
    let task = running(engine).await;
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    for turn in 0..32 {
        let placement = engine.place(&request).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &list[2]), "turn {turn}");
    }
    feed.publish(&rooms(4, 0));
    settle().await;
    for turn in 0..32 {
        let placement = engine.place(&request).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &list[0]), "turn {turn}");
    }
    task.abort();
}

fn served(worker: WorkerId) -> Outcome {
    Outcome {
        side: Side::Single,
        served: worker,
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    }
}

#[tokio::test(start_paused = true)]
async fn the_task_runs_the_upkeep_with_no_call_of_its_host() {
    let engine = preset("manual");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let task = running(&engine).await;
    let mut keyed = asks(51, &members, None);
    keyed.request.facts.session_key = Identity::hashed(51);
    let now = Instant::now();
    let mut first = DecisionGuard::decide_under(engine.as_ref(), GatewayId::LOCAL, &keyed, now)
        .expect("a decision");
    let pinned = first.take(0).expect("the first target");
    first.dispatched(now);
    first.completed(&served(pinned.id), now);
    drop(first);
    let sessions = engine.standing_spec().engine().sessions();
    assert_eq!(sessions.len(), 1);
    sleep(Duration::from_secs(14_000)).await;
    assert_eq!(sessions.len(), 1, "inside the idle time");
    sleep(Duration::from_secs(600)).await;
    assert_eq!(sessions.len(), 0, "past its end");
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_panic_in_the_upkeep_is_counted_and_the_task_goes_on() {
    let engine = preset("least_load");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&reports(4, 2));
    engine.set_loads(channel);
    let step = Arc::clone(&engine);
    let task = spawned(async move { step.run_with(|_| panic!("the upkeep's step")).await }).await;
    assert_eq!(engine.upkeep_faults(), 1, "the first run");
    sleep(Duration::from_secs(3)).await;
    assert_eq!(engine.upkeep_faults(), 4, "one run a second");
    feed.publish(&reports(4, 0));
    settle().await;
    for seed in 0..32 {
        let place = picked(&engine, &asks(seed, &members, None));
        assert_eq!(place, 0, "seed {seed}: the shortest queue published last");
    }
    assert_eq!(engine.upkeep_faults(), 4, "one run a second and no more");
    assert_eq!(engine.faults(), 0, "no decision panicked");
    task.abort();
}

#[cfg(debug_assertions)]
#[test]
fn a_panic_in_a_hosts_upkeep_is_counted_and_the_call_returns() {
    use std::{hint::black_box, panic::catch_unwind};

    // Profiles or compiler flags can disable overflow checks even with debug assertions.
    let sum = catch_unwind(|| black_box(u64::MAX) + black_box(1));
    assert!(
        sum.is_err(),
        "this build checks no sum, and the case stands on one"
    );
    let engine = preset("least_load");
    let now = Instant::now();
    engine.upkeep(now);
    assert_eq!(engine.upkeep_faults(), 0, "a sweep with no fault");
    // This relies on the sweep overflowing when it adds two evicted records' counts.
    // If that sum is fixed, inject a panic into `held` and check `upkeep` by inspection.
    engine.affinity().lone_records_past_the_bound();
    engine.upkeep(now);
    assert_eq!(
        engine.upkeep_faults(),
        1,
        "held and counted: the sweep's sum of two counts overflows, and this build checks a sum"
    );
    engine.upkeep(now);
    assert_eq!(engine.upkeep_faults(), 1, "the fault was one call's");
    assert_eq!(engine.faults(), 0, "no decision panicked");
}

#[test]
fn a_panic_under_the_tasks_catch_is_counted_and_its_caller_goes_on() {
    let engine = preset("least_load");
    let (loads, now) = (Arc::new(LoadSnapshot::default()), Instant::now());
    engine.reported(&loads, now);
    assert_eq!(engine.upkeep_faults(), 0, "a read with no fault");
    let answered: Option<()> = engine.held(|| panic!("a step of the case's own"));
    assert!(answered.is_none(), "the step answered nothing");
    assert_eq!(engine.upkeep_faults(), 1, "held and counted");
    engine.reported(&loads, now);
    assert_eq!(engine.upkeep_faults(), 1, "the fault was one step's");
    assert_eq!(engine.faults(), 0, "no decision panicked");
}

#[tokio::test(start_paused = true)]
async fn the_upkeep_runs_once_for_the_seconds_a_stall_missed() {
    let engine = preset("least_load");
    let (runs, dated) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let start = tokio::time::Instant::now().into_std();
    let (step, counted, last) = (Arc::clone(&engine), Arc::clone(&runs), Arc::clone(&dated));
    let count = move |now: Instant| {
        counted.fetch_add(1, Ordering::Relaxed);
        let since = now.saturating_duration_since(start);
        last.store(since.as_secs(), Ordering::Relaxed);
    };
    let task = spawned(async move { step.run_with(count).await }).await;
    assert_eq!(runs.load(Ordering::Relaxed), 1, "the first run");
    advance(Duration::from_secs(10)).await;
    settle().await;
    assert_eq!(runs.load(Ordering::Relaxed), 2, "one run for ten seconds");
    assert_eq!(dated.load(Ordering::Relaxed), 10, "dated behind them");
    sleep(Duration::from_secs(1)).await;
    assert_eq!(runs.load(Ordering::Relaxed), 3, "and one a second later");
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn the_task_outlives_its_monitor_and_reads_the_next_one() {
    let engine = preset("least_load");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (first, channel) = monitor(&reports(4, 2));
    engine.set_loads(channel);
    let runs = Arc::new(AtomicU64::new(0));
    let (step, counted) = (Arc::clone(&engine), Arc::clone(&runs));
    let count = move |_: Instant| {
        counted.fetch_add(1, Ordering::Relaxed);
    };
    let task = spawned(async move { step.run_with(count).await }).await;
    assert_eq!(picked(&engine, &asks(7, &members, None)), 2);
    drop(first);
    settle().await;
    let before = runs.load(Ordering::Relaxed);
    sleep(Duration::from_secs(3)).await;
    let behind = runs.load(Ordering::Relaxed);
    assert_eq!(behind, before + 3, "the upkeep runs on behind the monitor");
    let (_second, channel) = monitor(&reports(4, 3));
    engine.set_loads(channel);
    sleep(Duration::from_secs(1)).await;
    for seed in 0..32 {
        let place = picked(&engine, &asks(seed, &members, None));
        assert_eq!(place, 3, "seed {seed}: the monitor built afterwards");
    }
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn newest_if_returns_none_before_first_publication_and_when_unread() {
    let engine = preset("power_of_two");
    assert!(engine.loads.newest_if(true).is_none());
    assert!(engine.loads.newest_if(false).is_none());
    let (_feed, channel) = monitor(&reports(2, 0));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert!(engine.loads.newest_if(false).is_none());
    assert!(engine.loads.newest_if(true).is_some());
    task.abort();
}

#[test]
fn newest_if_sees_first_publication_once_newest_does() {
    let (_feed, mut channel) = monitor(&reports(2, 0));
    let slots: Vec<super::Loads> = (0..50_000).map(|_| super::Loads::default()).collect();
    let current = AtomicUsize::new(0);
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Acquire) {
                let loads = &slots[current.load(Ordering::Acquire)];
                if loads.newest().is_some() {
                    assert!(
                        loads.newest_if(true).is_some_and(|guard| guard.is_some()),
                        "newest() exposed the first snapshot while newest_if(true) still returned None"
                    );
                }
            }
        });
        for (i, loads) in slots.iter().enumerate() {
            current.store(i, Ordering::Release);
            loads.keep(0, Some(&mut channel), |_| {});
        }
        done.store(true, Ordering::Release);
    });
}

#[test]
fn keep_publishes_newest_before_seen_published() {
    use smg_worker::load::state::published_loads;

    struct ExitGuard<'a>(&'a AtomicBool);
    impl Drop for ExitGuard<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    const SLOTS: usize = 2_000;
    const STEP_TIMEOUT: Duration = Duration::from_secs(5);
    let (feed, mut channel) = monitor(&reports(2, 0));
    let slots: Vec<super::Loads> = (0..SLOTS)
        .map(|_| {
            let loads = super::Loads::default();
            loads.hand_over(channel.clone());
            loads.keep(1, Some(&mut channel), |_| {});
            loads
        })
        .collect();
    feed.publish(&reports(2, 1));
    let target_pub = published_loads();
    let ready = AtomicUsize::new(0);
    let reader_exited = AtomicBool::new(false);
    let observations = AtomicUsize::new(0);
    thread::scope(|scope| {
        scope.spawn(|| {
            let _guard = ExitGuard(&reader_exited);
            for (i, loads) in slots.iter().enumerate() {
                ready.store(i + 1, Ordering::Release);
                let deadline = Instant::now() + STEP_TIMEOUT;
                let mut spins = 0u32;
                loop {
                    let seen = loads.seen_published();
                    if seen >= target_pub && seen != super::UNSEEN {
                        observations.fetch_add(1, Ordering::Relaxed);
                        let kept = loads.newest();
                        let waiting = kept
                            .as_deref()
                            .and_then(|k| k.1.report(&url(1)))
                            .map(|(r, _)| r.total_waiting_uncached_tokens());
                        assert_eq!(
                            waiting,
                            Some(0),
                            "seen_published advanced before newest published the new snapshot"
                        );
                        break;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "timed out waiting for slot {i} seen_published acknowledgment"
                    );
                    spins = spins.wrapping_add(1);
                    if spins.is_multiple_of(1024) {
                        thread::yield_now();
                    } else {
                        std::hint::spin_loop();
                    }
                }
            }
        });
        for (i, loads) in slots.iter().enumerate() {
            let deadline = Instant::now() + STEP_TIMEOUT;
            let mut spins = 0u32;
            while ready.load(Ordering::Acquire) <= i {
                if reader_exited.load(Ordering::Acquire) {
                    return;
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for reader on slot {i}"
                );
                spins = spins.wrapping_add(1);
                if spins.is_multiple_of(1024) {
                    thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
            loads.keep(1, Some(&mut channel), |_| {});
        }
    });
    assert_eq!(
        observations.load(Ordering::Relaxed),
        SLOTS,
        "reader must observe every slot's seen_published update"
    );
}

#[test]
fn a_feed_replaced_right_before_the_borrow_is_not_told() {
    let (feed1, mut rx1) = monitor(&reports(2, 0));
    let (_feed2, rx2) = monitor(&reports(2, 1));
    let loads = Arc::new(super::Loads::default());
    loads.hand_over(rx1.clone());
    loads.keep(1, Some(&mut rx1), |_| {});
    let kept = loads.kept().expect("the first feed's report is kept");

    // Right before the borrow the feed is replaced, and the retired feed publishes once more.
    let replaced = Arc::clone(&loads);
    at_the_borrow(move || {
        replaced.hand_over(rx2);
        feed1.publish(&reports(2, 1));
    });
    let mut told = false;
    loads.keep(1, Some(&mut rx1), |_| told = true);
    assert!(!told, "a feed replaced before the borrow is not told");
    assert!(
        Arc::ptr_eq(&loads.kept().expect("a kept report"), &kept),
        "the kept report stays the one of the first keep"
    );
    assert_eq!(loads.seen_published(), super::UNSEEN);
}

#[test]
fn hand_over_invalidates_seen_published_and_blocks_stale_keep() {
    let (feed1, mut rx1) = monitor(&reports(2, 0));
    let (_feed2, mut rx2) = monitor(&reports(2, 1));
    let (_feed3, rx3) = monitor(&reports(2, 0));
    let loads = super::Loads::default();
    loads.hand_over(rx1.clone());
    assert_eq!(
        loads.seen_published(),
        super::UNSEEN,
        "hand_over must invalidate seen_published"
    );
    loads.keep(1, Some(&mut rx1), |_| {});
    let seen_after_first = loads.seen_published();
    assert_ne!(seen_after_first, super::UNSEEN);
    assert_ne!(seen_after_first, 0);

    loads.hand_over(rx2.clone());
    assert_eq!(
        loads.seen_published(),
        super::UNSEEN,
        "second hand_over must reset seen_published to UNSEEN"
    );

    // Stale keep from feed_gen 1 must neither run tell nor clobber newest/seen_published, also
    // when the retired feed has published since the hand-over.
    feed1.publish(&reports(2, 1));
    let mut stale_told = false;
    loads.keep(1, Some(&mut rx1), |_| stale_told = true);
    assert!(
        !stale_told,
        "stale feed_gen keep must not run its tell callback"
    );
    assert!(
        !rx1.has_changed().expect("the retired feed is alive"),
        "a stale keep must borrow the retired feed before its generation check"
    );
    assert_eq!(
        loads.seen_published(),
        super::UNSEEN,
        "stale feed_gen keep must not acknowledge seen_published"
    );

    // Spec reload (handed_again) bumps step token without bumping feed_gen.
    loads.handed_again();
    loads.keep(2, Some(&mut rx2), |_| {});
    assert_ne!(
        loads.seen_published(),
        super::UNSEEN,
        "current feed_gen keep must commit after handed_again"
    );
    let waiting = loads
        .newest()
        .as_deref()
        .and_then(|k| k.1.report(&url(1)))
        .map(|(r, _)| r.total_waiting_uncached_tokens());
    assert_eq!(waiting, Some(0), "newest must hold second feed's snapshot");

    // Concurrent hand_over during tell must still be rejected by the final feed_gen check.
    loads.keep(2, Some(&mut rx2), |_| {
        loads.hand_over(rx3.clone());
    });
    assert_eq!(
        loads.seen_published(),
        super::UNSEEN,
        "concurrent hand_over during tell must prevent keep from committing"
    );

    #[cfg(feature = "controller")]
    {
        let mut rx3 = rx3;
        loads.clear_kept();
        assert_eq!(loads.seen_published(), super::UNSEEN);
        let mut cleared_told = false;
        loads.keep(3, Some(&mut rx3), |_| cleared_told = true);
        assert!(
            !cleared_told,
            "keep from cleared feed_gen must not run its tell callback"
        );
        assert_eq!(
            loads.seen_published(),
            super::UNSEEN,
            "keep from cleared feed_gen must be ignored"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn in_process_concurrent_deciders_on_fresh_snapshot_pay_zero_on_path_conversions() {
    use std::sync::Barrier;

    use crate::engine::records::ON_PATH_WORK;

    let engine = preset("least_load");
    let list = pool(16);
    let members = Arc::new(PublishedList::new(Arc::clone(&list)));
    let (feed, channel) = monitor(&reports(16, 3));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(picked(&engine, &asks(1, &members, None)), 3);

    feed.publish(&reports(16, 11));
    settle().await;
    let kept = engine.loads.kept().expect("new snapshot kept");
    assert_eq!(
        kept.report(&url(11))
            .map(|(r, _)| r.total_waiting_uncached_tokens()),
        Some(0)
    );

    let barrier = Arc::new(Barrier::new(4));
    let on_path = Arc::new(AtomicUsize::new(0));
    let fallbacks = Arc::new(AtomicUsize::new(0));
    thread::scope(|scope| {
        for caller in 0..4u64 {
            let (engine, members, barrier, on_path, fallbacks) = (
                Arc::clone(&engine),
                Arc::clone(&members),
                Arc::clone(&barrier),
                Arc::clone(&on_path),
                Arc::clone(&fallbacks),
            );
            scope.spawn(move || {
                let _ = ON_PATH_WORK.replace((0, 0));
                barrier.wait();
                for turn in 0..8u64 {
                    assert_eq!(
                        picked(&engine, &asks(caller * 16 + turn, &members, None)),
                        11
                    );
                }
                let (c, f) = ON_PATH_WORK.replace((0, 0));
                on_path.fetch_add(c, Ordering::Relaxed);
                fallbacks.fetch_add(f, Ordering::Relaxed);
            });
        }
    });
    assert_eq!(
        (
            on_path.load(Ordering::Relaxed),
            fallbacks.load(Ordering::Relaxed)
        ),
        (0, 0),
        "concurrent deciders on a fresh kept LoadSnapshot must pay zero on-path conversions"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_panicking_worker_during_preconvert_is_isolated_and_counted_as_upkeep_fault() {
    use std::sync::atomic::AtomicU8;

    use smg_worker::test_support::{panicking_reads, PANIC_URL};

    use crate::engine::records::ON_PATH_WORK;

    let engine = preset("least_load");
    let mask = Arc::new(AtomicU8::new(0));
    let bad_list: Arc<[Arc<dyn Worker>]> = vec![panicking_reads(
        ready_worker("http://panic-worker:8000", MODEL),
        Arc::clone(&mask),
    )]
    .into();
    let good_list = pool(4);
    let bad_members = PublishedList::new(Arc::clone(&bad_list));
    let good_members = PublishedList::new(Arc::clone(&good_list));

    let (feed, channel) = monitor(&reports(4, 1));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert_eq!(picked(&engine, &asks(1, &bad_members, None)), 0);
    assert_eq!(picked(&engine, &asks(1, &good_members, None)), 1);

    mask.store(PANIC_URL, Ordering::Release);
    let before_faults = engine.upkeep_faults();
    feed.publish(&reports(4, 3));
    settle().await;
    assert!(
        engine.upkeep_faults() > before_faults,
        "preconvert panic must be isolated and counted as an upkeep fault"
    );
    assert!(
        !task.is_finished(),
        "upkeep task must survive preconvert panic"
    );

    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(picked(&engine, &asks(2, &good_members, None)), 3);
    assert_eq!(
        ON_PATH_WORK.replace((0, 0)),
        (0, 0),
        "healthy list must still be pre-converted after sibling list panicked"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn preconvert_loads_covers_named_override_documents_and_drops_retired_outside_tracked_lock() {
    use crate::{engine::records::ON_PATH_WORK, stages::StageRegistry};

    let doc_json = |gen_num: u64| {
        format!(
            r#"{{
                "apiVersion": "smg.policy/v1",
                "generation": {gen_num},
                "profiles": {{
                    "rr": {{ "filter": ["healthy"], "pick": "round-robin" }},
                    "ll": {{ "filter": ["healthy"], "score": ["least-load"], "pick": "best" }}
                }},
                "bindings": [
                    {{ "profile": "rr", "override": "allowed" }}
                ]
            }}"#
        )
    };
    let catalog = StageRegistry::builtin().naming_profiles();
    let spec1 = AppliedSpec::validate_in(
        &serde_json::from_str::<PolicySpec>(&doc_json(1)).expect("valid named override spec"),
        &catalog,
        &[],
    )
    .expect("spec validates");
    let engine = Arc::new(InProcess::new(spec1));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&reports(8, 2));
    engine.set_loads(channel);
    let task = running(&engine).await;

    let pick_ll = |seed: u64, m: &PublishedList| {
        let doc = engine.in_force();
        let named = doc
            .named(0, b"ll")
            .expect("named")
            .expect("named entry")
            .0
            .expect("named doc");
        assert!(named.applied > doc.applied);
        let req = asks(seed, m, None);
        let mut whole = None;
        let _ = engine
            .under(named)
            .decide_into(&req, None, || None, Instant::now, &mut whole)
            .expect("named override decides");
        let (outcome, _) = whole.expect("whole decision");
        outcome
            .decision
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("target")
            .position
    };
    assert_eq!(pick_ll(1, &members), 2);

    feed.publish(&reports(8, 5));
    settle().await;
    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(pick_ll(2, &members), 5);
    assert_eq!(
        ON_PATH_WORK.replace((0, 0)),
        (0, 0),
        "named override sub-documents must be pre-converted off-path"
    );

    // Reloading retires prior Made entries; `collect_tracked` returns retired Arcs so their
    // final Drop always runs strictly outside `InProcess::tracked.lock()`.
    let spec2 = AppliedSpec::validate_in(
        &serde_json::from_str::<PolicySpec>(&doc_json(2)).expect("valid gen 2 spec"),
        &catalog,
        &[],
    )
    .expect("spec 2 validates");
    engine.apply(spec2).expect("apply gen 2");
    let doc2 = engine.in_force();
    let (app, [live, retired], _) = engine.collect_tracked(0, None);
    assert_eq!(app, Some(doc2.applied));
    assert!(engine.tracked.try_lock().is_some());
    assert!(
        live.is_empty(),
        "gen 1 named override must be retired after gen 2 apply"
    );
    assert_eq!(
        retired.len(),
        1,
        "retired Made must be returned for drop outside tracked lock"
    );
    assert!(
        engine.tracked.lock().0.is_empty(),
        "retired entry must be pruned"
    );
    drop(members);
    assert_eq!(
        Arc::strong_count(&retired[0]),
        1,
        "caller owns the sole remaining strong ref so dropping retired runs final Drop unlocked"
    );
    drop(retired);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn cold_round_robin_request_in_mixed_profile_spec_performs_zero_load_conversions() {
    use smg_worker::runtime::PoolRoutingSummary;

    use crate::engine::records::ON_PATH_WORK;

    let raw = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "ll": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" },
            "rr": { "filter": ["healthy"], "pick": "round-robin" },
            "p2": { "filter": ["healthy"], "score": ["least-load"], "pick": "power-of-two" }
        },
        "bindings": [
            { "match": { "model": "model-ll" }, "profile": "ll" },
            { "match": { "model": "model-rr" }, "profile": "rr" },
            { "match": { "model": "model-p2" }, "profile": "p2" }
        ]
    }"#;
    let doc: PolicySpec = serde_json::from_str(raw).expect("valid mixed spec");
    let spec = AppliedSpec::validate(&doc).expect("spec validates");
    let engine = Arc::new(InProcess::new(spec));

    let (_feed, channel) = monitor(&reports(64, 2));
    engine.set_loads(channel);
    let task = running(&engine).await;
    assert!(engine.loads.kept().is_some());

    let rr_list: Arc<[Arc<dyn Worker>]> = (0..64)
        .map(|at| ready_worker(&url(at), "model-rr"))
        .collect();
    let p2_list: Arc<[Arc<dyn Worker>]> = (0..64)
        .map(|at| ready_worker(&url(at), "model-p2"))
        .collect();
    let rr_summary = PoolRoutingSummary::from_workers(&rr_list);
    let p2_summary = PoolRoutingSummary::from_workers(&p2_list);
    let rr_members = PublishedList::with_summary(rr_list, rr_summary);
    let p2_members = PublishedList::with_summary(p2_list, p2_summary);

    let _ = ON_PATH_WORK.replace((0, 0));
    let rr_ask = Asks {
        request: Request {
            id: b"rr",
            facts: RequestFacts {
                model: "model-rr",
                seed: 1,
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        },
        members: &rr_members,
        loads: None,
    };
    let _ = picked(&engine, &rr_ask);
    let p2_ask = Asks {
        request: Request {
            id: b"p2",
            facts: RequestFacts {
                model: "model-p2",
                seed: 2,
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        },
        members: &p2_members,
        loads: None,
    };
    let _ = picked(&engine, &p2_ask);
    assert_eq!(
        ON_PATH_WORK.replace((0, 0)),
        (0, 0),
        "cold round-robin and power-of-two requests must not run convert_rows on the request path"
    );
    assert_eq!(engine.members_of(rr_members.lent()).conversions(), 0);
    assert_eq!(engine.members_of(p2_members.lent()).conversions(), 0);
    task.abort();
}

#[test]
fn reloading_to_non_preconvert_spec_clears_tracked_lists_and_snapshot() {
    let engine = preset("least_load");
    let members = PublishedList::new(pool(4));
    let _ = engine.members_of(members.lent());
    let snap1 = LoadSnapshot::from_loads_for_test(vec![(url(0), one_rank_load(10, 0.1, 1_000.0))]);
    engine.preconvert_loads(&snap1, Instant::now());
    assert_eq!(engine.tracked.lock().0.len(), 1);

    engine
        .apply(stock("power_of_two", 2))
        .expect("reload to power_of_two");
    drop(members);
    let snap2 = LoadSnapshot::from_loads_for_test(vec![(url(0), one_rank_load(20, 0.1, 1_000.0))]);
    engine.preconvert_loads(&snap2, Instant::now());

    assert!(
        engine.tracked.lock().0.is_empty(),
        "reloading to non-preconvert spec must prune tracked weak list entries"
    );
    assert_eq!(
        Arc::weak_count(&snap1),
        0,
        "reloading to non-preconvert spec must drop the old snapshot weak ref"
    );
}

#[tokio::test(start_paused = true)]
async fn reloading_from_least_load_to_round_robin_clears_tracked_via_task() {
    let engine = preset("least_load");
    let members = PublishedList::new(pool(4));
    let _ = engine.members_of(members.lent());
    let (feed, channel) = monitor(&reports(4, 1));
    engine.set_loads(channel);
    let task = running(&engine).await;
    let snap1 = engine.loads.kept().expect("initial snapshot kept");
    assert_eq!(engine.tracked.lock().0.len(), 1);
    assert!(Arc::weak_count(&snap1) > 0);

    engine
        .apply(stock("round_robin", 2))
        .expect("reload to round_robin");
    drop(members);
    feed.publish(&reports(4, 2));
    advance(Duration::from_secs(2)).await;
    yield_now().await;
    let snap2 = engine.loads.kept().expect("snap2 kept");

    assert!(
        engine.tracked.lock().0.is_empty(),
        "reloading to round-robin must clear tracked weak list entries without manual preconvert"
    );
    assert_eq!(
        Arc::weak_count(&snap1),
        0,
        "reloading to round-robin must drop the old snapshot weak ref"
    );
    assert_eq!(
        Arc::weak_count(&snap2),
        0,
        "round-robin must not track new snapshot weak refs"
    );
    task.abort();
}

#[test]
fn preconvert_member_drops_tracked_lock_before_reading_worker_loads() {
    use std::sync::{atomic::AtomicU8, mpsc};

    use smg_worker::test_support::{panicking_reads_with, PANIC_URL};

    let engine = preset("least_load");
    let mask = Arc::new(AtomicU8::new(0));
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let gate = Arc::new(parking_lot::Mutex::new((
        Some(entered_tx),
        Some(release_rx),
    )));
    let hook_gate = Arc::clone(&gate);
    let blocking: Arc<[Arc<dyn Worker>]> = vec![panicking_reads_with(
        ready_worker("http://block-0:8000", MODEL),
        Arc::clone(&mask),
        Arc::new(move || {
            let (tx, rx) = {
                let mut g = hook_gate.lock();
                (g.0.take(), g.1.take())
            };
            if let Some(tx) = tx {
                let _ = tx.send(());
            }
            if let Some(rx) = rx {
                let _ = rx.recv_timeout(Duration::from_secs(10));
            }
        }),
    )]
    .into();
    let warm_list = Arc::new(PublishedList::new(blocking));
    let other_list = PublishedList::new(pool(2));

    let snap = LoadSnapshot::from_loads_for_test(vec![(
        "http://block-0:8000".to_owned(),
        one_rank_load(5, 0.1, 1_000.0),
    )]);
    engine.preconvert_loads(&snap, Instant::now());
    let _ = engine.members_of(warm_list.lent());
    mask.store(PANIC_URL, Ordering::Release);

    let (t_engine, t_list) = (Arc::clone(&engine), Arc::clone(&warm_list));
    let handle = thread::spawn(move || {
        t_engine.preconvert_member(t_engine.members_of(t_list.lent()));
    });

    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("preconvert_member must reach worker load read");
    let got_lock = engine.tracked.try_lock().is_some();
    if got_lock {
        let _ = engine.members_of(other_list.lent());
        assert_eq!(engine.tracked.lock().0.len(), 2);
    }
    let _ = release_tx.send(());
    handle.join().expect("preconvert_member thread finished");
    assert!(
        got_lock,
        "preconvert_member must drop tracked lock before running whole-list preconvert"
    );
}

#[tokio::test(start_paused = true)]
async fn list_warmed_between_stage_preconvert_and_publish_staged_gets_incoming_snapshot_rows() {
    use smg_worker::{
        common_proto::EngineLoad,
        test_support::{LoadReaders, WorkerMonitor, WorkerRegistry},
    };

    use crate::engine::records::ON_PATH_WORK;

    let engine = preset("least_load");
    let workers = pool(4);
    let reg = Arc::new(WorkerRegistry::new());
    for w in workers.iter() {
        reg.register(Arc::clone(w)).expect("register");
    }
    let mon = Arc::new(WorkerMonitor::new(
        reg,
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let t0 = Instant::now();
    let push = |short: usize, dt_ms: u64| {
        for (i, w) in workers.iter().enumerate() {
            mon.apply_pushed_load(
                w,
                0,
                &EngineLoad {
                    waiting_requests: if i == short { 0 } else { 90_000 },
                    ..EngineLoad::default()
                },
                t0 + Duration::from_millis(dt_ms),
            );
        }
        mon.flush_pushed_for_test();
        mon.load_snapshot()
    };
    let snap_a = push(1, 0);
    let snap_b = push(3, 10);
    mon.stop().await;
    assert!(snap_b.cursor().is_after(snap_a.cursor()));

    let list_a = PublishedList::new(Arc::clone(&workers));
    let list_b = PublishedList::new(Arc::clone(&workers));
    let list_c = PublishedList::new(Arc::clone(&workers));

    engine.preconvert_loads(&snap_a, t0);
    let _ = engine.under(&engine.in_force()).warm_members(list_a.lent());
    assert_eq!(
        picked(&engine, &asks(1, &list_a, Some(Arc::clone(&snap_a)))),
        1
    );

    let mut staged = engine.stage_preconvert(&snap_b, t0 + Duration::from_millis(10));

    // Warm a brand-new list between stage_preconvert and finish_staged while t.1 still points to A.
    let _ = engine.under(&engine.in_force()).warm_members(list_b.lent());
    assert!(engine.members_of(list_b.lent()).reported_is(&snap_a));
    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(
        picked(&engine, &asks(2, &list_b, Some(Arc::clone(&snap_a)))),
        1
    );
    assert_eq!(
        ON_PATH_WORK.replace((0, 0)),
        (0, 0),
        "intervening warm must still serve prior snapshot A before publish_staged"
    );

    engine.finish_staged(&mut staged);
    engine.publish_staged(staged);

    assert!(engine.members_of(list_b.lent()).reported_is(&snap_b));
    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(
        picked(&engine, &asks(3, &list_b, Some(Arc::clone(&snap_b)))),
        3
    );
    assert_eq!(
        ON_PATH_WORK.replace((0, 0)),
        (0, 0),
        "list warmed between stage_preconvert and publish_staged must incur zero on-path work on B"
    );
    assert_eq!(
        picked(&engine, &asks(4, &list_a, Some(Arc::clone(&snap_b)))),
        3
    );
    assert_eq!(ON_PATH_WORK.replace((0, 0)), (0, 0));

    let _ = engine.under(&engine.in_force()).warm_members(list_c.lent());
    assert!(engine.members_of(list_c.lent()).reported_is(&snap_b));
    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(
        picked(&engine, &asks(5, &list_c, Some(Arc::clone(&snap_b)))),
        3
    );
    assert_eq!(ON_PATH_WORK.replace((0, 0)), (0, 0));
}

#[tokio::test(start_paused = true)]
async fn catchup_bounds_registrations_and_later_warmers_prepare_incoming_snapshot() {
    use std::sync::{atomic::AtomicU8, OnceLock};

    use parking_lot::Mutex;
    use smg_worker::{
        common_proto::EngineLoad,
        test_support::{
            panicking_reads_with, LoadReaders, WorkerMonitor, WorkerRegistry, PANIC_URL,
        },
    };

    use crate::engine::records::ON_PATH_WORK;

    let engine = preset("least_load");
    let workers = pool(4);
    let reg = Arc::new(WorkerRegistry::new());
    for w in workers.iter() {
        reg.register(Arc::clone(w)).expect("register");
    }
    let mon = Arc::new(WorkerMonitor::new(
        reg,
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let t0 = Instant::now();
    let push = |short: usize, dt_ms: u64| {
        for (i, w) in workers.iter().enumerate() {
            mon.apply_pushed_load(
                w,
                0,
                &EngineLoad {
                    waiting_requests: if i == short { 0 } else { 90_000 },
                    ..EngineLoad::default()
                },
                t0 + Duration::from_millis(dt_ms),
            );
        }
        mon.flush_pushed_for_test();
        mon.load_snapshot()
    };
    let snap_a = push(1, 0);
    let snap_b = push(3, 10);
    mon.stop().await;
    assert!(snap_b.cursor().is_after(snap_a.cursor()));

    let (weak_churn, weak_eng) = {
        let list_0 = Arc::new(PublishedList::new(Arc::clone(&workers)));
        let mid_warmed = Arc::new(PublishedList::new(Arc::clone(&workers)));
        let late_warmed = Arc::new(PublishedList::new(Arc::clone(&workers)));
        let stage_mask = Arc::new(AtomicU8::new(0));
        let churn_mask = Arc::new(AtomicU8::new(0));
        let catchup_passes = Arc::new(AtomicUsize::new(0));
        let list0_stayed_a = Arc::new(AtomicBool::new(false));
        let late_stayed_a = Arc::new(AtomicBool::new(false));
        let late_a_work = Arc::new(Mutex::new(None));
        let kept_lists: Arc<Mutex<Vec<PublishedList>>> = Arc::new(Mutex::new(Vec::new()));
        type Workers = Arc<[Arc<dyn Worker>]>;
        let churn_pool_cell: Arc<OnceLock<Workers>> = Arc::new(OnceLock::new());

        let (
            c_eng,
            c_mask,
            c_passes,
            c_kept,
            c_pool,
            c_late,
            c_l0,
            c_stayed,
            c_late_stayed,
            c_late_work,
            c_snap_a,
        ) = (
            Arc::clone(&engine),
            Arc::clone(&churn_mask),
            Arc::clone(&catchup_passes),
            Arc::downgrade(&kept_lists),
            Arc::downgrade(&churn_pool_cell),
            Arc::clone(&late_warmed),
            Arc::clone(&list_0),
            Arc::clone(&list0_stayed_a),
            Arc::clone(&late_stayed_a),
            Arc::clone(&late_a_work),
            Arc::clone(&snap_a),
        );
        let churn_worker = panicking_reads_with(
            ready_worker("http://churn-0:8000", MODEL),
            Arc::clone(&churn_mask),
            Arc::new(move || {
                let pass = c_passes.fetch_add(1, Ordering::AcqRel) + 1;
                if pass == 1 {
                    let _ = c_eng.under(&c_eng.in_force()).warm_members(c_late.lent());
                    c_late_stayed.store(
                        c_eng.members_of(c_late.lent()).reported_is(&c_snap_a),
                        Ordering::Release,
                    );
                    let saved = ON_PATH_WORK.replace((0, 0));
                    let who = picked(&c_eng, &asks(8, &c_late, Some(Arc::clone(&c_snap_a))));
                    let work = ON_PATH_WORK.replace(saved);
                    *c_late_work.lock() = Some((who, work));
                    let _ = c_eng.under(&c_eng.in_force()).warm_members(c_l0.lent());
                    c_stayed.store(
                        c_eng.members_of(c_l0.lent()).reported_is(&c_snap_a),
                        Ordering::Release,
                    );
                }
                if pass < 8 {
                    if let (Some(pool_cell), Some(kept)) = (c_pool.upgrade(), c_kept.upgrade()) {
                        let next =
                            PublishedList::new(Arc::clone(pool_cell.get().expect("churn pool")));
                        c_mask.store(0, Ordering::Release);
                        let _ = c_eng.members_of(next.lent());
                        c_mask.store(PANIC_URL, Ordering::Release);
                        kept.lock().push(next);
                    }
                }
            }),
        );
        let weak_churn = Arc::downgrade(&churn_worker);
        let weak_eng = Arc::downgrade(&engine);
        let churn_pool: Arc<[Arc<dyn Worker>]> = vec![churn_worker].into();
        let _ = churn_pool_cell.set(Arc::clone(&churn_pool));

        let (s_eng, s_mask, s_cmask, s_mid, s_kept, s_cpool) = (
            Arc::clone(&engine),
            Arc::clone(&stage_mask),
            Arc::clone(&churn_mask),
            Arc::clone(&mid_warmed),
            Arc::downgrade(&kept_lists),
            Arc::clone(&churn_pool),
        );
        let stage_probe = PublishedList::new(
            vec![panicking_reads_with(
                ready_worker("http://stage-probe:8000", MODEL),
                Arc::clone(&stage_mask),
                Arc::new(move || {
                    s_mask.store(0, Ordering::Release);
                    let _ = s_eng.under(&s_eng.in_force()).warm_members(s_mid.lent());
                    let first_churn = PublishedList::new(Arc::clone(&s_cpool));
                    let _ = s_eng.members_of(first_churn.lent());
                    s_cmask.store(PANIC_URL, Ordering::Release);
                    if let Some(kept) = s_kept.upgrade() {
                        kept.lock().push(first_churn);
                    }
                }),
            )]
            .into(),
        );

        engine.preconvert_loads(&snap_a, t0);
        let _ = engine.under(&engine.in_force()).warm_members(list_0.lent());
        let _ = engine.members_of(stage_probe.lent());
        assert!(engine.members_of(list_0.lent()).reported_is(&snap_a));

        stage_mask.store(PANIC_URL, Ordering::Release);
        engine.preconvert_loads(&snap_b, t0 + Duration::from_millis(10));

        assert_eq!(
            catchup_passes.load(Ordering::Acquire),
            super::super::CATCHUP_PASSES,
            "catch-up must stop at the bounded pass limit under continuous registration"
        );
        assert!(
            list0_stayed_a.load(Ordering::Acquire),
            "re-warming a pre-cutoff list during catch-up must keep prior snapshot A"
        );
        assert!(
            late_stayed_a.load(Ordering::Acquire),
            "warming a post-cutoff list during catch-up must keep prior snapshot A until publish"
        );
        assert_eq!(
            *late_a_work.lock(),
            Some((1, (0, 0))),
            "decision on A over a late-warmed list during catch-up must incur zero on-path work"
        );
        for (name, list) in [
            ("list_0", &list_0),
            ("mid_warmed", &mid_warmed),
            ("late_warmed", &late_warmed),
        ] {
            assert!(
                engine.members_of(list.lent()).reported_is(&snap_b),
                "{name} must hold incoming snapshot B rows after publication"
            );
            let _ = ON_PATH_WORK.replace((0, 0));
            assert_eq!(
                picked(&engine, &asks(10, list, Some(Arc::clone(&snap_b)))),
                3
            );
            assert_eq!(
                ON_PATH_WORK.replace((0, 0)),
                (0, 0),
                "{name} must incur zero on-path work on B"
            );
        }
        drop(engine);
        (weak_churn, weak_eng)
    };
    assert_eq!(
        weak_churn.strong_count(),
        0,
        "churn worker must not leak through callback reference cycles"
    );
    assert_eq!(
        weak_eng.strong_count(),
        0,
        "engine must not leak through callback reference cycles"
    );

    let reload_engine = preset("least_load");
    reload_engine.preconvert_loads(&snap_a, t0);
    let gen1_list = PublishedList::new(Arc::clone(&workers));
    let _ = reload_engine
        .under(&reload_engine.in_force())
        .warm_members(gen1_list.lent());
    let mut staged_reload = reload_engine.stage_preconvert(&snap_b, t0 + Duration::from_millis(10));
    assert_eq!(staged_reload.1.len(), 1);
    let weak_gen1 = Arc::downgrade(&staged_reload.1[0].0);
    reload_engine
        .apply(stock("least_load", 2))
        .expect("reload least_load gen 2");
    drop(gen1_list);
    reload_engine.finish_staged(&mut staged_reload);
    assert_eq!(
        weak_gen1.strong_count(),
        0,
        "finish_staged must drop superseded generation entries instead of retaining them"
    );
    reload_engine.publish_staged(staged_reload);
}
