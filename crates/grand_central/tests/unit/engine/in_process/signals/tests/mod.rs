//! Check what stages read from the decision's load snapshot. Signal cells use positions
//! in the full worker list, even after a draw or filter. The caller's cells use its
//! own positions, so the engine must ignore them even without a snapshot.
//!
//! A report listing fewer ranks than it counts gives no signal value. Otherwise a single
//! row represents the whole worker regardless of width. For multiple rows, the row count
//! must match the number of ranks the worker represents. A registration for one specific
//! rank or with no width represents one rank. A zero report count can mean it was omitted.

use std::{
    mem,
    sync::Arc,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use smg_worker::{
    common_proto,
    identity::{
        basic::{ConnectionMode, Worker},
        builder::BasicWorkerBuilder,
    },
    load::{
        monitor::{poll_group_once_for_test, LoadConsumer, WorkerMonitor},
        state::{LoadReceiver, LoadSnapshot},
    },
    model_card::ModelCard,
    test_support::{no_health_check, ready_worker, Members, WorkerRegistry},
    worker::{
        NamedValue, SchedulerLoadSnapshot, WorkerGroupKey, WorkerLoadResponse, WorkerSpec,
        WorkerStatus, WorkerType,
    },
};
use tokio::{net::TcpListener, task::JoinSet};

use crate::{
    document::spec::{AcrossRanks, AppliedSpec, Needs, PolicySpec, ShadowSpec, SignalSpec},
    engine::{
        decision::Decision,
        decision_engine::{Decides, Request, RequestMaker},
        framework::{Scorer, TieBand},
        in_process::{lists::PublishedList, InProcess, LendsLists, WorkerLists},
        sticky_sessions::SessionVerdict,
        view::{Candidate, Constraints, Identity, RequestFacts, WorkerId},
    },
    load::{SignalCell, SignalCells, SignalColumn},
    stages::{registry::StageRegistry, Lifecycle},
    store::GatewayId,
    tracking::{
        lease::{EventKind, EventSet, Lease, Outcome, Side, TransportClass},
        DecisionGuard,
    },
};

mod pair;

const MODEL: &str = "model-a";
const PLAIN_MODEL: &str = "model-b";

/// List position and optional `held` value for each row scored.
type Read = Arc<Mutex<Vec<(u32, Option<f64>)>>>;

/// Scoring row by row lets a picker that draws first pass only the drawn rows.
#[derive(Debug)]
struct ReadsHeld {
    held: SignalColumn,
    read: Read,
}

impl Lifecycle for ReadsHeld {}

impl Scorer for ReadsHeld {
    fn name(&self) -> &'static str {
        "reads-held"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let rows = kept.iter().map(|&row| &candidates[row as usize]);
        let read = rows.map(|row| (row.position, self.held.read(facts, row)));
        self.read.lock().extend(read);
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn needs(&self) -> Needs {
        Needs {
            signal_cells: true,
            ..Needs::default()
        }
    }
}

#[derive(Debug)]
struct SeesCells(Arc<Mutex<Vec<bool>>>);

impl Lifecycle for SeesCells {}

impl Scorer for SeesCells {
    fn name(&self) -> &'static str {
        "sees-cells"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        self.0.lock().push(facts.signal_cells.is_some());
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

#[derive(Debug)]
struct HearsIssue(Arc<Mutex<Vec<u64>>>);

impl Lifecycle for HearsIssue {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.0.lock().push(lease.issued_micros);
    }

    fn hears(&self) -> EventSet {
        EventSet::of([EventKind::Issued])
    }
}

impl Scorer for HearsIssue {
    fn name(&self) -> &'static str {
        "hears-issue"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

struct Built {
    engine: InProcess,
    read: Read,
    seen: Arc<Mutex<Vec<bool>>>,
    issued: Arc<Mutex<Vec<u64>>>,
}

fn built(document: &str) -> Built {
    let document: PolicySpec = serde_json::from_str(document).expect("a well-formed document");
    built_of(&document)
}

fn built_of(document: &PolicySpec) -> Built {
    let (read, seen) = (Read::default(), Arc::new(Mutex::new(Vec::new())));
    let issued = Arc::new(Mutex::new(Vec::new()));
    let (kept, saw, heard) = (Arc::clone(&read), Arc::clone(&seen), Arc::clone(&issued));
    // The engine over worker lists holds a binding's labels.
    let mut stages = StageRegistry::builtin().holding_labels();
    let added = stages.scorer_with("reads-held", move |build| {
        Ok(Box::new(ReadsHeld {
            held: build.signal_column("held")?,
            read: Arc::clone(&kept),
        }))
    });
    added.expect("a free name");
    let added = stages.scorer("sees-cells", move || Box::new(SeesCells(Arc::clone(&saw))));
    added.expect("a free name");
    let added = stages.scorer("hears-issue", move || {
        Box::new(HearsIssue(Arc::clone(&heard)))
    });
    added.expect("a free name");
    let spec = AppliedSpec::validate_in(document, &stages, &[]);
    Built {
        engine: InProcess::new(spec.expect("the stages hold the three scorers")),
        read,
        seen,
        issued,
    }
}

fn reads(signal: &str, pick: &str) -> String {
    format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "signals":{{"held":{{"unit":"tokens"{signal}}}}},
            "profiles":{{"p":{{"score":["reads-held"],"pick":"{pick}"}}}}}}"#
    )
}

/// A request fits when used tokens plus prompt tokens do not exceed capacity.
const ROOM: &str = r#"{"has-room":{
    "used":{"signal.kv_tokens_used":1,"request.prompt_tokens":1},
    "capacity_per_worker":"signal.kv_tokens_capacity"}}"#;

fn url(at: usize) -> String {
    format!("http://worker-{at}:8000")
}

fn pool(workers: usize) -> Arc<[Arc<dyn Worker>]> {
    (0..workers)
        .map(|at| ready_worker(&url(at), MODEL))
        .collect()
}

fn stated(name: &str, unit: &str, value: f64) -> NamedValue {
    NamedValue {
        name: name.into(),
        unit: unit.into(),
        value,
        age_ms: None,
    }
}

fn held(value: f64) -> Vec<NamedValue> {
    vec![stated("held", "tokens", value)]
}

fn ranks(ranks: Vec<Vec<NamedValue>>) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: ranks.len() as i32,
        loads: (0..)
            .zip(ranks)
            .map(|(dp_rank, values)| SchedulerLoadSnapshot {
                dp_rank,
                values,
                ..SchedulerLoadSnapshot::default()
            })
            .collect(),
        ..WorkerLoadResponse::default()
    }
}

fn report(values: Vec<NamedValue>) -> WorkerLoadResponse {
    ranks(vec![values])
}

/// The fixed token counts are available by name even with an empty named-value list.
fn holds(used: i32, capacity: i32) -> WorkerLoadResponse {
    let mut report = report(vec![]);
    for rank in &mut report.loads {
        rank.num_used_tokens = used;
        rank.max_total_num_tokens = capacity;
    }
    report
}

fn snapshot(reports: impl IntoIterator<Item = (usize, WorkerLoadResponse)>) -> Arc<LoadSnapshot> {
    let reports = reports.into_iter().map(|(at, report)| (url(at), report));
    LoadSnapshot::from_loads_for_test(reports.collect())
}

fn stepped(workers: u32, base: f64) -> Arc<LoadSnapshot> {
    snapshot((0..workers).map(|at| (at as usize, report(held(base + f64::from(at))))))
}

fn stepped_values(base: f64) -> [(u32, Option<f64>); 4] {
    [0, 1, 2, 3].map(|at| (at, Some(base + f64::from(at))))
}

fn room_at(workers: usize, fits: usize) -> Arc<LoadSnapshot> {
    snapshot((0..workers).map(|at| (at, holds(if at == fits { 100 } else { 2_000 }, 1_000))))
}

fn rank_row(rank: usize) -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::new("http://ranked:8000")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(MODEL))
        .dp_config(rank, 2)
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

/// One worker represents all `ranks` without registering a particular rank.
fn wide_at(url: &str, ranks: usize) -> Arc<dyn Worker> {
    let mut spec = WorkerSpec::new(url);
    spec.dp_size = Some(ranks);
    let worker = <BasicWorkerBuilder>::from_spec(spec)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn wide(at: usize, ranks: usize) -> Arc<dyn Worker> {
    wide_at(&url(at), ranks)
}

/// Keep the returned task set alive while polling the load route.
async fn polled_engine(answer: &'static str) -> (String, JoinSet<std::io::Result<()>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("its address"));
    let route = axum::routing::get(move || async move { answer });
    let routes = axum::Router::new().route("/v1/loads", route);
    let mut served = JoinSet::new();
    served.spawn(async move { axum::serve(listener, routes).await });
    (url, served)
}

/// These decisions read snapshots without booking through the monitor.
struct Readers;

impl LoadConsumer for Readers {
    fn needs_loads(&self) -> bool {
        true
    }

    fn reconcile_in_flight(&self, _: &dyn Worker) {}
}

/// Use the worker monitor so pushed records go through its own report conversion.
fn monitor_over(workers: &[Arc<dyn Worker>]) -> (Arc<WorkerMonitor<Members>>, LoadReceiver) {
    let registry = Arc::new(WorkerRegistry::new());
    for worker in workers {
        let registered = registry.register(Arc::clone(worker));
        registered.expect("an address of its own");
    }
    let monitor = Arc::new(WorkerMonitor::new(
        registry,
        Arc::new(Readers),
        1,
        false,
        false,
    ));
    let published = monitor.subscribe();
    (monitor, published)
}

fn pushes(value: f64) -> common_proto::EngineLoad {
    let held = common_proto::NamedValue {
        name: "held".into(),
        unit: "tokens".into(),
        value,
        age_ms: None,
    };
    common_proto::EngineLoad {
        values: vec![held],
        ..Default::default()
    }
}

fn published(monitor: &Arc<WorkerMonitor<Members>>, channel: &LoadReceiver) -> Arc<LoadSnapshot> {
    monitor.flush_pushed_for_test();
    Arc::clone(&channel.borrow())
}

struct Asks<'a> {
    request: Request<'a>,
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

fn asks<'a>(seed: u64, members: &'a PublishedList, loads: Option<&Arc<LoadSnapshot>>) -> Asks<'a> {
    Asks {
        request: Request {
            id: b"request",
            facts: RequestFacts {
                model: MODEL,
                seed,
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        },
        members,
        loads: loads.cloned(),
    }
}

fn decided_at(engine: &InProcess, asks: &Asks<'_>, now: Instant) -> Decision {
    let decided = engine.decide_under(GatewayId::LOCAL, asks, now);
    let whole = decided.expect("an answer").whole();
    whole.expect("a whole decision").0.decision
}

fn first_of(decision: &Decision) -> u32 {
    let pick = decision.pick().expect("a pick");
    pick.targets.first().expect("a target").position
}

fn read_at(built: &Built, asks: &Asks<'_>, now: Instant) -> Vec<(u32, Option<f64>)> {
    built.read.lock().clear();
    let _ = decided_at(&built.engine, asks, now);
    let mut read = mem::take(&mut *built.read.lock());
    read.sort_by_key(|&(place, _)| place);
    read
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

#[test]
fn each_workers_stated_value_is_read_at_its_place_in_the_list() {
    let built = built(&reads("", "best"));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let both = vec![
        stated("other", "tokens", 1.0),
        stated("held", "tokens", 20.0),
    ];
    let loads = snapshot([
        (0, report(held(10.0))),
        (1, report(both)),
        (2, report(vec![stated("other", "tokens", 30.0)])),
    ]);
    let read = read_at(&built, &asks(7, &members, Some(&loads)), Instant::now());
    assert_eq!(
        read,
        [(0, Some(10.0)), (1, Some(20.0)), (2, None), (3, None)]
    );
}

#[test]
fn cells_a_caller_put_on_the_request_are_not_read() {
    let built = built(&reads("", "best"));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let callers = SignalCell {
        value: 7.0,
        sampled_at_micros: 0,
    };
    let cells = SignalCells::new(vec![callers; 4], 1);
    let loads = snapshot([(2, report(held(10.0)))]);
    let mut hosted = asks(7, &members, Some(&loads));
    hosted.request.facts.signal_cells = Some(&cells);
    let read = read_at(&built, &hosted, Instant::now());
    assert_eq!(read, [(0, None), (1, None), (2, Some(10.0)), (3, None)]);
    hosted.loads = None;
    let read = read_at(&built, &hosted, Instant::now());
    assert_eq!(read, [(0, None), (1, None), (2, None), (3, None)]);
}

/// The unit must match byte for byte. Values must be finite with magnitude at most 1e15.
#[test]
fn a_value_under_another_unit_or_out_of_range_is_not_read() {
    let built = built(&reads("", "best"));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let under = |unit: &str, value: f64| report(vec![stated("held", unit, value)]);
    let loads = snapshot([
        (0, under("tokens", 1e15)),
        (1, under("tokens", -1e15)),
        (2, under("tokens", 1e15 + 1.0)),
        (3, under("tokens", f64::INFINITY)),
        (4, under("tokens", f64::NAN)),
        (5, under("Tokens", 5.0)),
        (6, under("bytes", 6.0)),
        (7, under("tokens", 7.0)),
    ]);
    let read = read_at(&built, &asks(7, &members, Some(&loads)), Instant::now());
    let values: Vec<_> = read.iter().map(|&(_, value)| value).collect();
    let none = None;
    assert_eq!(
        values,
        [
            Some(1e15),
            Some(-1e15),
            none,
            none,
            none,
            none,
            none,
            Some(7.0)
        ]
    );
}

/// Here the inclusive age limit runs from the report's sample minus the value's stated age.
#[test]
fn a_value_ends_by_its_signals_maximum_age_from_its_own_sample() {
    let built = built(&reads(r#","max_age_ms":500"#, "best"));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let sampled = Instant::now();
    let at = |values| WorkerLoadResponse {
        sampled_at: Some(sampled),
        ..report(values)
    };
    let aged = NamedValue {
        age_ms: Some(200),
        ..stated("held", "tokens", 20.0)
    };
    let loads = snapshot([(0, at(held(10.0))), (1, at(vec![aged]))]);
    let asks = asks(7, &members, Some(&loads));
    for (millis, first, second) in [
        (300, Some(10.0), Some(20.0)),
        (301, Some(10.0), None),
        (500, Some(10.0), None),
        (501, None, None),
    ] {
        let read = read_at(&built, &asks, sampled + Duration::from_millis(millis));
        assert_eq!(
            read,
            [(0, first), (1, second)],
            "{millis} ms behind the report's sample"
        );
    }
}

/// The merged report models a poll with both pushed ranks present but no explicit rank count.
#[test]
fn a_whole_report_of_several_ranks_gives_one_value_and_a_short_one_none() {
    let made = [
        ("sum", 40.0, 12.0),
        ("max", 30.0, 7.0),
        ("min", 10.0, 5.0),
        ("mean", 20.0, 6.0),
    ];
    for (across, listed, published) in made {
        let signal = format!(r#","max_age_ms":500,"across_ranks":"{across}""#);
        let built = built(&reads(&signal, "best"));
        let one = ready_worker(&url(3), MODEL);
        let list: Arc<[Arc<dyn Worker>]> = [wide(0, 2), wide(1, 2), wide(2, 2), one].into();
        let members = PublishedList::new(Arc::clone(&list));
        let now = Instant::now();
        let merged = WorkerLoadResponse {
            version: "1".into(),
            dp_rank_count: 0,
            sampled_at: Some(now),
            ..ranks(vec![held(5.0), held(7.0)])
        };
        let partial = WorkerLoadResponse {
            dp_rank_count: 2,
            ..report(held(10.0))
        };
        let loads = snapshot([
            (0, ranks(vec![held(10.0), held(30.0)])),
            (1, merged),
            (2, partial),
            (3, report(held(10.0))),
        ]);
        let read = read_at(&built, &asks(7, &members, Some(&loads)), now);
        assert_eq!(
            read,
            [
                (0, Some(listed)),
                (1, Some(published)),
                (2, None),
                (3, Some(10.0))
            ],
            "{across}"
        );
    }
}

/// Counting the listed rows alone cannot detect a missing rank in a multi-row report.
#[test]
fn a_report_of_several_ranks_is_read_of_the_object_that_stands_for_as_many() {
    let built = built(&reads(r#","across_ranks":"sum""#, "best"));
    let list: Arc<[Arc<dyn Worker>]> = [
        wide(0, 2),
        ready_worker(&url(1), MODEL),
        rank_row(1),
        wide(3, 2),
        wide(4, 3),
        wide(5, 2),
    ]
    .into();
    let members = PublishedList::new(Arc::clone(&list));
    let two = || ranks(vec![held(10.0), held(30.0)]);
    let three = ranks(vec![held(1.0), held(2.0), held(4.0)]);
    let stated = [two(), two(), two(), three, two(), report(held(9.0))];
    let reports = list.iter().map(|worker| worker.url().to_owned());
    let loads = LoadSnapshot::from_loads_for_test(reports.zip(stated).collect());
    let read = read_at(&built, &asks(7, &members, Some(&loads)), Instant::now());
    let whole = [Some(40.0), None, None, None, None, Some(9.0)];
    assert_eq!(read, (0..).zip(whole).collect::<Vec<_>>());
}

const THREE_RANKS: &str = r#"{"dp_rank_count":3,"loads":[
    {"dp_rank":0,"values":[{"name":"held","unit":"tokens","value":5.0}]},
    {"dp_rank":1,"values":[{"name":"held","unit":"tokens","value":7.0}]},
    {"dp_rank":2,"values":[{"name":"held","unit":"tokens","value":9.0}]}]}"#;

/// Here the monitor keeps the pushed rank count at least three. A full poll adds no pushed rank.
#[tokio::test]
async fn a_pushed_report_short_of_its_objects_ranks_gives_no_value_behind_a_whole_poll() {
    const INTERVAL: Duration = Duration::from_secs(10);
    let built = built(&reads(r#","across_ranks":"sum""#, "best"));
    let (engine, _served) = polled_engine(THREE_RANKS).await;
    let list: Arc<[Arc<dyn Worker>]> = [wide_at(&engine, 3)].into();
    let members = PublishedList::new(Arc::clone(&list));
    let (monitor, channel) = monitor_over(&list);
    let stated = |loads: &LoadSnapshot| {
        let report = loads.get(&engine).expect("the worker's report");
        (report.loads.len(), report.dp_rank_count)
    };
    let read = |loads: &Arc<LoadSnapshot>, now| {
        let read = read_at(&built, &asks(7, &members, Some(loads)), now);
        read.first().expect("the one worker").1
    };
    // Both pushes are one interval old so the HTTP worker is polled at this tick.
    let tick = Instant::now();
    let pushed_at = tick.checked_sub(INTERVAL).expect("an older clock");
    monitor.apply_pushed_load(&list[0], 0, &pushes(50.0), pushed_at);
    monitor.apply_pushed_load(&list[0], 1, &pushes(70.0), pushed_at);
    let pushed = published(&monitor, &channel);
    assert_eq!(stated(&pushed), (2, 3), "the file expects three ranks");
    assert_eq!(read(&pushed, pushed_at), None, "two rows of three ranks");

    let group = WorkerGroupKey {
        model_id: MODEL.into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    poll_group_once_for_test(&monitor, &group, INTERVAL, tick).await;
    let polled = Arc::clone(&channel.borrow());
    assert_eq!(stated(&polled), (3, 3), "the poll's answer, whole");
    assert_eq!(read(&polled, tick), Some(21.0), "the three ranks' sum");

    let next = tick + Duration::from_millis(1);
    monitor.apply_pushed_load(&list[0], 0, &pushes(60.0), next);
    let pushed = published(&monitor, &channel);
    assert_eq!(
        stated(&pushed),
        (2, 3),
        "the poll added no rank and the file still expects three"
    );
    assert_eq!(read(&pushed, next), None, "two rows of three ranks again");
}

#[test]
fn a_rule_of_the_two_token_counts_keeps_the_workers_the_request_fits() {
    let built = built(&format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "signals":{{"kv_tokens_capacity":{{"unit":"tokens"}},
                        "kv_tokens_used":{{"unit":"tokens"}}}},
            "profiles":{{"p":{{"filter":["healthy",{ROOM}],
                               "score":["least-requests"],"pick":"best"}}}}}}"#
    ));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    // The fourth worker lacks a report, so the filter excludes it when another worker fits.
    for (fits, used) in [(1, [900, 100, 950]), (2, [801, 900, 800])] {
        let reports = used.into_iter().enumerate();
        let loads = snapshot(reports.map(|(at, used)| (at, holds(used, 1_000))));
        for seed in 0..16 {
            let mut asks = asks(seed, &members, Some(&loads));
            asks.request.facts.prompt_tokens = 200;
            let decision = decided_at(&built.engine, &asks, Instant::now());
            assert_eq!(first_of(&decision), fits, "seed {seed}");
            let bare = built.engine.decide_without_lease(&asks, Instant::now());
            let (bare, _) = bare.expect("a decision");
            assert_eq!(first_of(&bare), fits, "seed {seed}, no lease");
        }
    }
}

/// Within one spec, later decisions reuse the list's conversion for the same snapshot.
#[test]
fn a_lists_cells_are_made_once_a_snapshot() {
    let built = built(&reads("", "best"));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    assert_eq!(built.engine.conversions(members.lent()), 0);
    for (nth, base) in [(1, 10.0), (2, 20.0)] {
        let loads = stepped(4, base);
        for seed in 0..32 {
            let read = read_at(&built, &asks(seed, &members, Some(&loads)), Instant::now());
            assert_eq!(read, stepped_values(base), "seed {seed}");
        }
        assert_eq!(
            built.engine.conversions(members.lent()),
            nth,
            "one conversion a snapshot"
        );
    }
}

/// Reading the conversion count must leave an unused list's cell empty.
#[test]
fn a_lists_conversions_are_counted_under_the_asking_engines_document() {
    let (older, newer) = (built(&reads("", "best")), built(&reads("", "best")));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let (loads, now) = (stepped(4, 10.0), Instant::now());
    let counts = || [&older, &newer].map(|built| built.engine.conversions(members.lent()));
    assert_eq!(counts(), [0, 0], "no engine decided over the list");
    assert!(!members.filled(), "a count makes no value");
    let made = newer.engine.values_made();
    let _ = read_at(&older, &asks(7, &members, Some(&loads)), now);
    assert_eq!(counts(), [1, 0], "the newer engine made no value of it");
    assert_eq!(newer.engine.values_made(), made, "and its count made none");
    let _ = read_at(&newer, &asks(7, &members, Some(&loads)), now);
    assert_eq!(counts(), [1, 1], "each under its own document");
}

#[test]
fn a_draw_reads_the_drawn_workers_own_values() {
    let built = built(&reads("", "power-of-two"));
    let list = pool(32);
    let members = PublishedList::new(Arc::clone(&list));
    let loads = stepped(32, 100.0);
    let mut asked = [false; 32];
    for seed in 0..256 {
        built.read.lock().clear();
        let decision = decided_at(
            &built.engine,
            &asks(seed, &members, Some(&loads)),
            Instant::now(),
        );
        let pick = decision.pick().expect("a pick");
        assert!(
            pick.trace.drew_first(),
            "seed {seed}: no pass over the list"
        );
        let read = built.read.lock();
        assert!((1..=2).contains(&read.len()), "seed {seed}: {read:?}");
        for &(place, value) in read.iter() {
            assert_eq!(value, Some(100.0 + f64::from(place)), "seed {seed}");
            asked[place as usize] = true;
        }
    }
    let reached = asked.iter().filter(|&&asked| asked).count();
    assert!(reached > 16, "the draws reached {reached} of 32 workers");
    assert_eq!(
        built.engine.conversions(members.lent()),
        1,
        "one conversion for every draw"
    );
}

/// The pin check needs cells up front to follow the pin by its row alone when the request fits.
#[test]
fn a_pins_worker_is_asked_its_signal_ahead_of_the_pass_over_the_list() {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    for name in ["kv_tokens_capacity", "kv_tokens_used"] {
        let tokens = SignalSpec {
            unit: "tokens".into(),
            max_age_ms: None,
            across_ranks: AcrossRanks::default(),
        };
        document.signals.insert(name.into(), tokens);
    }
    let profile = document.profiles.get_mut("manual");
    let filters = &mut profile.expect("the preset's profile").filter;
    filters.push(serde_json::from_str(ROOM).expect("a filter"));
    let engine = built_of(&document).engine;
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));

    // Dispatch pins the key to the only worker with room.
    let mut keyed = asks(51, &members, Some(&room_at(4, 2)));
    keyed.request.facts.session_key = Identity::hashed(51);
    let now = Instant::now();
    let mut first =
        DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &keyed, now).expect("a decision");
    let pinned = first.take(0).expect("the first target");
    assert_eq!(pinned.position, 2);
    first.dispatched(now);
    first.completed(&served(pinned.id), now);
    drop(first);

    keyed.loads = Some(snapshot((0..4).map(|at| (at, holds(100, 1_000)))));
    for _ in 0..3 {
        let followed = decided_at(&engine, &keyed, Instant::now());
        let pick = followed.pick().expect("a pick");
        assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
        assert_eq!(first_of(&followed), 2);
        assert!(pick.trace.drew_first(), "the pin's row alone was read");
    }
    keyed.loads = Some(room_at(4, 0));
    let moved = decided_at(&engine, &keyed, Instant::now());
    assert_eq!(first_of(&moved), 0);
}

/// The plain request still converts the list for reuse by the other model but gets no cells here.
#[test]
fn a_profile_that_reads_no_signal_is_lent_no_cells() {
    let built = built(&format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "signals":{{"held":{{"unit":"tokens"}}}},
            "profiles":{{"plain":{{"score":["sees-cells"],"pick":"best"}},
                         "reads":{{"score":["reads-held"],"pick":"best"}}}},
            "bindings":[{{"match":{{"model":"{PLAIN_MODEL}"}},"profile":"plain"}},
                        {{"match":{{"model":"*"}},"profile":"reads"}}]}}"#
    ));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let loads = stepped(4, 10.0);
    let mut plain = asks(7, &members, Some(&loads));
    plain.request.facts.model = PLAIN_MODEL;
    for _ in 0..2 {
        let _ = decided_at(&built.engine, &plain, Instant::now());
    }
    assert_eq!(*built.seen.lock(), [false; 2], "no cells in its facts");
    assert!(built.read.lock().is_empty());
    assert_eq!(built.engine.conversions(members.lent()), 1);

    for _ in 0..2 {
        let read = read_at(&built, &asks(7, &members, Some(&loads)), Instant::now());
        assert_eq!(read, stepped_values(10.0));
    }
    assert_eq!(
        built.engine.conversions(members.lent()),
        1,
        "the cells the first decision left"
    );

    // The list caches the first model's needs. The other model consults the spec in either order.
    let members = PublishedList::new(Arc::clone(&list));
    let read = read_at(&built, &asks(7, &members, Some(&loads)), Instant::now());
    assert_eq!(read, stepped_values(10.0));
    let mut plain = asks(7, &members, Some(&loads));
    plain.request.facts.model = PLAIN_MODEL;
    built.seen.lock().clear();
    for _ in 0..2 {
        let _ = decided_at(&built.engine, &plain, Instant::now());
    }
    assert_eq!(*built.seen.lock(), [false; 2], "no cells in its facts");
}

#[test]
fn a_cost_term_of_a_named_signal_names_the_worker_that_states_the_least() {
    let built = built(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "signals":{"held":{"unit":"tokens"}},
            "profiles":{"p":{"score":[{"least-cost":{"terms":{"signal.held":1},
                                                      "unreported":"missing-as-zero"}}],
                             "pick":"best"}}}"#,
    );
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    for least in 0..4 {
        let value = |at| if at == least { 10.0 } else { 500.0 };
        let loads = snapshot((0..4).map(|at| (at, report(held(value(at))))));
        for seed in 0..8 {
            let asks = asks(seed, &members, Some(&loads));
            let decision = decided_at(&built.engine, &asks, Instant::now());
            assert_eq!(first_of(&decision) as usize, least, "seed {seed}");
        }
    }
}

/// Both entries lend cells when deciding this single request because its profile reads a signal.
#[test]
fn the_entry_that_issues_no_lease_is_lent_the_cells_too() {
    let built = built(&reads("", "best"));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let loads = stepped(4, 10.0);
    let asks = asks(7, &members, Some(&loads));
    let decided = built.engine.decide_without_lease(&asks, Instant::now());
    assert!(decided.is_ok(), "a decision");
    let mut read = mem::take(&mut *built.read.lock());
    read.sort_by_key(|&(place, _)| place);
    assert_eq!(read, stepped_values(10.0));
}

/// Here the shadow alone needs cells in the shared facts. Count it after issuing the live decision.
#[test]
fn a_shadow_profile_reads_the_cells_its_live_decision_was_lent() {
    let document = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "signals":{"held":{"unit":"tokens"}},
        "profiles":{"plain":{"score":["sees-cells"],"pick":"best"},
                    "reads":{"score":["reads-held"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"plain"}]}"#;
    let mut document: PolicySpec = serde_json::from_str(document).expect("a document");
    document.bindings[0].shadow = Some(ShadowSpec::Profile("reads".into()));
    let built = built_of(&document);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let loads = stepped(4, 10.0);
    let read = read_at(&built, &asks(7, &members, Some(&loads)), Instant::now());
    assert_eq!(read, stepped_values(10.0), "what the shadow's stage read");
    let counted = built.engine.shadow_kinds(0);
    assert_eq!(counted.iter().sum::<u64>(), 1, "{counted:?}");
}

/// The copy carrying cells must return the decision time to the original request for lease issue.
#[test]
fn a_lease_is_issued_at_its_decisions_instant_where_cells_were_lent() {
    let built = built(&format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "signals":{{"held":{{"unit":"tokens"}}}},
            "profiles":{{"plain":{{"score":["hears-issue"],"pick":"best"}},
                         "reads":{{"score":["reads-held","hears-issue"],"pick":"best"}}}},
            "bindings":[{{"match":{{"model":"{PLAIN_MODEL}"}},"profile":"plain"}},
                        {{"match":{{"model":"*"}},"profile":"reads"}}]}}"#
    ));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let loads = stepped(4, 10.0);
    let now = Instant::now() + Duration::from_secs(1);
    let mut plain = asks(7, &members, Some(&loads));
    plain.request.facts.model = PLAIN_MODEL;
    let _ = decided_at(&built.engine, &plain, now);
    let plain = mem::take(&mut *built.issued.lock());
    assert!(built.read.lock().is_empty(), "no signal was read");
    assert!(!plain.is_empty() && !plain.contains(&0), "{plain:?}");

    let _ = decided_at(&built.engine, &asks(7, &members, Some(&loads)), now);
    assert_eq!(built.read.lock().len(), 4, "the signal was read");
    assert_eq!(*built.issued.lock(), plain, "the same instant");
}

/// With a maximum age and a row per rank, each pushed value expires relative to its own sample.
#[tokio::test]
async fn each_rank_that_is_a_row_reads_its_own_pushed_values() {
    let built = built(&reads(r#","max_age_ms":1000"#, "best"));
    let list: Arc<[Arc<dyn Worker>]> = [0, 1].map(rank_row).into();
    let members = PublishedList::new(Arc::clone(&list));
    let (monitor, channel) = monitor_over(&list);
    let start = Instant::now();
    monitor.apply_pushed_load(&list[0], 0, &pushes(5.0), start);
    monitor.apply_pushed_load(&list[1], 1, &pushes(7.0), start);
    let loads = published(&monitor, &channel);
    let ranks = |report: &WorkerLoadResponse| report.loads.len();
    let both = [0, 1].map(|at| loads.get(list[at].url()).map(ranks));
    assert_eq!(both, [Some(1); 2], "each row's report is its own rank's");
    let read = read_at(&built, &asks(7, &members, Some(&loads)), start);
    assert_eq!(read, [(0, Some(5.0)), (1, Some(7.0))]);

    let later = start + Duration::from_secs(2);
    monitor.apply_pushed_load(&list[0], 0, &pushes(6.0), later);
    let loads = published(&monitor, &channel);
    let read = read_at(&built, &asks(7, &members, Some(&loads)), later);
    assert_eq!(read, [(0, Some(6.0)), (1, None)]);
}

/// Here a push omitting both fixed token counts preserves their last values and sample times.
#[tokio::test]
async fn a_pushing_workers_token_counts_are_read_behind_a_record_that_leaves_them_out() {
    let built = built(&format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "signals":{{"kv_tokens_capacity":{{"unit":"tokens","max_age_ms":500}},
                        "kv_tokens_used":{{"unit":"tokens","max_age_ms":500}}}},
            "profiles":{{"p":{{"filter":["healthy",{ROOM}],
                               "score":["least-requests"],"pick":"best"}}}}}}"#
    ));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (monitor, channel) = monitor_over(&list);
    let start = Instant::now();
    for (worker, used) in list.iter().zip([900, 100]) {
        let states = common_proto::EngineLoad {
            num_used_tokens: Some(used),
            max_total_num_tokens: Some(1_000),
            ..Default::default()
        };
        monitor.apply_pushed_load(worker, 0, &states, start);
    }
    let core = common_proto::EngineLoad::default();
    for worker in list.iter() {
        monitor.apply_pushed_load(worker, 0, &core, start + Duration::from_millis(200));
    }
    let loads = published(&monitor, &channel);
    let (report, sampled) = loads.report(list[0].url()).expect("a report");
    let counts = (
        report.loads[0].num_used_tokens,
        report.loads[0].max_total_num_tokens,
    );
    assert_eq!(counts, (900, 1_000), "the entry keeps both figures");
    let picked = |seed: u64, after: u64| {
        let mut asks = asks(seed, &members, Some(&loads));
        asks.request.facts.prompt_tokens = 200;
        let now = sampled + Duration::from_millis(after);
        first_of(&decided_at(&built.engine, &asks, now))
    };
    // At 300 ms after the second push the counts are exactly 500 ms old. A millisecond
    // later neither worker shows room, so the soft filter keeps both.
    for seed in 0..16 {
        assert_eq!(picked(seed, 300), 1, "seed {seed}");
    }
    assert!((0..16).any(|seed| picked(seed, 301) == 0));
}

/// The maximum expires with the oldest rank sample. Dating both by the newest push would hide that.
#[tokio::test]
async fn a_worker_that_pushes_over_several_ranks_gives_one_value_until_a_rank_stops() {
    let built = built(&reads(r#","max_age_ms":1000,"across_ranks":"max""#, "best"));
    let list: Arc<[Arc<dyn Worker>]> = [wide(0, 2), ready_worker(&url(1), MODEL)].into();
    let members = PublishedList::new(Arc::clone(&list));
    let (monitor, channel) = monitor_over(&list);
    let start = Instant::now();
    monitor.apply_pushed_load(&list[0], 0, &pushes(5.0), start);
    monitor.apply_pushed_load(&list[0], 1, &pushes(7.0), start);
    monitor.apply_pushed_load(&list[1], 0, &pushes(9.0), start);
    let loads = published(&monitor, &channel);
    let ranks = |report: &WorkerLoadResponse| report.loads.len();
    let listed = [0, 1].map(|at| loads.get(&url(at)).map(ranks));
    assert_eq!(listed, [Some(2), Some(1)]);
    let read = read_at(&built, &asks(7, &members, Some(&loads)), start);
    assert_eq!(read, [(0, Some(7.0)), (1, Some(9.0))]);

    let later = start + Duration::from_secs(2);
    monitor.apply_pushed_load(&list[0], 0, &pushes(6.0), later);
    monitor.apply_pushed_load(&list[1], 0, &pushes(9.5), later);
    let loads = published(&monitor, &channel);
    let read = read_at(&built, &asks(7, &members, Some(&loads)), later);
    assert_eq!(read, [(0, None), (1, Some(9.5))]);
}

#[test]
fn rows_a_demand_leaves_read_their_own_signal_values() {
    use crate::engine::{DemandFacts, FixedFacts};

    let built = built(&reads("", "best"));
    let list = pool(4);
    let mut runtimes = [9, 7, 9, 7].into_iter();
    let members = PublishedList::with_facts(Arc::clone(&list), |_| FixedFacts {
        demands: DemandFacts {
            runtime: runtimes.next().expect("one runtime per worker"),
            ..DemandFacts::default()
        },
        ..FixedFacts::default()
    });
    let loads = stepped(4, 10.0);
    let mut asked = asks(7, &members, Some(&loads));
    asked.request.constraints.demands.runtime = 7;

    let decision = decided_at(&built.engine, &asked, Instant::now());
    assert!(decision.pick().is_some(), "{decision:?}");
    let mut read = mem::take(&mut *built.read.lock());
    read.sort_by_key(|&(place, _)| place);
    assert_eq!(read, [(1, Some(11.0)), (3, Some(13.0))]);
}

#[test]
fn a_labelled_bindings_request_reads_its_signal_of_the_workers_that_carry_the_labels() {
    let document = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "signals":{"held":{"unit":"tokens"}},
        "profiles":{"p":{"score":["reads-held"],"pick":"best"}},
        "bindings":[{"match":{"model":"*"},"labels":["tier=gold"],"profile":"p"}]}"#;
    let built = built(document);
    let gold = |at: usize| -> Arc<dyn Worker> {
        let worker = <BasicWorkerBuilder>::new(url(at))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(MODEL))
            .label("tier", "gold")
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    let plain = |at: usize| ready_worker(&url(at), MODEL);
    let list: Arc<[Arc<dyn Worker>]> = [plain(0), gold(1), plain(2), gold(3)].into();
    let members = PublishedList::new(Arc::clone(&list));
    let loads = stepped(4, 10.0);
    let read = read_at(&built, &asks(7, &members, Some(&loads)), Instant::now());
    assert_eq!(read, [(1, Some(11.0)), (3, Some(13.0))]);
}

/// The copy with cells must keep the binding chosen by the label logic for this short prompt.
#[test]
fn a_labelled_request_that_reads_a_signal_beside_a_request_field_takes_its_own_binding() {
    let document = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "signals":{"held":{"unit":"tokens"}},
        "profiles":{"p":{"score":["reads-held"],"pick":"best"},
                    "long":{"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"long"},
          {"match":{"model":"*"},"labels":["tier=gold"],"profile":"p"}]}"#;
    let built = built(document);
    let gold = |at: usize| -> Arc<dyn Worker> {
        let worker = <BasicWorkerBuilder>::new(url(at))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(MODEL))
            .label("tier", "gold")
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    let plain = |at: usize| ready_worker(&url(at), MODEL);
    let list: Arc<[Arc<dyn Worker>]> = [plain(0), gold(1), plain(2), gold(3)].into();
    let members = PublishedList::new(Arc::clone(&list));
    let loads = stepped(4, 10.0);
    let read = read_at(&built, &asks(7, &members, Some(&loads)), Instant::now());
    assert_eq!(read, [(1, Some(11.0)), (3, Some(13.0))]);
}
