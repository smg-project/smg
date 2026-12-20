use std::{
    collections::HashMap,
    future::Future,
    net::{Ipv4Addr, SocketAddr},
    sync::Arc,
    time::Duration,
};

use smg_grand_central::{
    document::{operator::SpecRejected, AppliedSpec, PolicySpec, SpecError},
    engine::{
        Candidate, InProcess, LentList, ListCell, LoadRow, PlaceRequest, RequestFacts, Scorer,
        TieBand, Unplaced, WorkerLists, WorkerRule,
    },
    service::controller::{Config, Controller, Error, Listener, Scope},
    stages::StageRegistry,
};
use smg_worker::{
    identity::basic::Worker,
    load::state::{one_rank_load, TestFeed},
    test_support::ready_worker,
    worker::{WorkerLoadResponse, WorkerStatus},
};

use super::{stages, Pack};

const POLICY: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/policy.yaml"));

const POLICY_FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/policy.yaml");

const MODEL: &str = "a-model";

fn read(document: &str) -> PolicySpec {
    serde_yaml::from_str(document).expect("a well-formed document")
}

fn applied_in(document: &str, stages: &StageRegistry) -> AppliedSpec {
    AppliedSpec::validate_in(&read(document), stages, &[])
        .expect("the document names stages this build holds")
}

fn applied(document: &str) -> AppliedSpec {
    applied_in(document, &stages().expect("the scorer's name is free"))
}

struct Fleet {
    engine: &'static InProcess,
    workers: Arc<[Arc<dyn Worker>]>,
    cell: ListCell,
    loads: TestFeed,
    reports: HashMap<String, WorkerLoadResponse>,
    busy: Arc<dyn Worker>,
    idle: Arc<dyn Worker>,
}

impl Fleet {
    fn new() -> Self {
        Self::under(applied(POLICY))
    }

    fn under(spec: AppliedSpec) -> Self {
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        let loads = TestFeed::attached_to(|channel| {
            if let Some(channel) = channel {
                engine.set_loads(channel);
            }
        });
        let busy = ready_worker("http://busy:8000", MODEL);
        let idle = ready_worker("http://idle:8000", MODEL);
        let mut fleet = Self {
            engine,
            workers: Vec::new().into(),
            cell: ListCell::default(),
            loads,
            reports: HashMap::new(),
            busy: Arc::clone(&busy),
            idle: Arc::clone(&idle),
        };
        fleet.join(busy, Some(3));
        fleet.join(idle, Some(0));
        fleet
    }

    fn join(&mut self, worker: Arc<dyn Worker>, running: Option<i32>) {
        let listed = self.workers.iter().cloned();
        self.workers = listed.chain([Arc::clone(&worker)]).collect();
        self.cell = ListCell::default();
        self.engine.joined(worker.url());
        if let Some(running) = running {
            self.report(&worker, running);
        }
    }

    fn report(&mut self, worker: &Arc<dyn Worker>, running: i32) {
        let mut report = one_rank_load(0, 0.0, 0.0);
        for rank in &mut report.loads {
            rank.num_running_reqs = running;
        }
        self.reports.insert(worker.url().to_owned(), report);
        self.loads.publish(&self.reports);
    }

    fn pick(&self) -> Option<String> {
        self.pick_where(None)
    }

    fn fills(&self, worker: &Arc<dyn Worker>) -> bool {
        (0..8).all(|_| self.pick().as_deref() == Some(worker.url()))
    }

    fn pick_where(&self, admits: Option<WorkerRule<'_>>) -> Option<String> {
        self.place(admits).ok()
    }

    fn place(&self, admits: Option<WorkerRule<'_>>) -> Result<String, Unplaced> {
        let lent = LentList::of(&self.workers, &self.cell);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        request.admits = admits;
        let placement = self.engine.place(&request)?;
        Ok(placement.worker.url().to_owned())
    }
}

async fn beside_its_task(engine: &'static InProcess, case: impl Future<Output = ()>) {
    tokio::select! {
        biased;
        () = engine.run() => {}
        () = case => {}
    }
}

async fn seen() {
    tokio::time::sleep(Duration::from_millis(1)).await;
}

#[tokio::test(start_paused = true)]
async fn the_workers_load_reports_and_health_shape_the_decision() {
    let fleet = Fleet::new();
    let case = async {
        seen().await;
        assert!(fleet.fills(&fleet.busy));
        fleet.busy.set_status(WorkerStatus::NotReady);
        assert_eq!(fleet.pick().as_deref(), Some(fleet.idle.url()));
        fleet.idle.set_status(WorkerStatus::NotReady);
        match fleet.place(None) {
            Err(Unplaced::Shed { emptied_by, .. }) => assert_eq!(emptied_by, "healthy"),
            other => panic!("the request was answered {other:?}"),
        }
    };
    beside_its_task(fleet.engine, case).await;
}

#[test]
fn the_scorer_scores_a_workers_share_of_the_busiest_and_ties_an_idle_fleet() {
    let row = |running: Option<u32>| {
        let mut candidate = Candidate::default();
        candidate.load = running.map(|running| {
            let mut load = LoadRow::default();
            load.running = running;
            load
        });
        candidate
    };
    let scores = |rows: &[Candidate]| {
        let kept: Vec<u32> = (0..).take(rows.len()).collect();
        let mut out = vec![0.0_f32; rows.len()];
        let band = Pack.score(&RequestFacts::default(), rows, &kept, &mut out);
        assert_eq!(band, TieBand::NORMALIZED);
        out
    };
    let busy = [row(Some(4)), row(Some(1)), row(None)];
    assert_eq!(scores(&busy), [1.0, 0.25, 0.0]);
    let idle = [row(Some(0)), row(None), row(Some(0))];
    assert_eq!(scores(&idle), [1.0, 1.0, 1.0]);
}

#[tokio::test(start_paused = true)]
async fn a_worker_that_joins_late_is_in_force_at_once() {
    let mut fleet = Fleet::new();
    let engine = fleet.engine;
    let case = async {
        seen().await;
        assert!(fleet.fills(&fleet.busy));
        let late = ready_worker("http://late:8000", MODEL);
        fleet.join(Arc::clone(&late), Some(5));
        seen().await;
        assert!(fleet.fills(&late));
    };
    beside_its_task(engine, case).await;
}

#[tokio::test(start_paused = true)]
async fn a_worker_with_no_report_counts_as_idle_and_an_idle_fleet_ties() {
    let mut fleet = Fleet::new();
    let engine = fleet.engine;
    let case = async {
        let unreported = ready_worker("http://unreported:8000", MODEL);
        fleet.join(Arc::clone(&unreported), None);
        seen().await;
        assert!(fleet.fills(&fleet.busy));
        let busy = Arc::clone(&fleet.busy);
        fleet.report(&busy, 0);
        seen().await;
        let picks: Vec<_> = (0..64).map(|_| fleet.pick()).collect();
        for worker in [&fleet.busy, &fleet.idle, &unreported] {
            let address = Some(worker.url().to_owned());
            assert!(picks.contains(&address), "{} took no pick", worker.url());
        }
    };
    beside_its_task(engine, case).await;
}

#[tokio::test(start_paused = true)]
async fn a_routes_own_rule_takes_a_worker_out_for_its_requests_alone() {
    let fleet = Fleet::new();
    let case = async {
        seen().await;
        assert!(fleet.fills(&fleet.busy));
        let refused = fleet.busy.url().to_owned();
        let rule = |worker: &dyn Worker| worker.url() != refused;
        let ruled = fleet.pick_where(Some(&rule));
        assert_eq!(ruled.as_deref(), Some(fleet.idle.url()));
        assert!(fleet.fills(&fleet.busy));
    };
    beside_its_task(fleet.engine, case).await;
}

#[tokio::test(start_paused = true)]
async fn a_worker_judged_overloaded_is_passed_over_and_the_next_opens() {
    let fleet = Fleet::new();
    let case = async {
        seen().await;
        assert!(fleet.fills(&fleet.busy));
        fleet.busy.set_overloaded(true);
        assert_eq!(fleet.pick().as_deref(), Some(fleet.idle.url()));
        fleet.busy.set_overloaded(false);
        assert!(fleet.fills(&fleet.busy));
    };
    beside_its_task(fleet.engine, case).await;
}

#[test]
fn the_document_declares_the_load_reports_its_scorer_reads() {
    assert!(applied(POLICY).needs().loads);
}

#[test]
fn the_stock_build_refuses_the_document_by_the_scorers_name() {
    match read(POLICY).validate() {
        Err(SpecError::UnknownScorer { name, .. }) => assert_eq!(name, "pack"),
        other => panic!("the stock build read the document as {other:?}"),
    }
}

fn config() -> Config {
    let loopback = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
    let listener = |name: &str, scopes: &[Scope]| {
        Listener::of(name.to_owned(), loopback, scopes.to_vec(), None)
    };
    Config::of(
        "example-0".to_owned(),
        vec![
            listener("gateway", &[Scope::Gateway]),
            listener("control", &[Scope::Control]),
            listener("replication", &[Scope::Replication]),
        ],
        loopback,
    )
}

#[tokio::test]
async fn a_controller_handed_the_document_runs_it_and_it_decides_over_a_worker_list() {
    let stages = stages().expect("the scorer's name is free");
    let mut own = Controller::bind_with(config(), stages)
        .await
        .expect("binds");
    own.spec_file(POLICY_FILE).await.expect("the document runs");
    assert_eq!(own.store().snapshot().spec().generation(), 1);
    let fleet = Fleet::under(applied_in(POLICY, own.stage_registry()));
    let case = async {
        seen().await;
        assert!(fleet.fills(&fleet.busy));
        fleet.busy.set_overloaded(true);
        assert_eq!(fleet.pick().as_deref(), Some(fleet.idle.url()));
    };
    beside_its_task(fleet.engine, case).await;
    let mut stock = Controller::bind(config()).await.expect("binds");
    match stock.spec_file(POLICY_FILE).await {
        Err(Error::SpecFile {
            source: SpecRejected::Invalid(SpecError::UnknownScorer { name, .. }),
            ..
        }) => assert_eq!(name, "pack"),
        other => panic!("the stock controller read the file as {other:?}"),
    }
}

#[tokio::test]
async fn a_controller_bound_with_these_stages_judges_the_document_by_them() {
    let stages = stages().expect("the scorer's name is free");
    let own = Controller::bind_with(config(), stages)
        .await
        .expect("binds");
    assert!(read(POLICY).validate_in(own.stage_registry(), &[]).is_ok());
    let stock = Controller::bind(config()).await.expect("binds");
    match read(POLICY).validate_in(stock.stage_registry(), &[]) {
        Err(SpecError::UnknownScorer { name, .. }) => assert_eq!(name, "pack"),
        other => panic!("the stock controller read the document as {other:?}"),
    }
}
