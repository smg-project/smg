use smg_worker::{
    common_proto::EngineLoad,
    load::{monitor::poll_group_once_for_test, state::URL_LOOKUPS},
    model_card::ModelCard,
    test_support::{counting_url_reads, LoadReaders, WorkerMonitor, WorkerRegistry},
    worker::{ConnectionMode, WorkerGroupKey},
};

use super::*;

/// The window each worker of [`reported_fleet`] is bounded by.
const WINDOWS: [u32; 5] = [3, 4, 5, 6, 0];

fn limited(limit: &str) -> AppliedSpec {
    let document = format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"filter":["healthy",
            {{"has-capacity":{{"limits":[{{"limit":{limit},
                "metrics":[{{"name":"candidate.in_flight"}}]}}]}}}}],"pick":"random"}}}}}}"#
    );
    applied_of(serde_json::from_str(&document).expect("a well-formed document"))
}

/// A busy worker whose report states its window, a busy one whose newest report misses a rank's
/// window, an idle one that a failed poll set aside, a label with no report, and neither.
async fn reported_fleet(
    list: &str,
    wrap: impl Fn(Arc<dyn Worker>) -> Arc<dyn Worker>,
) -> (Vec<Arc<dyn Worker>>, Arc<LoadSnapshot>) {
    let registry = Arc::new(WorkerRegistry::new());
    let labels = [Some("9"), None, None, Some("6"), None];
    let workers: Vec<Arc<dyn Worker>> = labels
        .into_iter()
        .enumerate()
        .map(|(at, label)| {
            let mut worker = <BasicWorkerBuilder>::new(format!("grpc://{list}-{at}:8000"))
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new(MODEL))
                .health_config(no_health_check());
            if let Some(window) = label {
                worker = worker.label("max_num_seqs", window);
            }
            let worker = worker.build();
            worker.set_status(WorkerStatus::Ready);
            let worker = wrap(Arc::new(worker));
            registry.register(Arc::clone(&worker)).expect("registered");
            worker
        })
        .collect();
    let readers = Arc::new(LoadReaders::Aware);
    let monitor = Arc::new(WorkerMonitor::new(registry, readers, 1, false, false));
    let received = tokio::time::Instant::now().into_std();
    let push = |at: usize, rank: i32, ranks: u32, running: u32, window: u32| {
        let record = EngineLoad {
            running_requests: running,
            max_running_requests: window,
            dp_rank_count: Some(ranks),
            ..Default::default()
        };
        monitor.apply_pushed_load(&workers[at], rank, &record, received);
        monitor.flush_pushed_for_test();
    };
    push(0, 0, 1, 1, 3);
    push(1, 0, 2, 1, 2);
    push(1, 1, 2, 1, 2);
    push(1, 1, 2, 1, 0);
    push(2, 0, 1, 0, 5);
    let group = WorkerGroupKey {
        model_id: MODEL.into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Grpc,
    };
    let every = Duration::from_secs(1);
    poll_group_once_for_test(&monitor, &group, every, received + 2 * every).await;
    let loads = monitor.load_snapshot();
    let stated = |at: usize| {
        let row = loads.scored_row_for(workers[at].as_ref());
        row.map(|row| row.summary.max_running)
    };
    let scored: Vec<_> = (0..workers.len()).map(stated).collect();
    assert_eq!(scored, [Some(3), Some(0), None, None, None]);
    monitor.stop().await;
    (workers, loads)
}

/// A wrapped worker has no slot: its rows are looked up by URL.
fn unslotted(worker: Arc<dyn Worker>) -> Arc<dyn Worker> {
    counting_url_reads(worker, Arc::default())
}

#[derive(Debug, PartialEq, Eq)]
struct Read {
    road: &'static str,
    windows: Vec<u32>,
    url_lookups: usize,
    summed: u32,
}

/// Every road by which a decision comes to rows of `loads`, each over records of its own.
fn roads(
    spec: &AppliedSpec,
    clock: &DecisionClock,
    (workers, loads): (&[Arc<dyn Worker>], &Arc<LoadSnapshot>),
) -> Vec<Read> {
    let live = Live::at(spec.engine(), clock, Instant::now(), Some(loads), None);
    let read = |road, rows: &dyn Fn(&PoolRecords) -> Vec<Candidate>| {
        let pool = PoolRecords::new(workers, spec, clock);
        URL_LOOKUPS.set(0);
        REPORTS_SUMMED.set(0);
        let rows = rows(&pool);
        Read {
            road,
            windows: rows.iter().map(|row| row.running_window).collect(),
            url_lookups: URL_LOOKUPS.get(),
            summed: REPORTS_SUMMED.get(),
        }
    };
    let write = |pool: &PoolRecords| pool.write(workers, &live, &mut Vec::new()).0.to_vec();
    let kept = |pool: &PoolRecords| {
        let _hold = pool.hold_conversion();
        let mut kept = KeptRows::default();
        let prep = pool.prepare_kept((workers, &live), (&mut kept, false, true));
        pool.finish_kept((workers, &live), &mut kept, prep)
            .0
            .to_vec()
    };
    let one_by_one = |pool: &PoolRecords| {
        let at = |at| pool.read(workers, &live, at).expect("a listed worker");
        (0..workers.len() as u32).map(at).collect()
    };
    let drawn = |pool: &PoolRecords| {
        let singly = Singly::new(pool, workers, &live);
        let draw = |fixed: &Candidate| {
            let mut row = Candidate::default();
            singly.write(fixed, &mut row);
            row
        };
        pool.fixed().iter().map(draw).collect()
    };
    vec![
        read("converted", &write),
        read("one by one", &one_by_one),
        read("drawn", &drawn),
        read("claim taken", &|pool| {
            let _hold = pool.hold_conversion();
            write(pool)
        }),
        read("claim taken, kept rows", &kept),
    ]
}

/// What [`roads`] gives. `url_lookups` are of a road that reads by slot where it can, then of one
/// under a taken claim.
fn all_roads(windows: [u32; 5], url_lookups: [usize; 2], summed: u32) -> Vec<Read> {
    let [by_slot, claimed] = url_lookups;
    let roads = [
        ("converted", by_slot),
        ("one by one", by_slot),
        ("drawn", by_slot),
        ("claim taken", claimed),
        ("claim taken, kept rows", claimed),
    ];
    let read = |(road, url_lookups)| Read {
        road,
        windows: windows.to_vec(),
        url_lookups,
        summed,
    };
    roads.into_iter().map(read).collect()
}

#[tokio::test(start_paused = true)]
async fn a_running_window_comes_with_its_row_in_one_look_up_on_every_road() {
    let spec = limited(r#""load.max_running""#);
    let clock = DecisionClock::new();
    let (workers, loads) = reported_fleet("unslotted", unslotted).await;
    assert!(PoolRecords::new(&workers, &spec, &clock).states.is_empty());
    let read = roads(&spec, &clock, (&workers, &loads));
    assert_eq!(read, all_roads(WINDOWS, [5, 5], 0));

    let (workers, loads) = reported_fleet("slotted", |worker| worker).await;
    assert!(!PoolRecords::new(&workers, &spec, &clock).states.is_empty());
    let read = roads(&spec, &clock, (&workers, &loads));
    assert_eq!(read, all_roads(WINDOWS, [0, 5], 0));

    // An instant the packed clock cannot hold: each of the two scored reports is looked up again
    // and summed.
    let unpacked = DecisionClock {
        origin_packed: i64::MIN,
        ..DecisionClock::new()
    };
    let read = roads(&spec, &unpacked, (&workers, &loads));
    assert_eq!(read, all_roads(WINDOWS, [2, 7], 2));
}

#[tokio::test(start_paused = true)]
async fn a_limit_by_no_running_window_reads_none() {
    let spec = limited("100");
    let clock = DecisionClock::new();
    let (workers, loads) = reported_fleet("fixed-unslotted", unslotted).await;
    let read = roads(&spec, &clock, (&workers, &loads));
    assert_eq!(read, all_roads([0; 5], [5, 5], 0));

    let (workers, loads) = reported_fleet("fixed-slotted", |worker| worker).await;
    let read = roads(&spec, &clock, (&workers, &loads));
    assert_eq!(read, all_roads([0; 5], [0, 5], 0));
}
