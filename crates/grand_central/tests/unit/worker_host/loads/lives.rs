//! A host's load monitor across a worker's lives and the monitor's own
//! stop: one life's report is never read for another, and a stop leaves
//! no report and no verdict behind.

use smg_worker::load::state::LoadSnapshot;
use tokio::time::timeout;

use super::*;

/// Long enough that no poll after a group's first falls inside a case.
/// The first finds no engine, so every report is a pushed one.
const QUIET: Duration = Duration::from_secs(3_600);
/// Far past the eviction's debounce: a passing case never waits this long.
const BOUND: Duration = Duration::from_secs(10);

fn restarted(url: &str) -> WorkerFacts {
    WorkerFacts {
        incarnation: 2,
        ..facts(url)
    }
}

fn waiting(waiting_requests: u32) -> EngineLoad {
    EngineLoad {
        waiting_requests,
        ..Default::default()
    }
}

/// A worker's next life at its URL reads no report of the life before
/// it. The replacement takes the earlier
/// life's report out of the snapshot, and a record its stream pushes
/// later writes nothing: only the life the registry holds writes the
/// URL's report. A snapshot handed out ahead of it is not changed.
#[tokio::test]
async fn a_workers_next_life_reads_no_report_of_the_life_before_it() {
    let replica = Replica::new();
    let (life, first) = replica.add(facts(URL));
    let monitor = load_monitor(&replica.objects, QUIET);
    let mut published = monitor.subscribe();
    monitor.start_event_loop();

    monitor.apply_pushed_load(&first, 0, &waiting(9), Instant::now());
    monitor.flush_pushed_for_test();
    let before = published.borrow_and_update().clone();
    let waits = |snapshot: &LoadSnapshot| {
        snapshot
            .get(URL)
            .map(WorkerLoadResponse::total_waiting_reqs)
    };
    assert_eq!(waits(&before), Some(9));

    let (next_life, next) = replica.add(restarted(URL));
    assert_ne!(life, next_life, "a restart is the next life");
    // The seen snapshot's guard holds the channel: it is let go at once.
    let gone = matches!(
        timeout(BOUND, published.wait_for(|now| waits(now).is_none())).await,
        Ok(Ok(_))
    );
    assert!(gone, "the earlier life's report stands for the next");
    assert_eq!(waits(&before), Some(9), "a published snapshot changed");

    // The earlier life's stream outlives it.
    monitor.apply_pushed_load(&first, 0, &waiting(7), Instant::now());
    monitor.flush_pushed_for_test();
    assert_eq!(waits(&monitor.load_snapshot()), None);

    monitor.apply_pushed_load(&next, 0, &waiting(2), Instant::now());
    monitor.flush_pushed_for_test();
    assert_eq!(waits(&monitor.load_snapshot()), Some(2));
}

/// A host's load monitor that stops publishes its snapshot empty and
/// takes every overload verdict off the objects. Its channel stands: a
/// reader handed it ahead of the stop reads the next start's reports.
#[tokio::test]
async fn a_hosts_stopped_monitor_leaves_no_report_and_no_verdict() {
    let mut replica = Replica::new();
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: None,
    };
    replica.objects =
        Arc::new(Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(defaults));
    let (_, worker) = replica.add(facts(URL));
    let monitor = load_monitor(&replica.objects, QUIET);
    let published = monitor.subscribe();
    let waits = || {
        published
            .borrow()
            .get(URL)
            .map(WorkerLoadResponse::total_waiting_reqs)
    };
    monitor.start_event_loop();
    assert!(monitor.loads_wanted(slice::from_ref(&worker)));

    monitor.apply_pushed_load(&worker, 0, &waiting(9), Instant::now());
    monitor.flush_pushed_for_test();
    assert!(worker.is_overloaded());
    assert_eq!(waits(), Some(9));

    monitor.stop().await;
    assert!(!worker.is_overloaded(), "a stop left a verdict standing");
    assert!(
        published.borrow().is_empty(),
        "a stop left a report standing"
    );

    monitor.start_event_loop();
    monitor.apply_pushed_load(&worker, 0, &waiting(3), Instant::now());
    monitor.flush_pushed_for_test();
    assert_eq!(waits(), Some(3));
    assert!(!worker.is_overloaded());
}

/// The engine's read of a worker's report, which a host without the
/// in-process engine does not build.
#[cfg(feature = "in-process")]
mod scored {
    use super::*;
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::records::{DecisionClock, Live, PoolRecords},
    };

    /// A decision taken as a worker restarts at its URL scores the next life
    /// by no report of the life before it. Until the monitor's eviction
    /// runs, its snapshot still holds that report under the URL.
    #[tokio::test]
    async fn a_decision_scores_a_restarted_worker_by_no_report_of_its_last_life() {
        let replica = Replica::new();
        let (_, first) = replica.add(facts(URL));
        let monitor = load_monitor(&replica.objects, QUIET);
        monitor.start_event_loop();
        monitor.apply_pushed_load(&first, 0, &waiting(9), Instant::now());
        monitor.flush_pushed_for_test();

        // Nothing awaits from here: the monitor's eviction has not run.
        let (_, next) = replica.add(restarted(URL));
        let loads = monitor.load_snapshot();
        assert_eq!(
            loads
                .report_or_kept_for_worker(&first)
                .map(|(load, _)| load.total_waiting_reqs()),
            Some(9),
            "the snapshot still holds the first life's report"
        );
        assert!(loads.report_or_kept_for_worker(&next).is_none());
        let mut document = PolicySpec::preset("least_load").expect("a built-in preset");
        document.generation = 1;
        let spec = AppliedSpec::validate(&document).expect("the preset validates");
        let clock = DecisionClock::new();
        let workers = [next];
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
        let singly = pool.read(&workers, &live, 0).expect("a row");
        assert_eq!(
            singly.load.map(|load| load.queued),
            None,
            "a single read scores the next life by its last life's report"
        );
        let mut rows = Vec::new();
        let (written, _) = pool.write(&workers, &live, &mut rows);
        let queued = written[0].load.map(|load| load.queued);
        assert_eq!(
            queued, None,
            "the next life is scored by its last life's report"
        );
    }

    /// A decision's signal cells read no named value of a restarted worker's
    /// last life before the monitor evicts the old URL entry.
    #[tokio::test]
    async fn a_decisions_signal_cells_read_no_report_of_a_restarted_workers_last_life() {
        let replica = Replica::new();
        let (_, first) = replica.add(facts(URL));
        let monitor = load_monitor(&replica.objects, QUIET);
        monitor.start_event_loop();
        let loaded = EngineLoad {
            waiting_requests: 1,
            num_used_tokens: Some(400),
            max_total_num_tokens: Some(1_000),
            ..Default::default()
        };
        monitor.apply_pushed_load(&first, 0, &loaded, Instant::now());
        monitor.flush_pushed_for_test();

        let (_, next) = replica.add(restarted(URL));
        let loads = monitor.load_snapshot();
        let (first_load, _) = loads
            .report_or_kept_for_worker(&first)
            .expect("the snapshot still holds the first life's report");
        assert_eq!(first_load.loads[0].num_used_tokens, 400);
        assert_eq!(first_load.loads[0].max_total_num_tokens, 1_000);
        assert!(loads.report_or_kept_for_worker(&next).is_none());
        let document: PolicySpec = serde_json::from_str(
            r#"{"apiVersion":"smg.policy/v1","generation":1,
                "signals":{"kv_tokens_capacity":{"unit":"tokens"},
                           "kv_tokens_used":{"unit":"tokens"}},
                "profiles":{"p":{"filter":["healthy",{"has-room":{
                    "used":{"signal.kv_tokens_used":1},
                    "capacity_per_worker":"signal.kv_tokens_capacity"}}],
                    "pick":"random"}}}"#,
        )
        .expect("a well-formed document");
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let clock = DecisionClock::new();
        let workers = [next];
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
        let lent = pool.cells(&workers, &live).expect("held cells");
        let row = lent.cells().expect("cells").row(0).expect("a row of cells");
        assert_eq!(
            row.len(),
            2,
            "the cells hold no column for the document's two signals"
        );
        assert!(
            row.iter().all(|cell| cell.is_none()),
            "the next life's signal cells read its last life's report"
        );
    }
}
