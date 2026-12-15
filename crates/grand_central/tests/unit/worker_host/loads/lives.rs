//! A host's load monitor across a worker's lives and the monitor's own
//! stop: one life's report is never read for another, and a stop leaves
//! no report and no verdict behind.

use smg_worker::load::state::LoadSnapshot;
use tokio::time::timeout;

use super::*;

/// Long enough that no poll after a group's first falls inside a case.
/// The first finds no engine, so every report is a pushed one.
const QUIET: Duration = Duration::from_secs(3_600);
/// Far past any wait a passing case makes.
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
/// it. The replacement takes the earlier life's report out of the
/// snapshot, and a record its stream pushes later writes nothing: only
/// the life the registry holds writes the URL's report. A snapshot
/// handed out ahead of it is not changed.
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
    // The monitor starts the successor idle in place of the earlier report.
    // The seen snapshot's guard holds the channel: it is let go at once.
    let started = matches!(
        timeout(
            BOUND,
            published.wait_for(|now| now.sample_for(&next).is_some_and(|sample| sample.starting))
        )
        .await,
        Ok(Ok(_))
    );
    assert!(started, "the next life was not started in its place");
    assert_eq!(waits(&published.borrow()), None);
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
/// takes every overload verdict off the objects, a pushing worker's and a
/// bystander's. Its channel stands: a reader handed it ahead of the stop
/// reads the next start's reports.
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
    let (_, bystander) = replica.add(facts("http://bystander:8000"));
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
    bystander.set_overloaded(true);
    assert!(worker.is_overloaded());
    assert_eq!(waits(), Some(9));

    monitor.stop().await;
    assert!(!worker.is_overloaded(), "a stop left a verdict standing");
    assert!(!bystander.is_overloaded(), "a stop left a verdict standing");
    assert!(
        published.borrow().is_empty(),
        "a stop left a report standing"
    );

    monitor.start_event_loop();
    monitor.apply_pushed_load(&worker, 0, &waiting(12), Instant::now());
    monitor.flush_pushed_for_test();
    assert_eq!(waits(), Some(12));
    assert!(worker.is_overloaded(), "the next start judged no worker");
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
    /// by no report of the life before it. Until the monitor replaces it,
    /// its snapshot still holds that report under the URL.
    #[tokio::test]
    #[ignore = "finding: a decision scores a restarted worker by its last life's report until the monitor replaces it"]
    async fn a_decision_scores_a_restarted_worker_by_no_report_of_its_last_life() {
        let replica = Replica::new();
        let (_, first) = replica.add(facts(URL));
        let monitor = load_monitor(&replica.objects, QUIET);
        monitor.start_event_loop();
        monitor.apply_pushed_load(&first, 0, &waiting(9), Instant::now());
        monitor.flush_pushed_for_test();

        // Nothing awaits from here: the monitor has not seen the replacement.
        let (_, next) = replica.add(restarted(URL));
        let loads = monitor.load_snapshot();
        assert!(loads.report_or_kept_for(&next).is_none());
        let mut document = PolicySpec::preset("least_load").expect("a built-in preset");
        document.generation = 1;
        let spec = AppliedSpec::validate(&document).expect("the preset validates");
        let clock = DecisionClock::new();
        let workers = [next];
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
        let mut rows = Vec::new();
        let (written, _) = pool.write(&workers, &live, &mut rows);
        let queued = written[0].load.map(|load| load.queued);
        assert_eq!(
            queued, None,
            "the next life is scored by its last life's report"
        );
    }
}
