//! Workers that join, leave and restart under a load above the fleet's room,
//! with the gateways under a controller: no request fails, and no worker
//! holds more requests than the spec's limit, by the workers' own receipts.
//! The gateways' retries are off, so a request the change cuts fails here
//! instead of being sent again to another worker.

use std::{
    io::Write,
    path::PathBuf,
    time::{Duration, SystemTime},
};

use crate::{
    bed::{Controllers, Decisions, Gateway, MockWorker, Programs, Retries},
    load::Load,
};

/// What happens to one worker of the fleet while the load runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Churn {
    /// A worker registers.
    Joins,
    /// A worker is deregistered at once; its process keeps serving.
    Removed,
    /// A worker is drained until it runs nothing, removed, its process
    /// ended and started again on its address, and it registers again.
    Restarted,
}

/// The requests one worker may hold: its room in the spec's filter and in
/// its load limit, which holds the rest in a queue.
const LIMIT: usize = 4;
/// The fleet at its largest; it starts one short where a worker joins.
const WORKERS: usize = 4;
const GATEWAYS: usize = 2;
/// The fleet answers `LIMIT * WORKERS / HOLD`, 40 a second: the load sends
/// half that, then one and a quarter times it around the change.
const HOLD: Duration = Duration::from_millis(400);
const STEADY_RATE: u32 = 20;
const OVER_RATE: u32 = 50;

const STEADY: usize = 2 * STEADY_RATE as usize;
/// Answers above the fleet's room: two seconds' worth before the change,
/// three after it.
const OVER_BEFORE: usize = 100;
const OVER_AFTER: usize = 150;

/// A queue that holds every request of the backlog.
const HELD: usize = 2000;
const HELD_WAIT_MS: u64 = 60_000;

const CASE: Duration = Duration::from_secs(180);

fn spec_text() -> String {
    format!(
        r#"apiVersion: smg.policy/v1
view:
  max_report_age_ms: 5000
profiles:
  default:
    filter:
      - healthy
      - not-overloaded
      - has-room:
          used: {{ candidate.in_flight: 1 }}
          capacity_per_worker: {LIMIT}
    score: [least-requests]
    pick: best
admissions:
  gate:
    load_limits:
      - used: {{ load.running: 1, sent.requests: 1 }}
        capacity_per_worker: {LIMIT}
    scheduler:
      mode: enforce
      retry_after_s: {{ min: 1, max: 5 }}
      queues:
        - size: {HELD}
          timeout_ms: {HELD_WAIT_MS}
bindings:
  - match: {{ model: "*" }}
    profile: default
    admission: gate
    overload: {{ enabled: true, shed_when_all_vetoed: false }}
"#
    )
}

/// The join loses no request; the joiner takes requests and holds its limit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg and mock-worker programs: cargo build -p smg -p mock-worker"]
async fn a_worker_that_joins_under_load_holds_its_limit_from_its_first_request() {
    churned_under_load(Churn::Joins).await;
}

/// The removal cuts none of the worker's requests, and none comes after them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg and mock-worker programs: cargo build -p smg -p mock-worker"]
async fn a_worker_removed_under_load_finishes_its_requests_and_takes_no_more() {
    churned_under_load(Churn::Removed).await;
}

/// The drain loses no request; the new life takes requests and holds its limit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg and mock-worker programs: cargo build -p smg -p mock-worker"]
async fn a_worker_drained_and_restarted_under_load_loses_no_request() {
    churned_under_load(Churn::Restarted).await;
}

async fn churned_under_load(churn: Churn) {
    let case = async {
        let programs = Programs::find().expect("the programs");
        let dir = tempfile::tempdir().expect("a temp dir");
        let log = |name: &str| -> PathBuf { dir.path().join(format!("{name}.log")) };
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, spec_text()).expect("the spec file");

        let controllers = Controllers::start(&spec, true)
            .await
            .expect("the controllers start");
        let mut workers = Vec::with_capacity(WORKERS);
        for n in 0..WORKERS {
            let worker = MockWorker::start(&programs, HOLD, &log(&format!("worker-{n}")))
                .await
                .expect("a mock worker");
            workers.push(worker);
        }
        // The worker that churns is the last one.
        let churned = WORKERS - 1;
        let urls: Vec<String> = workers.iter().map(|w| w.url().to_owned()).collect();
        let first: Vec<&str> = urls[..if churn == Churn::Joins {
            churned
        } else {
            WORKERS
        }]
            .iter()
            .map(String::as_str)
            .collect();
        let ids = controllers
            .register(&first)
            .await
            .expect("the registrations");
        controllers
            .caught_up(&ids)
            .await
            .expect("the standby holds the fleet");
        let mut gateways = Vec::with_capacity(GATEWAYS);
        for n in 0..GATEWAYS {
            let at = controllers.standby_address();
            let gateway = Gateway::start(
                &programs,
                at,
                &first,
                Retries::Off,
                &log(&format!("gateway-{n}")),
            )
            .await
            .expect("a gateway");
            gateways.push(gateway);
        }
        let load = Load::start(gateways.iter().map(Gateway::address).collect(), STEADY_RATE);
        load.until_answered(STEADY).await.expect("the steady load");
        let over_from = SystemTime::now();
        let decided_before = decisions(&gateways).await;
        load.set_rate(OVER_RATE);
        load.until_answered(OVER_BEFORE)
            .await
            .expect("the load above the fleet's room");

        let changed = SystemTime::now();
        let mut emptied = None;
        let mut old_life = None;
        match churn {
            Churn::Joins => {
                controllers
                    .register(&[urls[churned].as_str()])
                    .await
                    .expect("the joiner's registration");
            }
            Churn::Removed => {
                controllers
                    .deregister(ids[churned], false)
                    .await
                    .expect("the removal");
                // Also the bound that no request comes after it: one would keep it busy.
                emptied = Some(
                    workers[churned]
                        .until_idle()
                        .await
                        .expect("the removed worker runs nothing"),
                );
            }
            Churn::Restarted => {
                controllers
                    .deregister(ids[churned], true)
                    .await
                    .expect("the drain");
                emptied = Some(
                    workers[churned]
                        .until_idle()
                        .await
                        .expect("the drained worker runs nothing"),
                );
                // A drain needs a later removal (`docs/service.md`).
                controllers
                    .deregister(ids[churned], false)
                    .await
                    .expect("the removal behind the drain");
                controllers.gone(ids[churned]).await.expect("the removal");
                old_life = Some(
                    workers[churned]
                        .arrivals()
                        .await
                        .expect("the old life's arrivals"),
                );
                let worker = workers.pop().expect("the churned worker");
                workers.push(
                    worker
                        .restart(&programs, &log("worker-restarted"))
                        .await
                        .expect("the worker starts again"),
                );
                controllers
                    .register(&[urls[churned].as_str()])
                    .await
                    .expect("the registration of the new life");
            }
        }
        load.until_answered(OVER_AFTER)
            .await
            .expect("the load above the fleet's room");
        let outcomes = load.stop().await;
        let ended = SystemTime::now();
        let decided: Vec<Decisions> = decisions(&gateways)
            .await
            .iter()
            .zip(&decided_before)
            .map(|(now, then)| now.since(*then))
            .collect();
        let mut lives = Vec::with_capacity(WORKERS + 1);
        for worker in &workers {
            lives.push(worker.arrivals().await.expect("a worker's arrivals"));
        }
        let churned_life = lives.last().expect("the churned worker's arrivals");
        let churned_first_ms = churned_life
            .first()
            .and_then(|first| first.duration_since(changed).ok())
            .map(|after| after.as_millis());
        let emptied_ms = emptied
            .and_then(|at| at.duration_since(changed).ok())
            .map(|after| after.as_millis());
        lives.extend(old_life);
        let peaks: Vec<usize> = lives
            .iter()
            .map(|life| life.peak(over_from, ended))
            .collect();

        // A request a gateway places by itself is outside the leader's count:
        // it adds one to a worker at the most.
        let placed_alone = decided.iter().map(|d| d.alone()).sum::<u64>();
        let placed_alone = usize::try_from(placed_alone).expect("a count of requests");
        let failed = outcomes.failed();
        writeln!(
            std::io::stdout().lock(),
            "WORKER_CHURN churn={churn:?} requests={} failed={} \
             from_overload_alone={placed_alone} from_overload_by_controller={} \
             peaks={peaks:?} churned_first_ms={churned_first_ms:?} emptied_ms={emptied_ms:?}",
            outcomes.len(),
            failed.len(),
            decided.iter().map(|d| d.by_controller()).sum::<u64>(),
        )
        .expect("stdout");

        assert!(
            failed.is_empty(),
            "{} requests failed with the gateways' retries off: {:?}",
            failed.len(),
            &failed[..failed.len().min(5)]
        );
        assert!(
            peaks.iter().all(|peak| *peak <= LIMIT + placed_alone),
            "no worker holds more than {LIMIT} requests in any of its lives, but for the \
             {placed_alone} placed alone: {peaks:?} (the staying workers, the churned \
             worker's last life, then its old life)"
        );
        assert!(
            peaks.contains(&LIMIT),
            "some worker reaches its limit of {LIMIT}, so the bound above is tested: {peaks:?}"
        );
        match churn {
            Churn::Joins => assert!(churned_first_ms.is_some(), "the joiner takes requests"),
            Churn::Removed => {}
            Churn::Restarted => {
                assert!(churned_first_ms.is_some(), "the new life takes requests");
            }
        }
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

async fn decisions(gateways: &[Gateway]) -> Vec<Decisions> {
    let mut read = Vec::with_capacity(gateways.len());
    for gateway in gateways {
        read.push(gateway.decisions().await.expect("a gateway's metrics"));
    }
    read
}
