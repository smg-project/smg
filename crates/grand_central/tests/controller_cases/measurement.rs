//! The resident memory of a serving controller as workers fill its store:
//! measurements, run by name.

use std::{
    cell::Cell,
    io::Write,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use smg_grand_central::{
    engine::Role,
    service::controller::{Controller, State},
    store::{HealthPolicy, Registrant, WorkerFacts},
};
use tokio::sync::{oneshot, Mutex};

use crate::{config, net::vm_rss_kib};

/// `VmRSS` is the whole process's: one measurement at a time.
static MEASURING: Mutex<()> = Mutex::const_new(());

/// Whether a case measured earlier in this process: memory it freed can stay
/// resident, so an absolute row read after it is not the controller's.
static MEASURED: AtomicBool = AtomicBool::new(false);

/// The registration of worker `i`: the row both measurements here count.
/// Unprobed, as a probe of its made-up address would put a failing lookup
/// and connect into the samples.
fn stated_worker(i: u32) -> WorkerFacts {
    let key = format!("http://worker-{i}.fleet:8000");
    WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role: Role::Single,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        max_running: Some(256),
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    }
}

/// The Numbers table's resident rows: the controller serving idle, then with
/// a thousand workers in its store. The bytes a worker here include the
/// replication ring's copy of each registration's event, since 1,000 is inside
/// `WATCHED_EVENTS` (4,096). A measurement, run by name with `--ignored`; it
/// prints and asserts only that the feed landed. It refuses to run after
/// another measurement in the same process.
#[tokio::test]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn rss_idle_and_with_a_thousand_workers_in_the_store() {
    const WORKERS: u32 = 1_000;
    let _alone = MEASURING.lock().await;
    assert!(
        !MEASURED.swap(true, Ordering::Relaxed),
        "another measurement ran first in this process: run this one by name with --exact"
    );
    let controller = Controller::bind(config()).await.expect("bind");
    let (store, holder) = (controller.store(), controller.workers());
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let feed = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        tokio::time::sleep(Duration::from_millis(200)).await;
        let idle = vm_rss_kib();
        assert_ne!(idle, 0, "no VmRSS in /proc: Linux only");
        for i in 0..WORKERS {
            let change = holder.upsert(&store, stated_worker(i), Registrant::Control);
            change.expect("the store took the registration");
            tokio::task::yield_now().await;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        let fed = vm_rss_kib();
        assert_ne!(fed, 0, "no VmRSS in /proc: Linux only");
        // The cut copies every row, so it comes after the sample.
        let cut = holder.checkpoint(&store);
        assert_eq!(cut.rows.len(), WORKERS as usize);
        drop(cut);
        let bytes_a_worker = (fed as i64 - idle as i64) * 1024 / i64::from(WORKERS);
        let mut out = std::io::stdout();
        writeln!(out, "RSS_IDLE_KIB {idle}").expect("stdout");
        writeln!(out, "RSS_1K_WORKERS_KIB {fed}").expect("stdout");
        writeln!(
            out,
            "RESULT metric=gc_controller_bytes_a_worker_at_1k value={bytes_a_worker} unit=bytes"
        )
        .expect("stdout");
        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, feed);
    served.expect("a clean stop");
}

/// The bytes a registered worker row adds to a serving controller, from the
/// fleet sizes in `FULL_STEPS`; `spread` is the range of the step slopes.
/// The rows are never polled: their made-up hosts get no connect signal.
/// Every step is past the replication log's ring, which holds a row's copy
/// for each of its last 4,096 events and so adds to the early steps only.
/// `SMG_GC_MEASURE_FAST=1` takes `FAST_STEPS`. Linux only: it refuses where
/// `/proc` gives no `VmRSS`, past 300 s, or above 4 GiB.
#[tokio::test]
#[ignore = "a measurement, run by name"]
async fn bytes_a_worker_adds_between_five_and_ten_thousand_workers() {
    const FULL_STEPS: [u32; 4] = [5_500, 7_000, 8_500, 10_000];
    const FAST_STEPS: [u32; 4] = [4_500, 5_000, 5_500, 6_000];
    // Past the ring: `WATCHED_EVENTS`, src/service/controller/replication/mod.rs.
    const { assert!(FAST_STEPS[0] > 4_096 && FULL_STEPS[0] > 4_096) };
    const LIMIT: Duration = Duration::from_secs(300);
    const MOST_KIB: u64 = 4 * 1024 * 1024;
    let _alone = MEASURING.lock().await;
    // An offset from an earlier case leaves the slopes alone.
    MEASURED.store(true, Ordering::Relaxed);
    let fast = std::env::var("SMG_GC_MEASURE_FAST").is_ok_and(|fast| fast == "1");
    let (steps, mode) = if fast {
        (FAST_STEPS, " mode=fast")
    } else {
        (FULL_STEPS, "")
    };
    let controller = Controller::bind(config()).await.expect("bind");
    let (store, holder) = (controller.store(), controller.workers());
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let feed = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let reached = Cell::new(0);
        let fill = async {
            let mut samples = [0; 4];
            for (sample, &workers) in samples.iter_mut().zip(&steps) {
                for i in reached.get()..workers {
                    let change = holder.upsert(&store, stated_worker(i), Registrant::Control);
                    change.expect("the store took the registration");
                    reached.set(i + 1);
                    // A turn for the registry's subscribers to read the
                    // event, and for the limit to end the feed.
                    tokio::task::yield_now().await;
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
                *sample = vm_rss_kib();
                assert_ne!(
                    *sample, 0,
                    "no VmRSS in /proc at {workers} workers: Linux only"
                );
            }
            samples
        };
        let samples = tokio::time::timeout(LIMIT, fill).await.unwrap_or_else(|_| {
            panic!("the feed ran past {LIMIT:?}, at {} workers", reached.get())
        });
        // The cut copies every row, so it comes after the last sample.
        let cut = holder.checkpoint(&store);
        assert_eq!(cut.rows.len(), steps[3] as usize, "the feed landed");
        drop(cut);
        assert!(
            samples[3] <= MOST_KIB,
            "{} KiB resident at {} workers, above 4 GiB",
            samples[3],
            steps[3]
        );
        let bytes_a_worker = |from: usize, to: usize| {
            let added_kib = samples[to] as i64 - samples[from] as i64;
            added_kib * 1024 / i64::from(steps[to] - steps[from])
        };
        let mut slopes = [
            bytes_a_worker(0, 1),
            bytes_a_worker(1, 2),
            bytes_a_worker(2, 3),
        ];
        slopes.sort_unstable();
        let mut out = std::io::stdout();
        for (workers, kib) in steps.iter().zip(samples) {
            writeln!(out, "rss_kib workers={workers} value={kib}").expect("stdout");
        }
        writeln!(
            out,
            "RESULT metric=gc_controller_bytes_a_worker{mode} value={} unit=bytes spread={}",
            bytes_a_worker(0, 3),
            slopes[2] - slopes[0]
        )
        .expect("stdout");
        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, feed);
    served.expect("a clean stop");
}
