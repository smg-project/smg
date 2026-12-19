use std::time::Duration;

use smg_worker::load::state::one_rank_load;
use tokio::task::JoinSet;

use super::*;
use crate::{
    engine::{
        decision::Target,
        view::{Candidate, LoadRow, WireModes},
    },
    service::controller::decision_slots::tests::{holder, preset, ready},
    tracking::{
        dispatch_credit::ReportedSends,
        lease::{Lease, Side},
    },
};

/// A channel nobody publishes on, with an empty snapshot: a case's
/// deciders read no load report.
pub(in crate::service::controller) fn silent() -> LoadReceiver {
    watch::channel(Arc::new(LoadSnapshot::default())).1
}

#[test]
fn a_thread_holds_the_snapshot_the_monitor_last_published() {
    let first = Arc::new(LoadSnapshot::default());
    let (monitor, channel) = watch::channel(Arc::clone(&first));
    let mut loads = FrameLoads::of(channel);
    assert!(Arc::ptr_eq(loads.newest(), &first));
    // A publication: the next read holds it, and so does the one after.
    let second = Arc::new(LoadSnapshot::default());
    monitor.send_replace(Arc::clone(&second));
    assert!(Arc::ptr_eq(loads.newest(), &second));
    assert!(Arc::ptr_eq(loads.newest(), &second));
    // Two publications between two reads: the newest alone is held.
    let third = Arc::new(LoadSnapshot::default());
    monitor.send_replace(Arc::new(LoadSnapshot::default()));
    monitor.send_replace(Arc::clone(&third));
    assert!(Arc::ptr_eq(loads.newest(), &third));
}

/// A thread that takes its channel behind a publication starts with
/// that snapshot: the channel counts no publication against a reader
/// that came after it, so the thread reads what stands at its start.
#[test]
fn a_publication_ahead_of_the_threads_start_is_the_one_it_starts_with() {
    let (monitor, _first) = watch::channel(Arc::new(LoadSnapshot::default()));
    let published = Arc::new(LoadSnapshot::default());
    monitor.send_replace(Arc::clone(&published));
    let mut loads = FrameLoads::of(monitor.subscribe());
    assert!(Arc::ptr_eq(loads.newest(), &published));
}

#[test]
fn a_monitor_that_is_gone_leaves_its_last_snapshot() {
    let (monitor, channel) = watch::channel(Arc::new(LoadSnapshot::default()));
    let mut loads = FrameLoads::of(channel);
    // The last publication, which the thread has not read, and the
    // monitor's end behind it.
    let last = Arc::new(LoadSnapshot::default());
    monitor.send_replace(Arc::clone(&last));
    drop(monitor);
    assert!(Arc::ptr_eq(loads.newest(), &last));
    assert!(Arc::ptr_eq(loads.newest(), &last));
}

/// The task that tells the store's engine waits for its stop. A monitor
/// that is gone publishes no more and ends no task: a task of the serve
/// that ends ahead of the stop ends the serve. The case's clock is
/// paused. An hour of it passes behind the monitor's end with no stop
/// said, and the task stands. Behind the stop it has ended with no more
/// of that clock passed.
#[tokio::test(start_paused = true)]
async fn the_engines_teller_outlasts_its_monitor_and_ends_at_its_stop() {
    let (monitor, channel) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (stop, stopped) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::new(MemoryStore::new()),
        None,
        channel,
        stopped,
    ));
    monitor.send_replace(Arc::new(LoadSnapshot::default()));
    drop(monitor);
    let early = tokio::time::timeout(Duration::from_secs(3_600), task.join_next()).await;
    assert!(
        early.is_err(),
        "the task ended with no stop said: {early:?}"
    );
    let said = tokio::time::Instant::now();
    stop.send(true).expect("the task holds the receiver");
    tokio::time::timeout(Duration::from_secs(20), task.join_next())
        .await
        .expect("the task ends within 20 s of its stop")
        .expect("one task")
        .expect("it ended by itself");
    assert_eq!(
        said.elapsed(),
        Duration::ZERO,
        "the task ended in the instant its stop was said"
    );
}

/// The task tells a count that tracks completions each standing worker's report, by the instant
/// a decision's record states of it. No decision has read the worker's row under that report: a
/// request sent ahead of the report is counted as ended behind it from the task's word alone,
/// and a decision that reads the report then takes the count.
#[tokio::test]
async fn the_engines_teller_tells_a_count_each_workers_report() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let served = ready(
        &store,
        &objects,
        "a",
        "model-a",
        Role::Single,
        WireModes::HTTP,
    );
    store.apply(preset("least_load", 1)).expect("a first spec");
    let count = store.deciding(|world| Arc::clone(&world.spec().engine().sent_credits[0]));
    // The request whose end the case tells went out here, ahead of the report the monitor
    // publishes below. The worker's row holds a send dated a minute behind that report alone,
    // so no read under the report reaches the row until it counts an end.
    let sent = store.micros(Instant::now() + Duration::from_millis(1));
    let lease = Lease {
        issued_micros: sent + 60_000_000,
        tokens: 1,
        ..Lease::default()
    };
    let target = Target {
        id: served,
        ..Target::default()
    };
    count.dispatched(&lease, &target, Side::Single, 0, || true);

    let (monitor, channel) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (stop, stopped) = watch::channel(false);
    let mut task = JoinSet::new();
    let told = Some(Arc::clone(&objects));
    task.spawn(tell_engine(Arc::clone(&store), told, channel, stopped));
    let url = objects
        .object_of(served)
        .expect("the worker")
        .url()
        .to_owned();
    tokio::time::sleep(Duration::from_millis(2)).await;
    let report = (url.clone(), one_rank_load(0, 0.1, 10.0));
    let published = LoadSnapshot::from_loads_for_test(vec![report]);
    let sampled = store.deciding(|world| {
        let (report, at) = published.report(&url).expect("the worker's report");
        stated_report(report, at, Role::Single, world.front().clock()).1
    });
    monitor.send_replace(published);

    let row = Candidate {
        id: served,
        load: Some(LoadRow::default()),
        load_sampled_at_micros: sampled,
        ..Candidate::default()
    };
    let ended = || {
        let mut ended = 0;
        let read = count.reads_unlimited();
        read.rows().reported(&row, |count, _| ended = count);
        ended
    };
    let reached = || {
        let tally = count.credits().tally.load();
        tally
            .get(&(served, 0))
            .is_some_and(|row| row.reaches(sampled))
    };
    let started = Instant::now();
    // An end told ahead of the task's word counts nothing. One told behind it is counted, and
    // the row is then reached by a read under the report.
    while !reached() {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the task told no report in 20 s"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
        count.completed((served, 0), sent);
    }
    assert_eq!(ended(), 1);
    stop.send_replace(true);
}
