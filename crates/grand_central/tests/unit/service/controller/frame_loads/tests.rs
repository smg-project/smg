use std::time::Duration;

use smg_worker::load::state::one_rank_load;
use tokio::task::JoinSet;

use super::*;
use crate::{
    engine::{decision::Target, view::WireModes},
    service::controller::decision_slots::tests::{holder, preset, ready, MODEL},
    tracking::lease::{Lease, Side},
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

/// One snapshot's telling tells a worker's row the report a decision scores of it, by its
/// publication number. Told again, the row keeps its count. A later publication starts it anew.
#[test]
fn a_telling_moves_a_workers_row_on_to_each_later_publication_once() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let worker = ready(&store, &objects, "a", MODEL, Role::Single, WireModes::HTTP);
    store.apply(preset("least_load", 1)).expect("a generation");
    let count = store.deciding(|world| Arc::clone(&world.spec().engine().sent_credits[0]));
    let (rank, sent) = ((worker, 0), Instant::now());
    let lease = Lease {
        issued_micros: store.micros(sent),
        ..Lease::default()
    };
    let target = Target {
        id: worker,
        ..Target::default()
    };
    count.dispatched(&lease, &target, Side::Single, 0, || true);
    let object = objects.object_of(worker).expect("the registered worker");
    let publish = || {
        let report = (object.url().to_owned(), one_rank_load(0, 0.0, 0.0));
        let newest = LoadSnapshot::from_loads_for_test(vec![report]);
        let scored = newest.scored_for(object.as_ref()).expect("its report");
        (scored.0.publication, newest)
    };
    let tell_at = |newest: &Arc<LoadSnapshot>| {
        let told = Instant::now();
        store.deciding(|world| tell(world, &objects, newest, told));
        store.micros(told)
    };
    // The request ends behind the telling: it counts under the number told, and no other.
    let ended = |told: u64, number: u64| {
        count.completed(rank, lease.issued_micros, told + 1);
        let tally = count.credits().tally.load();
        let row = tally.get(&rank).expect("its row");
        row.release_counting(0, number)
    };
    let (number, newest) = publish();
    assert_eq!(ended(store.micros(Instant::now()), number), 0, "not told");
    let told = tell_at(&newest);
    assert_eq!((ended(told, number), ended(told, number)), (1, 2));
    assert_eq!(ended(tell_at(&newest), number), 3, "told again");

    let (later, newest) = publish();
    assert!(later > number, "a later publication");
    let told = tell_at(&newest);
    assert_eq!((ended(told, number), ended(told, later)), (0, 2));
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
    let store = Arc::new(MemoryStore::new());
    task.spawn(tell_engine(
        Arc::clone(&store),
        holder(&store),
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
