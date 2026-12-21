use std::time::Duration;

use tokio::task::JoinSet;

use super::*;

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
    let second = Arc::new(LoadSnapshot::default());
    monitor.send_replace(Arc::clone(&second));
    assert!(Arc::ptr_eq(loads.newest(), &second));
    assert!(Arc::ptr_eq(loads.newest(), &second));
    let third = Arc::new(LoadSnapshot::default());
    monitor.send_replace(Arc::new(LoadSnapshot::default()));
    monitor.send_replace(Arc::clone(&third));
    assert!(Arc::ptr_eq(loads.newest(), &third));
}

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
    let objects = Arc::new(Objects::new(Arc::default()));
    task.spawn(tell_engine(
        Arc::new(MemoryStore::new()),
        objects,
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

#[test]
fn partial_aggregate_report_disables_completion_deduction_until_complete() {
    use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{
            decision::Target,
            view::{Role, WireModes},
        },
        service::controller::decision_slots::tests::{holder, written_ready},
        store::WorkerFacts,
        tracking::lease::{Lease, Side},
    };

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let mut doc = PolicySpec::preset("least_load").expect("least_load preset");
    doc.generation = 1;
    let spec = AppliedSpec::validate(&doc).expect("valid preset");
    store.apply(spec).expect("apply spec");

    let url = "http://multi-rank:8000".to_owned();
    let id = written_ready(
        &store,
        &objects,
        WorkerFacts {
            key: url.clone(),
            engine: url.clone(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::HTTP,
            models: vec!["m".to_owned()],
            dp_size: 2,
            ..WorkerFacts::default()
        },
    );
    let rank = (id, 0);
    let t0 = Instant::now();
    let sent_at = t0 + Duration::from_millis(8);
    let sent_micros = store.micros(sent_at);

    // Before any dispatch, telling a complete report must NOT create a row or dirty holds_any().
    let pre = LoadSnapshot::from_loads_for_test(vec![(
        url.clone(),
        WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(t0 + Duration::from_millis(5)),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 1,
                    sampled_at: Some(t0 + Duration::from_millis(5)),
                    ..SchedulerLoadSnapshot::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 0,
                    sampled_at: Some(t0 + Duration::from_millis(5)),
                    ..SchedulerLoadSnapshot::default()
                },
            ],
            ..WorkerLoadResponse::default()
        },
    )]);
    store.deciding(|world| {
        tell(world, &objects, &pre, t0 + Duration::from_millis(6));
        let (count, _) = world
            .spec()
            .engine()
            .counting_ended()
            .next()
            .expect("count");
        assert!(
            !count
                .pass(&crate::engine::view::RequestFacts::default())
                .holds_any(),
            "tell must not precreate rows before first dispatch"
        );
    });

    // Enter the rank via dispatch so subsequent tells update the existing row.
    store.deciding(|world| {
        let (count, _) = world
            .spec()
            .engine()
            .counting_ended()
            .next()
            .expect("count");
        count.dispatched(
            &Lease {
                issued_micros: sent_micros,
                tokens: 512,
                ..Lease::default()
            },
            &Target {
                id,
                dp_rank: 0,
                ..Target::default()
            },
            Side::Single,
            0,
            || true,
        );
    });

    let pub_of = |snap: &LoadSnapshot| {
        let worker = objects.object_of(id).expect("worker");
        snap.scored_for(worker.as_ref())
            .expect("sample")
            .0
            .publication
    };
    let ended_count = |through_at: Instant, publication: u64| {
        store.deciding(|world| {
            let (count, _) = world
                .spec()
                .engine()
                .counting_ended()
                .next()
                .expect("count");
            let tally = count.credits().tally.load();
            tally.get(&rank).expect("row").release_counting(
                world.micros(through_at),
                publication,
                0,
            )
        })
    };

    // Case 1: partial aggregate report omitting rank 1 (loads.len() == 1 < stated_ranks == 2).
    let partial_omitted = LoadSnapshot::from_loads_for_test(vec![(
        url.clone(),
        WorkerLoadResponse {
            dp_rank_count: 1,
            sampled_at: Some(t0 + Duration::from_millis(10)),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                sampled_at: Some(t0 + Duration::from_millis(10)),
                ..SchedulerLoadSnapshot::default()
            }],
            ..WorkerLoadResponse::default()
        },
    )]);
    let p1 = pub_of(&partial_omitted);
    store.deciding(|world| {
        tell(
            world,
            &objects,
            &partial_omitted,
            t0 + Duration::from_millis(11),
        );
        let (count, delay) = world
            .spec()
            .engine()
            .counting_ended()
            .next()
            .expect("count");
        count.completed(
            rank,
            (sent_micros, world.micros(t0 + Duration::from_millis(15))),
            (world.spec().generation(), delay),
            None,
            || 0,
        );
    });
    assert_eq!(
        ended_count(t0 + Duration::from_millis(10), p1),
        0,
        "omitted rank in partial aggregate report must disable completion deduction"
    );

    // Case 2: partial aggregate report with rank 1 verdict_excluded.
    let partial_excluded = LoadSnapshot::from_loads_for_test(vec![(
        url.clone(),
        WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(t0 + Duration::from_millis(20)),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 1,
                    sampled_at: Some(t0 + Duration::from_millis(20)),
                    ..SchedulerLoadSnapshot::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 1,
                    verdict_excluded: true,
                    sampled_at: Some(t0 + Duration::from_millis(20)),
                    ..SchedulerLoadSnapshot::default()
                },
            ],
            ..WorkerLoadResponse::default()
        },
    )]);
    let p2 = pub_of(&partial_excluded);
    store.deciding(|world| {
        tell(
            world,
            &objects,
            &partial_excluded,
            t0 + Duration::from_millis(21),
        );
        let (count, delay) = world
            .spec()
            .engine()
            .counting_ended()
            .next()
            .expect("count");
        count.completed(
            rank,
            (sent_micros, world.micros(t0 + Duration::from_millis(25))),
            (world.spec().generation(), delay),
            None,
            || 0,
        );
    });
    assert_eq!(
        ended_count(t0 + Duration::from_millis(20), p2),
        0,
        "verdict_excluded rank must disable completion deduction"
    );

    // Complete 2-rank report with distinct per-rank timestamps uses the oldest rank timestamp.
    let older = t0 + Duration::from_millis(30);
    let newer = t0 + Duration::from_millis(35);
    let complete = LoadSnapshot::from_loads_for_test(vec![(
        url,
        WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(newer),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 1,
                    sampled_at: Some(newer),
                    ..SchedulerLoadSnapshot::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 1,
                    sampled_at: Some(older),
                    ..SchedulerLoadSnapshot::default()
                },
            ],
            ..WorkerLoadResponse::default()
        },
    )]);
    let p3 = pub_of(&complete);
    store.deciding(|world| {
        tell(world, &objects, &complete, t0 + Duration::from_millis(36));
        let (count, delay) = world
            .spec()
            .engine()
            .counting_ended()
            .next()
            .expect("count");
        // Sent after older rank sample (32 ms > 30 ms): must NOT count.
        count.completed(
            rank,
            (
                world.micros(t0 + Duration::from_millis(32)),
                world.micros(t0 + Duration::from_millis(40)),
            ),
            (world.spec().generation(), delay),
            None,
            || 0,
        );
        // Sent at/before older rank sample (8 ms <= 30 ms): MUST count.
        count.completed(
            rank,
            (sent_micros, world.micros(t0 + Duration::from_millis(40))),
            (world.spec().generation(), delay),
            None,
            || 0,
        );
    });
    assert_eq!(
        ended_count(older, p3),
        1,
        "complete multi-rank report must enable completion deduction at oldest rank sample"
    );
}
