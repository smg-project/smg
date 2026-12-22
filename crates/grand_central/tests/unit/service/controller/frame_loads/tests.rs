use std::{
    mem,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
    time::Duration,
};

use parking_lot::Mutex;
use smg_worker::worker::WorkerLoadResponse;
use tokio::{sync::Notify, task::JoinSet, time::Instant as TokioInstant};

use super::*;
use crate::{
    document::spec::{AppliedSpec, Needs},
    engine::{
        framework::{Scorer, TieBand},
        view::{Candidate, LoadRow, RequestFacts, Role},
    },
    load::{ReportSignals, SignalColumn},
    store::WorkerPatch,
    tracking::lease::Signal,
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
            !count.pass(&RequestFacts::default()).holds_any(),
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

#[derive(Clone, Debug, PartialEq)]
struct ToldEvent {
    worker: WorkerId,
    dp_rank: u16,
    row: LoadRow,
    sampled_at_micros: u64,
    held_signal: Option<(f64, u64)>,
    unnamed: bool,
}

#[derive(Debug, Default)]
struct KeeperInbox {
    events: Mutex<Vec<ToldEvent>>,
    notify: Notify,
    panic_on: AtomicU64,
    panicker_ok: AtomicUsize,
}

impl KeeperInbox {
    async fn wait_for_len(&self, want: usize) -> Vec<ToldEvent> {
        let deadline = TokioInstant::now() + Duration::from_secs(1);
        loop {
            let notified = self.notify.notified();
            {
                let mut guard = self.events.lock();
                if guard.len() >= want {
                    return mem::take(&mut *guard);
                }
            }
            tokio::time::timeout_at(deadline, notified)
                .await
                .unwrap_or_else(|_| {
                    let got = self.events.lock().len();
                    panic!("timed out waiting for {want} told load reports (got {got})")
                });
        }
    }

    fn take(&self) -> Vec<ToldEvent> {
        mem::take(&mut *self.events.lock())
    }
}

#[derive(Debug)]
struct TestKeeper {
    name: &'static str,
    inbox: Arc<KeeperInbox>,
    column: Option<SignalColumn>,
    panics: bool,
}

impl Lifecycle for TestKeeper {
    fn keeps_loads(&self) -> bool {
        true
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        let Signal::Load {
            worker,
            dp_rank,
            row,
            sampled_at_micros,
            signals,
        } = *signal
        else {
            return;
        };
        if self.panics {
            assert_ne!(
                worker.0,
                self.inbox.panic_on.load(Ordering::Relaxed),
                "intentional keeper panic on load report"
            );
            self.inbox.panicker_ok.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let held_signal = self
            .column
            .as_ref()
            .and_then(|col| col.told(signals))
            .map(|cell| (cell.value, cell.sampled_at_micros));
        self.inbox.events.lock().push(ToldEvent {
            worker,
            dp_rank,
            row,
            sampled_at_micros,
            held_signal,
            unnamed: signals == ReportSignals::NONE,
        });
        self.inbox.notify.notify_waiters();
    }
}

impl Scorer for TestKeeper {
    fn name(&self) -> &'static str {
        self.name
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        Needs {
            signal_cells: self.column.is_some(),
            ..Needs::default()
        }
    }
}

fn keeper_spec(
    generation: u64,
    inbox: Arc<KeeperInbox>,
    with_signal: bool,
    with_panicker: bool,
) -> AppliedSpec {
    use crate::{
        document::spec::{AcrossRanks, PolicySpec, SignalSpec},
        stages::StageRegistry,
    };

    let mut catalog = StageRegistry::builtin();
    let obs_inbox = Arc::clone(&inbox);
    if with_signal {
        catalog
            .scorer_with("keeper", move |build| {
                Ok(Box::new(TestKeeper {
                    name: "keeper",
                    inbox: Arc::clone(&obs_inbox),
                    column: Some(build.signal_column("held")?),
                    panics: false,
                }))
            })
            .expect("free scorer name");
    } else {
        catalog
            .scorer("keeper", move || {
                Box::new(TestKeeper {
                    name: "keeper",
                    inbox: Arc::clone(&obs_inbox),
                    column: None,
                    panics: false,
                })
            })
            .expect("free scorer name");
    }
    if with_panicker {
        catalog
            .scorer("panicker", move || {
                Box::new(TestKeeper {
                    name: "panicker",
                    inbox: Arc::clone(&inbox),
                    column: None,
                    panics: true,
                })
            })
            .expect("free scorer name");
    }
    let scores = if with_panicker {
        r#"["panicker", "keeper"]"#
    } else {
        r#"["keeper"]"#
    };
    let raw = format!(
        r#"{{
            "apiVersion": "smg.policy/v1",
            "generation": {generation},
            "profiles": {{ "p": {{ "score": {scores}, "pick": "best" }} }},
            "bindings": [{{ "profile": "p" }}]
        }}"#
    );
    let mut doc: PolicySpec = serde_json::from_str(&raw).expect("valid policy json");
    if with_signal {
        doc.signals.insert(
            "held".into(),
            SignalSpec {
                unit: "tokens".into(),
                max_age_ms: None,
                across_ranks: AcrossRanks::default(),
            },
        );
    }
    AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid keeper spec")
}

fn load_report(
    sampled_at: Instant,
    waiting_tokens: i32,
    gen_rate: f64,
    dp_rank: i32,
    held_tokens: Option<f64>,
) -> WorkerLoadResponse {
    use smg_worker::worker::{NamedValue, SchedulerLoadSnapshot};

    let values = held_tokens
        .map(|value| {
            vec![NamedValue {
                name: "held".into(),
                unit: "tokens".into(),
                value,
                age_ms: None,
            }]
        })
        .unwrap_or_default();
    WorkerLoadResponse {
        dp_rank_count: 1,
        sampled_at: Some(sampled_at),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank,
            num_running_reqs: 1,
            num_waiting_reqs: 2,
            num_waiting_uncached_tokens: waiting_tokens,
            gen_throughput: gen_rate,
            sampled_at: Some(sampled_at),
            values,
            ..SchedulerLoadSnapshot::default()
        }],
        ..WorkerLoadResponse::default()
    }
}

fn register_worker(
    store: &Arc<MemoryStore>,
    objects: &Arc<Objects<Members>>,
    url: &str,
    role: Role,
    dp_rank: u16,
    dp_size: u16,
    incarnation: u64,
) -> WorkerId {
    use crate::{
        engine::view::WireModes, service::controller::decision_slots::tests::written_ready,
        store::WorkerFacts,
    };

    written_ready(
        store,
        objects,
        WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            incarnation,
            role,
            wire_modes: WireModes::HTTP,
            models: vec!["m".to_owned()],
            dp_rank,
            dp_size,
            ..WorkerFacts::default()
        },
    )
}

#[tokio::test]
async fn keeps_loads_stage_receives_reports_updates_and_named_signals_on_controller() {
    use crate::service::controller::decision_slots::tests::holder;

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let inbox = Arc::new(KeeperInbox::default());
    store
        .apply(keeper_spec(1, Arc::clone(&inbox), true, false))
        .expect("apply keeper spec");

    let w0 = register_worker(&store, &objects, "http://k0:8000", Role::Single, 0, 1, 1);
    let w1 = register_worker(&store, &objects, "http://k1:8000", Role::Prefill, 1, 2, 1);

    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));

    let t0 = Instant::now();
    let s1 = LoadSnapshot::from_loads_for_test(vec![
        (
            "http://k0:8000".to_owned(),
            load_report(t0, 400, 1200.0, 0, Some(77.0)),
        ),
        (
            "http://k1:8000".to_owned(),
            load_report(t0 + Duration::from_millis(1), 900, 1200.0, 1, Some(33.0)),
        ),
    ]);
    tx.send_replace(Arc::clone(&s1));
    let mut got = inbox.wait_for_len(2).await;
    got.sort_by_key(|ev| ev.worker);
    assert_eq!(got.len(), 2);
    let ev0 = got.iter().find(|e| e.worker == w0).expect("w0 report");
    assert_eq!(ev0.dp_rank, 0);
    assert_eq!(ev0.row.waiting_uncached_tokens, 400);
    assert_eq!(ev0.row.live_rate, 1200);
    assert_eq!(ev0.row.report_age_ms, 0);
    assert_eq!(ev0.sampled_at_micros, store.micros(t0));
    assert_eq!(ev0.held_signal, Some((77.0, store.micros(t0))));
    assert!(!ev0.unnamed);

    let ev1 = got.iter().find(|e| e.worker == w1).expect("w1 report");
    assert_eq!(ev1.dp_rank, 1);
    assert_eq!(ev1.row.waiting_uncached_tokens, 900);
    assert_eq!(ev1.row.live_rate, 0);
    assert_eq!(
        ev1.sampled_at_micros,
        store.micros(t0 + Duration::from_millis(1))
    );
    assert_eq!(
        ev1.held_signal,
        Some((33.0, store.micros(t0 + Duration::from_millis(1))))
    );

    // Re-publishing identical samples must not duplicate delivery; updating w0 alone delivers w0.
    tx.send_replace(Arc::clone(&s1));
    let t1 = t0 + Duration::from_millis(10);
    let s2 = LoadSnapshot::from_loads_for_test(vec![
        (
            "http://k0:8000".to_owned(),
            load_report(t1, 888, 1500.0, 0, Some(99.0)),
        ),
        (
            "http://k1:8000".to_owned(),
            load_report(t0 + Duration::from_millis(1), 900, 1200.0, 1, Some(33.0)),
        ),
    ]);
    tx.send_replace(s2);
    let updated = inbox.wait_for_len(1).await;
    assert_eq!(updated.len(), 1);
    assert_eq!(updated[0].worker, w0);
    assert_eq!(updated[0].row.waiting_uncached_tokens, 888);
    assert_eq!(updated[0].held_signal, Some((99.0, store.micros(t1))));

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped cleanly");
}

#[tokio::test]
async fn keeps_loads_stage_tracks_worker_additions_replacements_and_removals() {
    use crate::service::controller::decision_slots::tests::holder;

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let inbox = Arc::new(KeeperInbox::default());
    store
        .apply(keeper_spec(1, Arc::clone(&inbox), false, false))
        .expect("apply keeper spec");

    let w0 = register_worker(&store, &objects, "http://m0:8000", Role::Single, 0, 1, 1);

    let t0 = Instant::now();
    let s1 = LoadSnapshot::from_loads_for_test(vec![
        (
            "http://m0:8000".to_owned(),
            load_report(t0, 111, 500.0, 0, None),
        ),
        (
            "http://m1:8000".to_owned(),
            load_report(t0 + Duration::from_millis(1), 222, 500.0, 0, None),
        ),
    ]);
    let (tx, rx) = watch::channel(Arc::clone(&s1));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));

    let initial = inbox.wait_for_len(1).await;
    assert_eq!(initial.len(), 1);
    assert_eq!(initial[0].worker, w0);
    assert!(initial[0].unnamed);

    // Adding w1 delivers its report from the standing snapshot without a new load publication.
    let w1 = register_worker(&store, &objects, "http://m1:8000", Role::Single, 0, 1, 1);
    let added = inbox.wait_for_len(1).await;
    assert_eq!(added.len(), 1);
    assert_eq!(added[0].worker, w1);
    assert_eq!(added[0].row.waiting_uncached_tokens, 222);

    // Replacing w0 with a new incarnation mints a new id and delivers its report.
    let w0_replaced = register_worker(&store, &objects, "http://m0:8000", Role::Single, 0, 1, 2);
    assert_ne!(w0_replaced, w0);
    let replaced = inbox.wait_for_len(1).await;
    assert_eq!(replaced.len(), 1);
    assert_eq!(replaced[0].worker, w0_replaced);

    // Patching w0_replaced in place rebuilds its worker object and re-delivers its report.
    let rev0 = objects
        .read_row(w0_replaced)
        .expect("w0_replaced row")
        .revision;
    assert!(objects
        .patch(&store, w0_replaced, WorkerPatch::default(), rev0)
        .is_some());
    let patched = inbox.wait_for_len(1).await;
    assert_eq!(patched.len(), 1);
    assert_eq!(patched[0].worker, w0_replaced);

    // Removing w1 stops future reports for w1, and churn does not break live delivery.
    let rev1 = objects.read_row(w1).expect("w1 row").revision;
    assert!(objects.remove(&store, w1, rev1).is_some());
    for i in 0..16u16 {
        let url = format!("http://churn-{i}:8000");
        let id = register_worker(&store, &objects, &url, Role::Single, 0, 1, 1);
        let rev = objects.read_row(id).expect("churn row").revision;
        assert!(objects.remove(&store, id, rev).is_some());
    }
    let t1 = t0 + Duration::from_millis(20);
    let s2 = LoadSnapshot::from_loads_for_test(vec![
        (
            "http://m0:8000".to_owned(),
            load_report(t1, 333, 500.0, 0, None),
        ),
        (
            "http://m1:8000".to_owned(),
            load_report(t1, 444, 500.0, 0, None),
        ),
    ]);
    tx.send_replace(s2);
    let after_remove = inbox.wait_for_len(1).await;
    assert_eq!(after_remove.len(), 1);
    assert_eq!(after_remove[0].worker, w0_replaced);
    assert_eq!(after_remove[0].row.waiting_uncached_tokens, 333);

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped cleanly");
}

#[tokio::test]
async fn keeps_loads_stage_receives_reports_across_spec_reloads() {
    use crate::{document::spec::PolicySpec, service::controller::decision_slots::tests::holder};

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let mut doc1 = PolicySpec::preset("random").expect("random preset");
    doc1.generation = 1;
    store
        .apply(AppliedSpec::validate(&doc1).expect("valid random"))
        .expect("apply gen 1");

    let w0 = register_worker(&store, &objects, "http://r0:8000", Role::Single, 0, 1, 1);
    let w1 = register_worker(&store, &objects, "http://r1:8000", Role::Single, 0, 1, 1);

    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));

    let t0 = Instant::now();
    let s1 = LoadSnapshot::from_loads_for_test(vec![
        (
            "http://r0:8000".to_owned(),
            load_report(t0, 10, 500.0, 0, None),
        ),
        (
            "http://r1:8000".to_owned(),
            load_report(t0 + Duration::from_millis(1), 20, 500.0, 0, None),
        ),
    ]);
    tx.send_replace(s1);
    tokio::task::yield_now().await;

    // Reload from keeps_loads=false to keeps_loads=true delivers the standing snapshot immediately.
    let inbox2 = Arc::new(KeeperInbox::default());
    store
        .apply(keeper_spec(2, Arc::clone(&inbox2), false, false))
        .expect("apply gen 2");
    let mut got2 = inbox2.wait_for_len(2).await;
    got2.sort_by_key(|ev| ev.worker);
    assert_eq!(
        got2.iter()
            .map(|e| (e.worker, e.row.waiting_uncached_tokens))
            .collect::<Vec<_>>(),
        {
            let mut want = vec![(w0, 10), (w1, 20)];
            want.sort_by_key(|(w, _)| *w);
            want
        }
    );

    // Reload from keeps_loads=true to a new keeps_loads=true stage re-delivers to the new stage.
    let inbox3 = Arc::new(KeeperInbox::default());
    store
        .apply(keeper_spec(3, Arc::clone(&inbox3), false, false))
        .expect("apply gen 3");
    let got3 = inbox3.wait_for_len(2).await;
    assert_eq!(got3.len(), 2);

    let t1 = t0 + Duration::from_millis(10);
    let s2 = LoadSnapshot::from_loads_for_test(vec![(
        "http://r0:8000".to_owned(),
        load_report(t1, 55, 500.0, 0, None),
    )]);
    tx.send_replace(s2);
    let next3 = inbox3.wait_for_len(1).await;
    assert_eq!(next3[0].worker, w0);
    assert_eq!(next3[0].row.waiting_uncached_tokens, 55);
    assert!(
        inbox2.take().is_empty(),
        "retired gen 2 stage hears no more"
    );

    // Reload back to keeps_loads=false stops deliveries.
    let mut doc4 = PolicySpec::preset("random").expect("random preset");
    doc4.generation = 4;
    store
        .apply(AppliedSpec::validate(&doc4).expect("valid gen 4"))
        .expect("apply gen 4");
    let t2 = t1 + Duration::from_millis(10);
    tx.send_replace(LoadSnapshot::from_loads_for_test(vec![(
        "http://r0:8000".to_owned(),
        load_report(t2, 99, 500.0, 0, None),
    )]));
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(
        inbox3.take().is_empty(),
        "retired gen 3 stage hears no more"
    );

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped cleanly");
}

#[tokio::test]
async fn keeps_loads_stage_panic_is_isolated_and_counted_as_upkeep_fault() {
    use crate::service::controller::decision_slots::tests::holder;

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let inbox = Arc::new(KeeperInbox::default());
    let w0 = register_worker(&store, &objects, "http://p0:8000", Role::Single, 0, 1, 1);
    let w1 = register_worker(&store, &objects, "http://p1:8000", Role::Single, 0, 1, 1);
    inbox.panic_on.store(w0.0, Ordering::Relaxed);
    store
        .apply(keeper_spec(1, Arc::clone(&inbox), false, true))
        .expect("apply keeper spec with panicker");

    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));

    let t0 = Instant::now();
    let s1 = LoadSnapshot::from_loads_for_test(vec![
        (
            "http://p0:8000".to_owned(),
            load_report(t0, 100, 500.0, 0, None),
        ),
        (
            "http://p1:8000".to_owned(),
            load_report(t0 + Duration::from_millis(1), 200, 500.0, 0, None),
        ),
    ]);
    tx.send_replace(Arc::clone(&s1));
    let got = inbox.wait_for_len(2).await;
    assert_eq!(got.len(), 2, "stage behind panicking stage hears both");
    assert!(got.iter().any(|ev| ev.worker == w0));
    assert!(got.iter().any(|ev| ev.worker == w1));
    assert_eq!(inbox.panicker_ok.load(Ordering::Relaxed), 1);
    assert_eq!(store.with_snapshot(|w| w.applied().faults().upkeep), 1);

    // Same sample does not re-trigger the panic; a newer sample for w0 triggers once more.
    tx.send_replace(s1);
    let t1 = t0 + Duration::from_millis(10);
    tx.send_replace(LoadSnapshot::from_loads_for_test(vec![
        (
            "http://p0:8000".to_owned(),
            load_report(t1, 300, 500.0, 0, None),
        ),
        (
            "http://p1:8000".to_owned(),
            load_report(t0 + Duration::from_millis(1), 200, 500.0, 0, None),
        ),
    ]));
    let got2 = inbox.wait_for_len(1).await;
    assert_eq!(got2[0].worker, w0);
    assert_eq!(got2[0].row.waiting_uncached_tokens, 300);
    assert_eq!(store.with_snapshot(|w| w.applied().faults().upkeep), 2);

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine survived panics");
}

#[tokio::test]
async fn keeps_loads_applies_incremental_deltas_bounds_churn_and_skips_stock_specs() {
    use smg_worker::{
        load::{
            monitor::WorkerMonitor,
            port::{LoadSink, PollMode, PolledMember, PolledRanks},
        },
        worker::{LoadRecord, LoadTelemetry, SchedulerLoadSnapshot},
    };

    use crate::{document::spec::PolicySpec, service::controller::decision_slots::tests::holder};

    struct SilentSink;
    impl LoadSink for SilentSink {
        fn record(
            &self,
            _: &Arc<dyn Worker>,
            _: i32,
            _: &WorkerLoadResponse,
            _: Instant,
            _: Instant,
        ) {
        }
        fn poll_mode(&self, _: &Arc<dyn Worker>, _: Instant, _: Duration) -> PollMode {
            PollMode::Suppressed
        }
        fn report(&self, _: &[PolledMember<'_>], _: Instant) -> PolledRanks {
            PolledRanks::default()
        }
        fn report_empty(&self, _: &[PolledMember<'_>], _: Instant) -> Vec<i32> {
            Vec::new()
        }
        fn fetch_failed(&self, _: &[Arc<dyn Worker>], _: Instant) {}
        fn forget(&self, _: &Arc<dyn Worker>) {}
        fn reset(&self) {}
    }

    struct WaitingSample(i32);
    impl LoadRecord for WaitingSample {
        fn age(&self) -> Duration {
            Duration::ZERO
        }
        fn telemetry(&self) -> LoadTelemetry {
            LoadTelemetry::all()
        }
        fn fields(&self) -> SchedulerLoadSnapshot {
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                num_waiting_uncached_tokens: self.0,
                ..Default::default()
            }
        }
        fn values_sent(&self) -> usize {
            0
        }
        fn engine_silence(&self) -> Option<Duration> {
            None
        }
        fn reports_every_step(&self) -> bool {
            false
        }
        fn prefill_pending(&self) -> Option<u64> {
            None
        }
    }

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let mut stock = PolicySpec::preset("random").expect("random preset");
    stock.generation = 1;
    store
        .apply(AppliedSpec::validate(&stock).expect("valid random"))
        .expect("apply stock");
    let mut ids = Vec::new();
    for i in 0..4u16 {
        ids.push(register_worker(
            &store,
            &objects,
            &format!("http://inc-{i}:8000"),
            Role::Single,
            0,
            1,
            1,
        ));
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(objects.registry()),
        Arc::new(SilentSink),
        60,
        false,
        false,
    ));
    let mut members = objects.member_changes();
    let mut told = ToldLoads::default();
    let t0 = Instant::now();
    for &id in &ids {
        let w = objects.object_of(id).expect("worker");
        monitor.apply_pushed_load(&w, 0, &WaitingSample(10), t0);
    }
    monitor.flush_pushed_for_test();
    store.deciding(|world| {
        told.tell_keepers(world, &objects, &monitor.load_snapshot(), &mut members);
    });
    assert_eq!(told.generation, 0, "stock spec tracks zero keeper state");
    assert!(told.workers.is_empty());

    let inbox = Arc::new(KeeperInbox::default());
    store
        .apply(keeper_spec(2, Arc::clone(&inbox), false, false))
        .expect("apply keeper gen 2");
    store.deciding(|world| {
        told.tell_keepers(world, &objects, &monitor.load_snapshot(), &mut members);
    });
    assert_eq!(inbox.take().len(), 4);
    assert_eq!(told.workers.len(), 4);

    // Single-worker incremental delta delivers only worker 0.
    let t1 = t0 + Duration::from_millis(10);
    let w0 = objects.object_of(ids[0]).expect("w0");
    monitor.apply_pushed_load(&w0, 0, &WaitingSample(25), t1);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();
    assert!(snap.changed_since(told.cursor).is_some());
    store.deciding(|world| told.tell_keepers(world, &objects, &snap, &mut members));
    let delta = inbox.take();
    assert_eq!(delta.len(), 1);
    assert_eq!(delta[0].worker, ids[0]);
    assert_eq!(delta[0].row.waiting_uncached_tokens, 25);

    // Churn 80 temporary workers and verify ToldLoads stays bounded by live workers.
    for i in 0..80u16 {
        let id = register_worker(
            &store,
            &objects,
            &format!("http://tmp-{i}:8000"),
            Role::Single,
            0,
            1,
            1,
        );
        let rev = objects.read_row(id).expect("tmp row").revision;
        assert!(objects.remove(&store, id, rev).is_some());
    }
    let t2 = t1 + Duration::from_millis(10);
    // Outrun DELTA_HISTORY (8) to exercise the fallback full scan.
    for step in 0..10u64 {
        let w = objects.object_of(ids[1]).expect("w1");
        monitor.apply_pushed_load(
            &w,
            0,
            &WaitingSample(30 + step as i32),
            t2 + Duration::from_millis(step),
        );
        monitor.flush_pushed_for_test();
    }
    let snap = monitor.load_snapshot();
    assert!(snap.changed_since(told.cursor).is_none());
    store.deciding(|world| told.tell_keepers(world, &objects, &snap, &mut members));
    let after = inbox.take();
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].worker, ids[1]);
    assert_eq!(after[0].row.waiting_uncached_tokens, 39);
    assert_eq!(told.workers.len(), 4);
    assert_eq!(told.by_address.len(), 4);
}
