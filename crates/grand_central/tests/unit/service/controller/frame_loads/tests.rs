use std::{
    mem,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
    time::Duration,
};

use parking_lot::Mutex;
use smg_worker::{
    load::port::{LoadSink, PollMode, PolledMember, PolledRanks},
    worker::{LoadRecord, LoadTelemetry, SchedulerLoadSnapshot, WorkerLoadResponse},
};
use tokio::{sync::Notify, task::JoinSet, time::Instant as TokioInstant};

use super::*;
use crate::{
    document::spec::{AppliedSpec, Needs},
    engine::{
        framework::{Scorer, TieBand},
        view::{Candidate, LoadRow, RequestFacts, Role, WorkerId},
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
        let deadline = TokioInstant::now() + Duration::from_secs(60);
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

struct SilentSink;
impl LoadSink for SilentSink {
    fn record(&self, _: &Arc<dyn Worker>, _: i32, _: &WorkerLoadResponse, _: Instant, _: Instant) {}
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

#[tokio::test]
async fn keeps_loads_applies_incremental_deltas_bounds_churn_and_skips_stock_specs() {
    use smg_worker::load::monitor::WorkerMonitor;

    use crate::{document::spec::PolicySpec, service::controller::decision_slots::tests::holder};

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
    let gens = store.generations();
    let mut told = ToldLoads::default();
    let t0 = Instant::now();
    for &id in &ids {
        let w = objects.object_of(id).expect("worker");
        monitor.apply_pushed_load(&w, 0, &WaitingSample(10), t0);
    }
    monitor.flush_pushed_for_test();
    told.tell_keepers(
        (&store, &objects, &gens),
        &monitor.load_snapshot(),
        Vec::new(),
        false,
    );
    assert_eq!(told.generation, 0, "stock spec tracks zero keeper state");
    assert!(told.delivered.is_empty());
    assert!(told.events.is_none());

    let inbox = Arc::new(KeeperInbox::default());
    store
        .apply(keeper_spec(2, Arc::clone(&inbox), false, false))
        .expect("apply keeper gen 2");
    told.tell_keepers(
        (&store, &objects, &gens),
        &monitor.load_snapshot(),
        Vec::new(),
        false,
    );
    assert_eq!(inbox.take().len(), 4);
    assert_eq!(told.delivered.len(), 4);

    // Single-worker incremental delta delivers only worker 0.
    let t1 = t0 + Duration::from_millis(10);
    let w0 = objects.object_of(ids[0]).expect("w0");
    monitor.apply_pushed_load(&w0, 0, &WaitingSample(25), t1);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();
    assert!(snap.changed_since(told.cursor).is_some());
    told.tell_keepers((&store, &objects, &gens), &snap, Vec::new(), false);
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
    told.tell_keepers((&store, &objects, &gens), &snap, Vec::new(), false);
    let after = inbox.take();
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].worker, ids[1]);
    assert_eq!(after[0].row.waiting_uncached_tokens, 39);
    assert_eq!(told.delivered.len(), 4);
}

#[tokio::test]
async fn keeps_loads_checks_worker_incarnation_and_delivers_retained_busy_reports() {
    use smg_worker::{
        load::monitor::poll_group_once_for_test,
        worker::{
            ConnectionMode, LoadRecord, LoadTelemetry, SchedulerLoadSnapshot, WorkerGroupKey,
            WorkerType,
        },
    };

    use crate::{
        engine::view::WireModes,
        service::controller::decision_slots::tests::{holder, written_ready},
        store::WorkerFacts,
        worker_host::load_monitor,
    };

    struct BusySample(i32);
    impl LoadRecord for BusySample {
        fn age(&self) -> Duration {
            Duration::ZERO
        }
        fn telemetry(&self) -> LoadTelemetry {
            LoadTelemetry::all()
        }
        fn fields(&self) -> SchedulerLoadSnapshot {
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 2,
                num_waiting_reqs: 1,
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
    let inbox1 = Arc::new(KeeperInbox::default());
    store
        .apply(keeper_spec(1, Arc::clone(&inbox1), false, false))
        .expect("apply keeper gen 1");

    let w0 = register_worker(&store, &objects, "http://rep:8000", Role::Single, 0, 1, 1);
    let w0_obj = objects.object_of(w0).expect("w0 handle");
    let probe = register_worker(&store, &objects, "http://probe:8000", Role::Single, 0, 1, 1);
    let probe_obj = objects.object_of(probe).expect("probe handle");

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
    let s1 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(
            "http://rep:8000".to_owned(),
            load_report(t0, 500, 100.0, 0, None),
        )],
        |_| Some(Arc::clone(&w0_obj)),
    );
    tx.send_replace(s1);
    let first = inbox1.wait_for_len(1).await;
    assert_eq!(first[0].worker, w0);
    assert_eq!(first[0].row.waiting_uncached_tokens, 500);

    // Replace w0 at the same URL; the predecessor's report must NOT be delivered to w0_new.
    let w0_new = register_worker(&store, &objects, "http://rep:8000", Role::Single, 0, 1, 2);
    assert_ne!(w0_new, w0);
    let w0_new_obj = objects.object_of(w0_new).expect("w0_new handle");

    let t1 = t0 + Duration::from_millis(10);
    let s2 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (
                "http://rep:8000".to_owned(),
                load_report(t0, 500, 100.0, 0, None),
            ),
            (
                "http://probe:8000".to_owned(),
                load_report(t1, 111, 100.0, 0, None),
            ),
        ],
        |url| {
            if url == "http://rep:8000" {
                Some(Arc::clone(&w0_obj))
            } else {
                Some(Arc::clone(&probe_obj))
            }
        },
    );
    tx.send_replace(s2);
    let mut seen = Vec::new();
    let deadline = TokioInstant::now() + Duration::from_secs(60);
    while !seen.iter().any(|ev: &ToldEvent| ev.worker == probe) {
        let batch = tokio::time::timeout_at(deadline, inbox1.wait_for_len(1))
            .await
            .expect("probe report delivered");
        seen.extend(batch);
    }
    assert!(
        !seen.iter().any(|ev| ev.worker == w0_new),
        "replacement worker must not receive predecessor load report: {seen:?}"
    );

    // Once w0_new publishes its own report, keepers receive it.
    let t2 = t1 + Duration::from_millis(10);
    let s3 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(
            "http://rep:8000".to_owned(),
            load_report(t2, 777, 100.0, 0, None),
        )],
        |_| Some(Arc::clone(&w0_new_obj)),
    );
    tx.send_replace(s3);
    let own = inbox1.wait_for_len(1).await;
    assert_eq!(own[0].worker, w0_new);
    assert_eq!(own[0].row.waiting_uncached_tokens, 777);

    // Retained busy report after a failed poll must still be delivered to a fresh keeper.
    let busy_url = "grpc://127.0.0.1:1";
    let w_busy = written_ready(
        &store,
        &objects,
        WorkerFacts {
            key: busy_url.to_owned(),
            engine: busy_url.to_owned(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::GRPC,
            models: vec!["busy-model".to_owned()],
            dp_rank: 0,
            dp_size: 1,
            ..WorkerFacts::default()
        },
    );
    let w_busy_obj = objects.object_of(w_busy).expect("busy handle");
    let interval = Duration::from_secs(1);
    let monitor = load_monitor(&objects, interval);
    monitor.apply_pushed_load(&w_busy_obj, 0, &BusySample(42), t2);
    monitor.flush_pushed_for_test();
    let group = WorkerGroupKey {
        model_id: "busy-model".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Grpc,
    };
    poll_group_once_for_test(&monitor, &group, interval, t2 + 2 * interval).await;
    let retained = monitor.load_snapshot();
    assert!(
        retained.report(busy_url).is_none(),
        "failed poll clears live report"
    );
    assert!(
        retained.report_or_kept_for_worker(&w_busy_obj).is_some(),
        "busy report stays retained for scoring"
    );

    let inbox2 = Arc::new(KeeperInbox::default());
    tx.send_replace(retained);
    store
        .apply(keeper_spec(2, Arc::clone(&inbox2), false, false))
        .expect("apply keeper gen 2");
    let got_busy = inbox2.wait_for_len(1).await;
    assert_eq!(got_busy[0].worker, w_busy);
    assert_eq!(got_busy[0].row.waiting_uncached_tokens, 42);

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped cleanly");
}

#[tokio::test]
async fn kept_loads_fence_refuses_stale_keep_isolates_reads_by_generation_and_clears_on_reload() {
    use crate::{
        document::spec::PolicySpec,
        service::controller::{
            decision_slots::{
                tests::{frame_for, holder, taken_at, GATEWAY},
                Part,
            },
            frame_decision::{self, FrameBuffers},
            wire::Checked,
        },
        stages::StageRegistry,
    };

    let least_and_keeper = |generation: u64, inbox: Arc<KeeperInbox>| {
        let mut catalog = StageRegistry::builtin();
        catalog
            .scorer("keeper", move || {
                Box::new(TestKeeper {
                    name: "keeper",
                    inbox: Arc::clone(&inbox),
                    column: None,
                    panics: false,
                })
            })
            .expect("free scorer name");
        let raw = format!(
            r#"{{
                "apiVersion": "smg.policy/v1",
                "generation": {generation},
                "profiles": {{ "p": {{
                    "score": [{{ "least-load": {{ "weight": 8 }} }}, "keeper"],
                    "pick": "best"
                }} }},
                "bindings": [{{ "profile": "p" }}]
            }}"#
        );
        let doc: PolicySpec = serde_json::from_str(&raw).expect("valid policy json");
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid least-load + keeper spec")
    };

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let w0 = register_worker(&store, &objects, "http://f0:8000", Role::Single, 0, 1, 1);
    let w1 = register_worker(&store, &objects, "http://f1:8000", Role::Single, 0, 1, 1);
    let w2 = register_worker(&store, &objects, "http://f2:8000", Role::Single, 0, 1, 1);
    // Give w1 high local in-flight load so without a kept load snapshot least-load never picks w1.
    let w1_obj = objects.object_of(w1).expect("w1 handle");
    for _ in 0..10 {
        w1_obj.increment_load();
    }

    let decide_on = |world: &StoreSnapshot, req_id: u8| {
        let req = Checked::new(frame_for("m", req_id, u64::from(req_id))).expect("checked frame");
        let now = Instant::now();
        let taken = taken_at(&req, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let empty = Arc::new(LoadSnapshot::default());
        let (decision, _) =
            frame_decision::decide(&store, world, &objects, &taken, &mut frames, &empty, &own)
                .expect("decision succeeds");
        decision
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("target")
            .id
    };

    let inbox1 = Arc::new(KeeperInbox::default());
    store
        .apply(least_and_keeper(1, Arc::clone(&inbox1)))
        .expect("apply gen 1");
    let snap_gen1 = store.snapshot();

    let inbox2 = Arc::new(KeeperInbox::default());
    store
        .apply(least_and_keeper(2, Arc::clone(&inbox2)))
        .expect("apply gen 2");
    let snap_gen2 = store.snapshot();

    let w1_idle_snapshot = |at: Instant| {
        LoadSnapshot::from_loads_for_test(vec![
            (
                "http://f0:8000".to_owned(),
                load_report(at, 900_000, 10.0, 0, None),
            ),
            (
                "http://f1:8000".to_owned(),
                load_report(at, 0, 10.0, 0, None),
            ),
            (
                "http://f2:8000".to_owned(),
                load_report(at, 900_000, 10.0, 0, None),
            ),
        ])
    };

    // Stale generation keep must be refused.
    let t0 = Instant::now();
    let s1 = w1_idle_snapshot(t0);
    snap_gen1
        .front()
        .keep_loads_if_reads(&s1, objects.list_revision());
    assert_ne!(
        decide_on(&snap_gen2, 1),
        w1,
        "stale keep from retired generation 1 must not populate kept snapshot"
    );
    assert_ne!(
        decide_on(&snap_gen1, 2),
        w1,
        "retired generation 1 sees no kept snapshot after refused keep"
    );

    // Deliver s2 exclusively to generation 2's keepers and keep it under generation 2.
    let s2 = w1_idle_snapshot(t0 + Duration::from_millis(10));
    let (tx, rx) = watch::channel(Arc::clone(&s2));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));
    let got2 = inbox2.wait_for_len(3).await;
    assert_eq!(got2.len(), 3);
    assert!(
        inbox1.take().is_empty(),
        "gen 1 keeper never heard gen 2's snapshot"
    );
    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped");
    drop(tx);

    assert_eq!(
        decide_on(&snap_gen2, 3),
        w1,
        "generation 2 decision reads snapshot kept after telling generation 2's keepers"
    );
    assert_ne!(
        decide_on(&snap_gen1, 4),
        w1,
        "in-flight decision on older generation 1 StoreSnapshot must not read generation 2's kept snapshot"
    );

    // Reloading true -> false clears the kept snapshot.
    let mut doc3 = PolicySpec::preset("least_load").expect("least_load preset");
    doc3.generation = 3;
    store
        .apply(AppliedSpec::validate(&doc3).expect("valid gen 3"))
        .expect("apply gen 3");
    assert_ne!(
        decide_on(&snap_gen2, 5),
        w1,
        "true -> false reload must clear kept snapshot"
    );
    let _ = (w0, w2);
}

#[tokio::test]
async fn keeps_loads_waits_for_initial_membership_before_delivering_to_new_keeper() {
    use std::sync::{atomic::AtomicBool, Condvar, Mutex as StdMutex};

    use crate::{
        document::spec::PolicySpec, service::controller::decision_slots::tests::holder,
        stages::StageRegistry, store::memory::seam, tracking::lease::Membership,
    };

    #[derive(Debug)]
    struct Gate {
        swapped: (StdMutex<bool>, Condvar),
        proceed: (StdMutex<bool>, Condvar),
        deferred: Arc<Notify>,
        deferred_seen: AtomicBool,
        membership_done: AtomicBool,
        load_before_membership: AtomicBool,
        inbox: Arc<KeeperInbox>,
    }

    #[derive(Debug)]
    struct GatedKeeper(Arc<Gate>);

    impl Lifecycle for GatedKeeper {
        fn keeps_loads(&self) -> bool {
            true
        }

        fn on_membership(&self, change: &Membership<'_>) {
            if matches!(change, Membership::Snapshot(_)) {
                self.0.membership_done.store(true, Ordering::Release);
            }
        }

        fn on_signal(&self, signal: &Signal<'_>) {
            if let Signal::Load {
                worker,
                dp_rank,
                row,
                sampled_at_micros,
                signals,
            } = *signal
            {
                if !self.0.membership_done.load(Ordering::Acquire) {
                    self.0.load_before_membership.store(true, Ordering::Release);
                }
                self.0.inbox.events.lock().push(ToldEvent {
                    worker,
                    dp_rank,
                    row,
                    sampled_at_micros,
                    held_signal: None,
                    unnamed: signals == ReportSignals::NONE,
                });
                self.0.inbox.notify.notify_waiters();
            }
        }
    }

    impl Scorer for GatedKeeper {
        fn name(&self) -> &'static str {
            "gated-keeper"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let mut doc1 = PolicySpec::preset("random").expect("random preset");
    doc1.generation = 1;
    store
        .apply(AppliedSpec::validate(&doc1).expect("valid gen 1"))
        .expect("apply gen 1");
    let w0 = register_worker(&store, &objects, "http://g0:8000", Role::Single, 0, 1, 1);

    let t0 = Instant::now();
    let s1 = LoadSnapshot::from_loads_for_test(vec![(
        "http://g0:8000".to_owned(),
        load_report(t0, 100, 100.0, 0, None),
    )]);
    let (tx, rx) = watch::channel(s1);
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let gate = Arc::new(Gate {
        swapped: (StdMutex::new(false), Condvar::new()),
        proceed: (StdMutex::new(false), Condvar::new()),
        deferred: Arc::new(Notify::new()),
        deferred_seen: AtomicBool::new(false),
        membership_done: AtomicBool::new(false),
        load_before_membership: AtomicBool::new(false),
        inbox: Arc::new(KeeperInbox::default()),
    });
    let mut catalog = StageRegistry::builtin();
    let g_ref = Arc::clone(&gate);
    catalog
        .scorer("gated-keeper", move || {
            Box::new(GatedKeeper(Arc::clone(&g_ref)))
        })
        .expect("free name");
    let doc2: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 2,
            "profiles": { "p": { "score": ["gated-keeper"], "pick": "best" } },
            "bindings": [{ "profile": "p" }]
        }"#,
    )
    .expect("valid gen 2 json");
    let spec2 = AppliedSpec::validate_in(&doc2, &catalog, &[]).expect("valid gen 2");

    let g_defer = Arc::clone(&gate);
    on_deferred_for_gen(&store, move || {
        g_defer.deferred_seen.store(true, Ordering::Release);
        g_defer.deferred.notify_waiters();
    });

    let apply_store = Arc::clone(&store);
    let g_swap = Arc::clone(&gate);
    let applier = std::thread::spawn(move || {
        seam::on_swapped(move || {
            {
                let mut swapped = g_swap.swapped.0.lock().expect("swapped lock");
                *swapped = true;
                g_swap.swapped.1.notify_all();
            }
            let guard = g_swap.proceed.0.lock().expect("proceed lock");
            let (_guard, timed_out) = g_swap
                .proceed
                .1
                .wait_timeout_while(guard, Duration::from_secs(120), |ready| !*ready)
                .expect("proceed wait");
            assert!(
                !timed_out.timed_out(),
                "timed out waiting to release swapped handshake"
            );
        });
        apply_store.apply(spec2).expect("apply gen 2");
    });

    {
        let guard = gate.swapped.0.lock().expect("swapped lock");
        let (_guard, timed_out) = gate
            .swapped
            .1
            .wait_timeout_while(guard, Duration::from_secs(60), |seen| !*seen)
            .expect("swapped wait");
        assert!(
            !timed_out.timed_out(),
            "timed out waiting for world swap between store/memory.rs:686 and :689"
        );
    }

    let s2 = LoadSnapshot::from_loads_for_test(vec![(
        "http://g0:8000".to_owned(),
        load_report(t0 + Duration::from_millis(10), 654, 100.0, 0, None),
    )]);
    let deferred_wait = gate.deferred.notified();
    let premature_wait = gate.inbox.notify.notified();
    tx.send_replace(s2);
    let waited = tokio::time::timeout(Duration::from_secs(60), async {
        tokio::select! {
            () = deferred_wait => {}
            () = premature_wait => {}
        }
    })
    .await;

    {
        let mut proceed = gate.proceed.0.lock().expect("proceed lock");
        *proceed = true;
        gate.proceed.1.notify_all();
    }
    applier.join().expect("apply thread joined");
    assert!(
        waited.is_ok(),
        "timed out waiting for s2 pass at swap window"
    );
    assert!(
        !gate.load_before_membership.load(Ordering::Acquire),
        "newly installed keeper received Signal::Load before initial membership notification finished"
    );
    assert!(
        gate.deferred_seen.load(Ordering::Acquire),
        "s2 delivery must be deferred while generations < 2 between world swap and tell_built_new"
    );

    let got = gate.inbox.wait_for_len(1).await;
    tokio::time::sleep(Duration::from_millis(30)).await;
    let extra = gate.inbox.take();
    assert!(
        gate.membership_done.load(Ordering::Acquire),
        "initial membership snapshot must run before replay"
    );
    assert!(
        !gate.load_before_membership.load(Ordering::Acquire),
        "newly installed keeper received Signal::Load before initial membership notification finished"
    );
    assert_eq!(got.len(), 1, "expected exactly one replay: {got:?}");
    assert!(
        extra.is_empty(),
        "expected no duplicate replay after initial delivery: {extra:?}"
    );
    assert_eq!(got[0].worker, w0);
    assert_eq!(got[0].row.waiting_uncached_tokens, 654);

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped");
}

#[tokio::test]
async fn keeps_loads_batch_never_delivers_after_membership_removed() {
    use std::sync::{atomic::AtomicBool, Condvar, Mutex as StdMutex};

    use crate::{
        document::spec::PolicySpec, service::controller::decision_slots::tests::holder,
        stages::StageRegistry, tracking::lease::Membership,
    };

    #[derive(Debug)]
    struct RaceState {
        store: Arc<MemoryStore>,
        objects: Arc<Objects<Members>>,
        pair: Mutex<Option<(WorkerId, WorkerId)>>,
        triggered: AtomicBool,
        remover: Mutex<Option<std::thread::JoinHandle<()>>>,
        removed_cv: (StdMutex<bool>, Condvar),
        log: Mutex<Vec<(WorkerId, &'static str)>>,
        inbox: Arc<KeeperInbox>,
    }

    #[derive(Debug)]
    struct RemovingKeeper(Arc<RaceState>);

    impl Lifecycle for RemovingKeeper {
        fn keeps_loads(&self) -> bool {
            true
        }

        fn on_membership(&self, change: &Membership<'_>) {
            if let Membership::Removed(id) = *change {
                self.0.log.lock().push((id, "removed"));
                let mut done = self.0.removed_cv.0.lock().expect("removed lock");
                *done = true;
                self.0.removed_cv.1.notify_all();
            }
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
            self.0.log.lock().push((worker, "load"));
            if !self.0.triggered.swap(true, Ordering::AcqRel) {
                if let Some((a, b)) = *self.0.pair.lock() {
                    let other = if worker == a { b } else { a };
                    let store = Arc::clone(&self.0.store);
                    let objects = Arc::clone(&self.0.objects);
                    let rev = objects.read_row(other).expect("other row").revision;
                    let handle = std::thread::spawn(move || {
                        assert!(objects.remove(&store, other, rev).is_some());
                    });
                    *self.0.remover.lock() = Some(handle);
                    // Wait until leave(other) has been published to store.world (never deadlocks).
                    let start = Instant::now();
                    while self.0.store.with_snapshot(|w| w.lists(other))
                        && start.elapsed() < Duration::from_secs(1)
                    {
                        std::thread::yield_now();
                    }
                    // Give unsynchronized membership removal time to complete before returning.
                    let guard = self.0.removed_cv.0.lock().expect("removed lock");
                    let _ = self
                        .0
                        .removed_cv
                        .1
                        .wait_timeout_while(guard, Duration::from_millis(30), |done| !*done)
                        .expect("removed wait");
                }
            }
            self.0.inbox.events.lock().push(ToldEvent {
                worker,
                dp_rank,
                row,
                sampled_at_micros,
                held_signal: None,
                unnamed: signals == ReportSignals::NONE,
            });
            self.0.inbox.notify.notify_waiters();
        }
    }

    impl Scorer for RemovingKeeper {
        fn name(&self) -> &'static str {
            "removing-keeper"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let state = Arc::new(RaceState {
        store: Arc::clone(&store),
        objects: Arc::clone(&objects),
        pair: Mutex::new(None),
        triggered: AtomicBool::new(false),
        remover: Mutex::new(None),
        removed_cv: (StdMutex::new(false), Condvar::new()),
        log: Mutex::new(Vec::new()),
        inbox: Arc::new(KeeperInbox::default()),
    });
    let mut catalog = StageRegistry::builtin();
    let s_ref = Arc::clone(&state);
    catalog
        .scorer("removing-keeper", move || {
            Box::new(RemovingKeeper(Arc::clone(&s_ref)))
        })
        .expect("free name");
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "p": { "score": ["removing-keeper"], "pick": "best" } },
            "bindings": [{ "profile": "p" }]
        }"#,
    )
    .expect("valid policy json");
    store
        .apply(AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec"))
        .expect("apply gen 1");

    let w0 = register_worker(&store, &objects, "http://rm0:8000", Role::Single, 0, 1, 1);
    let w1 = register_worker(&store, &objects, "http://rm1:8000", Role::Single, 0, 1, 1);
    *state.pair.lock() = Some((w0, w1));

    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let t0 = Instant::now();
    tx.send_replace(LoadSnapshot::from_loads_for_test(vec![
        (
            "http://rm0:8000".to_owned(),
            load_report(t0, 100, 100.0, 0, None),
        ),
        (
            "http://rm1:8000".to_owned(),
            load_report(t0, 200, 100.0, 0, None),
        ),
    ]));
    let first_batch = state.inbox.wait_for_len(1).await;
    let first = first_batch[0].worker;
    let first_url = if first == w0 {
        "http://rm0:8000"
    } else {
        "http://rm1:8000"
    };
    if let Some(handle) = state.remover.lock().take() {
        handle.join().expect("remover thread finished");
    }

    // Deliver one more report to prove the first batch finished and tell_engine stayed live.
    tx.send_replace(LoadSnapshot::from_loads_for_test(vec![(
        first_url.to_owned(),
        load_report(t0 + Duration::from_millis(10), 300, 100.0, 0, None),
    )]));
    let deadline = TokioInstant::now() + Duration::from_secs(60);
    loop {
        let evs = tokio::time::timeout_at(deadline, state.inbox.wait_for_len(1))
            .await
            .expect("follow-up report delivered");
        if evs.iter().any(|ev| ev.row.waiting_uncached_tokens == 300) {
            break;
        }
    }

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped");

    let log = state.log.lock().clone();
    let mut removed = std::collections::HashSet::new();
    for &(id, kind) in &log {
        if kind == "removed" {
            removed.insert(id);
        } else if kind == "load" {
            assert!(
                !removed.contains(&id),
                "keeper received Signal::Load for {id:?} after Membership::Removed: {log:?}"
            );
        }
    }
    assert!(!removed.is_empty(), "removal must have occurred: {log:?}");
}

type BeforeTellHook = Box<dyn FnOnce() + Send>;
type DeferredHook = Box<dyn FnOnce() + Send>;
type BeforeKeepHook = Arc<dyn Fn(&StoreSnapshot, &Arc<LoadSnapshot>, bool) + Send + Sync>;

static BEFORE_TELL: Mutex<Vec<(WorkerId, BeforeTellHook)>> = Mutex::new(Vec::new());
static DEFERRED_HOOKS: Mutex<Vec<(usize, DeferredHook)>> = Mutex::new(Vec::new());
static BEFORE_DRAIN: Mutex<Vec<(usize, DeferredHook)>> = Mutex::new(Vec::new());
static BEFORE_RETRY: Mutex<Vec<(usize, DeferredHook)>> = Mutex::new(Vec::new());
static BEFORE_KEEP: Mutex<Vec<(usize, BeforeKeepHook)>> = Mutex::new(Vec::new());

fn on_before_tell_load(id: WorkerId, hook: impl FnOnce() + Send + 'static) {
    BEFORE_TELL.lock().push((id, Box::new(hook)));
}

pub(super) fn before_tell_load(id: WorkerId) {
    let hook = {
        let mut hooks = BEFORE_TELL.lock();
        hooks
            .iter()
            .position(|(target, _)| *target == id)
            .map(|idx| hooks.swap_remove(idx).1)
    };
    if let Some(hook) = hook {
        hook();
    }
}

fn on_deferred_for_gen(store: &MemoryStore, hook: impl FnOnce() + Send + 'static) {
    let key = std::ptr::from_ref(store).addr();
    DEFERRED_HOOKS.lock().push((key, Box::new(hook)));
}

pub(super) fn deferred_for_gen(store: &MemoryStore) {
    let key = std::ptr::from_ref(store).addr();
    let hook = {
        let mut hooks = DEFERRED_HOOKS.lock();
        hooks
            .iter()
            .position(|(target, _)| *target == key)
            .map(|idx| hooks.swap_remove(idx).1)
    };
    if let Some(hook) = hook {
        hook();
    }
}

fn on_before_drain_events(store: &MemoryStore, hook: impl FnOnce() + Send + 'static) {
    let key = std::ptr::from_ref(store).addr();
    BEFORE_DRAIN.lock().push((key, Box::new(hook)));
}

pub(super) fn before_drain_events(store: &MemoryStore) {
    let key = std::ptr::from_ref(store).addr();
    let hook = {
        let mut hooks = BEFORE_DRAIN.lock();
        hooks
            .iter()
            .position(|(target, _)| *target == key)
            .map(|idx| hooks.remove(idx).1)
    };
    if let Some(hook) = hook {
        hook();
    }
}

fn on_before_retry(store: &MemoryStore, hook: impl FnOnce() + Send + 'static) {
    let key = std::ptr::from_ref(store).addr();
    BEFORE_RETRY.lock().push((key, Box::new(hook)));
}

pub(super) fn before_retry(store: &MemoryStore) {
    let key = std::ptr::from_ref(store).addr();
    let hook = {
        let mut hooks = BEFORE_RETRY.lock();
        hooks
            .iter()
            .position(|(target, _)| *target == key)
            .map(|idx| hooks.remove(idx).1)
    };
    if let Some(hook) = hook {
        hook();
    }
}

struct KeepHookGuard(usize);

impl Drop for KeepHookGuard {
    fn drop(&mut self) {
        BEFORE_KEEP.lock().retain(|(target, _)| *target != self.0);
    }
}

fn on_before_keep_loads(
    store: &MemoryStore,
    hook: impl Fn(&StoreSnapshot, &Arc<LoadSnapshot>, bool) + Send + Sync + 'static,
) -> KeepHookGuard {
    let key = std::ptr::from_ref(store).addr();
    BEFORE_KEEP.lock().push((key, Arc::new(hook)));
    KeepHookGuard(key)
}

pub(super) fn before_keep_loads(
    store: &MemoryStore,
    world: &StoreSnapshot,
    newest: &Arc<LoadSnapshot>,
    is_copies: bool,
) {
    let key = std::ptr::from_ref(store).addr();
    let hook = BEFORE_KEEP
        .lock()
        .iter()
        .find(|(target, _)| *target == key)
        .map(|(_, hook)| Arc::clone(hook));
    if let Some(hook) = hook {
        hook(world, newest, is_copies);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn keeps_loads_on_signal_reading_worker_row_does_not_deadlock_concurrent_removal() {
    use std::sync::atomic::AtomicBool;

    use tokio::sync::oneshot;

    use crate::{
        document::spec::PolicySpec, service::controller::decision_slots::tests::holder,
        stages::StageRegistry, tracking::lease::Membership,
    };

    #[derive(Debug)]
    struct State {
        store: Arc<MemoryStore>,
        objects: Arc<Objects<Members>>,
        workers: Mutex<Option<[(WorkerId, u64); 2]>>,
        triggered: AtomicBool,
        remover: Mutex<Option<std::thread::JoinHandle<()>>>,
        read_tx: Mutex<Option<oneshot::Sender<Option<WorkerId>>>>,
        log: Mutex<Vec<(WorkerId, &'static str)>>,
        inbox: Arc<KeeperInbox>,
    }

    #[derive(Debug)]
    struct ReadRowKeeper(Arc<State>);

    impl Lifecycle for ReadRowKeeper {
        fn keeps_loads(&self) -> bool {
            true
        }

        fn on_membership(&self, change: &Membership<'_>) {
            if let Membership::Removed(id) = *change {
                self.0.log.lock().push((id, "removed"));
            }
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
            self.0.log.lock().push((worker, "load"));
            if !self.0.triggered.swap(true, Ordering::AcqRel) {
                if let Some([(a, a_rev), (b, b_rev)]) = *self.0.workers.lock() {
                    let (other, other_rev) = if worker == a { (b, b_rev) } else { (a, a_rev) };
                    let store = Arc::clone(&self.0.store);
                    let objects = Arc::clone(&self.0.objects);
                    let handle = std::thread::spawn(move || {
                        assert!(objects.remove(&store, other, other_rev).is_some());
                    });
                    *self.0.remover.lock() = Some(handle);
                    let start = Instant::now();
                    let mut listed = true;
                    while listed && start.elapsed() < Duration::from_secs(30) {
                        std::thread::yield_now();
                        listed = self.0.store.with_snapshot(|w| w.lists(other));
                    }
                    let tx = self.0.read_tx.lock().take();
                    // Remover now holds `turn` (or has already released it after enqueueing). A
                    // read ahead of it would show nothing, so it is told by the dropped sender.
                    if !listed {
                        let seen = self.0.objects.read_row(worker).map(|r| r.id);
                        if let Some(tx) = tx {
                            let _ = tx.send(seen);
                        }
                    }
                }
            }
            self.0.inbox.events.lock().push(ToldEvent {
                worker,
                dp_rank,
                row,
                sampled_at_micros,
                held_signal: None,
                unnamed: signals == ReportSignals::NONE,
            });
            self.0.inbox.notify.notify_waiters();
        }
    }

    impl Scorer for ReadRowKeeper {
        fn name(&self) -> &'static str {
            "read-row-keeper"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (read_tx, read_rx) = oneshot::channel();
    let state = Arc::new(State {
        store: Arc::clone(&store),
        objects: Arc::clone(&objects),
        workers: Mutex::new(None),
        triggered: AtomicBool::new(false),
        remover: Mutex::new(None),
        read_tx: Mutex::new(Some(read_tx)),
        log: Mutex::new(Vec::new()),
        inbox: Arc::new(KeeperInbox::default()),
    });
    let mut catalog = StageRegistry::builtin();
    let s_ref = Arc::clone(&state);
    catalog
        .scorer("read-row-keeper", move || {
            Box::new(ReadRowKeeper(Arc::clone(&s_ref)))
        })
        .expect("free name");
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "p": { "score": ["read-row-keeper"], "pick": "best" } },
            "bindings": [{ "profile": "p" }]
        }"#,
    )
    .expect("valid policy json");
    store
        .apply(AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec"))
        .expect("apply gen 1");

    let w0 = register_worker(&store, &objects, "http://dl0:8000", Role::Single, 0, 1, 1);
    let w1 = register_worker(&store, &objects, "http://dl1:8000", Role::Single, 0, 1, 1);
    let r0 = objects.read_row(w0).expect("w0 row").revision;
    let r1 = objects.read_row(w1).expect("w1 row").revision;
    *state.workers.lock() = Some([(w0, r0), (w1, r1)]);

    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let t0 = Instant::now();
    tx.send_replace(LoadSnapshot::from_loads_for_test(vec![
        (
            "http://dl0:8000".to_owned(),
            load_report(t0, 100, 100.0, 0, None),
        ),
        (
            "http://dl1:8000".to_owned(),
            load_report(t0, 200, 100.0, 0, None),
        ),
    ]));

    let read_id = tokio::time::timeout(Duration::from_secs(60), read_rx)
        .await
        .expect(
            "keeper on_signal calling Objects::read_row deadlocked with concurrent Objects::remove",
        )
        .expect("the removed worker left the list ahead of the read");
    let first = read_id.expect("standing worker row readable inside on_signal");
    let first_url = if first == w0 {
        "http://dl0:8000"
    } else {
        "http://dl1:8000"
    };

    if let Some(handle) = state.remover.lock().take() {
        handle.join().expect("remover thread finished");
    }

    tx.send_replace(LoadSnapshot::from_loads_for_test(vec![(
        first_url.to_owned(),
        load_report(t0 + Duration::from_millis(10), 333, 100.0, 0, None),
    )]));
    let deadline = TokioInstant::now() + Duration::from_secs(60);
    loop {
        let evs = tokio::time::timeout_at(deadline, state.inbox.wait_for_len(1))
            .await
            .expect("follow-up report delivered");
        if evs.iter().any(|ev| ev.row.waiting_uncached_tokens == 333) {
            break;
        }
    }

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped");

    let log = state.log.lock().clone();
    let mut removed = std::collections::HashSet::new();
    for &(id, kind) in &log {
        if kind == "removed" {
            removed.insert(id);
        } else if kind == "load" {
            assert!(
                !removed.contains(&id),
                "keeper received Signal::Load for {id:?} after Membership::Removed: {log:?}"
            );
        }
    }
    assert!(!removed.is_empty(), "removal must have occurred: {log:?}");
}

#[tokio::test]
async fn keeps_loads_in_place_resize_never_delivers_old_object_after_membership_resized() {
    use crate::{
        document::spec::PolicySpec,
        engine::view::WireModes,
        service::controller::decision_slots::tests::holder,
        stages::StageRegistry,
        store::{MembershipChange, Registrant, WorkerFacts},
        tracking::lease::Membership,
    };

    #[derive(Debug)]
    struct ResizeState {
        log: Mutex<Vec<(WorkerId, &'static str, u32)>>,
        inbox: Arc<KeeperInbox>,
    }

    #[derive(Debug)]
    struct ResizeKeeper(Arc<ResizeState>);

    impl Lifecycle for ResizeKeeper {
        fn keeps_loads(&self) -> bool {
            true
        }

        fn on_membership(&self, change: &Membership<'_>) {
            if let Membership::Resized(id) = *change {
                self.0.log.lock().push((id, "resized", 0));
            }
        }

        fn on_signal(&self, signal: &Signal<'_>) {
            if let Signal::Load {
                worker,
                dp_rank,
                row,
                sampled_at_micros,
                signals,
            } = *signal
            {
                self.0
                    .log
                    .lock()
                    .push((worker, "load", row.waiting_uncached_tokens));
                self.0.inbox.events.lock().push(ToldEvent {
                    worker,
                    dp_rank,
                    row,
                    sampled_at_micros,
                    held_signal: None,
                    unnamed: signals == ReportSignals::NONE,
                });
                self.0.inbox.notify.notify_waiters();
            }
        }
    }

    impl Scorer for ResizeKeeper {
        fn name(&self) -> &'static str {
            "resize-keeper"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let state = Arc::new(ResizeState {
        log: Mutex::new(Vec::new()),
        inbox: Arc::new(KeeperInbox::default()),
    });
    let mut catalog = StageRegistry::builtin();
    let s_ref = Arc::clone(&state);
    catalog
        .scorer("resize-keeper", move || {
            Box::new(ResizeKeeper(Arc::clone(&s_ref)))
        })
        .expect("free name");
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "p": { "score": ["resize-keeper"], "pick": "best" } },
            "bindings": [{ "profile": "p" }]
        }"#,
    )
    .expect("valid policy json");
    store
        .apply(AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec"))
        .expect("apply gen 1");

    let w0 = register_worker(&store, &objects, "http://rs0:8000", Role::Single, 0, 2, 1);
    let probe = register_worker(
        &store,
        &objects,
        "http://rs-probe:8000",
        Role::Single,
        0,
        1,
        1,
    );
    let w0_old = objects.object_of(w0).expect("w0 old handle");
    let probe_obj = objects.object_of(probe).expect("probe handle");

    // Resize w0 in place between `row_standing` and `tell_load` while `deliver_worker` holds `w0_old`.
    let resize_store = Arc::clone(&store);
    let resize_objects = Arc::clone(&objects);
    on_before_tell_load(w0, move || {
        let change = resize_objects.upsert(
            &resize_store,
            WorkerFacts {
                key: "http://rs0:8000".to_owned(),
                engine: "http://rs0:8000".to_owned(),
                incarnation: 1,
                role: Role::Single,
                wire_modes: WireModes::HTTP,
                models: vec!["m".to_owned()],
                dp_rank: 0,
                dp_size: 4,
                ..WorkerFacts::default()
            },
            Registrant::Control,
        );
        assert_eq!(change, Some(MembershipChange::Resized { id: w0 }));
    });

    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let t0 = Instant::now();
    let s1 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (
                "http://rs0:8000".to_owned(),
                load_report(t0, 321, 100.0, 0, None),
            ),
            (
                "http://rs-probe:8000".to_owned(),
                load_report(t0, 111, 100.0, 0, None),
            ),
        ],
        |url| match url {
            "http://rs0:8000" => Some(Arc::clone(&w0_old)),
            "http://rs-probe:8000" => Some(Arc::clone(&probe_obj)),
            _ => None,
        },
    );
    tx.send_replace(s1);

    let deadline = TokioInstant::now() + Duration::from_secs(60);
    loop {
        let evs = tokio::time::timeout_at(deadline, state.inbox.wait_for_len(1))
            .await
            .expect("probe report delivered");
        if evs.iter().any(|ev| ev.worker == probe) {
            break;
        }
    }

    let log = state.log.lock().clone();
    let resized_at = log
        .iter()
        .position(|&(id, kind, _)| id == w0 && kind == "resized")
        .expect("Membership::Resized must have been delivered");
    let stale_after = log[resized_at + 1..]
        .iter()
        .any(|&(id, kind, tokens)| id == w0 && kind == "load" && tokens == 321);
    assert!(
        !stale_after,
        "old worker object report (321) must not be delivered after Membership::Resized: {log:?}"
    );

    // Once the resized object publishes its own report, keepers receive it.
    let w0_new = objects.object_of(w0).expect("w0 new handle");
    assert!(!Arc::ptr_eq(&w0_old, &w0_new));
    let s2 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(
            "http://rs0:8000".to_owned(),
            load_report(t0 + Duration::from_millis(10), 654, 100.0, 0, None),
        )],
        |_| Some(Arc::clone(&w0_new)),
    );
    tx.send_replace(s2);
    let deadline = TokioInstant::now() + Duration::from_secs(60);
    loop {
        let evs = tokio::time::timeout_at(deadline, state.inbox.wait_for_len(1))
            .await
            .expect("new resized worker report delivered");
        if evs
            .iter()
            .any(|ev| ev.worker == w0 && ev.row.waiting_uncached_tokens == 654)
        {
            break;
        }
    }

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn keeps_loads_in_flight_decision_rejects_kept_snapshot_from_newer_worker_list_revision() {
    use std::{collections::BTreeMap, sync::mpsc};

    use tokio::sync::oneshot;

    use crate::{
        document::spec::PolicySpec,
        service::controller::{
            decision_slots::{
                tests::{frame_for, holder, taken_at, GATEWAY},
                Part,
            },
            frame_decision::{self, FrameBuffers},
            wire::Checked,
        },
        stages::StageRegistry,
    };

    let inbox = Arc::new(KeeperInbox::default());
    let mut catalog = StageRegistry::builtin();
    let i_ref = Arc::clone(&inbox);
    catalog
        .scorer("keeper", move || {
            Box::new(TestKeeper {
                name: "keeper",
                inbox: Arc::clone(&i_ref),
                column: None,
                panics: false,
            })
        })
        .expect("free scorer name");
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "p": {
                "score": [{ "least-load": { "weight": 8 } }, "keeper"],
                "pick": "best"
            } },
            "bindings": [{ "profile": "p" }]
        }"#,
    )
    .expect("valid policy json");

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec"))
        .expect("apply gen 1");

    let w0 = register_worker(&store, &objects, "http://lr0:8000", Role::Single, 0, 1, 1);
    let w1 = register_worker(&store, &objects, "http://lr1:8000", Role::Single, 0, 1, 1);
    let w2 = register_worker(&store, &objects, "http://lr2:8000", Role::Single, 0, 1, 1);

    let a_obj = objects.object_of(w0).expect("w0 A handle");
    let w1_obj = objects.object_of(w1).expect("w1 handle");
    let w2_obj = objects.object_of(w2).expect("w2 handle");
    // High in-flight load on w0 and w2 ensures least-load picks w1 when no kept snapshot is read.
    for _ in 0..10 {
        a_obj.increment_load();
        w2_obj.increment_load();
    }

    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let decide_once = |store: &Arc<MemoryStore>, objects: &Arc<Objects<Members>>, req_id: u8| {
        let world = store.snapshot();
        let req = Checked::new(frame_for("m", req_id, u64::from(req_id))).expect("checked frame");
        let now = Instant::now();
        let taken = taken_at(&req, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let empty = Arc::new(LoadSnapshot::default());
        let (decision, _) =
            frame_decision::decide(store, &world, objects, &taken, &mut frames, &empty, &own)
                .expect("decision succeeds");
        decision
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("target")
            .id
    };

    let (pinned_tx, pinned_rx) = oneshot::channel::<()>();
    let (resume_tx, resume_rx) = mpsc::channel::<()>();
    let d_store = Arc::clone(&store);
    let d_objects = Arc::clone(&objects);
    let in_flight = tokio::task::spawn_blocking(move || {
        frame_decision::tests::on_pinned_generation(move || {
            let _ = pinned_tx.send(());
            resume_rx.recv().expect("resume signal");
        });
        decide_once(&d_store, &d_objects, 1)
    });

    pinned_rx.await.expect("decision pinned worker list A");

    // Replace A with B in place while the decision is paused between pinning A and reading kept loads.
    let w0_rev = objects.read_row(w0).expect("w0 row").revision;
    let mut labels = BTreeMap::new();
    labels.insert("gen".to_owned(), "b".to_owned());
    assert!(objects
        .patch(
            &store,
            w0,
            WorkerPatch {
                labels: Some(labels),
                ..WorkerPatch::default()
            },
            w0_rev,
        )
        .is_some());
    let b_obj = objects.object_of(w0).expect("w0 B handle");
    assert!(!Arc::ptr_eq(&a_obj, &b_obj));

    // Publish an A-sourced idle report for w0 alongside busy reports for w1 and w2.
    let t0 = Instant::now();
    let s1 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (
                "http://lr0:8000".to_owned(),
                load_report(t0, 0, 10.0, 0, None),
            ),
            (
                "http://lr1:8000".to_owned(),
                load_report(t0, 900_000, 10.0, 0, None),
            ),
            (
                "http://lr2:8000".to_owned(),
                load_report(t0, 900_000, 10.0, 0, None),
            ),
        ],
        |url| match url {
            "http://lr0:8000" => Some(Arc::clone(&a_obj)),
            "http://lr1:8000" => Some(Arc::clone(&w1_obj)),
            "http://lr2:8000" => Some(Arc::clone(&w2_obj)),
            _ => None,
        },
    );
    tx.send_replace(s1);

    let mut seen = Vec::new();
    let deadline = TokioInstant::now() + Duration::from_secs(60);
    while !(seen.iter().any(|ev: &ToldEvent| ev.worker == w1)
        && seen.iter().any(|ev: &ToldEvent| ev.worker == w2))
    {
        let batch = tokio::time::timeout_at(deadline, inbox.wait_for_len(1))
            .await
            .expect("w1 and w2 reports delivered");
        seen.extend(batch);
    }
    // Give `keep_loads_if_reads` a moment to complete after the last `on_signal` in the batch.
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(
        !seen.iter().any(|ev| ev.worker == w0),
        "keeper must not have received A-sourced report for replaced worker B: {seen:?}"
    );

    resume_tx.send(()).expect("resume in-flight decision");
    let picked = in_flight.await.expect("in-flight decision finished");
    assert_ne!(
        picked, w0,
        "in-flight decision pinning worker A must not score A's untold report after A->B replacement"
    );

    // Once B's own idle report is delivered at the current list revision, decisions route to w0.
    let s2 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (
                "http://lr0:8000".to_owned(),
                load_report(t0 + Duration::from_millis(10), 0, 10.0, 0, None),
            ),
            (
                "http://lr1:8000".to_owned(),
                load_report(t0 + Duration::from_millis(10), 900_000, 10.0, 0, None),
            ),
            (
                "http://lr2:8000".to_owned(),
                load_report(t0 + Duration::from_millis(10), 900_000, 10.0, 0, None),
            ),
        ],
        |url| match url {
            "http://lr0:8000" => Some(Arc::clone(&b_obj)),
            "http://lr1:8000" => Some(Arc::clone(&w1_obj)),
            "http://lr2:8000" => Some(Arc::clone(&w2_obj)),
            _ => None,
        },
    );
    tx.send_replace(s2);
    let deadline = TokioInstant::now() + Duration::from_secs(60);
    loop {
        let evs = tokio::time::timeout_at(deadline, inbox.wait_for_len(1))
            .await
            .expect("B's own report delivered");
        if evs.iter().any(|ev| ev.worker == w0) {
            break;
        }
    }
    let deadline = TokioInstant::now() + Duration::from_secs(60);
    while decide_once(&store, &objects, 2) != w0 && TokioInstant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        decide_once(&store, &objects, 2),
        w0,
        "decision at current list revision reads B's delivered report"
    );

    // Removing an unrelated worker advances list revision and re-tags the kept snapshot.
    let w2_rev = objects.read_row(w2).expect("w2 row").revision;
    assert!(objects.remove(&store, w2, w2_rev).is_some());
    let deadline = TokioInstant::now() + Duration::from_secs(60);
    while decide_once(&store, &objects, 3) != w0 && TokioInstant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        decide_once(&store, &objects, 3),
        w0,
        "decision after unrelated removal still reads re-tagged kept snapshot"
    );

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped");
}

#[tokio::test]
async fn keeps_loads_retries_after_eight_pass_list_revision_burst_and_keeps_snapshot() {
    use std::sync::atomic::AtomicUsize;

    use crate::{
        document::spec::PolicySpec,
        service::controller::{
            decision_slots::{
                tests::{frame_for, holder, taken_at, GATEWAY},
                Part,
            },
            frame_decision::{self, FrameBuffers},
            wire::Checked,
        },
        stages::StageRegistry,
    };

    let inbox = Arc::new(KeeperInbox::default());
    let mut catalog = StageRegistry::builtin();
    let i_ref = Arc::clone(&inbox);
    catalog
        .scorer("keeper", move || {
            Box::new(TestKeeper {
                name: "keeper",
                inbox: Arc::clone(&i_ref),
                column: None,
                panics: false,
            })
        })
        .expect("free scorer name");
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "p": {
                "score": [{ "least-load": { "weight": 8 } }, "keeper"],
                "pick": "best"
            } },
            "bindings": [{ "profile": "p" }]
        }"#,
    )
    .expect("valid policy json");

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec"))
        .expect("apply gen 1");

    let w0 = register_worker(&store, &objects, "http://br0:8000", Role::Single, 0, 1, 1);
    let w1 = register_worker(&store, &objects, "http://br1:8000", Role::Single, 0, 1, 1);
    let w0_obj = objects.object_of(w0).expect("w0 handle");
    for _ in 0..10 {
        w0_obj.increment_load();
    }

    let t0 = Instant::now();
    let s0 = LoadSnapshot::from_loads_for_test(vec![
        (
            "http://br0:8000".to_owned(),
            load_report(t0, 900_000, 10.0, 0, None),
        ),
        (
            "http://br1:8000".to_owned(),
            load_report(t0, 0, 100.0, 0, None),
        ),
    ]);
    let (tx, rx) = watch::channel(s0);
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));
    tokio::time::timeout(Duration::from_secs(60), inbox.wait_for_len(2))
        .await
        .expect("initial snapshot delivered");

    let decide_once = |store: &Arc<MemoryStore>, objects: &Arc<Objects<Members>>, req_id: u8| {
        let world = store.snapshot();
        let req = Checked::new(frame_for("m", req_id, u64::from(req_id))).expect("checked frame");
        let now = Instant::now();
        let taken = taken_at(&req, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let empty = Arc::new(LoadSnapshot::default());
        let (decision, _) =
            frame_decision::decide(store, &world, objects, &taken, &mut frames, &empty, &own)
                .expect("decision succeeds");
        decision
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("target")
            .id
    };

    assert_eq!(decide_once(&store, &objects, 1), w1);

    let burst_hits = Arc::new(AtomicUsize::new(0));
    let burst7_id = Arc::new(Mutex::new(None));
    let t1 = t0 + Duration::from_millis(10);
    let mut loads = vec![
        (
            "http://br0:8000".to_owned(),
            load_report(t1, 0, 100.0, 0, None),
        ),
        (
            "http://br1:8000".to_owned(),
            load_report(t1, 900_000, 10.0, 0, None),
        ),
    ];
    for i in 0..8 {
        let url = format!("http://burst-{i}:8000");
        loads.push((url.clone(), load_report(t1, 900_000, 10.0, 0, None)));
        let h_store = Arc::clone(&store);
        let h_objects = Arc::clone(&objects);
        let h_hits = Arc::clone(&burst_hits);
        let h_burst7 = Arc::clone(&burst7_id);
        on_before_drain_events(&store, move || {
            let id = register_worker(&h_store, &h_objects, &url, Role::Single, 0, 1, 1);
            if i == 7 {
                *h_burst7.lock() = Some(id);
            }
            h_hits.fetch_add(1, Ordering::Release);
        });
    }

    tx.send_replace(LoadSnapshot::from_loads_for_test(loads));

    let burst_deadline = TokioInstant::now() + Duration::from_secs(60);
    while burst_hits.load(Ordering::Acquire) < 8 && TokioInstant::now() < burst_deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        burst_hits.load(Ordering::Acquire),
        8,
        "all 8 passes must observe a concurrent list revision move before drain_events"
    );

    let keep_deadline = TokioInstant::now() + Duration::from_secs(60);
    while decide_once(&store, &objects, 2) != w0 && TokioInstant::now() < keep_deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        decide_once(&store, &objects, 2),
        w0,
        "tell_engine must retry after 8-pass revision burst and keep snapshot without waiting for next load publication"
    );

    let burst7 = burst7_id.lock().expect("burst-7 registered");
    assert!(
        inbox.events.lock().iter().any(|ev| ev.worker == burst7),
        "retry full scan must deliver load report for burst-7 whose event was drained on pass 8"
    );

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped");
}

#[test]
fn keeps_loads_wildcard_decision_with_outgoing_worker_cannot_score_undelivered_snapshot() {
    use smg_worker::UNKNOWN_MODEL_ID;

    use crate::{
        document::spec::PolicySpec,
        engine::view::WireModes,
        service::controller::{
            decision_slots::{
                tests::{frame_for, holder, taken_at, GATEWAY},
                Part,
            },
            frame_decision::{self, FrameBuffers},
            wire::Checked,
        },
        stages::StageRegistry,
        store::{MembershipChange, Registrant, WorkerFacts},
    };

    let inbox = Arc::new(KeeperInbox::default());
    let mut catalog = StageRegistry::builtin();
    let i_ref = Arc::clone(&inbox);
    catalog
        .scorer("keeper", move || {
            Box::new(TestKeeper {
                name: "keeper",
                inbox: Arc::clone(&i_ref),
                column: None,
                panics: false,
            })
        })
        .expect("free scorer name");
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "p": {
                "score": [{ "least-load": { "weight": 8 } }, "keeper"],
                "pick": "best"
            } },
            "bindings": [{ "profile": "p" }]
        }"#,
    )
    .expect("valid policy json");

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec"))
        .expect("apply gen 1");

    let w0 = register_worker(&store, &objects, "http://out0:8000", Role::Single, 0, 1, 1);
    let w1 = register_worker(&store, &objects, "http://out1:8000", Role::Single, 0, 1, 1);
    let a_obj = objects.object_of(w0).expect("w0 A handle");
    let w1_obj = objects.object_of(w1).expect("w1 handle");
    let w0_obj_id = objects.object(w0).expect("w0 object id");
    // High in-flight load on w0 ensures least-load picks w1 when no kept snapshot is read.
    for _ in 0..10 {
        a_obj.increment_load();
    }

    let old_world = store.snapshot();
    let before_replace = objects.registry().global_generation();
    assert!(
        !before_replace.is_cut(),
        "wildcard fleet must start uncut so the decision exercises the outgoing fallback"
    );
    let rev_before = objects.list_revision();
    assert_eq!(rev_before & 1, 0, "quiescent list_revision must be even");

    let (mut told, gens) = (ToldLoads::default(), store.generations());

    let decide_wildcard = |world: &StoreSnapshot, req_id: u8| {
        let req = Checked::new(frame_for(UNKNOWN_MODEL_ID, req_id, u64::from(req_id)))
            .expect("checked wildcard frame");
        let now = Instant::now();
        let taken = taken_at(&req, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let empty = Arc::new(LoadSnapshot::default());
        let (decision, _) =
            frame_decision::decide(&store, world, &objects, &taken, &mut frames, &empty, &own)
                .expect("wildcard decision succeeds");
        decision
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("target")
            .id
    };

    // Pause same-URL incarnation replacement right after `held.leave(w0)` on `self.unstage`.
    let staged_guard = objects.lock_staged_for_test();
    let r_store = Arc::clone(&store);
    let r_objects = Arc::clone(&objects);
    let replace = std::thread::spawn(move || {
        r_objects.upsert(
            &r_store,
            WorkerFacts {
                key: "http://out0:8000".to_owned(),
                engine: "http://out0:8000".to_owned(),
                incarnation: 2,
                role: Role::Single,
                wire_modes: WireModes::HTTP,
                models: vec!["m".to_owned()],
                dp_rank: 0,
                dp_size: 1,
                ..WorkerFacts::default()
            },
            Registrant::Control,
        )
    });

    let leave_deadline = Instant::now() + Duration::from_secs(5);
    while objects.standing(&w0_obj_id).is_some() {
        assert!(
            Instant::now() < leave_deadline,
            "replacement writer did not leave outgoing row in time"
        );
        std::thread::yield_now();
    }
    assert!(objects.row_standing_revision(&a_obj).is_none());
    assert!(
        Arc::ptr_eq(&objects.registry().global_generation(), &before_replace),
        "registry fleet publication must still be paused on staged lock"
    );

    let t0 = Instant::now();
    let s1 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (
                "http://out0:8000".to_owned(),
                load_report(t0, 0, 10.0, 0, None),
            ),
            (
                "http://out1:8000".to_owned(),
                load_report(t0, 900_000, 10.0, 0, None),
            ),
        ],
        |url| match url {
            "http://out0:8000" => Some(Arc::clone(&a_obj)),
            "http://out1:8000" => Some(Arc::clone(&w1_obj)),
            _ => None,
        },
    );
    let kept = told.tell_keepers((&store, &objects, &gens), &s1, Vec::new(), false);
    assert!(
        !kept,
        "tell_keepers must request a retry while replacement holds list_revision odd"
    );

    let picked = decide_wildcard(&old_world, 1);
    assert_eq!(
        objects.unstated(),
        0,
        "wildcard fleet cut must resolve the outgoing worker through outgoing fallback"
    );
    assert!(
        !inbox.events.lock().iter().any(|ev| ev.worker == w0),
        "keeper must not have received w0's report after held.leave"
    );
    assert_ne!(
        picked, w0,
        "wildcard decision holding old world with outgoing worker must not score untold load snapshot"
    );
    assert_ne!(
        objects.list_revision() & 1,
        0,
        "list_revision must remain odd from held.leave through registry publication"
    );

    drop(staged_guard);
    let w_new = match replace.join().expect("replace writer") {
        Some(MembershipChange::Replaced { old, new }) => {
            assert_eq!(old, w0);
            new
        }
        other => panic!("expected replacement, got {other:?}"),
    };
    let rev_after = objects.list_revision();
    assert_eq!(rev_after & 1, 0, "list_revision must return even after put");
    assert!(rev_after > rev_before, "list_revision must advance");

    let new_row = objects.read_row(w_new).expect("replacement row");
    objects.connect_row(&store, w_new, new_row.revision);
    let b_obj = objects.object_of(w_new).expect("replacement B handle");
    let s2 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (
                "http://out0:8000".to_owned(),
                load_report(t0 + Duration::from_millis(10), 0, 10.0, 0, None),
            ),
            (
                "http://out1:8000".to_owned(),
                load_report(t0 + Duration::from_millis(10), 900_000, 10.0, 0, None),
            ),
        ],
        |url| match url {
            "http://out0:8000" => Some(Arc::clone(&b_obj)),
            "http://out1:8000" => Some(Arc::clone(&w1_obj)),
            _ => None,
        },
    );
    let kept_after = told.tell_keepers((&store, &objects, &gens), &s2, Vec::new(), true);
    assert!(
        kept_after,
        "tell_keepers must keep snapshot after replacement finishes"
    );
    {
        let events = inbox.events.lock();
        assert!(
            events.iter().any(|ev| ev.worker == w_new),
            "replacement B report must reach keeper"
        );
        assert!(
            !events.iter().any(|ev| ev.worker == w0),
            "outgoing w0 must never reach keeper"
        );
    }
    let current_world = store.snapshot();
    assert_eq!(
        decide_wildcard(&current_world, 2),
        w_new,
        "wildcard decision after replacement reads B's delivered load report"
    );
}

#[test]
fn keeps_loads_batched_reconcile_holds_list_revision_odd_until_batch_publishes() {
    use std::sync::mpsc;

    use crate::service::controller::decision_slots::tests::holder;

    let leader_store = Arc::new(MemoryStore::new());
    let leader = holder(&leader_store);
    let w0 = register_worker(
        &leader_store,
        &leader,
        "http://rec0:8000",
        Role::Single,
        0,
        1,
        1,
    );
    let w1 = register_worker(
        &leader_store,
        &leader,
        "http://rec1:8000",
        Role::Single,
        0,
        1,
        1,
    );
    let _w2 = register_worker(
        &leader_store,
        &leader,
        "http://rec2:8000",
        Role::Single,
        0,
        1,
        1,
    );

    let standby_store = Arc::new(MemoryStore::new());
    let standby = holder(&standby_store);
    assert!(standby.restore_from(&standby_store, leader.checkpoint(&leader_store)));

    let w0_rev = leader.read_row(w0).expect("leader w0").revision;
    assert!(leader.remove(&leader_store, w0, w0_rev).is_some());
    let w1_rev = leader.read_row(w1).expect("leader w1").revision;
    assert!(leader.remove(&leader_store, w1, w1_rev).is_some());
    let cut = leader.checkpoint(&leader_store);

    let before = standby.registry().global_generation();
    let w0_obj_id = standby.object(w0).expect("standby w0 object id");
    let w1_obj_id = standby.object(w1).expect("standby w1 object id");
    let rev_before = standby.list_revision();
    assert_eq!(rev_before & 1, 0);

    let (ended_tx, ended_rx) = mpsc::channel::<()>();
    let (resume_tx, resume_rx) = mpsc::channel::<()>();
    let (after_end_tx, after_end_rx) = mpsc::channel::<()>();
    let s_store = Arc::clone(&standby_store);
    let s_objects = Arc::clone(&standby);
    let restore = std::thread::spawn(move || {
        let mut ended = 0usize;
        let _end_hook = Objects::<Members>::on_after_end_for_test(move |id| {
            if id == w0 || id == w1 {
                ended += 1;
                if ended == 2 {
                    let _ = ended_tx.send(());
                    resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("resume after staged lock");
                }
            }
        });
        let _staged_hook = Objects::<Members>::on_before_reconcile_staged_for_test(move || {
            let _ = after_end_tx.send(());
        });
        s_objects.restore_from(&s_store, cut)
    });

    ended_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("reconcile ended second removed worker");
    assert_ne!(
        standby.list_revision() & 1,
        0,
        "list_revision must stay odd while nested end guard is live"
    );
    let staged_guard = standby.lock_staged_for_test();
    resume_tx
        .send(())
        .expect("resume reconcile past second end");

    after_end_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("reconcile returned from both removals");
    assert!(standby.standing(&w0_obj_id).is_none());
    assert!(standby.standing(&w1_obj_id).is_none());
    assert!(
        Arc::ptr_eq(&standby.registry().global_generation(), &before),
        "batched reconcile must still defer fleet publication until MembershipBatch drops"
    );
    assert_ne!(
        standby.list_revision() & 1,
        0,
        "list_revision must remain odd after end returns until batched fleet publication finishes"
    );

    drop(staged_guard);
    assert!(restore.join().expect("restore thread"));
    let rev_after = standby.list_revision();
    assert_eq!(rev_after & 1, 0);
    assert!(rev_after > rev_before);
}

#[test]
fn keeps_loads_deliver_retry_between_store_write_and_list_bump_keeps_no_snapshot() {
    use std::sync::mpsc;

    use crate::{
        document::spec::PolicySpec,
        service::controller::{
            decision_slots::{
                tests::{frame_for, holder, taken_at, GATEWAY},
                Part,
            },
            frame_decision::{self, FrameBuffers},
            wire::Checked,
        },
        stages::StageRegistry,
        store::MembershipChange,
    };

    let inbox = Arc::new(KeeperInbox::default());
    let mut catalog = StageRegistry::builtin();
    let i_ref = Arc::clone(&inbox);
    catalog
        .scorer("keeper", move || {
            Box::new(TestKeeper {
                name: "keeper",
                inbox: Arc::clone(&i_ref),
                column: None,
                panics: false,
            })
        })
        .expect("free scorer name");
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "p": {
                "score": [{ "least-load": { "weight": 8 } }, "keeper"],
                "pick": "best"
            } },
            "bindings": [{ "profile": "p" }]
        }"#,
    )
    .expect("valid policy json");

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec"))
        .expect("apply gen 1");

    let w0 = register_worker(&store, &objects, "http://win0:8000", Role::Single, 0, 1, 1);
    let w1 = register_worker(&store, &objects, "http://win1:8000", Role::Single, 0, 1, 1);
    let w0_obj = objects.object_of(w0).expect("w0 handle");
    let w1_obj = objects.object_of(w1).expect("w1 handle");
    let w0_rev = objects.read_row(w0).expect("w0 row").revision;
    for _ in 0..10 {
        w0_obj.increment_load();
    }

    let old_world = store.snapshot();
    let rev_before = objects.list_revision();
    assert_eq!(rev_before & 1, 0);

    let (paused_tx, paused_rx) = mpsc::channel::<()>();
    let (resume_tx, resume_rx) = mpsc::channel::<()>();
    let r_store = Arc::clone(&store);
    let r_objects = Arc::clone(&objects);
    let remove = std::thread::spawn(move || {
        let _hook = Objects::<Members>::on_after_store_leave_for_test(move |id| {
            if id == w0 {
                let _ = paused_tx.send(());
                resume_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("resume remove before end");
            }
        });
        r_objects.remove(&r_store, w0, w0_rev)
    });

    paused_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("remove paused between store write and ListBump");
    assert_eq!(
        objects.list_revision(),
        rev_before,
        "ListBump must not have opened before end(w0)"
    );
    assert!(objects.row_standing_revision(&w0_obj).is_some());

    let t0 = Instant::now();
    let s1 = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (
                "http://win0:8000".to_owned(),
                load_report(t0, 0, 10.0, 0, None),
            ),
            (
                "http://win1:8000".to_owned(),
                load_report(t0, 900_000, 10.0, 0, None),
            ),
        ],
        |url| match url {
            "http://win0:8000" => Some(Arc::clone(&w0_obj)),
            "http://win1:8000" => Some(Arc::clone(&w1_obj)),
            _ => None,
        },
    );
    let (mut told, gens) = (ToldLoads::default(), store.generations());
    let kept = told.tell_keepers((&store, &objects, &gens), &s1, Vec::new(), false);
    assert!(
        !kept,
        "Deliver::Retry must prevent keeping snapshot between store write and ListBump"
    );
    assert!(
        !inbox.events.lock().iter().any(|ev| ev.worker == w0),
        "removed worker w0 must not be delivered after store write"
    );

    let req = Checked::new(frame_for("m", 1, 1)).expect("checked frame");
    let now = Instant::now();
    let taken = taken_at(&req, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let empty = Arc::new(LoadSnapshot::default());
    let (decision, _) = frame_decision::decide(
        &store,
        &old_world,
        &objects,
        &taken,
        &mut frames,
        &empty,
        &own,
    )
    .expect("decision succeeds");
    let picked = decision
        .pick()
        .expect("pick")
        .targets
        .first()
        .expect("target")
        .id;
    assert_ne!(
        picked, w0,
        "decision pinned before store write must read no kept snapshot"
    );

    resume_tx.send(()).expect("resume remove");
    assert_eq!(
        remove.join().expect("remove thread"),
        Some(MembershipChange::Removed { id: w0 })
    );
    let rev_after = objects.list_revision();
    assert_eq!(rev_after & 1, 0);
    assert!(rev_after > rev_before);
    assert!(told.tell_keepers((&store, &objects, &gens), &s1, Vec::new(), true));
}

#[tokio::test]
async fn keeps_loads_retry_finishes_delivering_unaffected_workers_before_yielding() {
    use std::sync::mpsc;

    use smg_worker::load::monitor::WorkerMonitor;

    use crate::{service::controller::decision_slots::tests::holder, store::MembershipChange};

    let inbox = Arc::new(KeeperInbox::default());
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(keeper_spec(1, Arc::clone(&inbox), false, false))
        .expect("apply gen 1");

    let _w0 = register_worker(&store, &objects, "http://ret0:8000", Role::Single, 0, 1, 1);
    let _w1 = register_worker(&store, &objects, "http://ret1:8000", Role::Single, 0, 1, 1);
    let all = objects.registry().get_all();
    assert_eq!(all.len(), 2);
    let (failing_obj, unaffected_obj) = (Arc::clone(&all[0]), Arc::clone(&all[1]));
    let failing = objects
        .row_standing_revision(&failing_obj)
        .expect("failing standing")
        .row;
    let unaffected = objects
        .row_standing_revision(&unaffected_obj)
        .expect("unaffected standing")
        .row;
    let failing_rev = objects.read_row(failing).expect("failing row").revision;

    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(objects.registry()),
        Arc::new(SilentSink),
        60,
        false,
        false,
    ));
    let gens = store.generations();
    let mut told_inc = ToldLoads::default();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&failing_obj, 0, &WaitingSample(10), t0);
    monitor.apply_pushed_load(&unaffected_obj, 0, &WaitingSample(10), t0);
    monitor.flush_pushed_for_test();
    assert!(told_inc.tell_keepers(
        (&store, &objects, &gens),
        &monitor.load_snapshot(),
        Vec::new(),
        false,
    ));
    let _ = inbox.take();

    let (paused_tx, paused_rx) = mpsc::channel::<()>();
    let (resume_tx, resume_rx) = mpsc::channel::<()>();
    let r_store = Arc::clone(&store);
    let r_objects = Arc::clone(&objects);
    let remove = std::thread::spawn(move || {
        let _hook = Objects::<Members>::on_after_store_leave_for_test(move |id| {
            if id == failing {
                let _ = paused_tx.send(());
                resume_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("resume remove before end");
            }
        });
        r_objects.remove(&r_store, failing, failing_rev)
    });

    paused_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("remove paused between store write and ListBump");

    let t1 = t0 + Duration::from_millis(10);
    monitor.apply_pushed_load(&failing_obj, 0, &WaitingSample(111), t1);
    monitor.apply_pushed_load(&unaffected_obj, 0, &WaitingSample(222), t1);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();
    assert!(snap.changed_since(told_inc.cursor).is_some());

    let cursor_before = told_inc.cursor;
    let kept_inc = told_inc.tell_keepers(
        (&store, &objects, &gens),
        &snap,
        vec![Arc::clone(&failing_obj), Arc::clone(&unaffected_obj)],
        false,
    );
    assert!(
        !kept_inc,
        "incremental pass must still request retry when failing worker rejects revalidation"
    );
    assert_eq!(
        told_inc.cursor, cursor_before,
        "cursor must not advance when retry is needed"
    );
    let inc_events = inbox.take();
    assert!(
        !inc_events.iter().any(|ev| ev.worker == failing),
        "failing worker must not be delivered"
    );
    assert!(
        inc_events
            .iter()
            .any(|ev| ev.worker == unaffected && ev.row.waiting_uncached_tokens == 222),
        "incremental pass must finish delivering unaffected worker before returning false"
    );

    let mut told_full = ToldLoads::default();
    let kept_full = told_full.tell_keepers((&store, &objects, &gens), &snap, Vec::new(), true);
    assert!(
        !kept_full,
        "full-scan pass must still request retry when failing worker rejects revalidation"
    );
    let full_events = inbox.take();
    assert!(
        !full_events.iter().any(|ev| ev.worker == failing),
        "failing worker must not be delivered in full scan"
    );
    assert!(
        full_events
            .iter()
            .any(|ev| ev.worker == unaffected && ev.row.waiting_uncached_tokens == 222),
        "full-scan pass must finish delivering unaffected worker before returning false"
    );

    resume_tx.send(()).expect("resume remove");
    assert_eq!(
        remove.join().expect("remove thread"),
        Some(MembershipChange::Removed { id: failing })
    );
}

#[tokio::test]
async fn keeps_loads_delivers_equal_sent_by_buffered_burst_via_revision() {
    use smg_worker::load::monitor::WorkerMonitor;

    use crate::service::controller::decision_slots::tests::holder;

    let inbox = Arc::new(KeeperInbox::default());
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(keeper_spec(1, Arc::clone(&inbox), false, false))
        .expect("apply gen 1");

    let id = register_worker(&store, &objects, "http://burst:8000", Role::Single, 0, 1, 1);
    let w = objects.object_of(id).expect("worker");
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(objects.registry()),
        Arc::new(SilentSink),
        60,
        false,
        false,
    ));
    let gens = store.generations();
    let mut told = ToldLoads::default();
    let t0 = Instant::now();

    monitor.apply_pushed_load_sent_by(
        &w,
        0,
        &WaitingSample(10),
        t0 + Duration::from_millis(20),
        t0,
    );
    monitor.flush_pushed_for_test();
    let snap1 = monitor.load_snapshot();
    assert!(told.tell_keepers((&store, &objects, &gens), &snap1, Vec::new(), false));
    let first = inbox.take();
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].worker, id);
    assert_eq!(first[0].row.waiting_uncached_tokens, 10);

    monitor.apply_pushed_load_sent_by(
        &w,
        0,
        &WaitingSample(25),
        t0 + Duration::from_millis(80),
        t0,
    );
    monitor.flush_pushed_for_test();
    let snap2 = monitor.load_snapshot();
    let (_, at1, _) = snap1
        .report_or_kept_fresh_for_worker(&w)
        .expect("first report");
    let (_, at2, _) = snap2
        .report_or_kept_fresh_for_worker(&w)
        .expect("second report");
    let (_, rev1, _) = snap1.update_with_revision_for(&w).expect("first revision");
    let (_, rev2, _) = snap2.update_with_revision_for(&w).expect("second revision");
    assert_eq!(at1, at2, "equal sent_by must anchor sampled_at");
    assert_ne!(rev1, rev2, "distinct burst push must advance revision");
    assert!(snap2.changed_since(told.cursor).is_some());

    assert!(told.tell_keepers((&store, &objects, &gens), &snap2, Vec::new(), false));
    let second = inbox.take();
    assert_eq!(
        second.len(),
        1,
        "equal-sent_by buffered burst update must not be deduplicated"
    );
    assert_eq!(second[0].worker, id);
    assert_eq!(second[0].row.waiting_uncached_tokens, 25);
}

#[tokio::test(start_paused = true)]
async fn keeper_event_and_retry_branches_never_install_unconverted_snapshot() {
    use std::collections::HashMap;

    use tokio::sync::mpsc;

    use crate::{
        document::spec::{AcrossRanks, PolicySpec, SignalSpec},
        engine::{records::ON_PATH_WORK, view::WireModes},
        service::controller::{
            decision_slots::tests::{holder, written_ready},
            warm_lists,
        },
        stages::StageRegistry,
        store::WorkerFacts,
    };

    #[derive(Debug)]
    struct CheckingKeeper {
        store: Arc<MemoryStore>,
        objects: Arc<Objects<Members>>,
        column: SignalColumn,
        committed_convs: Arc<AtomicU64>,
        committed_marker: Arc<AtomicU64>,
        premature: Arc<AtomicUsize>,
    }

    impl Lifecycle for CheckingKeeper {
        fn keeps_loads(&self) -> bool {
            true
        }

        fn on_signal(&self, signal: &Signal<'_>) {
            let Signal::Load { signals, .. } = *signal else {
                return;
            };
            let marker = self
                .column
                .told(signals)
                .map_or(0, |cell| cell.value as u64);
            if marker > self.committed_marker.load(Ordering::Acquire) {
                let gen = self
                    .objects
                    .registry()
                    .canonical_model_generation("m")
                    .expect("model m generation");
                let convs = self.store.deciding(|w| {
                    w.front()
                        .members_of(self.objects.lent(&gen, Role::Single))
                        .conversions()
                });
                if convs > self.committed_convs.load(Ordering::Acquire) {
                    self.premature.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    impl Scorer for CheckingKeeper {
        fn name(&self) -> &'static str {
            "checking-keeper"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }

        fn needs(&self) -> Needs {
            Needs {
                signal_cells: true,
                ..Needs::default()
            }
        }
    }

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let committed_convs = Arc::new(AtomicU64::new(0));
    let committed_marker = Arc::new(AtomicU64::new(0));
    let premature = Arc::new(AtomicUsize::new(0));
    let not_ready_at_keep = Arc::new(AtomicUsize::new(0));
    let markers: Arc<Mutex<HashMap<usize, u64>>> = Arc::new(Mutex::new(HashMap::new()));
    let (kept_tx, mut kept_rx) = mpsc::unbounded_channel();

    let (kh_objects, kh_convs, kh_committed, kh_not_ready, kh_markers) = (
        Arc::clone(&objects),
        Arc::clone(&committed_convs),
        Arc::clone(&committed_marker),
        Arc::clone(&not_ready_at_keep),
        Arc::clone(&markers),
    );
    let _keep_hook = on_before_keep_loads(&store, move |world, newest, _| {
        let gen = kh_objects
            .registry()
            .canonical_model_generation("m")
            .expect("model m");
        let members = world
            .front()
            .members_of(kh_objects.lent(&gen, Role::Single));
        let convs = members.conversions();
        let ready = members.reported_is(newest);
        let marker = kh_markers
            .lock()
            .get(&(Arc::as_ptr(newest) as usize))
            .copied()
            .unwrap_or(0);
        let prev_convs = kh_convs.load(Ordering::Acquire);
        let prev_marker = kh_committed.load(Ordering::Acquire);
        if !ready || (marker > prev_marker && convs <= prev_convs) {
            kh_not_ready.fetch_add(1, Ordering::Relaxed);
        }
        kh_convs.store(convs, Ordering::Release);
        kh_committed.fetch_max(marker, Ordering::AcqRel);
        let _ = kept_tx.send(marker);
    });

    let mut catalog = StageRegistry::builtin();
    let (k_store, k_objects, k_convs, k_marker, k_premature) = (
        Arc::clone(&store),
        Arc::clone(&objects),
        Arc::clone(&committed_convs),
        Arc::clone(&committed_marker),
        Arc::clone(&premature),
    );
    catalog
        .scorer_with("checking-keeper", move |build| {
            Ok(Box::new(CheckingKeeper {
                store: Arc::clone(&k_store),
                objects: Arc::clone(&k_objects),
                column: build.signal_column("held")?,
                committed_convs: Arc::clone(&k_convs),
                committed_marker: Arc::clone(&k_marker),
                premature: Arc::clone(&k_premature),
            }))
        })
        .expect("free scorer");
    let mut doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "p": { "score": ["checking-keeper"], "pick": "best" } },
            "bindings": [{ "profile": "p" }]
        }"#,
    )
    .expect("valid spec");
    doc.signals.insert(
        "held".into(),
        SignalSpec {
            unit: "tokens".into(),
            max_age_ms: None,
            across_ranks: AcrossRanks::default(),
        },
    );
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid keeper spec");
    store.apply(spec).expect("apply spec");

    let _w0 = register_worker(
        &store,
        &objects,
        "http://keep-0:8000",
        Role::Single,
        0,
        1,
        1,
    );
    warm_lists::warm_all(&store, &objects);

    let (raw_tx, raw_rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (dec_tx, mut dec_rx) = watch::channel(Arc::clone(&raw_rx.borrow()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut teller = JoinSet::new();
    teller.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        LoadFeed(raw_rx, Some(dec_tx)),
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let t0 = Instant::now();
    let mut keep_alive = Vec::new();
    let mut snap_at = |marker: u64| {
        let s = LoadSnapshot::from_loads_for_test(vec![(
            "http://keep-0:8000".to_owned(),
            load_report(
                t0 + Duration::from_millis(marker * 10),
                marker as i32,
                100.0,
                0,
                Some(marker as f64),
            ),
        )]);
        markers.lock().insert(Arc::as_ptr(&s) as usize, marker);
        keep_alive.push(Arc::clone(&s));
        s
    };

    let convs_of = || {
        let gen = objects
            .registry()
            .canonical_model_generation("m")
            .expect("model m");
        store.deciding(|w| {
            w.front()
                .members_of(objects.lent(&gen, Role::Single))
                .conversions()
        })
    };

    async fn wait_kept(rx: &mut mpsc::UnboundedReceiver<u64>, target: u64) -> Vec<u64> {
        let mut saw = Vec::new();
        tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(m) = rx.recv().await {
                saw.push(m);
                if m == target {
                    break;
                }
            }
        })
        .await
        .expect("target snapshot kept");
        saw
    }

    let s1 = snap_at(1);
    raw_tx.send_replace(Arc::clone(&s1));
    tokio::time::timeout(
        Duration::from_secs(5),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &s1)),
    )
    .await
    .expect("s1 published")
    .expect("open");
    let _ = wait_kept(&mut kept_rx, 1).await;
    assert_eq!(
        not_ready_at_keep.load(Ordering::Relaxed),
        0,
        "s1 rows must be published before keep_loads_if_reads"
    );

    // Branch 1: membership event races a fresh LoadSnapshot publication.
    for round in 2..=33u64 {
        let next = snap_at(round);
        let aux_url = format!("http://aux-ev-{round}:8000");
        let _aux = written_ready(
            &store,
            &objects,
            WorkerFacts {
                key: aux_url.clone(),
                engine: aux_url,
                incarnation: 1,
                role: Role::Single,
                wire_modes: WireModes::HTTP,
                models: vec!["other".into()],
                ..WorkerFacts::default()
            },
        );
        raw_tx.send_replace(Arc::clone(&next));
        tokio::time::timeout(
            Duration::from_secs(5),
            dec_rx.wait_for(|s| Arc::ptr_eq(s, &next)),
        )
        .await
        .expect("event round snapshot published")
        .expect("open");
        let _ = wait_kept(&mut kept_rx, round).await;
        assert_eq!(
            not_ready_at_keep.load(Ordering::Relaxed),
            0,
            "event round {round} must publish converted rows before keep_loads_if_reads"
        );
        let _ = ON_PATH_WORK.replace((0, 0));
        let _ = pick_on(&store, &store.snapshot(), &objects);
        assert_eq!(
            ON_PATH_WORK.replace((0, 0)),
            (0, 0),
            "event round {round} kept snapshot must incur zero on-path work"
        );
    }
    assert_eq!(
        premature.load(Ordering::Relaxed),
        0,
        "membership-event branch must not publish new rows ahead of keeper delivery"
    );

    // Branch 2a: force the retry arm to run with a replacement already queued on raw_tx.
    let raw_tx = Arc::new(raw_tx);
    for round in 34..=37u64 {
        let burst_marker = round * 2;
        let race_marker = round * 2 + 1;
        let burst_snap = snap_at(burst_marker);
        let race_snap = snap_at(race_marker);
        let before = convs_of();
        for pass in 0..8usize {
            let (h_store, h_objects) = (Arc::clone(&store), Arc::clone(&objects));
            let url = format!("http://aux-retry-first-{round}-{pass}:8000");
            on_before_drain_events(&store, move || {
                let _ = written_ready(
                    &h_store,
                    &h_objects,
                    WorkerFacts {
                        key: url.clone(),
                        engine: url,
                        incarnation: 1,
                        role: Role::Single,
                        wire_modes: WireModes::HTTP,
                        models: vec!["other".into()],
                        ..WorkerFacts::default()
                    },
                );
            });
        }
        let (tx_retry, snap_retry) = (Arc::clone(&raw_tx), Arc::clone(&race_snap));
        on_before_retry(&store, move || {
            tx_retry.send_replace(snap_retry);
        });
        raw_tx.send_replace(Arc::clone(&burst_snap));
        tokio::time::timeout(
            Duration::from_secs(5),
            dec_rx.wait_for(|s| Arc::ptr_eq(s, &race_snap)),
        )
        .await
        .expect("replacement snapshot published after retry")
        .expect("open");
        let saw = wait_kept(&mut kept_rx, race_marker).await;
        assert_eq!(
            saw,
            vec![burst_marker, race_marker],
            "retry arm must replay burst snapshot before replacement arrives on round {round}"
        );
        assert_eq!(convs_of(), before + 2);
        assert_eq!(
            not_ready_at_keep.load(Ordering::Relaxed),
            0,
            "retry-first round {round} must publish rows before keep_loads_if_reads"
        );
        let _ = ON_PATH_WORK.replace((0, 0));
        let _ = pick_on(&store, &store.snapshot(), &objects);
        assert_eq!(ON_PATH_WORK.replace((0, 0)), (0, 0));
    }

    // Branch 2b: queue the replacement during the 8th drain hook so channel.changed() wins ahead of yield_now().
    for round in 38..=41u64 {
        let burst_marker = round * 2;
        let race_marker = round * 2 + 1;
        let burst_snap = snap_at(burst_marker);
        let race_snap = snap_at(race_marker);
        let before = convs_of();
        for pass in 0..8usize {
            let (h_store, h_objects) = (Arc::clone(&store), Arc::clone(&objects));
            let url = format!("http://aux-direct-first-{round}-{pass}:8000");
            let queued = (pass == 7).then(|| (Arc::clone(&raw_tx), Arc::clone(&race_snap)));
            on_before_drain_events(&store, move || {
                let _ = written_ready(
                    &h_store,
                    &h_objects,
                    WorkerFacts {
                        key: url.clone(),
                        engine: url,
                        incarnation: 1,
                        role: Role::Single,
                        wire_modes: WireModes::HTTP,
                        models: vec!["other".into()],
                        ..WorkerFacts::default()
                    },
                );
                if let Some((tx, snap)) = queued {
                    tx.send_replace(snap);
                }
            });
        }
        raw_tx.send_replace(Arc::clone(&burst_snap));
        tokio::time::timeout(
            Duration::from_secs(5),
            dec_rx.wait_for(|s| Arc::ptr_eq(s, &race_snap)),
        )
        .await
        .expect("direct replacement snapshot published")
        .expect("open");
        let saw = wait_kept(&mut kept_rx, race_marker).await;
        assert_eq!(
            saw,
            vec![race_marker],
            "direct replacement ahead of retry must keep only replacement on round {round}"
        );
        assert_eq!(convs_of(), before + 1);
        assert_eq!(
            not_ready_at_keep.load(Ordering::Relaxed),
            0,
            "direct-first round {round} must publish converted rows before keep_loads_if_reads"
        );
        let _ = ON_PATH_WORK.replace((0, 0));
        let _ = pick_on(&store, &store.snapshot(), &objects);
        assert_eq!(
            ON_PATH_WORK.replace((0, 0)),
            (0, 0),
            "direct-first round {round} kept snapshot must incur zero on-path work"
        );
    }
    assert_eq!(
        premature.load(Ordering::Relaxed),
        0,
        "retry branch must not publish new rows ahead of keeper delivery"
    );
    assert_eq!(
        not_ready_at_keep.load(Ordering::Relaxed),
        0,
        "all keeps must observe published rows before keep_loads_if_reads"
    );

    stop_tx.send_replace(true);
    let _ = teller.join_next().await;
    drop(keep_alive);
}

/// What each build of the `keeper` scorer heard: `(build, worker)` for each word.
#[derive(Debug, Default)]
struct Builds {
    made: AtomicUsize,
    added: Mutex<Vec<(usize, WorkerId)>>,
    heard: Mutex<Vec<(usize, WorkerId)>>,
    panic_build: AtomicUsize,
    notify: Notify,
}

impl Builds {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            panic_build: AtomicUsize::new(usize::MAX),
            ..Self::default()
        })
    }

    async fn wait(&self, want: usize) -> Vec<Vec<WorkerId>> {
        let deadline = TokioInstant::now() + Duration::from_secs(60);
        loop {
            let notified = self.notify.notified();
            {
                let mut heard = self.heard.lock();
                if heard.len() >= want {
                    return by_build(&mem::take(&mut *heard));
                }
            }
            tokio::time::timeout_at(deadline, notified)
                .await
                .unwrap_or_else(|_| {
                    let got = self.heard.lock().len();
                    panic!("timed out waiting for {want} told load reports (got {got})")
                });
        }
    }
}

fn by_build(words: &[(usize, WorkerId)]) -> Vec<Vec<WorkerId>> {
    let mut builds = std::collections::BTreeMap::<usize, Vec<WorkerId>>::new();
    for &(build, worker) in words {
        builds.entry(build).or_default().push(worker);
    }
    let sorted = |mut workers: Vec<WorkerId>| {
        workers.sort_unstable();
        workers
    };
    builds.into_values().map(sorted).collect()
}

fn shadowed_keepers_with(
    generation: u64,
    shadowed: bool,
    profile_yaml: &str,
    builds: &Arc<Builds>,
) -> AppliedSpec {
    use crate::{document::spec::PolicySpec, stages::StageRegistry, tracking::lease::Membership};

    #[derive(Debug)]
    struct BuildKeeper(usize, Arc<Builds>);

    impl Lifecycle for BuildKeeper {
        fn keeps_loads(&self) -> bool {
            true
        }

        fn on_membership(&self, change: &Membership<'_>) {
            if let Membership::Added(worker) = *change {
                self.1.added.lock().push((self.0, worker));
            }
        }

        fn on_signal(&self, signal: &Signal<'_>) {
            if let Signal::Load { worker, .. } = *signal {
                assert_ne!(
                    self.0,
                    self.1.panic_build.load(Ordering::Relaxed),
                    "intentional copies keeper load panic"
                );
                self.1.heard.lock().push((self.0, worker));
                self.1.notify.notify_waiters();
            }
        }
    }

    impl Scorer for BuildKeeper {
        fn name(&self) -> &'static str {
            "keeper"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            o: &mut [f32],
        ) -> TieBand {
            o.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let mut catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let made = Arc::clone(builds);
    catalog
        .scorer_with("keeper", move |_| {
            let build = made.made.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(BuildKeeper(build, Arc::clone(&made))))
        })
        .expect("free scorer name");
    let shadow = if shadowed {
        "\n    shadow: { labels: [lane=trial], percent: 100 }"
    } else {
        ""
    };
    let mut doc: PolicySpec = serde_yaml::from_str(&format!(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  p:
{profile_yaml}
bindings:
  - match: {{ model: \"*\" }}
    labels: [lane=live]
    profile: p{shadow}
"
    ))
    .expect("keeper spec");
    doc.generation = generation;
    AppliedSpec::validate_in(&doc, &catalog, &[]).expect("a controller's keeper spec")
}

fn shadowed_keepers(generation: u64, shadowed: bool, builds: &Arc<Builds>) -> AppliedSpec {
    shadowed_keepers_with(
        generation,
        shadowed,
        "    score: [{ least-load: { weight: 8 } }, keeper]\n    pick: best",
        builds,
    )
}

const LANES: [(&str, &str); 3] = [
    ("http://lane-live:8000", "live"),
    ("http://lane-trial-0:8000", "trial"),
    ("http://lane-trial-1:8000", "trial"),
];

fn register_lane_worker(
    store: &Arc<MemoryStore>,
    objects: &Arc<Objects<Members>>,
    url: &str,
    lane: &str,
    incarnation: u64,
) -> WorkerId {
    use crate::{
        engine::view::WireModes, service::controller::decision_slots::tests::written_ready,
        store::WorkerFacts,
    };

    let mut facts = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation,
        wire_modes: WireModes::HTTP,
        models: vec!["m".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    facts.labels.insert("lane".to_owned(), lane.to_owned());
    written_ready(store, objects, facts)
}

fn lane_workers(store: &Arc<MemoryStore>, objects: &Arc<Objects<Members>>) -> [WorkerId; 3] {
    LANES.map(|(url, lane)| register_lane_worker(store, objects, url, lane, 1))
}

/// Each lane's report, by its sample instant and the tokens it states waiting.
fn lane_loads(reports: [(Instant, i32); 3]) -> Arc<LoadSnapshot> {
    let loads = LANES.iter().zip(reports).map(|(&(url, _), (at, waiting))| {
        (url.to_owned(), load_report(at, waiting, 10.0, 0, None))
    });
    LoadSnapshot::from_loads_for_test(loads.collect())
}

fn pick_on(store: &MemoryStore, world: &StoreSnapshot, objects: &Objects<Members>) -> WorkerId {
    use crate::service::controller::{
        decision_slots::{
            tests::{frame_for, taken_at, GATEWAY},
            Part,
        },
        frame_decision::{self, FrameBuffers},
        wire::Checked,
    };

    let req = Checked::new(frame_for("m", 1, 1)).expect("checked frame");
    let now = Instant::now();
    let taken = taken_at(&req, GATEWAY, (now, now), None);
    let (mut frames, own, handed) = (
        FrameBuffers::default(),
        Part::default(),
        Arc::new(LoadSnapshot::default()),
    );
    let decided = frame_decision::decide(store, world, objects, &taken, &mut frames, &handed, &own);
    let (decision, _) = decided.expect("a decision");
    let pick = decision.pick().expect("pick");
    pick.targets.first().expect("target").id
}

/// The worker a copy goes to, decided from the copies engine's kept snapshot alone.
fn copies_pick(store: &MemoryStore, objects: &Objects<Members>) -> WorkerId {
    let world = store.snapshot();
    let copies = world.copies_world().expect("the shadow's copies engine");
    pick_on(store, copies, objects)
}

#[tokio::test]
async fn keeps_loads_tells_a_shadows_copies_engine_apart_and_its_decisions_read_them() {
    use crate::service::controller::decision_slots::tests::holder;

    let builds = Builds::new();
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(shadowed_keepers(1, true, &builds))
        .expect("apply gen 1");
    let [live, t0, t1] = lane_workers(&store, &objects);
    let mut lanes = vec![live, t0, t1];
    lanes.sort_unstable();
    let mut trials = vec![t0, t1];
    trials.sort_unstable();
    assert_eq!(
        by_build(&builds.added.lock()),
        [lanes.clone(), lanes.clone()]
    );
    let tie = copies_pick(&store, &objects);
    let (heavy, light) = if tie == t0 { (t0, t1) } else { (t1, t0) };
    let waiting = |worker| if worker == heavy { 900_000 } else { 0 };

    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));
    let (at, later) = (Instant::now(), Instant::now() + Duration::from_millis(10));
    let first = lane_loads([(at, 900_000), (at, waiting(t0)), (at, waiting(t1))]);
    tx.send_replace(Arc::clone(&first));
    assert_eq!(builds.wait(6).await, [lanes.clone(), lanes.clone()]);
    assert_eq!(pick_on(&store, &store.snapshot(), &objects), live);
    assert_eq!(copies_pick(&store, &objects), light);

    // Repeating an identical snapshot deduplicates independently on both engines.
    tx.send_replace(first);
    tokio::task::yield_now().await;
    let swapped = |worker| if worker == light { 900_000 } else { 0 };
    tx.send_replace(lane_loads([
        (at, 900_000),
        (later, swapped(t0)),
        (later, swapped(t1)),
    ]));
    assert_eq!(builds.wait(4).await, [trials.clone(), trials]);
    assert_eq!(copies_pick(&store, &objects), heavy);

    // A panic in the copies keeper stays isolated from live delivery and live fault totals.
    builds.panic_build.store(1, Ordering::Relaxed);
    let third = later + Duration::from_millis(10);
    tx.send_replace(lane_loads([(third, 1), (third, 2), (third, 3)]));
    assert_eq!(builds.wait(3).await, [lanes]);
    assert_eq!(store.stats().engine_faults.upkeep, 0);
    let copies_upkeep = store.deciding(|world| {
        world
            .copies_world()
            .expect("copies world")
            .applied()
            .faults()
            .upkeep
    });
    assert_eq!(copies_upkeep, 3);

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped cleanly");
}

#[tokio::test]
async fn keeps_loads_copies_has_room_filter_reads_kept_snapshot_without_least_load() {
    use crate::service::controller::decision_slots::tests::holder;

    let builds = Builds::new();
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let profile = "    filter: [{ has-room: { used: { load.waiting_uncached_tokens: 1 }, capacity_per_worker: 1000 } }]\n    score: [keeper]\n    pick: best";
    store
        .apply(shadowed_keepers_with(1, true, profile, &builds))
        .expect("apply has-room keeper gen 1");
    let [live, t0, t1] = lane_workers(&store, &objects);
    let mut lanes = vec![live, t0, t1];
    lanes.sort_unstable();
    let mut trials = vec![t0, t1];
    trials.sort_unstable();
    let tie = copies_pick(&store, &objects);
    let (heavy, light) = if tie == t0 { (t0, t1) } else { (t1, t0) };
    let waiting = |worker| if worker == heavy { 900_000 } else { 10 };

    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));
    let (at, later) = (Instant::now(), Instant::now() + Duration::from_millis(10));
    tx.send_replace(lane_loads([(at, 10), (at, waiting(t0)), (at, waiting(t1))]));
    assert_eq!(builds.wait(6).await, [lanes.clone(), lanes]);
    assert_eq!(copies_pick(&store, &objects), light);

    let swapped = |worker| if worker == light { 900_000 } else { 10 };
    tx.send_replace(lane_loads([
        (at, 10),
        (later, swapped(t0)),
        (later, swapped(t1)),
    ]));
    assert_eq!(builds.wait(4).await, [trials.clone(), trials]);
    assert_eq!(copies_pick(&store, &objects), heavy);

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped cleanly");
}

#[tokio::test]
async fn keeps_loads_tells_a_shadows_copies_engine_across_reloads_and_its_removal() {
    use crate::{
        document::spec::PolicySpec, service::controller::decision_slots::tests::holder,
        stages::StageRegistry,
    };

    let builds = Builds::new();
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(shadowed_keepers(1, true, &builds))
        .expect("apply gen 1");
    let [live, t0, t1] = lane_workers(&store, &objects);
    let mut lanes = vec![live, t0, t1];
    lanes.sort_unstable();
    let heavy = copies_pick(&store, &objects);

    let at = Instant::now();
    let waiting = |worker| if worker == heavy { 900_000 } else { 0 };
    let loads = lane_loads([(at, 0), (at, waiting(t0)), (at, waiting(t1))]);
    let (_tx, rx) = watch::channel(Arc::clone(&loads));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));
    assert_eq!(builds.wait(6).await, [lanes.clone(), lanes.clone()]);
    let mut retired_gen2 = None;
    for (generation, shadowed) in [(2, true), (3, false), (4, true)] {
        store
            .apply(shadowed_keepers(generation, shadowed, &builds))
            .expect("apply the next generation");
        let engines = if shadowed { 2 } else { 1 };
        let heard = builds.wait(3 * engines).await;
        assert_eq!(heard, vec![lanes.clone(); engines], "gen {generation}");
        if shadowed {
            assert_ne!(copies_pick(&store, &objects), heavy, "gen {generation}");
            if generation == 2 {
                retired_gen2 = Some(store.snapshot());
            }
        } else {
            assert!(store.deciding(|world| world.copies_world().is_none()));
            let stale = retired_gen2.take().expect("gen 2 snapshot");
            let stale_copies = stale.copies_world().expect("gen 2 copies");
            assert_eq!(
                pick_on(&store, stale_copies, &objects),
                heavy,
                "removing shadow must clear the retired copies kept snapshot"
            );
            stale_copies
                .front()
                .keep_loads_if_reads(&loads, objects.list_revision());
            assert_eq!(
                pick_on(&store, stale_copies, &objects),
                heavy,
                "stale keep_loads_if_reads on a retired copies engine must be refused"
            );
        }
    }

    // Reloading to a live-only keeper beside a plain shadow clears copies keeper revisions.
    let inbox = Arc::new(KeeperInbox::default());
    let mut catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let i_ref = Arc::clone(&inbox);
    catalog
        .scorer("keeper", move || {
            Box::new(TestKeeper {
                name: "keeper",
                inbox: Arc::clone(&i_ref),
                column: None,
                panics: false,
            })
        })
        .expect("free scorer name");
    let mut doc5: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  keeping: { score: [keeper], pick: best }
  plain: { pick: round-robin }
bindings:
  - match: { model: m }
    labels: [lane=live]
    profile: keeping
  - match: { model: other }
    labels: [lane=live]
    profile: plain
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("gen 5 spec");
    doc5.generation = 5;
    store
        .apply(AppliedSpec::validate_in(&doc5, &catalog, &[]).expect("valid gen 5"))
        .expect("apply gen 5");
    assert_eq!(inbox.wait_for_len(3).await.len(), 3);
    store.deciding(|world| {
        let copies = world.copies_world().expect("plain shadow copies world");
        assert!(!copies.spec().engine().keeps_loads());
        assert_eq!(copies.applied().keeper_revisions(), (0, 0));
    });

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped cleanly");
}

#[tokio::test]
async fn keeps_loads_copies_orders_initial_membership_and_worker_lifecycle_without_stale_loads() {
    use std::sync::{atomic::AtomicBool, Condvar, Mutex as StdMutex};

    use crate::{
        document::spec::PolicySpec, service::controller::decision_slots::tests::holder,
        stages::StageRegistry, store::memory::seam, tracking::lease::Membership,
    };

    #[derive(Debug)]
    struct Side {
        snapshot_done: AtomicBool,
        load_before_snapshot: AtomicBool,
        removed: Mutex<std::collections::HashSet<WorkerId>>,
        load_after_remove: AtomicBool,
        heard: Mutex<Vec<WorkerId>>,
        notify: Notify,
    }

    impl Side {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                snapshot_done: AtomicBool::new(false),
                load_before_snapshot: AtomicBool::new(false),
                removed: Mutex::new(std::collections::HashSet::new()),
                load_after_remove: AtomicBool::new(false),
                heard: Mutex::new(Vec::new()),
                notify: Notify::new(),
            })
        }

        async fn wait_len(&self, want: usize) -> Vec<WorkerId> {
            let deadline = TokioInstant::now() + Duration::from_secs(60);
            loop {
                let notified = self.notify.notified();
                {
                    let mut heard = self.heard.lock();
                    if heard.len() >= want {
                        return mem::take(&mut *heard);
                    }
                }
                tokio::time::timeout_at(deadline, notified)
                    .await
                    .unwrap_or_else(|_| panic!("timed out waiting for {want} copies signals"));
            }
        }
    }

    #[derive(Debug)]
    struct OrderedKeeper(Arc<Side>);

    impl Lifecycle for OrderedKeeper {
        fn keeps_loads(&self) -> bool {
            true
        }

        fn on_membership(&self, change: &Membership<'_>) {
            match *change {
                Membership::Snapshot(_) => {
                    self.0.snapshot_done.store(true, Ordering::Release);
                }
                Membership::Removed(id) => {
                    self.0.removed.lock().insert(id);
                }
                _ => {}
            }
        }

        fn on_signal(&self, signal: &Signal<'_>) {
            if let Signal::Load { worker, .. } = *signal {
                if !self.0.snapshot_done.load(Ordering::Acquire) {
                    self.0.load_before_snapshot.store(true, Ordering::Release);
                }
                if self.0.removed.lock().contains(&worker) {
                    self.0.load_after_remove.store(true, Ordering::Release);
                }
                self.0.heard.lock().push(worker);
                self.0.notify.notify_waiters();
            }
        }
    }

    impl Scorer for OrderedKeeper {
        fn name(&self) -> &'static str {
            "ordered-keeper"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let mut doc1 = PolicySpec::preset("random").expect("random preset");
    doc1.generation = 1;
    store
        .apply(AppliedSpec::validate(&doc1).expect("valid gen 1"))
        .expect("apply gen 1");
    let w0 = register_lane_worker(&store, &objects, "http://ord-0:8000", "trial", 1);

    let t0 = Instant::now();
    let s1 = LoadSnapshot::from_loads_for_test(vec![
        (
            "http://ord-0:8000".to_owned(),
            load_report(t0, 100, 10.0, 0, None),
        ),
        (
            "http://ord-1:8000".to_owned(),
            load_report(t0, 200, 10.0, 0, None),
        ),
    ]);
    let (tx, rx) = watch::channel(s1);
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        rx,
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let live_side = Side::new();
    let copies_side = Side::new();
    let made = Arc::new(AtomicUsize::new(0));
    let mut catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let (l_ref, c_ref, m_ref) = (
        Arc::clone(&live_side),
        Arc::clone(&copies_side),
        Arc::clone(&made),
    );
    catalog
        .scorer_with("ordered-keeper", move |_| {
            let side = if m_ref.fetch_add(1, Ordering::Relaxed) == 0 {
                Arc::clone(&l_ref)
            } else {
                Arc::clone(&c_ref)
            };
            Ok(Box::new(OrderedKeeper(side)))
        })
        .expect("free scorer name");
    let mut doc2: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  p: { score: [ordered-keeper], pick: best }
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: p
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("gen 2 spec");
    doc2.generation = 2;
    let spec2 = AppliedSpec::validate_in(&doc2, &catalog, &[]).expect("valid gen 2");
    assert_eq!(made.load(Ordering::Relaxed), 2);

    let swapped = Arc::new((StdMutex::new(false), Condvar::new()));
    let proceed = Arc::new((StdMutex::new(false), Condvar::new()));
    let deferred = Arc::new(Notify::new());
    let d_ref = Arc::clone(&deferred);
    on_deferred_for_gen(&store, move || d_ref.notify_waiters());

    let (s_swap, p_swap, apply_store) = (
        Arc::clone(&swapped),
        Arc::clone(&proceed),
        Arc::clone(&store),
    );
    let applier = std::thread::spawn(move || {
        seam::on_swapped(move || {
            *s_swap.0.lock().expect("swapped") = true;
            s_swap.1.notify_all();
            let guard = p_swap.0.lock().expect("proceed");
            let (_g, waited) = p_swap
                .1
                .wait_timeout_while(guard, Duration::from_secs(60), |ok| !*ok)
                .expect("wait proceed");
            assert!(!waited.timed_out(), "applier timed out");
        });
        apply_store.apply(spec2).expect("apply gen 2");
    });

    {
        let guard = swapped.0.lock().expect("wait swapped");
        let (_g, waited) = swapped
            .1
            .wait_timeout_while(guard, Duration::from_secs(60), |done| !*done)
            .expect("wait swapped");
        assert!(!waited.timed_out(), "swap timed out");
    }

    let wait_defer = deferred.notified();
    tx.send_replace(LoadSnapshot::from_loads_for_test(vec![
        (
            "http://ord-0:8000".to_owned(),
            load_report(t0 + Duration::from_millis(1), 110, 10.0, 0, None),
        ),
        (
            "http://ord-1:8000".to_owned(),
            load_report(t0 + Duration::from_millis(1), 210, 10.0, 0, None),
        ),
    ]));
    tokio::time::timeout(Duration::from_secs(60), wait_defer)
        .await
        .expect("tell_keepers must defer before BuiltNew completes");
    assert!(copies_side.heard.lock().is_empty());

    *proceed.0.lock().expect("release proceed") = true;
    proceed.1.notify_all();
    applier.join().expect("applier joined");

    assert_eq!(live_side.wait_len(1).await, vec![w0]);
    assert_eq!(copies_side.wait_len(1).await, vec![w0]);
    assert!(copies_side.snapshot_done.load(Ordering::Acquire));
    assert!(!copies_side.load_before_snapshot.load(Ordering::Acquire));

    let w1 = register_lane_worker(&store, &objects, "http://ord-1:8000", "trial", 1);
    assert_eq!(copies_side.wait_len(1).await, vec![w1]);
    assert_eq!(live_side.wait_len(1).await, vec![w1]);

    let w0_new = register_lane_worker(&store, &objects, "http://ord-0:8000", "trial", 2);
    assert_ne!(w0_new, w0);
    assert_eq!(copies_side.wait_len(1).await, vec![w0_new]);
    assert_eq!(live_side.wait_len(1).await, vec![w0_new]);

    let rev1 = objects.read_row(w1).expect("w1 row").revision;
    assert!(objects.remove(&store, w1, rev1).is_some());
    for i in 0..16u16 {
        let url = format!("http://ord-churn-{i}:8000");
        let id = register_lane_worker(&store, &objects, &url, "trial", 1);
        let rev = objects.read_row(id).expect("churn row").revision;
        assert!(objects.remove(&store, id, rev).is_some());
    }
    let t2 = t0 + Duration::from_millis(20);
    tx.send_replace(LoadSnapshot::from_loads_for_test(vec![
        (
            "http://ord-0:8000".to_owned(),
            load_report(t2, 333, 10.0, 0, None),
        ),
        (
            "http://ord-1:8000".to_owned(),
            load_report(t2, 444, 10.0, 0, None),
        ),
    ]));
    assert_eq!(copies_side.wait_len(1).await, vec![w0_new]);
    assert_eq!(live_side.wait_len(1).await, vec![w0_new]);
    assert!(!copies_side.load_after_remove.load(Ordering::Acquire));

    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped cleanly");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn paused_shadow_keeper_keeps_warmed_mirror_decision_on_prior_snapshot_rows() {
    use std::sync::{atomic::AtomicBool, mpsc};

    use smg_worker::{load::monitor::WorkerMonitor, worker::NamedValue};

    use crate::{
        document::spec::{AcrossRanks, PolicySpec, SignalSpec},
        engine::records::ON_PATH_WORK,
        service::controller::{decision_slots::tests::holder, warm_lists},
        stages::StageRegistry,
    };

    struct HeldSample(i32, f64);
    impl LoadRecord for HeldSample {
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
                values: vec![NamedValue {
                    name: "held".into(),
                    unit: "tokens".into(),
                    value: self.1,
                    age_ms: None,
                }],
                ..Default::default()
            }
        }
        fn values_sent(&self) -> usize {
            1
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

    #[derive(Debug)]
    struct PauseGate {
        pause_on_marker: AtomicU64,
        paused_once: AtomicBool,
        paused_tx: Mutex<Option<mpsc::Sender<()>>>,
        resume_rx: Mutex<Option<mpsc::Receiver<()>>>,
    }

    #[derive(Debug)]
    struct PausingShadowKeeper {
        is_shadow: bool,
        column: SignalColumn,
        gate: Arc<PauseGate>,
    }

    impl Lifecycle for PausingShadowKeeper {
        fn keeps_loads(&self) -> bool {
            true
        }

        fn on_signal(&self, signal: &Signal<'_>) {
            let Signal::Load { signals, .. } = *signal else {
                return;
            };
            if !self.is_shadow {
                return;
            }
            let marker = self
                .column
                .told(signals)
                .map_or(0, |cell| cell.value as u64);
            let want = self.gate.pause_on_marker.load(Ordering::Acquire);
            if marker == want && want != 0 && !self.gate.paused_once.swap(true, Ordering::AcqRel) {
                if let Some(tx) = self.gate.paused_tx.lock().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.gate.resume_rx.lock().take() {
                    rx.recv_timeout(Duration::from_secs(30))
                        .expect("resume shadow keeper callback");
                }
            }
        }
    }

    impl Scorer for PausingShadowKeeper {
        fn name(&self) -> &'static str {
            "pausing-shadow-keeper"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }

        fn needs(&self) -> Needs {
            Needs {
                signal_cells: true,
                ..Needs::default()
            }
        }
    }

    let (paused_tx, paused_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let gate = Arc::new(PauseGate {
        pause_on_marker: AtomicU64::new(0),
        paused_once: AtomicBool::new(false),
        paused_tx: Mutex::new(Some(paused_tx)),
        resume_rx: Mutex::new(Some(resume_rx)),
    });
    let made = Arc::new(AtomicUsize::new(0));
    let mut catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let (g_ref, m_ref) = (Arc::clone(&gate), Arc::clone(&made));
    catalog
        .scorer_with("pausing-shadow-keeper", move |build| {
            let is_shadow = m_ref.fetch_add(1, Ordering::Relaxed) > 0;
            Ok(Box::new(PausingShadowKeeper {
                is_shadow,
                column: build.signal_column("held")?,
                gate: Arc::clone(&g_ref),
            }))
        })
        .expect("free scorer");

    let mut doc: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  p:
    filter:
      - has-room:
          used: { signal.held: 1 }
          capacity_per_worker: 1000
    score:
      - least-load: { weight: 8 }
      - pausing-shadow-keeper
    pick: best
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: p
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("valid spec");
    doc.generation = 1;
    doc.signals.insert(
        "held".into(),
        SignalSpec {
            unit: "tokens".into(),
            max_age_ms: None,
            across_ranks: AcrossRanks::default(),
        },
    );

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(AppliedSpec::validate_in(&doc, &catalog, &[]).expect("spec validates"))
        .expect("apply spec");
    let [live, t0, t1] = lane_workers(&store, &objects);
    let live_obj = objects.object_of(live).expect("live obj");
    let t0_obj = objects.object_of(t0).expect("t0 obj");
    let t1_obj = objects.object_of(t1).expect("t1 obj");
    warm_lists::warm_all(&store, &objects);

    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(objects.registry()),
        Arc::new(SilentSink),
        60,
        false,
        false,
    ));
    let keep_events = Arc::new(Mutex::new(Vec::new()));
    let (kh_objects, kh_events) = (Arc::clone(&objects), Arc::clone(&keep_events));
    let _keep_hook = on_before_keep_loads(&store, move |world, newest, is_copies| {
        let gen = kh_objects
            .registry()
            .canonical_model_generation("m")
            .expect("model m");
        let members = world
            .front()
            .members_of(kh_objects.lent(&gen, Role::Single));
        kh_events.lock().push((
            is_copies,
            Arc::as_ptr(newest) as usize,
            members.reported_is(newest),
            members.conversions(),
        ));
    });
    let (raw_tx, raw_rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (dec_tx, mut dec_rx) = watch::channel(Arc::clone(&raw_rx.borrow()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        LoadFeed(raw_rx, Some(dec_tx)),
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let base = Instant::now();
    monitor.apply_pushed_load(&live_obj, 0, &HeldSample(10, 10.0), base);
    monitor.apply_pushed_load(&t0_obj, 0, &HeldSample(900_000, 10.0), base);
    monitor.apply_pushed_load(&t1_obj, 0, &HeldSample(0, 10.0), base);
    monitor.flush_pushed_for_test();
    let snap_a = monitor.load_snapshot();
    raw_tx.send_replace(Arc::clone(&snap_a));
    tokio::time::timeout(
        Duration::from_secs(10),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &snap_a)),
    )
    .await
    .expect("snap A published")
    .expect("channel open");

    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(copies_pick(&store, &objects), t1);
    assert_eq!(pick_on(&store, &store.snapshot(), &objects), live);
    assert_eq!(
        ON_PATH_WORK.replace((0, 0)),
        (0, 0),
        "warmed snapshot A decisions must do zero on-path work"
    );

    gate.pause_on_marker.store(20, Ordering::Release);
    let later = base + Duration::from_millis(10);
    monitor.apply_pushed_load(&live_obj, 0, &HeldSample(10, 20.0), later);
    monitor.apply_pushed_load(&t0_obj, 0, &HeldSample(0, 20.0), later);
    monitor.apply_pushed_load(&t1_obj, 0, &HeldSample(900_000, 20.0), later);
    monitor.flush_pushed_for_test();
    let snap_b = monitor.load_snapshot();
    assert!(snap_b.cursor().is_after(snap_a.cursor()));
    raw_tx.send_replace(Arc::clone(&snap_b));

    paused_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("shadow keeper callback must pause on snapshot B");

    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(
        copies_pick(&store, &objects),
        t1,
        "paused mirror decision must still read kept snapshot A"
    );
    let mirror_work = ON_PATH_WORK.replace((0, 0));
    assert_eq!(
        mirror_work,
        (0, 0),
        "paused shadow keeper must not force mirror decision to rebuild cells or rows on-path"
    );
    assert_eq!(pick_on(&store, &store.snapshot(), &objects), live);
    let main_work = ON_PATH_WORK.replace((0, 0));
    assert_eq!(
        main_work,
        (0, 0),
        "paused shadow keeper must not force main decision to rebuild cells or rows on-path"
    );

    let (before_main, before_copies) = {
        let gen = objects
            .registry()
            .canonical_model_generation("m")
            .expect("model m");
        let w = store.snapshot();
        (
            w.front()
                .members_of(objects.lent(&gen, Role::Single))
                .conversions(),
            w.copies_world()
                .expect("copies")
                .front()
                .members_of(objects.lent(&gen, Role::Single))
                .conversions(),
        )
    };
    resume_tx.send(()).expect("release shadow keeper");
    tokio::time::timeout(
        Duration::from_secs(10),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &snap_b)),
    )
    .await
    .expect("snap B published")
    .expect("channel open");

    let snap_b_ptr = Arc::as_ptr(&snap_b) as usize;
    let events = keep_events.lock().clone();
    for (is_copies, before) in [(false, before_main), (true, before_copies)] {
        let (_, _, ready, convs) = events
            .iter()
            .copied()
            .find(|&(c, ptr, _, _)| c == is_copies && ptr == snap_b_ptr)
            .expect("snap B must fire keep hook for world");
        assert!(
            ready && convs > before,
            "world (copies={is_copies}) must publish snap B rows before keep_loads_if_reads"
        );
    }

    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(
        copies_pick(&store, &objects),
        t0,
        "mirror decision after delivery must read kept snapshot B"
    );
    assert_eq!(pick_on(&store, &store.snapshot(), &objects), live);
    assert_eq!(
        ON_PATH_WORK.replace((0, 0)),
        (0, 0),
        "decisions after keeper delivery must hit pre-converted snapshot B rows"
    );

    monitor.stop().await;
    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped cleanly");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_keeper_controller_keeps_prior_snapshot_rows_until_channel_send() {
    use std::sync::{atomic::AtomicBool, mpsc};

    use smg_worker::load::monitor::WorkerMonitor;

    use crate::{
        document::spec::PolicySpec,
        engine::records::ON_PATH_WORK,
        service::controller::{
            decision_slots::{
                tests::{frame_for, holder, taken_at, GATEWAY},
                Part,
            },
            frame_decision::{self, FrameBuffers},
            warm_lists,
            wire::Checked,
        },
        stages::StageRegistry,
    };

    #[derive(Debug)]
    struct Gate {
        arm: AtomicBool,
        paused_once: AtomicBool,
        paused_tx: Mutex<Option<mpsc::Sender<()>>>,
        resume_rx: Mutex<Option<mpsc::Receiver<()>>>,
    }

    #[derive(Debug)]
    struct PausingMainKeeper(Arc<Gate>);

    impl Lifecycle for PausingMainKeeper {
        fn keeps_loads(&self) -> bool {
            true
        }

        fn on_signal(&self, signal: &Signal<'_>) {
            let Signal::Load { .. } = *signal else {
                return;
            };
            if self.0.arm.load(Ordering::Acquire)
                && !self.0.paused_once.swap(true, Ordering::AcqRel)
            {
                if let Some(tx) = self.0.paused_tx.lock().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.0.resume_rx.lock().take() {
                    rx.recv_timeout(Duration::from_secs(30))
                        .expect("resume main keeper");
                }
            }
        }
    }

    impl Scorer for PausingMainKeeper {
        fn name(&self) -> &'static str {
            "pausing-main-keeper"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let (paused_tx, paused_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let gate = Arc::new(Gate {
        arm: AtomicBool::new(false),
        paused_once: AtomicBool::new(false),
        paused_tx: Mutex::new(Some(paused_tx)),
        resume_rx: Mutex::new(Some(resume_rx)),
    });
    let mut catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let g_ref = Arc::clone(&gate);
    catalog
        .scorer("pausing-main-keeper", move || {
            Box::new(PausingMainKeeper(Arc::clone(&g_ref)))
        })
        .expect("free scorer");

    let mut doc: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  ll:
    score: [{ least-load: { weight: 8 } }]
    pick: best
  keep:
    score: [pausing-main-keeper]
    pick: best
bindings:
  - match: { model: m }
    labels: [lane=live]
    profile: ll
    shadow: { labels: [lane=trial], percent: 100 }
  - match: { model: k }
    labels: [lane=live]
    profile: keep
",
    )
    .expect("valid spec");
    doc.generation = 1;

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(AppliedSpec::validate_in(&doc, &catalog, &[]).expect("spec validates"))
        .expect("apply spec");
    let [live, t0, t1] = lane_workers(&store, &objects);
    let live_obj = objects.object_of(live).expect("live obj");
    let t0_obj = objects.object_of(t0).expect("t0 obj");
    let t1_obj = objects.object_of(t1).expect("t1 obj");
    warm_lists::warm_all(&store, &objects);

    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(objects.registry()),
        Arc::new(SilentSink),
        60,
        false,
        false,
    ));
    let (raw_tx, raw_rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (dec_tx, mut dec_rx) = watch::channel(Arc::clone(&raw_rx.borrow()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        LoadFeed(raw_rx, Some(dec_tx)),
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let decide_copies = |loads: &Arc<LoadSnapshot>| {
        let world = store.snapshot();
        let copies = world.copies_world().expect("copies world");
        assert!(!copies.spec().engine().keeps_loads());
        let req = Checked::new(frame_for("m", 1, 1)).expect("frame");
        let now = Instant::now();
        let taken = taken_at(&req, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let (decision, _) =
            frame_decision::decide(&store, copies, &objects, &taken, &mut frames, loads, &own)
                .expect("copies decision");
        decision
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("target")
            .id
    };

    let base = Instant::now();
    monitor.apply_pushed_load(&live_obj, 0, &WaitingSample(10), base);
    monitor.apply_pushed_load(&t0_obj, 0, &WaitingSample(900_000), base);
    monitor.apply_pushed_load(&t1_obj, 0, &WaitingSample(0), base);
    monitor.flush_pushed_for_test();
    let snap_a = monitor.load_snapshot();
    raw_tx.send_replace(Arc::clone(&snap_a));
    tokio::time::timeout(
        Duration::from_secs(10),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &snap_a)),
    )
    .await
    .expect("snap A published")
    .expect("open");

    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(decide_copies(&dec_rx.borrow().clone()), t1);
    assert_eq!(ON_PATH_WORK.replace((0, 0)), (0, 0));

    gate.arm.store(true, Ordering::Release);
    let later = base + Duration::from_millis(10);
    monitor.apply_pushed_load(&live_obj, 0, &WaitingSample(20), later);
    monitor.apply_pushed_load(&t0_obj, 0, &WaitingSample(0), later);
    monitor.apply_pushed_load(&t1_obj, 0, &WaitingSample(900_000), later);
    monitor.flush_pushed_for_test();
    let snap_b = monitor.load_snapshot();
    assert!(snap_b.cursor().is_after(snap_a.cursor()));
    raw_tx.send_replace(Arc::clone(&snap_b));

    paused_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("main keeper callback must pause before decider channel advances");

    let current = Arc::clone(&dec_rx.borrow());
    assert!(
        Arc::ptr_eq(&current, &snap_a),
        "decider channel must still hold snapshot A while tell_keepers is in flight"
    );
    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(decide_copies(&current), t1);
    assert_eq!(
        ON_PATH_WORK.replace((0, 0)),
        (0, 0),
        "non-keeper deciders reading snapshot A before send must not fall back to per-worker reads"
    );

    resume_tx.send(()).expect("release main keeper");
    tokio::time::timeout(
        Duration::from_secs(10),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &snap_b)),
    )
    .await
    .expect("snap B published")
    .expect("open");

    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(decide_copies(&dec_rx.borrow().clone()), t0);
    assert_eq!(ON_PATH_WORK.replace((0, 0)), (0, 0));

    monitor.stop().await;
    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped cleanly");

    let mut plain_doc: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  ll:
    score: [{ least-load: { weight: 8 } }]
    pick: best
bindings:
  - match: { model: m }
    labels: [lane=live]
    profile: ll
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("plain spec");
    plain_doc.generation = 1;
    let plain_store = Arc::new(MemoryStore::new());
    let plain_objects = holder(&plain_store);
    plain_store
        .apply(AppliedSpec::validate_in(&plain_doc, &catalog, &[]).expect("plain validates"))
        .expect("apply plain");
    let [pl_live, pl_t0, pl_t1] = lane_workers(&plain_store, &plain_objects);
    let pl_live_obj = plain_objects.object_of(pl_live).expect("live");
    let pl_t0_obj = plain_objects.object_of(pl_t0).expect("t0");
    let pl_t1_obj = plain_objects.object_of(pl_t1).expect("t1");
    warm_lists::warm_all(&plain_store, &plain_objects);

    let plain_mon = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(plain_objects.registry()),
        Arc::new(SilentSink),
        60,
        false,
        false,
    ));
    let decide_on = |world: &StoreSnapshot, loads: &Arc<LoadSnapshot>| {
        let req = Checked::new(frame_for("m", 1, 1)).expect("frame");
        let now = Instant::now();
        let taken = taken_at(&req, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let (d, _) = frame_decision::decide(
            &plain_store,
            world,
            &plain_objects,
            &taken,
            &mut frames,
            loads,
            &own,
        )
        .expect("decide");
        d.pick().expect("pick").targets.first().expect("target").id
    };
    let t0 = Instant::now();
    plain_mon.apply_pushed_load(&pl_live_obj, 0, &WaitingSample(10), t0);
    plain_mon.apply_pushed_load(&pl_t0_obj, 0, &WaitingSample(900_000), t0);
    plain_mon.apply_pushed_load(&pl_t1_obj, 0, &WaitingSample(0), t0);
    plain_mon.flush_pushed_for_test();
    let p1 = plain_mon.load_snapshot();
    plain_store.deciding(|w| {
        tell(w, &plain_objects, &p1, t0);
        w.applied().preconvert_loads(&p1, t0, Some(false), |_| {});
    });

    let t1 = t0 + Duration::from_millis(10);
    plain_mon.apply_pushed_load(&pl_live_obj, 0, &WaitingSample(20), t1);
    plain_mon.apply_pushed_load(&pl_t0_obj, 0, &WaitingSample(0), t1);
    plain_mon.apply_pushed_load(&pl_t1_obj, 0, &WaitingSample(900_000), t1);
    plain_mon.flush_pushed_for_test();
    let p2 = plain_mon.load_snapshot();
    assert!(p2.cursor().is_after(p1.cursor()));

    plain_store.deciding(|w| tell(w, &plain_objects, &p2, t1));
    let _ = ON_PATH_WORK.replace((0, 0));
    let pw = plain_store.snapshot();
    assert_eq!(decide_on(&pw, &p1), pl_live);
    assert_eq!(decide_on(pw.copies_world().expect("copies"), &p1), pl_t1);
    assert_eq!(
        ON_PATH_WORK.replace((0, 0)),
        (0, 0),
        "tell must keep both main and copies on P1 rows until preconvert_loads publishes"
    );

    plain_store.deciding(|w| w.applied().preconvert_loads(&p2, t1, Some(false), |_| {}));
    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(decide_on(&pw, &p2), pl_live);
    assert_eq!(decide_on(pw.copies_world().expect("copies"), &p2), pl_t0);
    assert_eq!(ON_PATH_WORK.replace((0, 0)), (0, 0));
    plain_mon.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn paused_mirror_catchup_keeps_warmed_main_decisions_on_prior_snapshot_rows() {
    use std::sync::{atomic::AtomicU8, mpsc};

    use smg_worker::{
        load::monitor::WorkerMonitor,
        test_support::{panicking_reads_with, ready_worker, PANIC_URL},
        worker::NamedValue,
    };

    use crate::{
        document::spec::{AcrossRanks, PolicySpec, SignalSpec},
        engine::{in_process::lists::PublishedList, records::ON_PATH_WORK},
        service::controller::{
            decision_slots::{
                tests::{frame_for, holder, taken_at, GATEWAY},
                Part,
            },
            frame_decision::{self, FrameBuffers},
            warm_lists,
            wire::Checked,
        },
        stages::StageRegistry,
    };

    struct HeldSample(i32, f64);
    impl LoadRecord for HeldSample {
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
                values: vec![NamedValue {
                    name: "held".into(),
                    unit: "tokens".into(),
                    value: self.1,
                    age_ms: None,
                }],
                ..Default::default()
            }
        }
        fn values_sent(&self) -> usize {
            1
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

    let catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let mut doc: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  p:
    filter:
      - has-room:
          used: { signal.held: 1 }
          capacity_per_worker: 1000
    score:
      - least-load: { weight: 8 }
    pick: best
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: p
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("valid spec");
    doc.generation = 1;
    doc.signals.insert(
        "held".into(),
        SignalSpec {
            unit: "tokens".into(),
            max_age_ms: None,
            across_ranks: AcrossRanks::default(),
        },
    );

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(AppliedSpec::validate_in(&doc, &catalog, &[]).expect("spec validates"))
        .expect("apply spec");
    let snap = store.snapshot();
    assert!(!snap.spec().engine().keeps_loads());
    assert!(!snap
        .copies_world()
        .expect("copies")
        .spec()
        .engine()
        .keeps_loads());

    let [live, t0, t1] = lane_workers(&store, &objects);
    let live_obj = objects.object_of(live).expect("live obj");
    let t0_obj = objects.object_of(t0).expect("t0 obj");
    let t1_obj = objects.object_of(t1).expect("t1 obj");
    warm_lists::warm_all(&store, &objects);

    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(objects.registry()),
        Arc::new(SilentSink),
        60,
        false,
        false,
    ));
    let (raw_tx, raw_rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (dec_tx, mut dec_rx) = watch::channel(Arc::clone(&raw_rx.borrow()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        LoadFeed(raw_rx, Some(dec_tx)),
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let decide_on = |world: &StoreSnapshot, loads: &Arc<LoadSnapshot>| {
        let req = Checked::new(frame_for("m", 1, 1)).expect("frame");
        let now = Instant::now();
        let taken = taken_at(&req, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let (d, _) =
            frame_decision::decide(&store, world, &objects, &taken, &mut frames, loads, &own)
                .expect("decide");
        d.pick().expect("pick").targets.first().expect("target").id
    };

    let base = Instant::now();
    monitor.apply_pushed_load(&live_obj, 0, &HeldSample(10, 10.0), base);
    monitor.apply_pushed_load(&t0_obj, 0, &HeldSample(900_000, 10.0), base);
    monitor.apply_pushed_load(&t1_obj, 0, &HeldSample(0, 10.0), base);
    monitor.flush_pushed_for_test();
    let snap_a = monitor.load_snapshot();
    raw_tx.send_replace(Arc::clone(&snap_a));
    tokio::time::timeout(
        Duration::from_secs(10),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &snap_a)),
    )
    .await
    .expect("snap A published")
    .expect("channel open");

    let w = store.snapshot();
    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(decide_on(&w, &snap_a), live);
    assert_eq!(decide_on(w.copies_world().expect("copies"), &snap_a), t1);
    assert_eq!(ON_PATH_WORK.replace((0, 0)), (0, 0));

    let (paused_tx, paused_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let stage_mask = Arc::new(AtomicU8::new(0));
    let late_mask = Arc::new(AtomicU8::new(0));
    let gate = Arc::new(Mutex::new((Some(paused_tx), Some(resume_rx))));
    let (g_late, lm_late) = (Arc::clone(&gate), Arc::clone(&late_mask));
    let late_mirror = Arc::new(PublishedList::new(
        vec![panicking_reads_with(
            ready_worker("http://late-mirror:8000", "other"),
            Arc::clone(&late_mask),
            Arc::new(move || {
                lm_late.store(0, Ordering::Release);
                let (tx, rx) = {
                    let mut g = g_late.lock();
                    (g.0.take(), g.1.take())
                };
                if let Some(tx) = tx {
                    let _ = tx.send(());
                }
                if let Some(rx) = rx {
                    let _ = rx.recv_timeout(Duration::from_secs(10));
                }
            }),
        )]
        .into(),
    ));
    let (st_probe, sm_probe, lm_probe, late_probe) = (
        Arc::clone(&store),
        Arc::clone(&stage_mask),
        Arc::clone(&late_mask),
        Arc::clone(&late_mirror),
    );
    let stage_probe = PublishedList::new(
        vec![panicking_reads_with(
            ready_worker("http://stage-mirror:8000", "other"),
            Arc::clone(&stage_mask),
            Arc::new(move || {
                sm_probe.store(0, Ordering::Release);
                st_probe.deciding(|w| {
                    let _ = w
                        .copies_world()
                        .expect("copies")
                        .front()
                        .members_of(late_probe.lent());
                });
                lm_probe.store(PANIC_URL, Ordering::Release);
            }),
        )]
        .into(),
    );
    store.deciding(|w| {
        let _ = w
            .copies_world()
            .expect("copies")
            .front()
            .members_of(stage_probe.lent());
    });
    stage_mask.store(PANIC_URL, Ordering::Release);

    let later = base + Duration::from_millis(10);
    monitor.apply_pushed_load(&live_obj, 0, &HeldSample(20, 20.0), later);
    monitor.apply_pushed_load(&t0_obj, 0, &HeldSample(0, 20.0), later);
    monitor.apply_pushed_load(&t1_obj, 0, &HeldSample(900_000, 20.0), later);
    monitor.flush_pushed_for_test();
    let snap_b = monitor.load_snapshot();
    assert!(snap_b.cursor().is_after(snap_a.cursor()));
    raw_tx.send_replace(Arc::clone(&snap_b));

    paused_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("late mirror catch-up conversion must pause");

    let current = Arc::clone(&dec_rx.borrow());
    let _ = ON_PATH_WORK.replace((0, 0));
    let main_pick = decide_on(&w, &current);
    let main_work = ON_PATH_WORK.replace((0, 0));
    let copies_pick_paused = decide_on(w.copies_world().expect("copies"), &current);
    let copies_work = ON_PATH_WORK.replace((0, 0));
    let _ = resume_tx.send(());

    assert!(
        Arc::ptr_eq(&current, &snap_a),
        "decider channel must still expose A while mirror catch-up is paused"
    );
    assert_eq!(main_pick, live);
    assert_eq!(
        main_work,
        (0, 0),
        "paused mirror catch-up must not force warmed main signal-reading decision to rescan workers"
    );
    assert_eq!(copies_pick_paused, t1);
    assert_eq!(
        copies_work,
        (0, 0),
        "paused mirror catch-up must keep warmed mirror list on prior snapshot A"
    );

    tokio::time::timeout(
        Duration::from_secs(10),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &snap_b)),
    )
    .await
    .expect("snap B published")
    .expect("channel open");

    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(decide_on(&w, &dec_rx.borrow().clone()), live);
    assert_eq!(
        decide_on(w.copies_world().expect("copies"), &dec_rx.borrow().clone()),
        t0
    );
    assert_eq!(ON_PATH_WORK.replace((0, 0)), (0, 0));

    monitor.stop().await;
    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped cleanly");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn late_warm_during_catchup_keeps_prior_signal_rows_until_publish() {
    use std::sync::{atomic::AtomicU8, mpsc};

    use smg_worker::{
        load::monitor::WorkerMonitor,
        test_support::{panicking_reads_with, ready_worker, PANIC_URL},
        worker::NamedValue,
    };

    use crate::{
        document::spec::{AcrossRanks, PolicySpec, SignalSpec},
        engine::{
            in_process::lists::PublishedList,
            records::ON_PATH_WORK,
            view::{Role, WireModes},
        },
        service::controller::{
            decision_slots::{
                tests::{frame_for, holder, taken_at, written_ready, GATEWAY},
                Part,
            },
            frame_decision::{self, FrameBuffers},
            warm_lists,
            wire::Checked,
        },
        stages::StageRegistry,
        store::WorkerFacts,
    };

    struct HeldSample(i32, f64);
    impl LoadRecord for HeldSample {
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
                values: vec![NamedValue {
                    name: "held".into(),
                    unit: "tokens".into(),
                    value: self.1,
                    age_ms: None,
                }],
                ..Default::default()
            }
        }
        fn values_sent(&self) -> usize {
            1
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

    let catalog = StageRegistry::builtin().stating_places_by_frames();
    let mut doc: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
profiles:
  p:
    filter:
      - has-room:
          used: { signal.held: 1 }
          capacity_per_worker: 1000
    score:
      - least-load: { weight: 8 }
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: p
",
    )
    .expect("valid spec");
    doc.generation = 1;
    doc.signals.insert(
        "held".into(),
        SignalSpec {
            unit: "tokens".into(),
            max_age_ms: None,
            across_ranks: AcrossRanks::default(),
        },
    );

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(AppliedSpec::validate_in(&doc, &catalog, &[]).expect("spec validates"))
        .expect("apply spec");

    let add_worker = |url: &str, model: &str| {
        written_ready(
            &store,
            &objects,
            WorkerFacts {
                key: url.to_owned(),
                engine: url.to_owned(),
                incarnation: 1,
                wire_modes: WireModes::HTTP,
                models: vec![model.to_owned()],
                dp_size: 1,
                ..WorkerFacts::default()
            },
        )
    };
    let m0 = add_worker("http://lw-m0:8000", "m");
    let m1 = add_worker("http://lw-m1:8000", "m");
    let l0 = add_worker("http://lw-l0:8000", "late");
    let l1 = add_worker("http://lw-l1:8000", "late");
    let m0_obj = objects.object_of(m0).expect("m0 obj");
    let m1_obj = objects.object_of(m1).expect("m1 obj");
    let l0_obj = objects.object_of(l0).expect("l0 obj");
    let l1_obj = objects.object_of(l1).expect("l1 obj");

    let gen_m = objects
        .registry()
        .canonical_model_generation("m")
        .expect("m gen");
    let _ = store
        .snapshot()
        .front()
        .warm_members(objects.lent(&gen_m, Role::Single));

    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(objects.registry()),
        Arc::new(SilentSink),
        60,
        false,
        false,
    ));
    let (raw_tx, raw_rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (dec_tx, mut dec_rx) = watch::channel(Arc::clone(&raw_rx.borrow()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        LoadFeed(raw_rx, Some(dec_tx)),
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let decide_on = |world: &StoreSnapshot, model: &str, loads: &Arc<LoadSnapshot>| {
        let req = Checked::new(frame_for(model, 1, 1)).expect("frame");
        let now = Instant::now();
        let taken = taken_at(&req, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let (d, _) =
            frame_decision::decide(&store, world, &objects, &taken, &mut frames, loads, &own)
                .expect("decide");
        d.pick().expect("pick").targets.first().expect("target").id
    };

    let base = Instant::now();
    monitor.apply_pushed_load(&m0_obj, 0, &HeldSample(900_000, 10.0), base);
    monitor.apply_pushed_load(&m1_obj, 0, &HeldSample(0, 10.0), base);
    monitor.apply_pushed_load(&l0_obj, 0, &HeldSample(900_000, 10.0), base);
    monitor.apply_pushed_load(&l1_obj, 0, &HeldSample(0, 10.0), base);
    monitor.flush_pushed_for_test();
    let snap_a = monitor.load_snapshot();
    raw_tx.send_replace(Arc::clone(&snap_a));
    tokio::time::timeout(
        Duration::from_secs(10),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &snap_a)),
    )
    .await
    .expect("snap A published")
    .expect("channel open");

    let (paused_tx, paused_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let stage_mask = Arc::new(AtomicU8::new(0));
    let catch_mask = Arc::new(AtomicU8::new(0));
    let gate = Arc::new(Mutex::new((Some(paused_tx), Some(resume_rx))));
    let (g_catch, cm_catch) = (Arc::clone(&gate), Arc::clone(&catch_mask));
    let catch_probe = Arc::new(PublishedList::new(
        vec![panicking_reads_with(
            ready_worker("http://lw-catch:8000", "other"),
            Arc::clone(&catch_mask),
            Arc::new(move || {
                cm_catch.store(0, Ordering::Release);
                let (tx, rx) = {
                    let mut g = g_catch.lock();
                    (g.0.take(), g.1.take())
                };
                if let Some(tx) = tx {
                    let _ = tx.send(());
                }
                if let Some(rx) = rx {
                    let _ = rx.recv_timeout(Duration::from_secs(10));
                }
            }),
        )]
        .into(),
    ));
    let (st_probe, sm_probe, cm_probe, cp_probe) = (
        Arc::clone(&store),
        Arc::clone(&stage_mask),
        Arc::clone(&catch_mask),
        Arc::clone(&catch_probe),
    );
    let stage_probe = PublishedList::new(
        vec![panicking_reads_with(
            ready_worker("http://lw-stage:8000", "other"),
            Arc::clone(&stage_mask),
            Arc::new(move || {
                sm_probe.store(0, Ordering::Release);
                st_probe.deciding(|w| {
                    let _ = w.front().members_of(cp_probe.lent());
                });
                cm_probe.store(PANIC_URL, Ordering::Release);
            }),
        )]
        .into(),
    );
    store.deciding(|w| {
        let _ = w.front().members_of(stage_probe.lent());
    });
    stage_mask.store(PANIC_URL, Ordering::Release);

    let later = base + Duration::from_millis(10);
    monitor.apply_pushed_load(&m0_obj, 0, &HeldSample(0, 20.0), later);
    monitor.apply_pushed_load(&m1_obj, 0, &HeldSample(900_000, 20.0), later);
    monitor.apply_pushed_load(&l0_obj, 0, &HeldSample(0, 20.0), later);
    monitor.apply_pushed_load(&l1_obj, 0, &HeldSample(900_000, 20.0), later);
    monitor.flush_pushed_for_test();
    let snap_b = monitor.load_snapshot();
    assert!(snap_b.cursor().is_after(snap_a.cursor()));
    raw_tx.send_replace(Arc::clone(&snap_b));

    paused_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("catch-up conversion must pause");

    warm_lists::warm_all(&store, &objects);
    let w = store.snapshot();
    let current = Arc::clone(&dec_rx.borrow());
    let _ = ON_PATH_WORK.replace((0, 0));
    let late_pick_a = decide_on(&w, "late", &current);
    let late_work_a = ON_PATH_WORK.replace((0, 0));
    let _ = resume_tx.send(());

    assert!(
        Arc::ptr_eq(&current, &snap_a),
        "decider channel must still expose A while catch-up is paused"
    );
    assert_eq!(late_pick_a, l1);
    assert_eq!(
        late_work_a,
        (0, 0),
        "late warm after cutoff must keep prior snapshot A usable until publication"
    );

    tokio::time::timeout(
        Duration::from_secs(10),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &snap_b)),
    )
    .await
    .expect("snap B published")
    .expect("channel open");

    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(decide_on(&w, "late", &dec_rx.borrow().clone()), l0);
    assert_eq!(
        ON_PATH_WORK.replace((0, 0)),
        (0, 0),
        "late warm staged during catch-up must incur zero on-path work on B"
    );

    monitor.stop().await;
    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped cleanly");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn named_override_first_used_during_catchup_gets_incoming_snapshot_rows() {
    use std::sync::{atomic::AtomicU8, mpsc};

    use smg_worker::{
        load::monitor::WorkerMonitor,
        test_support::{panicking_reads_with, ready_worker, PANIC_URL},
        worker::NamedValue,
    };

    use crate::{
        document::spec::{AcrossRanks, PolicySpec, SignalSpec},
        engine::{in_process::lists::PublishedList, records::ON_PATH_WORK, view::WireModes},
        service::controller::{
            decision_slots::{
                tests::{frame_for, holder, taken_at, written_ready, GATEWAY},
                Part,
            },
            frame_decision::{self, FrameBuffers},
            warm_lists,
            wire::Checked,
        },
        stages::StageRegistry,
        store::WorkerFacts,
    };

    struct HeldSample(i32, f64);
    impl LoadRecord for HeldSample {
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
                values: vec![NamedValue {
                    name: "held".into(),
                    unit: "tokens".into(),
                    value: self.1,
                    age_ms: None,
                }],
                ..Default::default()
            }
        }
        fn values_sent(&self) -> usize {
            1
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

    let catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .naming_profiles()
        .stating_places_by_frames();
    let mut doc: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  p:
    filter:
      - has-room:
          used: { signal.held: 1 }
          capacity_per_worker: 1000
    score:
      - least-load: { weight: 8 }
    pick: best
  alt:
    filter:
      - has-room:
          used: { signal.held: 1 }
          capacity_per_worker: 1000
    score:
      - least-load: { weight: 8 }
    pick: best
  alt2:
    filter:
      - has-room:
          used: { signal.held: 1 }
          capacity_per_worker: 1000
    score:
      - least-load: { weight: 8 }
    pick: best
bindings:
  - match: { model: \"m\" }
    labels: [lane=live]
    profile: p
    override: allowed
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: p
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("valid spec");
    doc.generation = 1;
    doc.signals.insert(
        "held".into(),
        SignalSpec {
            unit: "tokens".into(),
            max_age_ms: None,
            across_ranks: AcrossRanks::default(),
        },
    );

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(AppliedSpec::validate_in(&doc, &catalog, &[]).expect("spec validates"))
        .expect("apply spec");

    let add_lane = |url: &str, lane: &str| {
        let mut facts = WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            incarnation: 1,
            wire_modes: WireModes::HTTP,
            models: vec!["m".to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        facts.labels.insert("lane".to_owned(), lane.to_owned());
        written_ready(&store, &objects, facts)
    };
    let live0 = add_lane("http://no-live0:8000", "live");
    let live1 = add_lane("http://no-live1:8000", "live");
    let trial0 = add_lane("http://no-trial0:8000", "trial");
    let live0_obj = objects.object_of(live0).expect("live0 obj");
    let live1_obj = objects.object_of(live1).expect("live1 obj");
    let trial0_obj = objects.object_of(trial0).expect("trial0 obj");
    warm_lists::warm_all(&store, &objects);

    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(objects.registry()),
        Arc::new(SilentSink),
        60,
        false,
        false,
    ));
    let (raw_tx, raw_rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (dec_tx, mut dec_rx) = watch::channel(Arc::clone(&raw_rx.borrow()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        LoadFeed(raw_rx, Some(dec_tx)),
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let decide_named =
        |world: &StoreSnapshot, profile: Option<&[u8]>, loads: &Arc<LoadSnapshot>| {
            let mut frame = frame_for("m", 1, 1);
            if let Some(name) = profile {
                frame.named_profile = name.to_vec();
            }
            let req = Checked::new(frame).expect("frame");
            let now = Instant::now();
            let taken = taken_at(&req, GATEWAY, (now, now), None);
            let (mut frames, own) = (FrameBuffers::default(), Part::default());
            let (d, _) =
                frame_decision::decide(&store, world, &objects, &taken, &mut frames, loads, &own)
                    .expect("decide");
            d.pick().expect("pick").targets.first().expect("target").id
        };

    let base = Instant::now();
    monitor.apply_pushed_load(&live0_obj, 0, &HeldSample(900_000, 10.0), base);
    monitor.apply_pushed_load(&live1_obj, 0, &HeldSample(0, 10.0), base);
    monitor.apply_pushed_load(&trial0_obj, 0, &HeldSample(10, 10.0), base);
    monitor.flush_pushed_for_test();
    let snap_a = monitor.load_snapshot();
    raw_tx.send_replace(Arc::clone(&snap_a));
    tokio::time::timeout(
        Duration::from_secs(10),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &snap_a)),
    )
    .await
    .expect("snap A published")
    .expect("channel open");

    let (paused_tx, paused_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let stage_mask = Arc::new(AtomicU8::new(0));
    let catch_mask = Arc::new(AtomicU8::new(0));
    let gate = Arc::new(Mutex::new((Some(paused_tx), Some(resume_rx))));
    let (g_catch, cm_catch) = (Arc::clone(&gate), Arc::clone(&catch_mask));
    let catch_probe = Arc::new(PublishedList::new(
        vec![panicking_reads_with(
            ready_worker("http://no-catch:8000", "other"),
            Arc::clone(&catch_mask),
            Arc::new(move || {
                cm_catch.store(0, Ordering::Release);
                let (tx, rx) = {
                    let mut g = g_catch.lock();
                    (g.0.take(), g.1.take())
                };
                if let Some(tx) = tx {
                    let _ = tx.send(());
                }
                if let Some(rx) = rx {
                    let _ = rx.recv_timeout(Duration::from_secs(10));
                }
            }),
        )]
        .into(),
    ));
    let (st_probe, sm_probe, cm_probe, cp_probe) = (
        Arc::clone(&store),
        Arc::clone(&stage_mask),
        Arc::clone(&catch_mask),
        Arc::clone(&catch_probe),
    );
    let stage_probe = PublishedList::new(
        vec![panicking_reads_with(
            ready_worker("http://no-stage:8000", "other"),
            Arc::clone(&stage_mask),
            Arc::new(move || {
                sm_probe.store(0, Ordering::Release);
                st_probe.deciding(|w| {
                    let _ = w.front().members_of(cp_probe.lent());
                });
                cm_probe.store(PANIC_URL, Ordering::Release);
            }),
        )]
        .into(),
    );
    store.deciding(|w| {
        let _ = w.front().members_of(stage_probe.lent());
    });
    stage_mask.store(PANIC_URL, Ordering::Release);

    let t_b = base + Duration::from_millis(10);
    monitor.apply_pushed_load(&live0_obj, 0, &HeldSample(0, 20.0), t_b);
    monitor.apply_pushed_load(&live1_obj, 0, &HeldSample(900_000, 20.0), t_b);
    monitor.apply_pushed_load(&trial0_obj, 0, &HeldSample(10, 20.0), t_b);
    monitor.flush_pushed_for_test();
    let snap_b = monitor.load_snapshot();
    assert!(snap_b.cursor().is_after(snap_a.cursor()));
    raw_tx.send_replace(Arc::clone(&snap_b));

    paused_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("main catch-up conversion must pause");

    let w = store.snapshot();
    let current = Arc::clone(&dec_rx.borrow());
    assert!(Arc::ptr_eq(&current, &snap_a));
    assert_eq!(decide_named(&w, Some(b"alt"), &current), live1);
    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(decide_named(&w, Some(b"alt"), &current), live1);
    assert_eq!(ON_PATH_WORK.replace((0, 0)), (0, 0));
    let _ = resume_tx.send(());

    tokio::time::timeout(
        Duration::from_secs(10),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &snap_b)),
    )
    .await
    .expect("snap B published")
    .expect("channel open");

    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(
        decide_named(&w, Some(b"alt"), &dec_rx.borrow().clone()),
        live0
    );
    assert_eq!(
        ON_PATH_WORK.replace((0, 0)),
        (0, 0),
        "named override first used during catch-up must incur zero on-path work on B"
    );

    let (m_paused_tx, m_paused_rx) = mpsc::channel();
    let (m_resume_tx, m_resume_rx) = mpsc::channel();
    let m_stage_mask = Arc::new(AtomicU8::new(0));
    let m_catch_mask = Arc::new(AtomicU8::new(0));
    let m_gate = Arc::new(Mutex::new((Some(m_paused_tx), Some(m_resume_rx))));
    let (mg_catch, mcm_catch) = (Arc::clone(&m_gate), Arc::clone(&m_catch_mask));
    let mirror_catch = Arc::new(PublishedList::new(
        vec![panicking_reads_with(
            ready_worker("http://no-mcatch:8000", "other"),
            Arc::clone(&m_catch_mask),
            Arc::new(move || {
                mcm_catch.store(0, Ordering::Release);
                let (tx, rx) = {
                    let mut g = mg_catch.lock();
                    (g.0.take(), g.1.take())
                };
                if let Some(tx) = tx {
                    let _ = tx.send(());
                }
                if let Some(rx) = rx {
                    let _ = rx.recv_timeout(Duration::from_secs(10));
                }
            }),
        )]
        .into(),
    ));
    let (mst, msm, mcm, mcp) = (
        Arc::clone(&store),
        Arc::clone(&m_stage_mask),
        Arc::clone(&m_catch_mask),
        Arc::clone(&mirror_catch),
    );
    let mirror_stage = PublishedList::new(
        vec![panicking_reads_with(
            ready_worker("http://no-mstage:8000", "other"),
            Arc::clone(&m_stage_mask),
            Arc::new(move || {
                msm.store(0, Ordering::Release);
                mst.deciding(|w| {
                    let _ = w
                        .copies_world()
                        .expect("copies")
                        .front()
                        .members_of(mcp.lent());
                });
                mcm.store(PANIC_URL, Ordering::Release);
            }),
        )]
        .into(),
    );
    store.deciding(|w| {
        let _ = w
            .copies_world()
            .expect("copies")
            .front()
            .members_of(mirror_stage.lent());
    });
    m_stage_mask.store(PANIC_URL, Ordering::Release);

    let t_c = base + Duration::from_millis(20);
    monitor.apply_pushed_load(&live0_obj, 0, &HeldSample(900_000, 30.0), t_c);
    monitor.apply_pushed_load(&live1_obj, 0, &HeldSample(0, 30.0), t_c);
    monitor.apply_pushed_load(&trial0_obj, 0, &HeldSample(10, 30.0), t_c);
    monitor.flush_pushed_for_test();
    let snap_c = monitor.load_snapshot();
    assert!(snap_c.cursor().is_after(snap_b.cursor()));
    raw_tx.send_replace(Arc::clone(&snap_c));

    m_paused_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("mirror catch-up conversion must pause");

    let current_b = Arc::clone(&dec_rx.borrow());
    assert!(Arc::ptr_eq(&current_b, &snap_b));
    assert_eq!(decide_named(&w, Some(b"alt2"), &current_b), live0);
    let _ = m_resume_tx.send(());

    tokio::time::timeout(
        Duration::from_secs(10),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &snap_c)),
    )
    .await
    .expect("snap C published")
    .expect("channel open");

    let _ = ON_PATH_WORK.replace((0, 0));
    assert_eq!(
        decide_named(&w, Some(b"alt2"), &dec_rx.borrow().clone()),
        live1
    );
    assert_eq!(
        ON_PATH_WORK.replace((0, 0)),
        (0, 0),
        "named override on main during mirror catch-up must incur zero on-path work on C"
    );

    monitor.stop().await;
    stop_tx.send_replace(true);
    task.join_next()
        .await
        .expect("one task")
        .expect("tell_engine stopped cleanly");
}
