use std::{sync::Arc, time::Duration};

use metrics_exporter_prometheus::PrometheusBuilder;
use smg_worker::{
    metrics::writers::{describe_series, Metrics as WorkerSeries},
    metrics_labels::{CB_FAILURE, CB_SUCCESS},
    worker::WorkerType,
};

use super::{
    Generations, LoadTotals, MemoryStore, Metrics, ProbeTotals, Scraped, StoreStats,
    LEASE_TAKEOVERS_TOTAL, MEMBERS_OUTSIDE_LIST, POLICY_FAULTS_HELP, POLICY_FAULTS_TOTAL,
    POLICY_SHADOW_DECISIONS_HELP, POLICY_SHADOW_DECISIONS_TOTAL, REPLICATION_LAG_SECONDS,
    REPLICATION_OFF, REPLICATION_RESTORES_ASKED_TOTAL, REPLICATION_SYNCED, SPEC_APPLY_TOTAL,
    SPEC_FILE_DIFFERS, SPEC_GENERATION, SPEC_STORE_REFUSED, START_TIME_SECONDS, STATE,
    WORKER_HEALTH_CHECKS_TOTAL,
};
use crate::{
    document::spec::{AppliedSpec, PolicySpec, ShadowSpec},
    engine::{decision::ShadowKind, explain::shadow::Shadowed},
    service::controller::{
        decision_slots::DecideStats,
        readiness::{Sample, State},
    },
    store::EngineFaults,
};

/// The store's counts alone, for a case that reads no member outside a
/// list. No scrape is built so: the gauge is never rendered unread.
impl From<StoreStats> for Scraped<'_> {
    fn from(store: StoreStats) -> Self {
        Self {
            store,
            ..Self::default()
        }
    }
}

impl Metrics {
    /// Whether the spec series are bound, as a case reads it.
    pub(in crate::service::controller) fn spec_bound(&self) -> bool {
        self.spec.get().is_some()
    }

    /// The rendered line of [`REPLICATION_OFF`], from one scrape of a
    /// starting replica, as a case reads it.
    pub(in crate::service::controller) fn replication_off_line(&self) -> Option<String> {
        let rendered = self.render(
            || State::Starting,
            &LoadTotals::default(),
            &DecideStats::default(),
            StoreStats::default,
        );
        line(&rendered, REPLICATION_OFF, "")
    }
}

fn line(rendered: &str, series: &str, label: &str) -> Option<String> {
    rendered
        .lines()
        .find(|l| l.starts_with(series) && l.contains(label))
        .map(str::to_owned)
}

#[test]
fn the_state_gauge_follows_the_transitions_on_the_controllers_own_recorder() {
    let metrics = Metrics::new();
    let rendered = metrics.render(
        || State::Starting,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    assert_eq!(
        line(&rendered, STATE, "state=\"starting\"").as_deref(),
        Some("smg_grand_central_state{state=\"starting\"} 1")
    );
    assert_eq!(
        line(&rendered, STATE, "state=\"leader\"").as_deref(),
        Some("smg_grand_central_state{state=\"leader\"} 0")
    );
    assert!(rendered.contains("# HELP smg_grand_central_state "));

    let rendered = metrics.render(
        || State::Leader,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    assert_eq!(
        line(&rendered, STATE, "state=\"starting\"").as_deref(),
        Some("smg_grand_central_state{state=\"starting\"} 0")
    );
    assert_eq!(
        line(&rendered, STATE, "state=\"leader\"").as_deref(),
        Some("smg_grand_central_state{state=\"leader\"} 1")
    );

    let other = Metrics::new();
    assert_eq!(
        line(
            &other.render(
                || State::Starting,
                &LoadTotals::default(),
                &DecideStats::default(),
                StoreStats::default
            ),
            STATE,
            "state=\"leader\""
        )
        .as_deref(),
        Some("smg_grand_central_state{state=\"leader\"} 0"),
        "a second controller starts from its own recorder"
    );
}

#[test]
fn two_scrapes_across_a_change_of_role_each_render_one_state() {
    use std::{
        sync::{
            atomic::{AtomicBool, Ordering},
            mpsc, Arc,
        },
        thread,
        time::Instant,
    };

    let metrics = Arc::new(Metrics::new());
    let stats = LoadTotals::default();
    let inside = Arc::new(AtomicBool::new(false));
    let (sampling, sampled) = mpsc::channel();
    // The first scrape stays inside its sample while the second begins,
    // and the role changes between the two. It runs on a thread the
    // case does not wait for without a bound.
    let first = thread::spawn({
        let (metrics, inside) = (Arc::clone(&metrics), Arc::clone(&inside));
        move || {
            metrics.render(
                || {
                    inside.store(true, Ordering::SeqCst);
                    sampling.send(()).expect("the case listens");
                    thread::sleep(Duration::from_millis(100));
                    inside.store(false, Ordering::SeqCst);
                    State::Leader
                },
                &stats,
                &DecideStats::default(),
                StoreStats::default,
            )
        }
    });
    // A scrape that blocks before its sample fails the case by name.
    sampled
        .recv_timeout(Duration::from_secs(20))
        .expect("the first scrape samples within 20 s");
    let mut overlapped = false;
    let second = metrics.render(
        || {
            overlapped = inside.load(Ordering::SeqCst);
            State::Follower
        },
        &stats,
        &DecideStats::default(),
        StoreStats::default,
    );
    let waited = Instant::now();
    while !first.is_finished() {
        assert!(
            waited.elapsed() < Duration::from_secs(20),
            "the first scrape did not end in 20 s"
        );
        thread::sleep(Duration::from_millis(2));
    }
    let first = first.join().expect("the first scrape ends");
    assert!(!overlapped, "the second scrape sampled inside the first");
    for (rendered, own) in [(&first, State::Leader), (&second, State::Follower)] {
        for state in State::ALL {
            let label = format!("state=\"{}\"", state.as_str());
            let value = u8::from(state == own);
            assert_eq!(
                line(rendered, STATE, &label),
                Some(format!("{STATE}{{{label}}} {value}")),
                "the scrape that sampled {}",
                own.as_str()
            );
        }
    }
}

#[tokio::test]
async fn a_scrape_leaves_health_free_and_keeps_its_turn_after_disconnect() {
    use std::{
        future::Future,
        task::{Context, Poll, Waker},
        thread,
    };

    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use parking_lot::Mutex;
    use tokio::sync::oneshot;
    use tower::ServiceExt;

    use crate::service::controller::{
        admin::{router, Admin},
        readiness::tests::fenced,
    };

    let runtime = thread::current().id();
    let (entered, started) = oneshot::channel();
    let (release, resume) = oneshot::channel();
    let first = Mutex::new(Some((entered, resume)));
    let (_elector, _phase, _steps, readiness) = fenced();
    let app = router(Admin {
        readiness,
        metrics: Arc::new(Metrics::new()),
        loads: Arc::new(LoadTotals::default),
        decides: Arc::default(),
        store: Arc::new(MemoryStore::new()),
        outside: Arc::new(move || {
            assert_ne!(
                thread::current().id(),
                runtime,
                "render on the runtime thread"
            );
            if let Some((entered, resume)) = first.lock().take() {
                entered.send(()).expect("the scrape started");
                let _ = resume.blocking_recv();
            }
            [0; 2]
        }),
    });
    let get = |path: &str| {
        app.clone()
            .oneshot(Request::get(path).body(Body::empty()).expect("a request"))
    };
    tokio::select! {
        _ = get("/metrics") => panic!("the first render should still be waiting"),
        result = started => result.expect("the first render entered"),
    }
    assert_eq!(
        get("/health").await.expect("health").status(),
        StatusCode::OK
    );

    let mut cx = Context::from_waker(Waker::noop());
    let mut waiting = Vec::new();
    for _ in 0..32 {
        let mut next = Box::pin(get("/metrics"));
        assert!(next.as_mut().poll(&mut cx).is_pending());
        waiting.push(next);
    }
    let mut extra = Box::pin(get("/metrics"));
    let Poll::Ready(response) = extra.as_mut().poll(&mut cx) else {
        panic!("a full scrape queue must refuse the next request");
    };
    assert_eq!(
        response.expect("busy").status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    drop(waiting);
    let mut next = Box::pin(get("/metrics"));
    assert!(next.as_mut().poll(&mut cx).is_pending());
    release
        .send(())
        .expect("the first render still holds its turn");
    assert_eq!(next.await.expect("next scrape").status(), StatusCode::OK);
}

/// Every load series renders the number the load monitor's one read
/// states for it, each mode and each reason under its own label, and
/// the overload flips render the registry's count of its edges. Every
/// number of the read is another, so a series that took a neighbour's
/// would read wrong.
#[test]
fn the_load_counters_render_the_monitors_counts() {
    let metrics = Metrics::new();
    let rendered = metrics.render(
        || State::Starting,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    assert!(rendered.contains("smg_grand_central_load_polls_total{mode=\"poll\"} 0"));
    assert!(rendered.contains("smg_grand_central_load_rows_total 0"));
    assert!(rendered.contains("smg_grand_central_overload_flips_total 0"));

    let mut totals = LoadTotals {
        overload_flips: 9,
        ..LoadTotals::default()
    };
    let polled = &mut totals.polls;
    (polled.polls, polled.fallbacks, polled.suppressed) = (3, 5, 2);
    (polled.scrapes, polled.rows, polled.values_dropped) = (11, 7, 4);
    let failed = &mut polled.poll_failures;
    (failed.transport, failed.answer, failed.deadline) = (21, 22, 23);
    (failed.no_load, failed.unsupported, failed.client) = (24, 25, 26);
    let failed = &mut polled.scrape_failures;
    (failed.transport, failed.answer, failed.deadline) = (31, 32, 33);
    (failed.no_load, failed.unsupported, failed.client) = (34, 35, 36);
    let rendered = metrics.render(
        || State::Starting,
        &totals,
        &DecideStats::default(),
        StoreStats::default,
    );
    let mut lines = vec![
        "smg_grand_central_load_polls_total{mode=\"poll\"} 3".to_string(),
        "smg_grand_central_load_polls_total{mode=\"fallback\"} 5".to_string(),
        "smg_grand_central_load_polls_total{mode=\"suppressed\"} 2".to_string(),
        "smg_grand_central_load_scrapes_total 11".to_string(),
        "smg_grand_central_load_rows_total 7".to_string(),
        "smg_grand_central_load_values_dropped_total 4".to_string(),
        "smg_grand_central_overload_flips_total 9".to_string(),
    ];
    let reasons = [
        "transport",
        "answer",
        "deadline",
        "no_load",
        "unsupported",
        "client",
    ];
    for (at, reason) in (1..).zip(reasons) {
        lines.push(format!(
            "smg_grand_central_load_poll_failures_total{{reason=\"{reason}\"}} {}",
            20 + at
        ));
        lines.push(format!(
            "smg_grand_central_load_scrape_failures_total{{reason=\"{reason}\"}} {}",
            30 + at
        ));
    }
    for line in lines {
        assert!(rendered.contains(&line), "{line}\n{rendered}");
    }
}

/// A worker type and result join the render at their first probe, and
/// their number only grows. The load counters beside them stand at 0 from
/// the start.
#[test]
fn a_probes_series_joins_the_render_at_its_first_count_and_only_grows() {
    let metrics = Metrics::new();
    let render = |totals: &LoadTotals| {
        metrics.render(
            || State::Leader,
            totals,
            &DecideStats::default(),
            StoreStats::default,
        )
    };
    let rendered = render(&LoadTotals::default());
    assert!(
        !rendered.contains(WORKER_HEALTH_CHECKS_TOTAL),
        "no probe counted yet:\n{rendered}"
    );

    let prefill = ProbeTotals::slot(WorkerType::Prefill);
    let mut totals = LoadTotals::default();
    totals.probes.counts[prefill] = [2, 5];
    let failed = "smg_worker_health_checks_total{worker_type=\"prefill\",result=\"failure\"}";
    let passed = "smg_worker_health_checks_total{worker_type=\"prefill\",result=\"success\"}";
    for _ in 0..2 {
        let rendered = render(&totals);
        assert!(rendered.contains(&format!("{failed} 2\n")), "{rendered}");
        assert!(rendered.contains(&format!("{passed} 5\n")), "{rendered}");
        assert!(
            !rendered.contains("worker_type=\"regular\""),
            "a type that never counted renders no series:\n{rendered}"
        );
    }

    totals.probes.counts[prefill] = [2, 6];
    totals.probes.counts[ProbeTotals::slot(WorkerType::Regular)] = [0, 1];
    let rendered = render(&totals);
    assert!(rendered.contains(&format!("{failed} 2\n")), "{rendered}");
    assert!(rendered.contains(&format!("{passed} 6\n")), "{rendered}");
    assert!(
        rendered.contains(
            "smg_worker_health_checks_total{worker_type=\"regular\",result=\"success\"} 1\n"
        ),
        "{rendered}"
    );
    assert!(
        !rendered.contains("worker_type=\"regular\",result=\"failure\""),
        "a result that never counted renders no series:\n{rendered}"
    );
}

/// The series is the worker crate's own to the letter: its name, its
/// description, its type and its labels in their order. The case holds
/// the render against that crate's own write of each worker type and
/// result, on a recorder of the case's.
#[test]
fn the_probes_series_reads_as_the_worker_crates_own_write() {
    let recorder = PrometheusBuilder::new().build_recorder();
    metrics::with_local_recorder(&recorder, || {
        describe_series();
        for worker_type in ProbeTotals::TYPES {
            for result in [CB_FAILURE, CB_SUCCESS] {
                WorkerSeries::record_worker_health_check(worker_type.as_str(), result);
            }
        }
    });
    let totals = LoadTotals {
        probes: ProbeTotals {
            counts: [[1; 2]; 4],
        },
        ..LoadTotals::default()
    };
    let rendered = Metrics::new().render(
        || State::Leader,
        &totals,
        &DecideStats::default(),
        StoreStats::default,
    );
    let of = |text: &str| {
        let mut lines: Vec<String> = text
            .lines()
            .filter(|line| line.contains(WORKER_HEALTH_CHECKS_TOTAL))
            .map(str::to_owned)
            .collect();
        lines.sort();
        lines
    };
    let own = of(&recorder.handle().render());
    assert_eq!(
        own.len(),
        10,
        "a description, a type and eight series: {own:?}"
    );
    assert_eq!(of(&rendered), own);
}

#[test]
fn the_decide_counters_render_the_deciders_and_the_streams_counts() {
    let metrics = Metrics::new();
    let counts = DecideStats::default();
    let rendered = metrics.render(
        || State::Starting,
        &LoadTotals::default(),
        &counts,
        StoreStats::default,
    );
    // Every series stands at zero from the first scrape, by its labels.
    for (series, labels) in [
        (
            "decide_busy_total",
            &DecideStats::BUSY.map(|reason| format!("{{reason=\"{reason}\"}}"))[..],
        ),
        (
            "decide_no_decision_total",
            &[
                "fault",
                "pair_side",
                "prompt_text",
                "decider_gone",
                "lease_ids_spent",
                "document_awaited",
                "no_member",
            ]
            .map(|cause| format!("{{cause=\"{cause}\"}}"))[..],
        ),
        ("decide_hashes_cut_total", &[String::new()][..]),
        (
            "decide_answers_dropped_total",
            &["queue_full", "stream_gone"].map(|cause| format!("{{cause=\"{cause}\"}}"))[..],
        ),
        (
            "decide_asked_again_total",
            &["none", "ended"].map(|lease| format!("{{earlier_lease=\"{lease}\"}}"))[..],
        ),
        ("decide_candidates_undialed_total", &[String::new()][..]),
        ("decide_budget_outlasted_total", &[String::new()][..]),
    ] {
        for labels in labels {
            // A whole line of the scrape, as each count's below.
            let line = format!("smg_grand_central_{series}{labels} 0");
            let whole = rendered.lines().any(|found| found == line);
            assert!(whole, "{line}\n{rendered}");
        }
    }

    // Each count under its own series and label, none under another's.
    counts.set_distinct_counts();
    let rendered = metrics.render(
        || State::Starting,
        &LoadTotals::default(),
        &counts,
        StoreStats::default,
    );
    for line in [
        "decide_busy_total{reason=\"unspecified\"} 1",
        "decide_busy_total{reason=\"queue_depth\"} 2",
        "decide_busy_total{reason=\"no_credit\"} 3",
        "decide_busy_total{reason=\"budget_gone_on_arrival\"} 4",
        "decide_busy_total{reason=\"not_leader\"} 5",
        "decide_busy_total{reason=\"decode_no_lease\"} 6",
        "decide_busy_total{reason=\"decode_not_chosen\"} 7",
        "decide_busy_total{reason=\"decode_prefill_not_held\"} 8",
        "decide_busy_total{reason=\"decode_stands\"} 9",
        "decide_no_decision_total{cause=\"fault\"} 10",
        "decide_no_decision_total{cause=\"pair_side\"} 11",
        "decide_no_decision_total{cause=\"prompt_text\"} 12",
        "decide_no_decision_total{cause=\"decider_gone\"} 13",
        "decide_answers_dropped_total{cause=\"queue_full\"} 14",
        "decide_answers_dropped_total{cause=\"stream_gone\"} 15",
        "decide_budget_outlasted_total 16",
        "decide_no_decision_total{cause=\"lease_ids_spent\"} 17",
        "decide_no_decision_total{cause=\"document_awaited\"} 18",
        "decide_asked_again_total{earlier_lease=\"none\"} 19",
        "decide_asked_again_total{earlier_lease=\"ended\"} 20",
        "decide_no_decision_total{cause=\"no_member\"} 21",
        "decide_candidates_undialed_total 31",
        "decide_hashes_cut_total 42",
    ] {
        // A whole line of the scrape: a count is a prefix of another.
        let line = format!("smg_grand_central_{line}");
        let whole = rendered.lines().any(|found| found == line);
        assert!(whole, "{line}\n{rendered}");
    }
}

#[test]
fn the_stores_counts_render_by_list_from_each_scrapes_own_read() {
    let metrics = Metrics::new();
    let rendered = metrics.render(
        || State::Leader,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    assert_eq!(
        line(&rendered, MEMBERS_OUTSIDE_LIST, "list=\"engines\"").as_deref(),
        Some("smg_grand_central_members_outside_list{list=\"engines\"} 0")
    );
    assert!(rendered.contains("smg_grand_central_lifecycle_faults_total 0"));
    assert!(rendered.contains("# HELP smg_grand_central_members_outside_list "));

    let counts = Scraped {
        store: StoreStats {
            lifecycle_faults: 4,
            engine_faults: EngineFaults::default(),
        },
        outside: [2, 5],
        list_unproven: false,
        shadows: None,
    };
    let rendered = metrics.render(
        || State::Leader,
        &LoadTotals::default(),
        &DecideStats::default(),
        || counts,
    );
    assert_eq!(
        line(&rendered, MEMBERS_OUTSIDE_LIST, "list=\"engines\"").as_deref(),
        Some("smg_grand_central_members_outside_list{list=\"engines\"} 2")
    );
    assert_eq!(
        line(&rendered, MEMBERS_OUTSIDE_LIST, "list=\"zones\"").as_deref(),
        Some("smg_grand_central_members_outside_list{list=\"zones\"} 5")
    );
    assert!(rendered.contains("smg_grand_central_lifecycle_faults_total 4"));

    // The count outside a list falls once a generation names the member.
    let rendered = metrics.render(
        || State::Leader,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    assert_eq!(
        line(&rendered, MEMBERS_OUTSIDE_LIST, "list=\"zones\"").as_deref(),
        Some("smg_grand_central_members_outside_list{list=\"zones\"} 0")
    );
}

/// The panics the store's engine held render as the engine's
/// family, a series a kind, each at zero from the first scrape. Each is
/// set to its count as its scrape's read answers it, under its own kind.
/// The store's counts never fall. Were a read to answer less, the series
/// would stay where it stood: a scraper reads a fall as a restart.
#[test]
fn the_panics_the_stores_engine_held_render_by_kind_and_never_fall() {
    let metrics = Metrics::new();
    let scraped = |held: [u64; 3]| {
        let [decisions, events, upkeep] = held;
        let counts = StoreStats {
            engine_faults: EngineFaults {
                decisions,
                events,
                upkeep,
            },
            ..StoreStats::default()
        };
        let rendered = metrics.render(
            || State::Leader,
            &LoadTotals::default(),
            &DecideStats::default(),
            || counts,
        );
        assert_eq!(POLICY_FAULTS_TOTAL, crate::engine::POLICY_FAULTS_TOTAL);
        let help = format!("# HELP smg_policy_faults_total {POLICY_FAULTS_HELP}\n");
        assert!(rendered.contains(&help), "{rendered}");
        assert!(rendered.contains("# TYPE smg_policy_faults_total counter"));
        ["decision", "event", "upkeep"].map(|kind| {
            let label = format!("kind=\"{kind}\"");
            let series = line(&rendered, POLICY_FAULTS_TOTAL, &label).expect("the kind's series");
            assert!(series.starts_with(&format!("smg_policy_faults_total{{{label}}} ")));
            let count = series.rsplit(' ').next().expect("the series' value");
            count.parse::<u64>().expect("a whole count")
        })
    };
    assert_eq!(scraped([0, 0, 0]), [0, 0, 0]);
    assert_eq!(scraped([1, 2, 3]), [1, 2, 3]);
    assert_eq!(
        scraped([1, 2, 3]),
        [1, 2, 3],
        "a second scrape adds nothing"
    );
    assert_eq!(scraped([4, 2, 5]), [4, 2, 5]);
    assert_eq!(scraped([0, 0, 0]), [4, 2, 5]);
    // The older series are not this family's: neither moved.
    let rendered = metrics.render(
        || State::Leader,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    assert!(rendered.contains("smg_grand_central_lifecycle_faults_total 0"));
    let fault = "smg_grand_central_decide_no_decision_total{cause=\"fault\"} 0";
    assert!(rendered.contains(fault), "{rendered}");
}

#[test]
fn the_start_time_is_set_once_at_construction() {
    let metrics = Metrics::new();
    let rendered = metrics.render(
        || State::Starting,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    let start = rendered
        .lines()
        .find(|l| l.starts_with(START_TIME_SECONDS) && !l.starts_with('#'))
        .and_then(|l| l.rsplit(' ').next())
        .and_then(|v| v.parse::<f64>().ok())
        .expect("the start time line");
    assert!(start > 1.7e9, "seconds since the epoch, read {start}");
}

/// A controller with no spec source renders no spec series. Once one is
/// bound, every render reads the generation and the apply counter by
/// result as they stand at that render.
#[test]
fn the_spec_series_render_once_a_source_is_bound() {
    use crate::{
        service::controller::policy::generations::{
            tests::{with_line, LEAST_LOAD, RANDOM},
            Format,
        },
        store::MemoryStore,
    };

    let metrics = Metrics::new();
    let rendered = metrics.render(
        || State::Leader,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    assert!(!rendered.contains("smg_policy_spec"), "{rendered}");

    let generations = Arc::new(Generations::new(
        Arc::new(MemoryStore::new()),
        Arc::new(crate::stages::StageRegistry::builtin()),
    ));
    metrics.spec(Arc::clone(&generations));
    let series = |generation: u64, applied: u64, rejected: u64| {
        let rendered = metrics.render(
            || State::Leader,
            &LoadTotals::default(),
            &DecideStats::default(),
            StoreStats::default,
        );
        for line in [
            format!("{SPEC_GENERATION} {generation}"),
            format!("{SPEC_APPLY_TOTAL}{{result=\"applied\"}} {applied}"),
            format!("{SPEC_APPLY_TOTAL}{{result=\"rejected\"}} {rejected}"),
            format!("{SPEC_STORE_REFUSED} 0"),
        ] {
            assert!(
                rendered.lines().any(|rendered| rendered == line),
                "no line {line:?} in {rendered}"
            );
        }
    };
    series(0, 0, 0);
    generations
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    series(1, 1, 0);
    let refused = generations
        .apply(with_line(RANDOM, 1), Format::Yaml)
        .expect_err("a changed document under the standing line");
    generations.reject(refused);
    series(1, 1, 1);
    generations
        .apply(RANDOM.into(), Format::Yaml)
        .expect("a valid document");
    series(2, 2, 1);
}

/// A scrape renders the files a start refused, and 0 once an apply runs above them.
#[test]
fn a_scrape_renders_the_files_a_start_refused_until_an_apply_runs_above_them() {
    use crate::{
        document::operator::spec_store::{tests::name_of, SpecStore},
        service::controller::policy::generations::{
            tests::{LEAST_LOAD, RANDOM},
            Format,
        },
    };

    let dir = tempfile::tempdir().expect("a temp dir");
    let unknown_filter = RANDOM.replace("healthy", "nowhere");
    for (number, document) in [(4, RANDOM), (5, &unknown_filter), (6, &unknown_filter)] {
        std::fs::write(dir.path().join(name_of(number, "yaml")), document).expect("the file");
    }
    let generations = Arc::new(Generations::new(
        Arc::new(MemoryStore::new()),
        Arc::new(crate::stages::StageRegistry::builtin()),
    ));
    let opened = SpecStore::open(dir.path().to_owned()).expect("the directory opens");
    generations.bind_store(opened).expect("the store binds");
    let metrics = Metrics::new();
    metrics.spec(Arc::clone(&generations));
    let refused = || {
        let rendered = metrics.render(
            || State::Leader,
            &LoadTotals::default(),
            &DecideStats::default(),
            StoreStats::default,
        );
        line(&rendered, SPEC_STORE_REFUSED, "")
    };
    assert_eq!(refused(), Some(format!("{SPEC_STORE_REFUSED} 2")));
    generations
        .enforce("", LEAST_LOAD.into(), Format::Yaml)
        .expect("no guard")
        .ran
        .expect("it runs");
    assert_eq!(refused(), Some(format!("{SPEC_STORE_REFUSED} 0")));
}

/// 1 where a synced standby's leader runs another document than its file, 0 in a leader's sample.
#[test]
fn a_scrape_tells_whether_this_replicas_spec_file_differs_from_its_leaders() {
    use crate::{
        service::controller::policy::generations::{
            tests::{LEAST_LOAD, RANDOM},
            Format,
        },
        stages::StageRegistry,
    };

    let scraped = |metrics: &Metrics, state: State| {
        let sample = || Sample {
            state,
            leads: state == State::Leader,
            lag: None,
            synced: state == State::Follower,
            restores: 0,
            takeovers: [0; 2],
        };
        let rendered = metrics.render(
            sample,
            &LoadTotals::default(),
            &DecideStats::default(),
            StoreStats::default,
        );
        line(&rendered, SPEC_FILE_DIFFERS, "")
    };
    let door = |store| {
        Arc::new(Generations::new(
            Arc::new(store),
            Arc::new(StageRegistry::builtin()),
        ))
    };
    let (leader, standby) = (door(MemoryStore::new()), door(MemoryStore::new()));
    let metrics = Metrics::new();
    metrics.spec(Arc::clone(&standby));
    standby.shown(Some(LEAST_LOAD.as_bytes()), Format::Yaml);
    leader
        .apply(RANDOM.into(), Format::Yaml)
        .expect("a valid document");
    let told = leader.standing_sent().expect("a held document");
    standby
        .following(&told)
        .expect("above its own")
        .land(None)
        .expect("it lands");
    standby.streams_under(1);
    let read = |differs: u8| Some(format!("{SPEC_FILE_DIFFERS} {differs}"));
    assert_eq!(scraped(&metrics, State::Follower), read(1));
    assert_eq!(
        scraped(&metrics, State::Leader),
        read(0),
        "a scrape that sampled a leader"
    );
}

/// A standby that runs the last number tells a file that differs: its file's pass takes no number.
#[test]
fn a_standby_at_the_last_number_tells_a_file_that_differs() {
    use crate::{
        service::controller::policy::generations::{
            tests::{with_line, LEAST_LOAD, RANDOM},
            Format,
        },
        stages::StageRegistry,
    };

    let door = || {
        Arc::new(Generations::new(
            Arc::new(MemoryStore::new()),
            Arc::new(StageRegistry::builtin()),
        ))
    };
    let (leader, standby) = (door(), door());
    let metrics = Metrics::new();
    metrics.spec(Arc::clone(&standby));
    leader
        .apply(with_line(RANDOM, u64::MAX), Format::Yaml)
        .expect("a valid document");
    let told = leader.standing_sent().expect("a held document");
    standby
        .following(&told)
        .expect("above its own")
        .land(None)
        .expect("it lands");
    standby.streams_under(1);
    standby.shown(Some(LEAST_LOAD.as_bytes()), Format::Yaml);
    let rendered = metrics.render(
        || Sample {
            state: State::Follower,
            leads: false,
            lag: None,
            synced: true,
            restores: 0,
            takeovers: [0; 2],
        },
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    let differs = Some(format!("{SPEC_FILE_DIFFERS} 1"));
    assert_eq!(line(&rendered, SPEC_FILE_DIFFERS, ""), differs);
}

#[test]
fn a_scrape_tells_the_standbys_sync_and_its_lag_from_one_sample() {
    let metrics = Metrics::new();
    let scrape = |state, lag, synced| {
        let rendered = metrics.render(
            || Sample {
                state,
                leads: state == State::Leader,
                lag,
                synced,
                restores: 0,
                takeovers: [0; 2],
            },
            &LoadTotals::default(),
            &DecideStats::default(),
            StoreStats::default,
        );
        (
            line(&rendered, REPLICATION_SYNCED, ""),
            line(&rendered, REPLICATION_LAG_SECONDS, ""),
        )
    };
    let read = |synced: &str, lag: &str| {
        (
            Some(format!("smg_grand_central_replication_synced {synced}")),
            Some(format!("smg_grand_central_replication_lag_seconds {lag}")),
        )
    };
    // A follower a second and a half behind its leader, and synced.
    assert_eq!(
        scrape(State::Follower, Some(Duration::from_millis(1500)), true),
        read("1", "1.5")
    );
    // Its stream fell silent: the lag grows and the sync is gone.
    assert_eq!(
        scrape(State::Syncing, Some(Duration::from_secs(40)), false),
        read("0", "40")
    );
    // A leader follows nobody: both read zero, as before any frame.
    let rendered = metrics.render(
        || State::Leader,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    assert_eq!(
        (
            line(&rendered, REPLICATION_SYNCED, ""),
            line(&rendered, REPLICATION_LAG_SECONDS, "")
        ),
        read("0", "0")
    );
    assert!(rendered.contains("# HELP smg_grand_central_replication_synced "));
    assert!(rendered.contains("# HELP smg_grand_central_replication_lag_seconds "));
}

#[test]
fn a_scrape_tells_whether_this_replica_copies_nothing_from_a_leader() {
    let metrics = Metrics::new();
    let read = |off: &str| Some(format!("smg_grand_central_replication_off {off}"));
    metrics.replication_off(true);
    assert_eq!(metrics.replication_off_line(), read("1"));
    // The sample of a scrape does not move it.
    let rendered = metrics.render(
        || State::Leader,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    assert_eq!(line(&rendered, REPLICATION_OFF, ""), read("1"));
    assert!(rendered.contains("# HELP smg_grand_central_replication_off "));
    metrics.replication_off(false);
    assert_eq!(metrics.replication_off_line(), read("0"));
}

#[test]
fn a_scrape_tells_the_restores_this_replica_asked_of_its_leader() {
    let metrics = Metrics::new();
    let scrape = |restores| {
        let rendered = metrics.render(
            || Sample {
                restores,
                ..Sample::from(State::Syncing)
            },
            &LoadTotals::default(),
            &DecideStats::default(),
            StoreStats::default,
        );
        line(&rendered, REPLICATION_RESTORES_ASKED_TOTAL, "")
    };
    let read = |asked: u64| {
        Some(format!(
            "smg_grand_central_replication_restores_asked_total {asked}"
        ))
    };
    // The series is there before any ask.
    assert_eq!(scrape(0), read(0));
    // A scrape tells the standby's own count: it is set, never added.
    assert_eq!(scrape(2), read(2));
    assert_eq!(scrape(2), read(2));
    assert_eq!(scrape(3), read(3));
    let rendered = metrics.render(
        || State::Leader,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    assert!(rendered.contains("# TYPE smg_grand_central_replication_restores_asked_total counter"));
}

#[test]
fn a_scrape_tells_the_lease_takeovers_by_whether_the_standby_was_synced() {
    let metrics = Metrics::new();
    let scrape = |takeovers| {
        let rendered = metrics.render(
            || Sample {
                takeovers,
                ..Sample::from(State::Leader)
            },
            &LoadTotals::default(),
            &DecideStats::default(),
            StoreStats::default,
        );
        ["false", "true"].map(|synced| {
            line(
                &rendered,
                LEASE_TAKEOVERS_TOTAL,
                &format!("synced=\"{synced}\""),
            )
        })
    };
    let read = |synced: &str, count: u64| {
        Some(format!(
            "smg_grand_central_lease_takeovers_total{{synced=\"{synced}\"}} {count}"
        ))
    };
    // Both series are there before any takeover.
    assert_eq!(scrape([0, 0]), [read("false", 0), read("true", 0)]);
    assert_eq!(scrape([2, 1]), [read("false", 2), read("true", 1)]);
    // A scrape tells the loop's own count: it is set, never added.
    assert_eq!(scrape([2, 1]), [read("false", 2), read("true", 1)]);
}

/// The `random` preset as generation `generation`, with a twin of its
/// profile named as its binding's shadow.
pub(in crate::service::controller) fn shadowed(generation: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    let twin = document.profiles.values().next().cloned();
    let twin = twin.expect("the preset's profile");
    document.profiles.insert("twin".into(), twin);
    document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    document.generation = generation;
    AppliedSpec::validate(&document).expect("the document validates")
}

/// Counts `times` shadow decisions of `kind` beside single requests of
/// the first binding, under the document `store` holds: what a deciding
/// thread counts behind a decision whose lease it filed.
pub(in crate::service::controller) fn count_shadows(
    store: &MemoryStore,
    kind: ShadowKind,
    times: u64,
) {
    store.deciding(|world| {
        for _ in 0..times {
            let said = Shadowed {
                binding: 0,
                kind,
                first: None,
            };
            world.front().count_shadow(Some(said));
        }
    });
}

/// One scrape of `metrics` over `store`'s engine: its text, and the shadow
/// series of the first binding's single requests in the order of the
/// kinds, `None` for a kind that has no series. The series are read by the
/// text a gateway's endpoint shows them under.
fn shadow_series(metrics: &Metrics, store: &MemoryStore) -> (String, [Option<u64>; 4]) {
    let rendered = metrics.render(
        || State::Leader,
        &LoadTotals::default(),
        &DecideStats::default(),
        || Scraped {
            shadows: Some(store),
            ..Scraped::default()
        },
    );
    let kinds = ["agreed", "other-target", "other-outcome", "skipped"].map(|kind| {
        let series = format!(
            "smg_policy_shadow_decisions_total{{binding=\"0\",side=\"single\",kind=\"{kind}\"}} "
        );
        let line = rendered.lines().find(|line| line.starts_with(&series))?;
        line.rsplit(' ').next()?.parse().ok()
    });
    (rendered, kinds)
}

/// A served controller's shadow decisions render as the family a gateway
/// that embeds the engine publishes: its name, its labels and their
/// texts, and the engine's description. A document that names no shadow
/// has no series. Each kind of a binding that names one has its series
/// from the first scrape under its document, at zero. A scrape adds what
/// each count grew by since the scrape before, and one with nothing
/// counted between adds nothing. A scrape that reads no store's engine
/// leaves the series where they stood.
#[test]
fn a_served_controllers_shadow_decisions_render_as_the_engines_family() {
    let (metrics, store) = (Metrics::new(), MemoryStore::new());
    let mut unshadowed = PolicySpec::preset("random").expect("a preset of this build");
    unshadowed.generation = 1;
    let unshadowed = AppliedSpec::validate(&unshadowed).expect("the document validates");
    store.apply(unshadowed).expect("above the unbound start");
    let (rendered, kinds) = shadow_series(&metrics, &store);
    assert_eq!(kinds, [None; 4], "no binding names a shadow");
    assert!(!rendered.contains("smg_policy_shadow_decisions_total{"));

    store.apply(shadowed(2)).expect("a later generation");
    let (rendered, kinds) = shadow_series(&metrics, &store);
    assert_eq!(kinds, [Some(0); 4], "a zero series from the first scrape");
    assert_eq!(
        POLICY_SHADOW_DECISIONS_TOTAL,
        "smg_policy_shadow_decisions_total"
    );
    let help = format!("# HELP smg_policy_shadow_decisions_total {POLICY_SHADOW_DECISIONS_HELP}\n");
    assert!(rendered.contains(&help), "{rendered}");
    assert!(rendered.contains("# TYPE smg_policy_shadow_decisions_total counter"));
    let series = |rendered: &str| {
        let family = |line: &&str| line.starts_with("smg_policy_shadow_decisions_total{");
        rendered.lines().filter(family).count()
    };
    assert_eq!(series(&rendered), 4, "one side of one binding");

    count_shadows(&store, ShadowKind::OtherTarget, 3);
    count_shadows(&store, ShadowKind::Agreed, 1);
    let read = |metrics: &Metrics| shadow_series(metrics, &store).1;
    assert_eq!(read(&metrics), [Some(1), Some(3), Some(0), Some(0)]);
    assert_eq!(
        read(&metrics),
        [Some(1), Some(3), Some(0), Some(0)],
        "a second scrape adds nothing"
    );
    count_shadows(&store, ShadowKind::Skipped, 2);
    assert_eq!(read(&metrics), [Some(1), Some(3), Some(0), Some(2)]);

    let rendered = metrics.render(
        || State::Leader,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    );
    assert_eq!(series(&rendered), 4, "the series stand");
    let skipped =
        "smg_policy_shadow_decisions_total{binding=\"0\",side=\"single\",kind=\"skipped\"} 2";
    assert!(rendered.contains(skipped), "{rendered}");
}

/// A policy document put in force later starts its shadow counts at zero.
/// The series never fall: at the first scrape under the new document they
/// stand where they stood. A count of the new document is added whole,
/// though it reads under the one the scrape before read of the old
/// document. What the old document counted behind its last scrape is in
/// no series. Two controllers' recorders in one process keep their own
/// series.
#[test]
fn a_shadow_count_under_a_later_document_is_added_whole_and_no_series_falls() {
    let (metrics, store) = (Metrics::new(), MemoryStore::new());
    store.apply(shadowed(1)).expect("above the unbound start");
    let read = |metrics: &Metrics| shadow_series(metrics, &store).1;
    count_shadows(&store, ShadowKind::OtherTarget, 5);
    assert_eq!(read(&metrics), [Some(0), Some(5), Some(0), Some(0)]);

    count_shadows(&store, ShadowKind::OtherTarget, 4);
    store.apply(shadowed(2)).expect("a later generation");
    assert_eq!(
        read(&metrics),
        [Some(0), Some(5), Some(0), Some(0)],
        "the four counted behind the last scrape of the old document are in no series"
    );
    count_shadows(&store, ShadowKind::OtherTarget, 1);
    count_shadows(&store, ShadowKind::OtherOutcome, 2);
    assert_eq!(read(&metrics), [Some(0), Some(6), Some(2), Some(0)]);
    assert_eq!(read(&metrics), [Some(0), Some(6), Some(2), Some(0)]);

    let other = Metrics::new();
    assert_eq!(
        read(&other),
        [Some(0), Some(1), Some(2), Some(0)],
        "another recorder reads the document's counts from its own start"
    );
}

/// The engine in a host's own process writes the controller's two names
/// of the spec it runs, each family once: the names are held one here,
/// where the controller declares its own.
#[test]
fn an_engine_in_its_hosts_own_process_writes_the_controllers_two_names() {
    use crate::{engine::InProcess, stages::registry::StageRegistry};

    let document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let applied = AppliedSpec::validate_in(&document, &StageRegistry::builtin(), &[]);
    let engine = InProcess::new(applied.expect("the document validates"));
    let mut page = String::new();
    engine.render_series(&mut page);
    for head in [
        format!("# TYPE {SPEC_GENERATION} gauge\n"),
        format!("# TYPE {SPEC_APPLY_TOTAL} counter\n"),
    ] {
        assert_eq!(page.matches(&head).count(), 1, "{head}: {page}");
    }
}

mod worker_loads {
    use std::{collections::BTreeSet, fmt::Display, sync::Arc, time::Duration};

    use metrics_exporter_prometheus::PrometheusBuilder;
    use smg_worker::{
        common_proto::EngineLoad,
        identity::basic::Worker,
        load::{
            monitor::poll_group_once_for_test,
            state::{one_rank_load_reqs_only, LoadSnapshot},
        },
        metrics::writers::{describe_series, registered_engine_role, Metrics as WorkerSeries},
        model_card::ModelCard,
        registry::WorkerRegistry,
        test_support::BasicWorkerBuilder,
        worker::{
            ConnectionMode, SchedulerLoadSnapshot, WorkerGroupKey, WorkerLoadResponse,
            WorkerStatus, WorkerType,
        },
        UNKNOWN_MODEL_ID,
    };
    use tokio::{sync::watch, time::Instant};

    use super::super::{
        HeldLoads, Metrics, ENGINE_CACHE_HIT_RATE, ENGINE_KV_CAPACITY_TOKENS,
        ENGINE_RUNNING_REQUESTS, ENGINE_TOKEN_USAGE, ENGINE_WAITING_REQUESTS, WORKERS_OVERLOADED,
    };
    use crate::{
        service::controller::{decision_slots::DecideStats, metrics::LoadTotals, readiness::State},
        store::StoreStats,
        worker_host::{load_monitor, Members, Objects},
    };

    fn worker(url: &str, worker_type: WorkerType, models: &[&str]) -> Arc<dyn Worker> {
        let cards = models
            .iter()
            .copied()
            .map(ModelCard::new)
            .collect::<Vec<_>>();
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .models(cards)
                .build(),
        )
    }

    fn report(running: i32, waiting: i32) -> WorkerLoadResponse {
        let mut report = one_rank_load_reqs_only(waiting, 0.5, 1.0);
        report.loads[0].num_running_reqs = running;
        report
    }

    fn snapshot(
        registry: &WorkerRegistry<Members>,
        reports: Vec<(String, WorkerLoadResponse)>,
    ) -> Arc<LoadSnapshot> {
        LoadSnapshot::from_loads_with_sources_for_test(reports, |url| registry.get_by_url(url))
    }

    fn page(workers: Vec<Arc<dyn Worker>>, reports: Vec<(String, WorkerLoadResponse)>) -> String {
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        for worker in workers {
            registry.register(worker).expect("distinct worker URL");
        }
        scrape(&metrics_for(&registry, snapshot(&registry, reports)))
    }

    fn metrics_for(registry: &Arc<WorkerRegistry<Members>>, loads: Arc<LoadSnapshot>) -> Metrics {
        let metrics = Metrics::new();
        metrics.worker_loads(Arc::clone(registry), watch::channel(loads).1);
        metrics
    }

    fn scrape(metrics: &Metrics) -> String {
        metrics.render(
            || State::Leader,
            &LoadTotals::default(),
            &DecideStats::default(),
            StoreStats::default,
        )
    }

    const FAMILIES: [&str; 6] = [
        ENGINE_CACHE_HIT_RATE,
        ENGINE_KV_CAPACITY_TOKENS,
        ENGINE_RUNNING_REQUESTS,
        ENGINE_TOKEN_USAGE,
        ENGINE_WAITING_REQUESTS,
        WORKERS_OVERLOADED,
    ];

    fn samples(page: &str) -> Vec<&str> {
        let mut lines: Vec<_> = page
            .lines()
            .filter(|line| FAMILIES.iter().any(|&name| line.starts_with(name)))
            .collect();
        lines.sort_unstable();
        lines
    }

    #[test]
    fn the_page_shows_each_workers_running_and_waiting_counts_and_the_overloaded_count() {
        let (calm, busy) = (
            worker("http://w:1", WorkerType::Regular, &["m"]),
            worker("http://w:2", WorkerType::Decode, &["m"]),
        );
        busy.set_overloaded(true);
        let loads = vec![
            ("http://w:1".to_owned(), report(3, 1)),
            ("http://w:2".to_owned(), report(9, 40)),
        ];
        let rendered = page(vec![calm, busy], loads);
        assert_eq!(
            rendered
                .matches("# TYPE smg_grand_central_decide_seconds histogram\n")
                .count(),
            1
        );
        assert_eq!(
            samples(&rendered),
            [
                r#"smg_engine_cache_hit_rate{worker="http://w:1",model="m",dp_rank="0",role="null"} 0"#,
                r#"smg_engine_cache_hit_rate{worker="http://w:2",model="m",dp_rank="0",role="decode"} 0"#,
                r#"smg_engine_running_requests{worker="http://w:1",model="m",dp_rank="0",role="null"} 3"#,
                r#"smg_engine_running_requests{worker="http://w:2",model="m",dp_rank="0",role="decode"} 9"#,
                r#"smg_engine_token_usage{worker="http://w:1",model="m",dp_rank="0",role="null"} 0.5"#,
                r#"smg_engine_token_usage{worker="http://w:2",model="m",dp_rank="0",role="decode"} 0.5"#,
                r#"smg_engine_waiting_requests{worker="http://w:1",model="m",dp_rank="0",role="null"} 1"#,
                r#"smg_engine_waiting_requests{worker="http://w:2",model="m",dp_rank="0",role="decode"} 40"#,
                r#"smg_workers_overloaded{model="m"} 1"#,
            ]
        );
    }

    fn requests<T: Display>(
        address: &str,
        model: &str,
        rank: i32,
        running: T,
        waiting: T,
    ) -> [String; 4] {
        rank_series(address, model, rank, running, waiting, 0.5, 0)
    }

    fn rank_series<R: Display, W: Display, U: Display, H: Display>(
        address: &str,
        model: &str,
        rank: i32,
        running: R,
        waiting: W,
        token_usage: U,
        cache_hit_rate: H,
    ) -> [String; 4] {
        let labels = format!(r#"worker="{address}",model="{model}",dp_rank="{rank}",role="null""#);
        [
            format!("smg_engine_cache_hit_rate{{{labels}}} {cache_hit_rate}"),
            format!("smg_engine_running_requests{{{labels}}} {running}"),
            format!("smg_engine_token_usage{{{labels}}} {token_usage}"),
            format!("smg_engine_waiting_requests{{{labels}}} {waiting}"),
        ]
    }

    fn ready_worker(url: &str, model: &str) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new(model))
                .connection_mode(ConnectionMode::Grpc)
                .status(WorkerStatus::Ready)
                .build(),
        )
    }

    #[tokio::test(start_paused = true)]
    async fn a_replacement_at_the_same_url_inherits_neither_live_nor_kept_requests() {
        const URL: &str = "grpc://replacement:1";
        let interval = Duration::from_secs(1);
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let monitor = load_monitor(&Arc::new(Objects::new(Arc::clone(&registry))), interval);
        let old = ready_worker(URL, "old");
        let id = registry.register(Arc::clone(&old)).expect("registered");
        let received = Instant::now().into_std();
        let record = EngineLoad {
            running_requests: 3,
            waiting_requests: 2,
            ..Default::default()
        };
        monitor.apply_pushed_load(&old, 0, &record, received);
        monitor.flush_pushed_for_test();
        let live = metrics_for(&registry, monitor.load_snapshot());
        let current = Metrics::new();
        current.worker_loads(Arc::clone(&registry), monitor.subscribe());
        assert!(monitor.load_snapshot().get(URL).is_some());
        let group = WorkerGroupKey {
            model_id: "old".into(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Grpc,
        };
        poll_group_once_for_test(&monitor, &group, interval, received + 2 * interval).await;
        assert!(monitor.load_snapshot().get(URL).is_none());
        let mut expected = Vec::from(rank_series(URL, "old", 0, 3, 2, 0, 0));
        expected.push(r#"smg_workers_overloaded{model="old"} 0"#.to_owned());
        expected.sort_unstable();
        for metrics in [&live, &current] {
            assert_eq!(samples(&scrape(metrics)), expected);
        }

        let new = ready_worker(URL, "new");
        assert!(registry.replace(&id, Arc::clone(&new)));
        for metrics in [&live, &current] {
            assert_eq!(
                samples(&scrape(metrics)),
                [r#"smg_workers_overloaded{model="new"} 0"#]
            );
        }
        let record = EngineLoad {
            running_requests: 7,
            waiting_requests: 4,
            ..Default::default()
        };
        monitor.apply_pushed_load(&new, 0, &record, received);
        monitor.flush_pushed_for_test();
        let mut expected = Vec::from(rank_series(URL, "new", 0, 7, 4, 0, 0));
        expected.push(r#"smg_workers_overloaded{model="new"} 0"#.to_owned());
        expected.sort_unstable();
        assert_eq!(samples(&scrape(&current)), expected);
    }

    #[tokio::test(start_paused = true)]
    async fn a_failed_poll_keeps_both_request_gauges_only_for_a_recent_report_of_work() {
        const URL: &str = "grpc://worker:1";
        let interval = Duration::from_secs(1);
        let group = WorkerGroupKey {
            model_id: "m".into(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Grpc,
        };
        for (running_requests, waiting_requests, age_ms, kept) in [
            (3, 0, 0, true),
            (0, 2, 0, true),
            (0, 0, 0, false),
            (3, 2, 30_000, false),
        ] {
            let registry = Arc::new(WorkerRegistry::<Members>::new());
            let monitor = load_monitor(&Arc::new(Objects::new(Arc::clone(&registry))), interval);
            let worker = ready_worker(URL, "m");
            registry.register(Arc::clone(&worker)).expect("registered");
            let metrics = Metrics::new();
            metrics.worker_loads(registry, monitor.subscribe());
            let record = EngineLoad {
                running_requests,
                waiting_requests,
                age_ms,
                ..Default::default()
            };
            let received = Instant::now().into_std();
            monitor.apply_pushed_load(&worker, 0, &record, received);
            monitor.flush_pushed_for_test();
            let overload = r#"smg_workers_overloaded{model="m"} 0"#;
            let mut expected = Vec::from(rank_series(
                URL,
                "m",
                0,
                running_requests,
                waiting_requests,
                0,
                0,
            ));
            expected.push(overload.to_owned());
            expected.sort_unstable();
            assert_eq!(samples(&scrape(&metrics)), expected);

            // The stream goes quiet and the worker has no connector to answer the poll.
            poll_group_once_for_test(&monitor, &group, interval, received + 2 * interval).await;
            assert!(monitor.load_snapshot().get(URL).is_none());
            let after = scrape(&metrics);
            if kept {
                assert_eq!(samples(&after), expected);
            } else {
                assert_eq!(samples(&after), [overload]);
            }
        }
    }

    #[test]
    fn each_model_label_shows_both_ranks_and_counts_an_overloaded_worker_once() {
        let long = "x".repeat(257);
        let mut response = report(9, 40);
        response.dp_rank_count = 2;
        response.loads[0].dp_rank = 1;
        response.loads.extend(report(3, 1).loads);
        let cases: &[(&[&str], &[&str])] = &[
            (&["m", "n"], &["m", "n"]),
            (&["m", "m"], &["m"]),
            (&[], &[UNKNOWN_MODEL_ID]),
            (&["m", long.as_str(), "other"], &["m", "other"]),
        ];
        for &(models, labels) in cases {
            let busy = worker("http://w:1", WorkerType::Regular, models);
            busy.set_overloaded(true);
            let rendered = page(
                vec![busy],
                vec![("http://w:1".to_owned(), response.clone())],
            );
            let mut expected = Vec::new();
            for &model in labels {
                expected.push(format!(r#"smg_workers_overloaded{{model="{model}"}} 1"#));
                expected.extend(requests("http://w:1", model, 0, 3, 1));
                expected.extend(requests("http://w:1", model, 1, 9, 40));
            }
            expected.sort_unstable();
            assert_eq!(samples(&rendered), expected, "{models:?}");
        }
    }

    #[test]
    fn workers_with_the_same_redacted_address_keep_separate_labels_across_scrapes() {
        for (one, two, address) in [
            (
                "http://private-user:private-pass@w:1/v1",
                "http://private-token@w:1/v1",
                "http://***@w:1/v1",
            ),
            (
                "http://w:1/v1?token=private-query",
                "http://w:1/v1#private-fragment",
                "http://w:1/v1",
            ),
        ] {
            let registry = Arc::new(WorkerRegistry::<Members>::new());
            let register = |url| {
                registry
                    .register(worker(url, WorkerType::Regular, &["m"]))
                    .expect("distinct worker URL")
            };
            let first = register(one);
            let second = register(two);
            let loads = snapshot(
                &registry,
                vec![
                    (one.to_owned(), report(3, 1)),
                    (two.to_owned(), report(9, 40)),
                ],
            );
            let metrics = metrics_for(&registry, loads);
            let remaining = format!("{address} [{}]", second.as_str());
            let mut expected = Vec::from(requests(&remaining, "m", 0, 9, 40));
            expected.push(r#"smg_workers_overloaded{model="m"} 0"#.to_owned());
            let mut both = expected.clone();
            let leaving = format!("{address} [{}]", first.as_str());
            both.extend(requests(&leaving, "m", 0, 3, 1));
            both.sort_unstable();
            let before = scrape(&metrics);
            assert!(!before.contains("private"));
            assert_eq!(samples(&before), both);

            registry.remove(&first).expect("first worker");
            assert_eq!(samples(&scrape(&metrics)), expected);
        }
    }

    #[test]
    fn literal_backslashes_survive_in_each_worker_and_model_label() {
        let at_limit = "\\".repeat(256);
        let escaped = "\\".repeat(512);
        let models = [
            (r"team\model", r"team\\model"),
            (r"team\\model", r"team\\\\model"),
            (r#"team"model"#, r#"team\"model"#),
            (r#"team\"model"#, r#"team\\\"model"#),
            (r"team\", r"team\\"),
            (r"team\\", r"team\\\\"),
            (at_limit.as_str(), escaped.as_str()),
        ];
        let names = models.map(|(name, _)| name);
        let mut workers = Vec::new();
        let mut reports = Vec::new();
        let mut expected = Vec::new();
        for (url, address, running, waiting) in [
            (r"http://w:1/a\b", r"http://w:1/a\\b", 3, 1),
            (r"http://w:1/a\\b", r"http://w:1/a\\\\b", 9, 40),
        ] {
            let busy = worker(url, WorkerType::Regular, &names);
            busy.set_overloaded(true);
            workers.push(busy);
            reports.push((url.to_owned(), report(running, waiting)));
            for (_, model) in models {
                expected.extend(requests(address, model, 0, running, waiting));
            }
        }
        for (_, model) in models {
            expected.push(format!(r#"smg_workers_overloaded{{model="{model}"}} 2"#));
        }
        expected.sort_unstable();
        let rendered = page(workers, reports);
        assert_eq!(samples(&rendered), expected);
    }

    #[test]
    fn each_gauge_is_written_once_even_when_many_rows_share_a_rank() {
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let models = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"];
        let url = "http://gateway:1";
        registry
            .register(worker(url, WorkerType::Regular, &models))
            .expect("gateway registration");
        for (rows, ranks) in [(1, 1), (100, 1), (100, 4)] {
            let response = WorkerLoadResponse {
                dp_rank_count: rows,
                loads: (1..=rows)
                    .map(|i| SchedulerLoadSnapshot {
                        worker: Some(format!("http://w:{i}")),
                        dp_rank: i % ranks,
                        num_running_reqs: 3,
                        num_waiting_reqs: 1,
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            };
            let loads = snapshot(&registry, vec![(url.to_owned(), response)]);
            let held = HeldLoads {
                registry: Arc::clone(&registry),
                loads: watch::channel(loads).1,
            };
            let mut keys = BTreeSet::new();
            held.for_each_sample(|key, _| {
                assert!(
                    keys.insert(key),
                    "a gauge was written twice for {rows} rows and {ranks} ranks"
                );
            });
            assert_eq!(keys.len(), models.len() * (1 + 4 * ranks as usize));
        }
    }

    #[test]
    fn a_gateways_requests_add_up_per_rank_and_model_on_each_scrape() {
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let gateway = "http://gateway:1";
        registry
            .register(worker(gateway, WorkerType::Regular, &["m", "n"]))
            .expect("gateway registration");
        let (publish, loads) = watch::channel(Arc::new(LoadSnapshot::default()));
        let metrics = Metrics::new();
        metrics.worker_loads(Arc::clone(&registry), loads);
        let rows = [
            ("a", 0, 3, 1, 0.25, 0.5, 1000),
            ("a", 1, 2, 8, 0.4, 0.25, 2000),
            ("b", 0, 9, 40, 0.75, 1.0, 3000),
        ];
        let mut expected = Vec::new();
        for model in ["m", "n"] {
            expected.extend(rank_series(gateway, model, 0, 12, 41, 0.625, 0.75));
            expected.push(format!(
                r#"smg_engine_kv_capacity_tokens{{worker="{gateway}",model="{model}",dp_rank="0",role="null"}} 4000"#
            ));
            expected.extend(rank_series(gateway, model, 1, 2, 8, 0.4, 0.25));
            expected.push(format!(
                r#"smg_engine_kv_capacity_tokens{{worker="{gateway}",model="{model}",dp_rank="1",role="null"}} 2000"#
            ));
            expected.push(format!(r#"smg_workers_overloaded{{model="{model}"}} 0"#));
        }
        expected.sort_unstable();
        let downstream = |(
            name,
            dp_rank,
            num_running_reqs,
            num_waiting_reqs,
            token_usage,
            cache_hit_rate,
            max_total_num_tokens,
        )| SchedulerLoadSnapshot {
            worker: Some(format!("http://{name}:1")),
            worker_type: Some("decode".to_owned()),
            dp_rank,
            num_running_reqs,
            num_waiting_reqs,
            token_usage,
            cache_hit_rate,
            max_total_num_tokens,
            ..Default::default()
        };
        for order in [rows, [rows[2], rows[1], rows[0]]] {
            let response = WorkerLoadResponse {
                dp_rank_count: 3,
                loads: order.map(downstream).into(),
                ..Default::default()
            };
            publish.send_replace(snapshot(&registry, vec![(gateway.to_owned(), response)]));
            assert_eq!(samples(&scrape(&metrics)), expected);
        }
        publish.send_replace(Arc::new(LoadSnapshot::default()));
        assert_eq!(
            samples(&scrape(&metrics)),
            [
                r#"smg_workers_overloaded{model="m"} 0"#,
                r#"smg_workers_overloaded{model="n"} 0"#,
            ]
        );
    }

    #[test]
    fn a_gateways_rank_without_full_capacity_averages_usage_and_omits_capacity() {
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let gateway = "http://gateway:1";
        registry
            .register(worker(gateway, WorkerType::Regular, &["m"]))
            .expect("gateway registration");
        let response = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![
                SchedulerLoadSnapshot {
                    worker: Some("http://a:1".to_owned()),
                    dp_rank: 0,
                    num_running_reqs: 3,
                    num_waiting_reqs: 1,
                    token_usage: 0.25,
                    cache_hit_rate: 0.5,
                    max_total_num_tokens: 1000,
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    worker: Some("http://b:1".to_owned()),
                    dp_rank: 0,
                    num_running_reqs: 9,
                    num_waiting_reqs: 40,
                    token_usage: 0.75,
                    cache_hit_rate: 1.0,
                    max_total_num_tokens: 0,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let loads = snapshot(&registry, vec![(gateway.to_owned(), response)]);
        let metrics = metrics_for(&registry, loads);
        let mut expected = Vec::from(rank_series(gateway, "m", 0, 12, 41, 0.5, 0.75));
        expected.push(r#"smg_workers_overloaded{model="m"} 0"#.to_owned());
        expected.sort_unstable();
        let rendered = scrape(&metrics);
        assert_eq!(samples(&rendered), expected);
        assert!(
            !rendered.contains(ENGINE_KV_CAPACITY_TOKENS),
            "partial capacity must not be exported:\n{rendered}"
        );
    }

    #[test]
    fn a_withdrawn_rank_is_omitted_from_scraped_gauges() {
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let url = "http://w:1";
        registry
            .register(worker(url, WorkerType::Regular, &["m"]))
            .expect("worker registration");
        let response = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 2,
                    num_waiting_reqs: 8,
                    token_usage: 0.9,
                    cache_hit_rate: 0.8,
                    max_total_num_tokens: 4096,
                    verdict_excluded: true,
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 1,
                    num_waiting_reqs: 0,
                    token_usage: 0.1,
                    cache_hit_rate: 0.25,
                    max_total_num_tokens: 8192,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let loads = snapshot(&registry, vec![(url.to_owned(), response)]);
        let metrics = metrics_for(&registry, loads);
        let mut expected = Vec::from(rank_series(url, "m", 1, 1, 0, 0.1, 0.25));
        expected.push(format!(
            r#"smg_engine_kv_capacity_tokens{{worker="{url}",model="m",dp_rank="1",role="null"}} 8192"#
        ));
        expected.push(r#"smg_workers_overloaded{model="m"} 0"#.to_owned());
        expected.sort_unstable();
        let rendered = scrape(&metrics);
        assert_eq!(samples(&rendered), expected);
    }

    #[test]
    fn excluded_ranks_export_nothing_and_do_not_add_to_a_rollup() {
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let gateway = "http://gateway:1";
        registry
            .register(worker(gateway, WorkerType::Regular, &["m"]))
            .expect("gateway registration");
        let (publish, loads) = watch::channel(Arc::new(LoadSnapshot::default()));
        let metrics = Metrics::new();
        metrics.worker_loads(Arc::clone(&registry), loads);

        let row = |name: &str,
                   dp_rank: i32,
                   running: i32,
                   waiting: i32,
                   token_usage: f64,
                   cache_hit_rate: f64,
                   max_total_num_tokens: i32,
                   excluded: bool| SchedulerLoadSnapshot {
            worker: Some(format!("http://{name}:1")),
            dp_rank,
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            token_usage,
            cache_hit_rate,
            max_total_num_tokens,
            verdict_excluded: excluded,
            ..Default::default()
        };
        let partial = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![
                row("a", 0, 5, 2, 0.25, 0.5, 1000, false),
                row("b", 0, 7, 3, 0.9, 1.0, 0, true),
                row("c", 1, 9, 4, 0.8, 0.75, 2000, true),
            ],
            ..Default::default()
        };
        publish.send_replace(snapshot(&registry, vec![(gateway.to_owned(), partial)]));
        let mut expected = Vec::from(rank_series(gateway, "m", 0, 5, 2, 0.25, 0.5));
        expected.push(format!(
            r#"smg_engine_kv_capacity_tokens{{worker="{gateway}",model="m",dp_rank="0",role="null"}} 1000"#
        ));
        expected.push(r#"smg_workers_overloaded{model="m"} 0"#.to_owned());
        expected.sort_unstable();
        assert_eq!(samples(&scrape(&metrics)), expected);

        let all_excluded = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![row("a", 0, 5, 2, 0.25, 0.5, 1000, true)],
            ..Default::default()
        };
        publish.send_replace(snapshot(
            &registry,
            vec![(gateway.to_owned(), all_excluded)],
        ));
        assert_eq!(
            samples(&scrape(&metrics)),
            [r#"smg_workers_overloaded{model="m"} 0"#]
        );
    }

    #[test]
    fn the_three_gauges_share_the_gateway_model_limit() {
        use std::{env, process::Command};

        const NAME: &str = concat!(
            "service::controller::metrics::tests::worker_loads::",
            "the_three_gauges_share_the_gateway_model_limit"
        );
        const ALONE: &str = "SMG_TEST_CONTROLLER_MODEL_LABELS";

        // Filling the gateway's process-wide label set must not change other tests.
        if env::var_os(ALONE).is_none() {
            let child = Command::new(env::current_exe().expect("this test binary"))
                .args(["--exact", NAME])
                .env(ALONE, "1")
                .output()
                .expect("run the label test alone");
            let stdout = String::from_utf8_lossy(&child.stdout);
            let stderr = String::from_utf8_lossy(&child.stderr);
            assert!(
                child.status.success() && stdout.contains("1 passed"),
                "{stdout}{stderr}"
            );
            return;
        }
        WorkerSeries::set_workers_overloaded("other", 0);
        for index in 1..1_024 {
            WorkerSeries::set_workers_overloaded(&format!("m{index}"), 0);
        }
        let first = worker(
            "http://w:1",
            WorkerType::Regular,
            &["m1023", "m1024", "m1025"],
        );
        let second = worker("http://w:2", WorkerType::Decode, &["other", "m1026"]);
        first.set_overloaded(true);
        second.set_overloaded(true);
        let loads = vec![("http://w:1".to_owned(), report(3, 1))];
        let rendered = page(vec![first, second], loads);
        let mut expected = Vec::from(requests("http://w:1", "m1023", 0, 3, 1));
        expected.extend(requests("http://w:1", "other", 0, 3, 1));
        expected.extend([
            r#"smg_workers_overloaded{model="m1023"} 1"#.to_owned(),
            r#"smg_workers_overloaded{model="other"} 2"#.to_owned(),
        ]);
        expected.sort_unstable();
        assert_eq!(samples(&rendered), expected);
    }

    #[test]
    fn removing_the_last_worker_for_a_model_drops_its_series_even_if_the_report_remains() {
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let busy = worker("http://left:1", WorkerType::Regular, &["gone"]);
        busy.set_overloaded(true);
        let leaving = registry.register(busy).expect("first registration");
        let staying = registry
            .register(worker("http://w:1", WorkerType::Regular, &["m"]))
            .expect("second registration");
        let loads = snapshot(&registry, vec![("http://left:1".to_owned(), report(5, 5))]);
        let metrics = metrics_for(&registry, loads);
        assert_eq!(
            samples(&scrape(&metrics)),
            [
                r#"smg_engine_cache_hit_rate{worker="http://left:1",model="gone",dp_rank="0",role="null"} 0"#,
                r#"smg_engine_running_requests{worker="http://left:1",model="gone",dp_rank="0",role="null"} 5"#,
                r#"smg_engine_token_usage{worker="http://left:1",model="gone",dp_rank="0",role="null"} 0.5"#,
                r#"smg_engine_waiting_requests{worker="http://left:1",model="gone",dp_rank="0",role="null"} 5"#,
                r#"smg_workers_overloaded{model="gone"} 1"#,
                r#"smg_workers_overloaded{model="m"} 0"#,
            ]
        );

        registry.remove(&leaving).expect("worker was registered");
        let remaining = scrape(&metrics);
        assert_eq!(
            samples(&remaining),
            [r#"smg_workers_overloaded{model="m"} 0"#]
        );
        for name in [
            ENGINE_RUNNING_REQUESTS,
            ENGINE_WAITING_REQUESTS,
            ENGINE_TOKEN_USAGE,
            ENGINE_CACHE_HIT_RATE,
            ENGINE_KV_CAPACITY_TOKENS,
        ] {
            assert!(!remaining.contains(name), "{name}\n{remaining}");
        }
        registry
            .remove(&staying)
            .expect("last worker was registered");
        let empty = scrape(&metrics);
        for name in FAMILIES {
            assert!(!empty.contains(name), "{name}\n{empty}");
        }
    }

    /// Match the gateway's names, descriptions, types and label order.
    #[test]
    fn the_load_series_read_as_the_worker_crates_own_writes() {
        let busy = worker("http://w:2", WorkerType::Prefill, &["m"]);
        busy.set_overloaded(true);
        let mut response = report(9, 40);
        response.loads[0].cache_hit_rate = 0.75;
        response.loads[0].max_total_num_tokens = 131_072;
        let recorder = PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, || {
            describe_series();
            let role = registered_engine_role(*busy.worker_type());
            WorkerSeries::record_engine_load(busy.as_ref(), "m", role, &response);
            WorkerSeries::set_workers_overloaded("m", 1);
        });
        let rendered = page(vec![busy], vec![("http://w:2".to_owned(), response)]);
        let of = |text: &str| {
            let mut lines: Vec<String> = text
                .lines()
                .filter(|line| {
                    FAMILIES.iter().any(|name| {
                        line.contains(&format!("{name} ")) || line.contains(&format!("{name}{{"))
                    })
                })
                .map(str::to_owned)
                .collect();
            lines.sort();
            lines
        };
        let own = of(&recorder.handle().render());
        assert_eq!(
            own.len(),
            18,
            "six descriptions, six types and six series: {own:?}"
        );
        assert_eq!(of(&rendered), own);
    }

    /// An annotated rollup renders identically across gateway and controller for shared families.
    #[test]
    fn annotated_rollup_matches_worker_crate_writes() {
        let row = |name: &str,
                   dp_rank: i32,
                   running: i32,
                   waiting: i32,
                   token_usage: f64,
                   cache_hit_rate: f64,
                   capacity: i32| SchedulerLoadSnapshot {
            worker: Some(format!("http://{name}:1")),
            dp_rank,
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            token_usage,
            cache_hit_rate,
            max_total_num_tokens: capacity,
            ..Default::default()
        };
        let full = WorkerLoadResponse {
            dp_rank_count: 3,
            loads: vec![
                row("a", 0, 3, 1, 0.25, 0.5, 1000),
                row("b", 0, 9, 40, 0.75, 1.0, 3000),
                row("a", 1, 2, 8, 0.4, 0.25, 2000),
            ],
            ..Default::default()
        };
        let partial = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![
                row("a", 0, 3, 1, 0.25, 0.5, 1000),
                row("b", 0, 9, 40, 0.75, 1.0, 0),
            ],
            ..Default::default()
        };
        let of = |text: &str| {
            let mut lines: Vec<String> = text
                .lines()
                .filter(|line| {
                    !line.starts_with('#')
                        && FAMILIES.iter().any(|name| {
                            line.starts_with(&format!("{name} "))
                                || line.starts_with(&format!("{name}{{"))
                        })
                })
                .map(str::to_owned)
                .collect();
            lines.sort();
            lines
        };
        for response in [full, partial] {
            let gw = worker("http://gw:1", WorkerType::Regular, &["m"]);
            let recorder = PrometheusBuilder::new().build_recorder();
            metrics::with_local_recorder(&recorder, || {
                let role = registered_engine_role(*gw.worker_type());
                WorkerSeries::record_engine_load(gw.as_ref(), "m", role, &response);
                WorkerSeries::set_workers_overloaded("m", 0);
            });
            let controller = page(vec![gw], vec![("http://gw:1".to_owned(), response)]);
            assert_eq!(of(&controller), of(&recorder.handle().render()));
        }
    }

    /// The gauge counts the workers whose breaker is open inside its timeout. One past its
    /// timeout is not counted, and a scrape leaves it open for a decision's read to try.
    #[test]
    fn the_page_counts_the_workers_whose_circuit_breaker_is_open_inside_its_timeout() {
        use smg_worker::{
            health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
            identity::basic::BasicWorker,
        };

        let held = |url: &str, timeout: Duration| -> Arc<dyn Worker> {
            let config = CircuitBreakerConfig {
                failure_threshold: 2,
                timeout_duration: timeout,
                ..CircuitBreakerConfig::default()
            };
            let builder = BasicWorkerBuilder::new(url).circuit_breaker_config(config);
            Arc::new(builder.build())
        };
        let hour = Duration::from_secs(3600);
        let failing = held("http://w:1", hour);
        let lapsed = held("http://w:2", Duration::ZERO);
        let sound = held("http://w:3", hour);
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        for worker in [&failing, &lapsed, &sound] {
            let worker = Arc::clone(worker);
            registry.register(worker).expect("distinct worker URL");
        }
        let metrics = metrics_for(&registry, snapshot(&registry, Vec::new()));
        let series = "smg_grand_central_circuit_breakers_open";
        let open = || {
            let page = scrape(&metrics);
            let line = page.lines().find(|line| line.starts_with(series));
            line.map(str::to_owned)
        };
        let read = |open: u8| Some(format!("{series} {open}"));
        assert_eq!(open(), read(0));
        for worker in [&failing, &lapsed] {
            worker.record_circuit_breaker_outcome(false);
            worker.record_circuit_breaker_outcome(false);
        }
        assert_eq!(open(), read(1), "one of the two is past its timeout");
        let object = lapsed.as_any().downcast_ref::<BasicWorker>();
        let state = object.map(|object| object.circuit_breaker.load().peek_state());
        assert!(
            matches!(state, Some(CircuitState::Open)),
            "a scrape puts no breaker on trial"
        );
    }
}

mod worker_kv {
    use std::sync::Arc;

    use metrics_exporter_prometheus::PrometheusBuilder;
    use smg_worker::{
        kv_events::{
            port::{BatchFacts, ResyncReason},
            KvBatchDisposition, KvGapOutcome,
        },
        metrics::writers::{describe_series, Metrics as WorkerSeries},
        registry::WorkerRegistry,
    };

    use super::super::{
        Metrics, KV_EVENTS_UNAVAILABLE, KV_EVENT_BATCHES_TOTAL, KV_EVENT_DEGRADED_RANKS,
        KV_EVENT_GAPS_TOTAL, KV_EVENT_MISSED_BATCHES_TOTAL, KV_EVENT_RESYNCS_TOTAL,
        KV_EVENT_STREAM_ERRORS_TOTAL, KV_INDEX_BLOCKS, KV_INDEX_ENTRIES,
    };
    use crate::{
        engine::{Role, WireModes},
        service::controller::{decision_slots::DecideStats, metrics::LoadTotals, readiness::State},
        store::{MemoryStore, Registrant, Signals, StoreStats, WorkerFacts},
        worker_host::{KvTables, Members, Objects},
    };

    const KV_FAMILIES: [&str; 9] = [
        KV_EVENTS_UNAVAILABLE,
        KV_EVENT_BATCHES_TOTAL,
        KV_EVENT_DEGRADED_RANKS,
        KV_EVENT_GAPS_TOTAL,
        KV_EVENT_MISSED_BATCHES_TOTAL,
        KV_EVENT_RESYNCS_TOTAL,
        KV_EVENT_STREAM_ERRORS_TOTAL,
        KV_INDEX_BLOCKS,
        KV_INDEX_ENTRIES,
    ];

    fn scrape(metrics: &Metrics) -> String {
        metrics.render(
            || State::Leader,
            &LoadTotals::default(),
            &DecideStats::default(),
            StoreStats::default,
        )
    }

    fn kv_samples(page: &str) -> Vec<&str> {
        let mut lines: Vec<_> = page
            .lines()
            .filter(|line| KV_FAMILIES.iter().any(|&name| line.starts_with(name)))
            .collect();
        lines.sort_unstable();
        lines
    }

    fn events_facts(url: &str, model: &str, events: bool) -> WorkerFacts {
        WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::GRPC,
            models: vec![model.to_owned()],
            dp_size: 1,
            signals: Signals {
                events,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        }
    }

    /// Match the gateway's KV series names, descriptions, types and label order.
    #[test]
    fn the_kv_series_read_as_the_worker_crates_own_writes() {
        let store = MemoryStore::new();
        let tables = Arc::new(KvTables::default());
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let objects =
            Arc::new(Objects::new(Arc::clone(&registry)).with_kv_tables(Arc::clone(&tables)));
        let url = "grpc://w:1";
        let row = objects
            .upsert(&store, events_facts(url, "m", true), Registrant::Control)
            .expect("upsert")
            .id();
        let worker = registry.get_by_url(url).expect("registered");
        let rt = worker.runtime_state().expect("runtime");
        rt.init_kv_event_stats(true);
        rt.set_kv_events_unavailable(true);
        rt.record_kv_event_batch(KvBatchDisposition::Applied);
        rt.record_kv_event_resync(ResyncReason::OutOfRange);
        rt.record_kv_event_gap(KvGapOutcome::UnrecoveredKept, 3);
        rt.record_kv_event_stream_error(tonic::Code::Unavailable);

        // Store two distinct blocks and trigger an unrecovered kept gap to degrade the lane.
        let blocks = [
            kv_index::StoredBlock {
                seq_hash: kv_index::SequenceHash(10),
                content_hash: kv_index::ContentHash(100),
            },
            kv_index::StoredBlock {
                seq_hash: kv_index::SequenceHash(11),
                content_hash: kv_index::ContentHash(101),
            },
        ];
        tables.admit_through(
            row,
            0,
            BatchFacts {
                sequence: 1,
                clears: false,
                snapshot: None,
            },
            &mut |lane| {
                let mut map = std::mem::take(lane.map());
                lane.stored(&blocks, None, &mut map).expect("store");
                *lane.map() = map;
            },
        );
        // Gap replay_requested then unrecovered_kept (missed 3) -> degraded = true.
        tables.admit_through(
            row,
            0,
            BatchFacts {
                sequence: 5,
                clears: false,
                snapshot: None,
            },
            &mut |_| {},
        );
        tables.admit_through(
            row,
            0,
            BatchFacts {
                sequence: 5,
                clears: false,
                snapshot: None,
            },
            &mut |_| {},
        );

        let metrics = Metrics::new();
        metrics.worker_kv(Arc::clone(&objects));
        let rendered = scrape(&metrics);

        let recorder = PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, || {
            describe_series();
            WorkerSeries::init_kv_event_series(url);
            WorkerSeries::set_kv_events_unavailable(url, true);
            WorkerSeries::record_kv_event_batch(url, "applied");
            WorkerSeries::record_kv_event_resync(url, "out_of_range");
            WorkerSeries::record_kv_event_gap(url, "unrecovered_kept", 3);
            WorkerSeries::record_kv_event_stream_error(url, "unavailable");
            WorkerSeries::set_kv_event_degraded_ranks(url, 1);
            WorkerSeries::set_kv_index_blocks(url, 2);
            WorkerSeries::set_kv_index_size("m", 2, 2);
        });
        let of = |text: &str| {
            let mut lines: Vec<String> = text
                .lines()
                .filter(|line| {
                    KV_FAMILIES.iter().any(|name| {
                        line.contains(&format!("{name} ")) || line.contains(&format!("{name}{{"))
                    })
                })
                .map(str::to_owned)
                .collect();
            lines.sort();
            lines
        };
        assert_eq!(of(&rendered), of(&recorder.handle().render()));

        // Removing the worker drops every KV series on the next scrape.
        let revision = objects.read_row(row).expect("row").revision;
        objects.remove(&store, row, revision).expect("removed");
        let after = scrape(&metrics);
        assert!(kv_samples(&after).is_empty(), "{after}");
    }

    #[test]
    fn a_loads_only_stream_exports_load_only_batches_without_seeding_event_integrity_series() {
        let store = MemoryStore::new();
        let tables = Arc::new(KvTables::default());
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let objects = Arc::new(Objects::new(Arc::clone(&registry)).with_kv_tables(tables));
        let url = "grpc://loads-only:1";
        objects
            .upsert(&store, events_facts(url, "m", false), Registrant::Control)
            .expect("upsert");
        let worker = registry.get_by_url(url).expect("registered");
        let rt = worker.runtime_state().expect("runtime");
        rt.init_kv_event_stats(false);
        rt.record_kv_event_batch(KvBatchDisposition::LoadOnly);
        rt.record_kv_event_batch(KvBatchDisposition::LoadOnly);

        let metrics = Metrics::new();
        metrics.worker_kv(objects);
        assert_eq!(
            kv_samples(&scrape(&metrics)),
            [
                r#"smg_kv_event_batches_total{worker="grpc://loads-only:1",disposition="load_only"} 2"#
            ]
        );
    }

    #[test]
    fn dp_ranks_export_per_rank_index_gauges_and_rank_zero_stream_counters() {
        let store = MemoryStore::new();
        let tables = Arc::new(KvTables::default());
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let objects =
            Arc::new(Objects::new(Arc::clone(&registry)).with_kv_tables(Arc::clone(&tables)));
        let engine = "grpc://dp:1";
        let mut rows = Vec::new();
        for dp_rank in 0..2u16 {
            let mut facts = events_facts(&format!("{engine}@{dp_rank}"), "m", true);
            facts.engine = engine.to_owned();
            facts.dp_rank = dp_rank;
            facts.dp_size = 2;
            rows.push(
                objects
                    .upsert(&store, facts, Registrant::Control)
                    .expect("upsert")
                    .id(),
            );
        }
        let rank0 = registry.get_by_url("grpc://dp:1@0").expect("rank 0");
        let rt0 = rank0.runtime_state().expect("runtime");
        rt0.init_kv_event_stats(true);
        rt0.record_kv_event_gap(KvGapOutcome::UnrecoveredKept, 2);

        // Degrade rank 1's lane and store a block on rank 1 only.
        let block = [kv_index::StoredBlock {
            seq_hash: kv_index::SequenceHash(20),
            content_hash: kv_index::ContentHash(200),
        }];
        for seq in [1, 4, 4] {
            tables.admit_through(
                rows[1],
                1,
                BatchFacts {
                    sequence: seq,
                    clears: false,
                    snapshot: None,
                },
                &mut |lane| {
                    if seq == 1 {
                        let mut map = std::mem::take(lane.map());
                        lane.stored(&block, None, &mut map).expect("store");
                        *lane.map() = map;
                    }
                },
            );
        }

        let metrics = Metrics::new();
        metrics.worker_kv(objects);
        let page = scrape(&metrics);
        let lines = kv_samples(&page);
        assert!(lines.contains(&r#"smg_kv_index_blocks{worker="grpc://dp:1@0"} 0"#));
        assert!(lines.contains(&r#"smg_kv_index_blocks{worker="grpc://dp:1@1"} 1"#));
        assert!(lines.contains(&r#"smg_kv_event_degraded_ranks{worker="grpc://dp:1@0"} 0"#));
        assert!(lines.contains(&r#"smg_kv_event_degraded_ranks{worker="grpc://dp:1@1"} 1"#));
        assert!(lines.contains(
            &r#"smg_kv_event_gaps_total{worker="grpc://dp:1@0",outcome="unrecovered_kept"} 1"#
        ));
        assert!(!lines
            .iter()
            .any(|line| line.starts_with(KV_EVENT_GAPS_TOTAL) && line.contains("grpc://dp:1@1")));
    }
}
