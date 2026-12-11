use std::{sync::Arc, time::Duration};

use metrics_exporter_prometheus::PrometheusBuilder;
use smg_worker::{
    metrics::writers::{describe_series, Metrics as WorkerSeries},
    metrics_labels::{CB_FAILURE, CB_SUCCESS},
    worker::WorkerType,
};

use super::{
    Generations, LoadTotals, MemoryStore, Metrics, ProbeTotals, Scraped, StoreStats,
    MEMBERS_OUTSIDE_LIST, POLICY_FAULTS_HELP, POLICY_FAULTS_TOTAL, POLICY_SHADOW_DECISIONS_HELP,
    POLICY_SHADOW_DECISIONS_TOTAL, REPLICATION_LAG_SECONDS, REPLICATION_OFF,
    REPLICATION_RESTORES_ASKED_TOTAL, REPLICATION_SYNCED, SPEC_APPLY_TOTAL, SPEC_FILE_DIFFERS,
    SPEC_GENERATION, START_TIME_SECONDS, STATE, WORKER_HEALTH_CHECKS_TOTAL,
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
    use std::sync::atomic::Ordering;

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
    let all = counts.busy.iter().chain([
        &counts.faults,
        &counts.pair_sides,
        &counts.texts,
        &counts.gone,
        &counts.dropped_full,
        &counts.dropped_gone,
        &counts.outlasted,
        &counts.unleased,
        &counts.awaited,
        &counts.again[0],
        &counts.again[1],
        &counts.no_member,
    ]);
    for (count, value) in all.zip(1..) {
        count.store(value, Ordering::Relaxed);
    }
    // The two counts kept in parts are read as the sums of their
    // deciders' parts.
    let (first, fourth) = (counts.part(0), counts.part(3));
    first.undialed.store(14, Ordering::Relaxed);
    fourth.undialed.store(17, Ordering::Relaxed);
    first.hashes_cut.store(20, Ordering::Relaxed);
    fourth.hashes_cut.store(22, Ordering::Relaxed);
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
            lag: None,
            synced: state == State::Follower,
            restores: 0,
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

#[test]
fn a_scrape_tells_the_standbys_sync_and_its_lag_from_one_sample() {
    let metrics = Metrics::new();
    let scrape = |state, lag, synced| {
        let rendered = metrics.render(
            || Sample {
                state,
                lag,
                synced,
                restores: 0,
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
    use std::sync::Arc;

    use metrics_exporter_prometheus::PrometheusBuilder;
    use smg_worker::{
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        load::state::{one_rank_load_reqs_only, LoadSnapshot},
        metrics::writers::{describe_series, registered_engine_role, Metrics as WorkerSeries},
        model_card::ModelCard,
        worker::{WorkerLoadResponse, WorkerType},
    };

    use super::super::{
        HeldLoads, Metrics, ENGINE_RUNNING_REQUESTS, ENGINE_WAITING_REQUESTS, WORKERS_OVERLOADED,
    };
    use crate::{
        service::controller::{decision_slots::DecideStats, metrics::LoadTotals, readiness::State},
        store::StoreStats,
    };

    fn worker(url: &str, worker_type: WorkerType) -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(worker_type)
                .model(ModelCard::new("m"))
                .build(),
        )
    }

    fn report(running: i32, waiting: i32) -> WorkerLoadResponse {
        let mut report = one_rank_load_reqs_only(waiting, 0.5, 1.0);
        report.loads[0].num_running_reqs = running;
        report
    }

    fn page(workers: Vec<Arc<dyn Worker>>, loads: Arc<LoadSnapshot>) -> String {
        let metrics = Metrics::new();
        metrics.worker_loads(move || HeldLoads {
            workers: workers.clone(),
            loads: Arc::clone(&loads),
        });
        metrics.render(
            || State::Leader,
            &LoadTotals::default(),
            &DecideStats::default(),
            StoreStats::default,
        )
    }

    /// Two held workers with a report each, one judged overloaded.
    #[test]
    fn the_page_shows_each_workers_running_and_waiting_counts_and_the_overloaded_count() {
        let (calm, busy) = (
            worker("http://w:1", WorkerType::Regular),
            worker("http://w:2", WorkerType::Decode),
        );
        busy.set_overloaded(true);
        let loads = LoadSnapshot::from_loads_for_test(vec![
            ("http://w:1".to_owned(), report(3, 1)),
            ("http://w:2".to_owned(), report(9, 40)),
        ]);
        let rendered = page(vec![calm, busy], loads);
        for line in [
            "smg_engine_running_requests{worker=\"http://w:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 3",
            "smg_engine_waiting_requests{worker=\"http://w:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 1",
            "smg_engine_running_requests{worker=\"http://w:2\",model=\"m\",dp_rank=\"0\",role=\"decode\"} 9",
            "smg_engine_waiting_requests{worker=\"http://w:2\",model=\"m\",dp_rank=\"0\",role=\"decode\"} 40",
            "smg_workers_overloaded{model=\"m\"} 1",
        ] {
            assert!(rendered.contains(&format!("{line}\n")), "{line}\n{rendered}");
        }
    }

    /// A report of a worker that left renders no series, a held worker with
    /// no report renders no load, and a model none of whose workers is
    /// overloaded reads 0.
    #[test]
    fn only_held_workers_render_and_a_worker_with_no_report_renders_no_load() {
        let loads =
            LoadSnapshot::from_loads_for_test(vec![("http://left:1".to_owned(), report(5, 5))]);
        let rendered = page(vec![worker("http://w:1", WorkerType::Regular)], loads);
        assert!(!rendered.contains("http://left:1"), "{rendered}");
        assert!(!rendered.contains(ENGINE_RUNNING_REQUESTS), "{rendered}");
        assert!(!rendered.contains(ENGINE_WAITING_REQUESTS), "{rendered}");
        assert!(
            rendered.contains("smg_workers_overloaded{model=\"m\"} 0\n"),
            "{rendered}"
        );

        let rendered = page(Vec::new(), LoadSnapshot::from_loads_for_test(Vec::new()));
        assert!(!rendered.contains(WORKERS_OVERLOADED), "{rendered}");
    }

    /// The three families read as the worker crate's own writes on a
    /// gateway: name, description, type, labels and their order.
    #[test]
    fn the_load_series_read_as_the_worker_crates_own_writes() {
        let busy = worker("http://w:2", WorkerType::Prefill);
        busy.set_overloaded(true);
        let response = report(9, 40);
        let recorder = PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, || {
            describe_series();
            let role = registered_engine_role(*busy.worker_type());
            WorkerSeries::record_engine_load(busy.as_ref(), "m", role, &response);
            WorkerSeries::set_workers_overloaded("m", 1);
        });
        let loads = LoadSnapshot::from_loads_for_test(vec![("http://w:2".to_owned(), response)]);
        let rendered = page(vec![busy], loads);
        let of = |text: &str| {
            let mut lines: Vec<String> = text
                .lines()
                .filter(|line| {
                    [
                        ENGINE_RUNNING_REQUESTS,
                        ENGINE_WAITING_REQUESTS,
                        WORKERS_OVERLOADED,
                    ]
                    .iter()
                    .any(|name| {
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
            9,
            "three descriptions, three types and three series: {own:?}"
        );
        assert_eq!(of(&rendered), own);
    }
}
