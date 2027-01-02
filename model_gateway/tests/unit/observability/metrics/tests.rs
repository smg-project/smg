use std::{
    net::TcpListener,
    pin::pin,
    sync::atomic::{AtomicU8, Ordering},
    task::Poll,
};

use metrics_exporter_prometheus::PrometheusBuilder;
use smg_grand_central::{
    document::{AppliedSpec, DecodePick, PolicySpec, ShadowSpec},
    engine::{Candidate, Decision, Members, RequestFacts, Scorer, TieBand, POLICY_FAULTS_HELP},
    stages::{Lifecycle, StageRegistry},
    tracking::{EventSet, Lease},
};
use smg_worker::{
    identity::basic::Worker,
    metrics::writers::{Metrics as WorkerMetrics, WorkerHandles},
    registry::{event::WorkerEvent, WorkerId as ObjectId},
    test_support::{gone, held, ready_worker},
};
use tokio::sync::broadcast::Receiver;

use super::{
    test_support::{
        assert_metric, fault_kinds, render_with_recorder, shadow_kinds, shadowing_spec, side_kinds,
        sorted_series,
    },
    *,
};
use crate::{
    config::types::RouterConfig,
    policies::PolicyRegistry,
    routers::common::{
        placement::{
            decode_again, select_pair, select_single,
            tests::{engine_on, engine_registry, one_pair, pairs_of, MODEL},
            PlacementInputs, Stated,
        },
        snapshot::{RoutingPool, WorkerRegistry},
    },
};

#[test]
fn tokenizer_activity_registers_both_layers_on_scrape() {
    let rendered = render_with_recorder(|| {
        init_metrics();
        record_tokenizer_cache_activity();
    });
    for layer in ["l0", "l1"] {
        for name in [
            "smg_tokenizer_cache_lookups_total",
            "smg_tokenizer_cache_evictions_total",
            "smg_tokenizer_cache_reused_bytes_total",
        ] {
            assert!(rendered
                .lines()
                .any(|line| line.starts_with(&format!("{name}{{"))
                    && line.contains(&format!("layer=\"{layer}\""))));
        }
    }
}

#[test]
fn encode_path_activity_registers_every_path_and_reason_on_scrape() {
    let rendered = render_with_recorder(|| {
        init_metrics();
        record_tokenizer_encode_activity();
    });
    for path in ["v1", "native", "tokenizers"] {
        assert!(
            rendered.lines().any(|line| {
                line.starts_with("smg_tokenizer_encode_path_loads_total{")
                    && line.contains(&format!("path=\"{path}\""))
            }),
            "missing path {path}: {rendered}"
        );
    }
    assert!(
        rendered.lines().any(|line| {
            line.starts_with("smg_tokenizer_encode_fallbacks_total{")
                && line.contains("reason=\"piece_declined\"")
        }),
        "missing reason piece_declined: {rendered}"
    );
}

struct Shadowing {
    workers: WorkerRegistry,
    policies: PolicyRegistry,
    engine: &'static InProcess,
}

impl Shadowing {
    fn new() -> Self {
        let workers = WorkerRegistry::new();
        let worker = ready_worker("http://h:1", "m");
        workers.register(worker).expect("the worker registers");
        let policies = engine_registry();
        policies.set_engine(Box::leak(Box::new(InProcess::new(shadowing_spec()))));
        let engine = policies.engine().expect("the engine that was set");
        Self {
            workers,
            policies,
            engine,
        }
    }

    fn place(&self, requests: usize) {
        for _ in 0..requests {
            let (inputs, pool) = (PlacementInputs::default(), RoutingPool::HttpRegular);
            let placed = select_single(
                &self.workers,
                &self.policies,
                "m",
                pool,
                None,
                inputs,
                Stated::nothing,
            );
            assert!(placed.is_ok(), "the one worker is selectable");
        }
    }
}

#[test]
fn the_engines_shadow_counts_are_published_from_zero_and_added_by_their_growth() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        init_metrics();
        let published = ShadowsPublished::default();
        let scraped = |shadowing: &Shadowing| {
            record_policy_shadow_activity(shadowing.engine, &published);
            shadow_kinds(&handle.render())
        };
        let agreed = |count| [Some(count), Some(0), Some(0), Some(0)];
        assert!(!handle
            .render()
            .contains("smg_policy_compare_decisions_total"));

        let first = Shadowing::new();
        assert_eq!(scraped(&first), agreed(0));
        let rendered = handle.render();
        let help =
            "# HELP smg_policy_compare_decisions_total Compare profiles' decisions beside the";
        assert!(rendered.contains(help));
        let series = |line: &&str| line.starts_with("smg_policy_compare_decisions_total{");
        assert_eq!(rendered.lines().filter(series).count(), 4, "{rendered}");
        first.place(3);
        assert_eq!(scraped(&first), agreed(3));
        assert_eq!(scraped(&first), agreed(3));
        first.place(2);
        assert_eq!(scraped(&first), agreed(5));

        let second = Shadowing::new();
        second.place(2);
        assert_eq!(scraped(&second), agreed(7));
        assert_eq!(scraped(&second), agreed(7));
    });
}

#[test]
fn a_pair_bindings_shadow_counts_are_published_by_side() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        init_metrics();
        let pairs = PolicySpec::pair_presets("round_robin", "round_robin");
        let mut document = pairs.expect("the presets of a pair");
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        let sides = ["prefill", "decode"].map(|side| {
            let twin = document.profiles[side].clone();
            let next = format!("{side}-next");
            document.profiles.insert(next.clone(), twin);
            (side.to_owned(), next)
        });
        document.bindings[0].compare = Some(ShadowSpec::Sides(sides.into()));
        let config = RouterConfig::default();
        let spec = config.hosted_policy(&document, &StageRegistry::builtin());
        let registry = one_pair();
        let policies = engine_registry();
        engine_on(&policies, spec.expect("the gateway loads a pair's shadows"));
        let engine = policies.engine().expect("the engine that was set");

        let published = ShadowsPublished::default();
        let scraped = || {
            record_policy_shadow_activity(engine, &published);
            let rendered = handle.render();
            ["single", "prefill", "decode", "decode-again"]
                .map(|side| side_kinds(&rendered, 0, side))
        };
        let agreed = |count| [Some(count), Some(0), Some(0), Some(0)];
        assert_eq!(scraped(), [[None; 4], agreed(0), agreed(0), agreed(0)]);

        let pairs = || pairs_of(&registry, &policies);
        let pair = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs(),
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        );
        let pair = pair.expect("the engine places the pair");
        assert_eq!(scraped(), [[None; 4], agreed(1), agreed(1), agreed(0)]);

        drop(pair.prefill.guard(None));
        let ahead = pair.decode.ahead(None);
        let (moved, guard) = decode_again(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            PlacementInputs::default(),
            &pair.decode,
            ahead,
            false,
        );
        assert!(moved.is_none(), "the one decode stands");
        assert_eq!(scraped(), [[None; 4], agreed(1), agreed(1), agreed(1)]);
        drop(pair.decode.sent(guard));
    });
}

const FAULTY: &str = "of-the-case";

const NOWHERE: u8 = 0;
const AT_ITS_SCORE: u8 = 1;
const AT_AN_ISSUE: u8 = 2;

#[derive(Debug)]
struct PanicsAt(Arc<AtomicU8>);

impl Lifecycle for PanicsAt {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, _: &Lease, _: &Decision) {
        let at = self.0.load(Ordering::Relaxed);
        assert_ne!(at, AT_AN_ISSUE, "the case's panic at an issue");
    }
}

impl Scorer for PanicsAt {
    fn name(&self) -> &'static str {
        FAULTY
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        let at = self.0.load(Ordering::Relaxed);
        assert_ne!(at, AT_ITS_SCORE, "the case's panic at a score");
        out.fill(1.0);
        TieBand::NORMALIZED
    }
}

struct PanicsAtItsEvents;

impl Members for PanicsAtItsEvents {
    fn events(&self) -> Receiver<WorkerEvent> {
        panic!("the case's panic in the host's own code")
    }

    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
        Vec::new()
    }
}

struct Faulty {
    workers: WorkerRegistry,
    policies: PolicyRegistry,
    engine: &'static InProcess,
    at: Arc<AtomicU8>,
}

impl Faulty {
    fn new() -> Self {
        let workers = WorkerRegistry::new();
        for url in ["http://h:1", "http://h:2"] {
            let worker = ready_worker(url, "m");
            workers.register(worker).expect("the worker registers");
        }
        let at = Arc::new(AtomicU8::new(NOWHERE));
        let asked = Arc::clone(&at);
        let mut stages = StageRegistry::builtin();
        stages
            .scorer(FAULTY, move || Box::new(PanicsAt(Arc::clone(&asked))))
            .expect("a free name");
        let mut document = PolicySpec::preset("round_robin").expect("a stock preset");
        for profile in document.profiles.values_mut() {
            profile.score = vec![FAULTY.into()];
            profile.pick = "best".into();
        }
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let spec = spec.expect("the stages hold the scorer");
        let policies = engine_registry();
        policies.set_engine(Box::leak(Box::new(InProcess::new(spec))));
        let engine = policies.engine().expect("the engine that was set");
        engine.set_registry(Arc::new(PanicsAtItsEvents));
        Self {
            workers,
            policies,
            engine,
            at,
        }
    }

    fn places(&self) -> bool {
        let (inputs, pool) = (PlacementInputs::default(), RoutingPool::HttpRegular);
        let placed = select_single(
            &self.workers,
            &self.policies,
            "m",
            pool,
            None,
            inputs,
            Stated::nothing,
        );
        placed.is_ok()
    }

    fn runs_one_upkeep(&self) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("a runtime");
        runtime.block_on(async {
            let mut task = pin!(self.engine.run());
            assert!(matches!(futures::poll!(task.as_mut()), Poll::Pending));
        });
    }
}

#[test]
fn the_engines_fault_counts_are_published_from_zero_each_under_its_kind() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        init_metrics();
        let faulty = Faulty::new();
        let scraped = || {
            record_policy_fault_activity(faulty.engine);
            fault_kinds(&handle.render())
        };
        assert!(!handle.render().contains("smg_policy_faults_total"));

        assert_eq!(scraped(), [Some(0); 3]);
        let rendered = handle.render();
        let help = format!("# HELP smg_policy_faults_total {POLICY_FAULTS_HELP}\n");
        assert!(rendered.contains(&help), "{rendered}");
        let series = |line: &&str| line.starts_with("smg_policy_faults_total{");
        assert_eq!(rendered.lines().filter(series).count(), 3, "{rendered}");

        faulty.at.store(AT_ITS_SCORE, Ordering::Relaxed);
        assert!(!faulty.places(), "a decision that panicked places nothing");
        assert_eq!(scraped(), [Some(1), Some(0), Some(0)]);

        faulty.at.store(AT_AN_ISSUE, Ordering::Relaxed);
        for _ in 0..2 {
            assert!(faulty.places(), "the request keeps its decision");
        }
        assert_eq!(scraped(), [Some(1), Some(2), Some(0)]);

        faulty.at.store(NOWHERE, Ordering::Relaxed);
        for _ in 0..3 {
            faulty.runs_one_upkeep();
        }
        assert!(faulty.places(), "no panic is left behind");
        assert_eq!(scraped(), [Some(1), Some(2), Some(3)]);
        assert_eq!(scraped(), [Some(1), Some(2), Some(3)]);
    });
}

#[test]
fn tokenizer_activity_exports_monotonic_totals_without_double_counting() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        init_metrics();
        for layer in ["l0", "l1"] {
            for (hits, misses, evictions, reused_bytes) in [(7, 3, 2, 1024), (9, 4, 3, 2048)] {
                let snapshot = CacheActivityStats {
                    layer,
                    hits,
                    misses,
                    evictions,
                    reused_bytes,
                };
                record_tokenizer_cache_activity_snapshot(snapshot);
                record_tokenizer_cache_activity_snapshot(snapshot);
                record_tokenizer_cache_activity_snapshot(CacheActivityStats {
                    hits: 0,
                    misses: 0,
                    evictions: 0,
                    reused_bytes: 0,
                    ..snapshot
                });
                let rendered = handle.render();
                for (name, result, value) in [
                    ("smg_tokenizer_cache_lookups_total", Some("hit"), hits),
                    ("smg_tokenizer_cache_lookups_total", Some("miss"), misses),
                    ("smg_tokenizer_cache_evictions_total", None, evictions),
                    ("smg_tokenizer_cache_reused_bytes_total", None, reused_bytes),
                ] {
                    assert!(rendered.contains(&format!("# TYPE {name} counter")));
                    assert!(
                        rendered.lines().any(|line| {
                            line.starts_with(&format!("{name}{{"))
                                && line.contains(&format!("layer=\"{layer}\""))
                                && result.is_none_or(|r| line.contains(&format!("result=\"{r}\"")))
                                && line.ends_with(&format!(" {value}"))
                        }),
                        "missing {name} for {layer}: {rendered}"
                    );
                }
            }
        }
    });
}

#[test]
fn prefill_worker_removal_releases_its_admission_series() {
    let workers = Arc::new(WorkerSeries::new(DistributionBuilder::new(
        parse_quantiles(DEFAULT_SUMMARY_QUANTILES),
        None,
        None,
        None,
        None,
        None,
    )));
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(&workers),
    );
    metrics::with_local_recorder(&recorder, || {
        Metrics::set_pd_prefill_admission_inflight("http://removed-prefill", 7);
        Metrics::set_pd_prefill_admission_inflight("http://kept-prefill", 3);
        workers.retire("http://removed-prefill", gone("http://removed-prefill"));
        // A release racing the removal must not bring the series back.
        Metrics::set_pd_prefill_admission_inflight("http://removed-prefill", 6);
    });
    let mut rendered = String::new();
    workers.render_into(&mut rendered);
    assert!(
        !rendered.contains("http://removed-prefill"),
        "removed worker still rendered:\n{rendered}"
    );
    assert_metric(
        &rendered,
        "smg_pd_prefill_admission_inflight",
        &[r#"worker="http://kept-prefill""#],
        "3",
    );
}

#[test]
fn cache_tree_setters_emit_per_model_gauges() {
    let rendered = render_with_recorder(|| {
        Metrics::set_cache_tree_chars("m", 120);
        Metrics::set_cache_tree_tokens("m", 64);
        Metrics::set_cache_tree_tenants("m", "string", 3);
        Metrics::set_cache_tree_tenants("m", "token", 2);
    });

    assert_metric(&rendered, "smg_cache_tree_chars", &["model=\"m\""], "120");
    assert_metric(&rendered, "smg_cache_tree_tokens", &["model=\"m\""], "64");
    // Series order within the family is exporter-defined, so each line is matched independently.
    for (tree, value) in [("string", "3"), ("token", "2")] {
        let label = format!("tree=\"{tree}\"");
        assert!(
            rendered.lines().any(|l| {
                l.starts_with("smg_cache_tree_tenants{")
                    && l.contains("model=\"m\"")
                    && l.contains(&label)
                    && l.ends_with(&format!(" {value}"))
            }),
            "smg_cache_tree_tenants {tree} series missing; rendered:\n{rendered}"
        );
    }
}

/// The buckets are registered as `start_prometheus` registers them; without them the recorder
/// falls back to a summary.
#[test]
fn cache_aware_decision_metrics_render_counter_and_bucketed_histogram() {
    let recorder = PrometheusBuilder::new()
        .set_buckets_for_metric(
            Matcher::Full(String::from("smg_cache_aware_match_ratio")),
            CACHE_AWARE_MATCH_RATIO_BUCKETS,
        )
        .expect("bucket override")
        .build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        Metrics::record_worker_cache_aware_policy_branch("cache-aware-default", "tree_match");
        Metrics::record_worker_cache_aware_policy_branch("cache-aware-default", "tree_match");
        Metrics::record_worker_cache_aware_policy_branch("cache-aware-default", "spill");
        Metrics::record_cache_aware_match_ratio("cache-aware-default", 0.0);
        Metrics::record_cache_aware_match_ratio("cache-aware-default", 0.75);
    });
    let rendered = handle.render();

    for (branch, value) in [("tree_match", "2"), ("spill", "1")] {
        let series = format!(
            "smg_cache_aware_policy_branch_total{{selection=\"cache-aware-default\",branch=\"{branch}\"}} {value}"
        );
        assert!(
            rendered.lines().any(|l| l == series),
            "{series} missing; rendered:\n{rendered}"
        );
    }
    for (le, count) in [
        ("0", "1"),
        ("0.7", "1"),
        ("0.8", "2"),
        ("1", "2"),
        ("+Inf", "2"),
    ] {
        let series = format!(
            "smg_cache_aware_match_ratio_bucket{{selection=\"cache-aware-default\",le=\"{le}\"}} {count}"
        );
        assert!(
            rendered.lines().any(|l| l == series),
            "{series} missing; rendered:\n{rendered}"
        );
    }
    assert!(
        rendered
            .lines()
            .any(|l| l == "smg_cache_aware_match_ratio_count{selection=\"cache-aware-default\"} 2"),
        "histogram count missing; rendered:\n{rendered}"
    );
    assert!(
        !rendered.contains("smg_cache_aware_match_ratio{quantile="),
        "match ratio rendered as a summary; rendered:\n{rendered}"
    );
}

/// A selection label at a second address keeps a kept handle of its own in each
/// address-keyed map, and both handles count into the one series. Run it with
/// `cargo test -p smg --lib a_selection_label_at_two_addresses`.
#[test]
fn a_selection_label_at_two_addresses_counts_into_one_series() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let copy: &'static str = String::from("cache_aware").leak();
    let kept = metrics::with_local_recorder(&recorder, || {
        handles::force_on_this_thread(Some(true));
        for selection in ["cache_aware", copy] {
            Metrics::record_worker_cache_aware_policy_branch(selection, "spill");
            Metrics::record_cache_aware_match_ratio(selection, 0.5);
            Metrics::record_selection_decision(PickClass {
                selection,
                outcome: "miss",
            });
        }
        [
            handles::CACHE_AWARE_BRANCHES.with_borrow(HashMap::len),
            handles::CACHE_AWARE_MATCH_RATIO.with_borrow(HashMap::len),
            handles::SELECTION_DECISIONS.with_borrow(HashMap::len),
        ]
    });
    handles::reset();
    assert_eq!(kept, [2, 2, 2], "a kept handle for each address");
    let rendered = handle.render();
    for series in [
        "smg_cache_aware_policy_branch_total{selection=\"cache_aware\",branch=\"spill\"} 2",
        "smg_cache_aware_match_ratio_count{selection=\"cache_aware\"} 2",
        "smg_selection_decisions_total{selection=\"cache_aware\",outcome=\"miss\"} 2",
    ] {
        assert!(
            rendered.lines().any(|l| l == series),
            "{series} missing; rendered:\n{rendered}"
        );
    }
}

#[test]
fn first_token_and_per_output_token_families_render_on_their_own_edges() {
    let mut builder = PrometheusBuilder::new();
    for (matcher, buckets) in histogram_bucket_overrides(None) {
        builder = builder
            .set_buckets_for_metric(matcher, &buckets)
            .expect("bucket override");
    }
    let recorder = builder.build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: None,
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: metrics_labels::BACKEND_REGULAR,
            model_id: "m1",
            endpoint: metrics_labels::ENDPOINT_CHAT,
            ttft: Some(Duration::from_millis(120)),
            dispatch_wait: None,
            dispatch_wait_after_body: None,
            generation_duration: Duration::from_millis(156),
            input_tokens: Some(10),
            cached_tokens: None,
            output_tokens: 3,
            selection: None,
        });
    });
    let rendered = handle.render();

    let labels = "router_type=\"grpc\",backend_type=\"regular\",model=\"m1\",endpoint=\"chat\"";
    for (family, le, count) in [
        (REQUEST_TIME_PER_OUTPUT_TOKEN_SECONDS, "0.015", "0"),
        (REQUEST_TIME_PER_OUTPUT_TOKEN_SECONDS, "0.02", "1"),
        (TIME_TO_FIRST_TOKEN_SECONDS, "0.1", "0"),
        (TIME_TO_FIRST_TOKEN_SECONDS, "0.15", "1"),
        ("smg_router_tpot_seconds", "0.01", "0"),
        ("smg_router_tpot_seconds", "0.025", "1"),
        ("smg_router_ttft_seconds", "0.1", "0"),
        ("smg_router_ttft_seconds", "0.25", "1"),
    ] {
        let series = format!("{family}_bucket{{{labels},le=\"{le}\"}} {count}");
        assert!(
            rendered.lines().any(|l| l == series),
            "{series} missing; rendered:\n{rendered}"
        );
    }
    for (family, le) in [
        ("smg_router_tpot_seconds", "0.015"),
        ("smg_router_ttft_seconds", "0.15"),
    ] {
        let edge = format!("{family}_bucket{{{labels},le=\"{le}\"}}");
        assert!(
            !rendered.contains(&edge),
            "{edge} is not a request-duration edge; rendered:\n{rendered}"
        );
    }
    for family in [
        TIME_TO_FIRST_TOKEN_SECONDS,
        REQUEST_TIME_PER_OUTPUT_TOKEN_SECONDS,
    ] {
        let count = format!("{family}_count{{{labels}}} 1");
        assert!(
            rendered.lines().any(|l| l == count),
            "{count} missing; rendered:\n{rendered}"
        );
        let summary = format!("{family}{{");
        assert!(
            !rendered.contains(&summary),
            "{family} rendered as a summary; rendered:\n{rendered}"
        );
    }
}

#[test]
fn a_streamed_answer_files_its_first_token_under_its_picks_class() {
    let mut builder = PrometheusBuilder::new();
    for (matcher, buckets) in histogram_bucket_overrides(None) {
        builder = builder
            .set_buckets_for_metric(matcher, &buckets)
            .expect("bucket override");
    }
    let recorder = builder.build_recorder();
    let handle = recorder.handle();
    let class = PickClass {
        selection: "cache-aware-default",
        outcome: "deepest_holder",
    };
    let answer = |ttft: Option<Duration>, selection| StreamingMetricsParams {
        request_id: None,
        router_type: metrics_labels::ROUTER_GRPC,
        backend_type: metrics_labels::BACKEND_REGULAR,
        model_id: "m1",
        endpoint: metrics_labels::ENDPOINT_CHAT,
        ttft,
        dispatch_wait: None,
        dispatch_wait_after_body: None,
        generation_duration: Duration::from_millis(156),
        input_tokens: Some(10),
        cached_tokens: None,
        output_tokens: 3,
        selection,
    };
    metrics::with_local_recorder(&recorder, || {
        Metrics::record_streaming_metrics(answer(Some(Duration::from_millis(120)), Some(class)));
        Metrics::record_streaming_metrics(answer(None, Some(class)));
        Metrics::record_streaming_metrics(answer(Some(Duration::from_millis(120)), None));
    });
    let rendered = handle.render();
    let labels = "model=\"m1\",selection=\"cache-aware-default\",outcome=\"deepest_holder\"";
    for series in [
        format!("{SELECTION_TIME_TO_FIRST_TOKEN_SECONDS}_bucket{{{labels},le=\"0.1\"}} 0"),
        format!("{SELECTION_TIME_TO_FIRST_TOKEN_SECONDS}_bucket{{{labels},le=\"0.15\"}} 1"),
        format!("{SELECTION_TIME_TO_FIRST_TOKEN_SECONDS}_count{{{labels}}} 1"),
    ] {
        assert!(
            rendered.lines().any(|l| l == series),
            "{series} missing; rendered:\n{rendered}"
        );
    }
    let filed = rendered
        .lines()
        .filter(|l| l.starts_with(&format!("{SELECTION_TIME_TO_FIRST_TOKEN_SECONDS}_count")))
        .count();
    assert_eq!(filed, 1, "{rendered}");
}

#[test]
fn the_dispatch_wait_renders_on_the_request_duration_edges() {
    let mut builder = PrometheusBuilder::new();
    for (matcher, buckets) in histogram_bucket_overrides(None) {
        builder = builder
            .set_buckets_for_metric(matcher, &buckets)
            .expect("bucket override");
    }
    let recorder = builder.build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: None,
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: metrics_labels::BACKEND_REGULAR,
            model_id: "m1",
            endpoint: metrics_labels::ENDPOINT_CHAT,
            ttft: Some(Duration::from_millis(120)),
            dispatch_wait: Some(Duration::from_millis(7)),
            dispatch_wait_after_body: None,
            generation_duration: Duration::from_millis(156),
            input_tokens: Some(10),
            cached_tokens: None,
            output_tokens: 3,
            selection: None,
        });
    });
    let rendered = handle.render();

    let labels = "router_type=\"grpc\",backend_type=\"regular\",model=\"m1\",endpoint=\"chat\"";
    for series in [
        format!("{DISPATCH_WAIT_SECONDS}_bucket{{{labels},le=\"0.005\"}} 0"),
        format!("{DISPATCH_WAIT_SECONDS}_bucket{{{labels},le=\"0.01\"}} 1"),
        format!("{DISPATCH_WAIT_SECONDS}_count{{{labels}}} 1"),
        format!("smg_router_ttft_seconds_count{{{labels}}} 1"),
    ] {
        assert!(
            rendered.lines().any(|l| l == series),
            "{series} missing; rendered:\n{rendered}"
        );
    }
    let summary = format!("{DISPATCH_WAIT_SECONDS}{{");
    assert!(
        !rendered.contains(&summary),
        "{DISPATCH_WAIT_SECONDS} rendered as a summary; rendered:\n{rendered}"
    );
}

#[test]
fn the_dispatch_wait_after_body_renders_on_the_dispatch_wait_edges() {
    let mut builder = PrometheusBuilder::new();
    for (matcher, buckets) in histogram_bucket_overrides(None) {
        builder = builder
            .set_buckets_for_metric(matcher, &buckets)
            .expect("bucket override");
    }
    let recorder = builder.build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: None,
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: metrics_labels::BACKEND_REGULAR,
            model_id: "m1",
            endpoint: metrics_labels::ENDPOINT_CHAT,
            ttft: Some(Duration::from_millis(120)),
            dispatch_wait: Some(Duration::from_millis(7)),
            dispatch_wait_after_body: Some(Duration::from_millis(6)),
            generation_duration: Duration::from_millis(156),
            input_tokens: Some(10),
            cached_tokens: None,
            output_tokens: 3,
            selection: None,
        });
    });
    let rendered = handle.render();

    let labels = "router_type=\"grpc\",backend_type=\"regular\",model=\"m1\",endpoint=\"chat\"";
    for (family, sum) in [
        (DISPATCH_WAIT_SECONDS, "0.007"),
        (DISPATCH_WAIT_AFTER_BODY_SECONDS, "0.006"),
    ] {
        for series in [
            format!("{family}_bucket{{{labels},le=\"0.005\"}} 0"),
            format!("{family}_bucket{{{labels},le=\"0.01\"}} 1"),
            format!("{family}_count{{{labels}}} 1"),
            format!("{family}_sum{{{labels}}} {sum}"),
        ] {
            assert!(
                rendered.lines().any(|l| l == series),
                "{series} missing; rendered:\n{rendered}"
            );
        }
        let summary = format!("{family}{{");
        assert!(
            !rendered.contains(&summary),
            "{family} rendered as a summary; rendered:\n{rendered}"
        );
    }

    let after_body = Matcher::Full(String::from(DISPATCH_WAIT_AFTER_BODY_SECONDS));
    let dispatch_wait = Matcher::Full(String::from(DISPATCH_WAIT_SECONDS));
    let defaults = histogram_bucket_overrides(None);
    assert_eq!(defaults[&after_body], defaults[&dispatch_wait]);
    let custom = vec![0.5, 1.0];
    let overridden = histogram_bucket_overrides(Some(custom.clone()));
    assert_eq!(overridden[&after_body], custom);
}

#[test]
fn duration_bucket_override_leaves_the_token_timing_families_alone() {
    let custom = vec![0.5, 1.0];
    let overridden = histogram_bucket_overrides(Some(custom.clone()));
    for suffix in ["duration_seconds", "ttft_seconds", "tpot_seconds"] {
        assert_eq!(
            overridden[&Matcher::Suffix(String::from(suffix))],
            custom,
            "{suffix}"
        );
    }
    // The dispatch wait ends in `_wait_seconds`: it is matched by its full
    // name and follows the same list.
    let dispatch_wait = Matcher::Full(String::from(DISPATCH_WAIT_SECONDS));
    assert_eq!(overridden[&dispatch_wait], custom);
    let defaults = histogram_bucket_overrides(None);
    let duration = &defaults[&Matcher::Suffix(String::from("duration_seconds"))];
    assert_eq!(&defaults[&dispatch_wait], duration);
    assert_eq!(duration.len(), 29);
    assert_eq!(duration.first(), Some(&0.001));
    assert_eq!(duration.last(), Some(&7200.0));
    assert_eq!(
        &defaults[&Matcher::Suffix(String::from("ttft_seconds"))],
        duration
    );
    assert_eq!(
        &defaults[&Matcher::Suffix(String::from("tpot_seconds"))],
        duration
    );
    for (family, edges) in [
        (TIME_TO_FIRST_TOKEN_SECONDS, TIME_TO_FIRST_TOKEN_BUCKETS),
        (
            "smg_mirror_first_token_seconds",
            TIME_TO_FIRST_TOKEN_BUCKETS,
        ),
        (
            REQUEST_TIME_PER_OUTPUT_TOKEN_SECONDS,
            REQUEST_TIME_PER_OUTPUT_TOKEN_BUCKETS,
        ),
    ] {
        let matcher = Matcher::Full(String::from(family));
        assert_eq!(defaults[&matcher], edges, "{family}");
        assert_eq!(overridden[&matcher], edges, "{family} under the override");
        assert!(
            edges[0] > 0.0 && edges.windows(2).all(|w| w[0] < w[1]),
            "{family}: edges ascend strictly from above zero"
        );
    }
    let within =
        |edges: &[f64], lo: f64, hi: f64| edges.iter().filter(|e| (lo..=hi).contains(*e)).count();
    assert_eq!(within(duration, 0.005, 0.05), 4);
    assert_eq!(
        within(REQUEST_TIME_PER_OUTPUT_TOKEN_BUCKETS, 0.005, 0.05),
        7
    );
    assert_eq!(within(duration, 0.05, 0.5), 4);
    assert_eq!(within(TIME_TO_FIRST_TOKEN_BUCKETS, 0.05, 0.5), 7);
}

#[test]
fn test_prometheus_config_default() {
    let config = PrometheusConfig::default();
    assert_eq!(config.port, 29000);
    assert_eq!(config.host, "0.0.0.0");
}

#[test]
fn test_prometheus_config_custom() {
    let config = PrometheusConfig {
        port: 8080,
        host: "127.0.0.1".to_string(),
        duration_buckets: None,
    };
    assert_eq!(config.port, 8080);
    assert_eq!(config.host, "127.0.0.1");
}

#[test]
fn test_prometheus_config_clone() {
    let config = PrometheusConfig {
        port: 9090,
        host: "192.168.1.1".to_string(),
        duration_buckets: None,
    };
    let cloned = config.clone();
    assert_eq!(cloned.port, config.port);
    assert_eq!(cloned.host, config.host);
}

#[test]
fn test_valid_ipv4_parsing() {
    let test_cases = vec!["127.0.0.1", "192.168.1.1", "0.0.0.0"];

    for ip_str in test_cases {
        let config = PrometheusConfig {
            port: 29000,
            host: ip_str.to_string(),
            duration_buckets: None,
        };

        let ip_addr: IpAddr = config.host.parse().unwrap();
        assert!(matches!(ip_addr, IpAddr::V4(_)));
    }
}

#[test]
fn test_valid_ipv6_parsing() {
    let test_cases = vec!["::1", "2001:db8::1", "::"];

    for ip_str in test_cases {
        let config = PrometheusConfig {
            port: 29000,
            host: ip_str.to_string(),
            duration_buckets: None,
        };

        let ip_addr: IpAddr = config.host.parse().unwrap();
        assert!(matches!(ip_addr, IpAddr::V6(_)));
    }
}

#[test]
fn test_invalid_ip_parsing() {
    let test_cases = vec!["invalid", "256.256.256.256", "hostname"];

    for ip_str in test_cases {
        let config = PrometheusConfig {
            port: 29000,
            host: ip_str.to_string(),
            duration_buckets: None,
        };

        let ip_addr: IpAddr = config
            .host
            .parse()
            .unwrap_or(IpAddr::V4(Ipv4Addr::new(0, 0, 0, 0)));

        assert_eq!(ip_addr, IpAddr::V4(Ipv4Addr::new(0, 0, 0, 0)));
    }
}

#[test]
fn test_socket_addr_creation() {
    let test_cases = vec![("127.0.0.1", 8080), ("0.0.0.0", 29000), ("::1", 9090)];

    for (host, port) in test_cases {
        let config = PrometheusConfig {
            port,
            host: host.to_string(),
            duration_buckets: None,
        };

        let ip_addr: IpAddr = config.host.parse().unwrap();
        let socket_addr = SocketAddr::new(ip_addr, config.port);

        assert_eq!(socket_addr.port(), port);
        assert_eq!(socket_addr.ip().to_string(), host);
    }
}

#[test]
fn test_socket_addr_with_different_ports() {
    let ports = vec![0, 80, 8080, 65535];

    for port in ports {
        let config = PrometheusConfig {
            port,
            host: "127.0.0.1".to_string(),
            duration_buckets: None,
        };

        let ip_addr: IpAddr = config.host.parse().unwrap();
        let socket_addr = SocketAddr::new(ip_addr, config.port);

        assert_eq!(socket_addr.port(), port);
    }
}

#[test]
fn test_duration_bucket_coverage() {
    let test_cases: [(f64, &str); 7] = [
        (0.0005, "sub-millisecond"),
        (0.005, "5ms"),
        (0.05, "50ms"),
        (1.0, "1s"),
        (10.0, "10s"),
        (60.0, "1m"),
        (240.0, "4m"),
    ];

    let buckets: [f64; 20] = [
        0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 30.0, 45.0,
        60.0, 90.0, 120.0, 180.0, 240.0,
    ];

    for (duration, label) in test_cases {
        let bucket_found = buckets
            .iter()
            .any(|&b| (b - duration).abs() < 0.0001 || b > duration);
        assert!(bucket_found, "No bucket found for {duration} ({label})");
    }
}

#[test]
fn test_duration_suffix_matcher() {
    let matcher = Matcher::Suffix(String::from("duration_seconds"));

    let _matching_metrics = [
        "request_duration_seconds",
        "response_duration_seconds",
        "smg_request_duration_seconds",
    ];

    let _non_matching_metrics = ["duration_total", "duration_seconds_total", "other_metric"];

    match matcher {
        Matcher::Suffix(suffix) => assert_eq!(suffix, "duration_seconds"),
        _ => panic!("Expected Suffix matcher"),
    }
}

#[test]
fn test_prometheus_builder_configuration() {
    let _config = PrometheusConfig::default();

    let duration_matcher = Matcher::Suffix(String::from("duration_seconds"));
    let duration_bucket = [
        0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 30.0, 45.0,
        60.0, 90.0, 120.0, 180.0, 240.0,
    ];

    assert_eq!(duration_bucket.len(), 20);

    match duration_matcher {
        Matcher::Suffix(s) => assert_eq!(s, "duration_seconds"),
        _ => panic!("Expected Suffix matcher"),
    }
}

#[test]
fn test_upkeep_timeout_duration() {
    let timeout = Duration::from_secs(5 * 60);
    assert_eq!(timeout.as_secs(), 300);
}

#[test]
fn test_custom_buckets_for_different_metrics() {
    let request_buckets = [0.001, 0.01, 0.1, 1.0, 10.0];
    let generate_buckets = [0.1, 0.5, 1.0, 5.0, 30.0, 60.0];

    assert_eq!(request_buckets.len(), 5);
    assert_eq!(generate_buckets.len(), 6);

    for i in 1..request_buckets.len() {
        assert!(request_buckets[i] > request_buckets[i - 1]);
    }

    for i in 1..generate_buckets.len() {
        assert!(generate_buckets[i] > generate_buckets[i - 1]);
    }
}

#[test]
fn test_port_already_in_use() {
    let port = 29123;

    if let Ok(_listener) = TcpListener::bind(("127.0.0.1", port)) {
        let config = PrometheusConfig {
            port,
            host: "127.0.0.1".to_string(),
            duration_buckets: None,
        };

        assert_eq!(config.port, port);
    }
}

#[test]
fn test_metrics_endpoint_accessibility() {
    let config = PrometheusConfig {
        port: 29000,
        host: "127.0.0.1".to_string(),
        duration_buckets: None,
    };

    let ip_addr: IpAddr = config.host.parse().unwrap();
    let socket_addr = SocketAddr::new(ip_addr, config.port);

    assert_eq!(socket_addr.to_string(), "127.0.0.1:29000");
}

#[test]
fn test_bool_to_static_str() {
    assert_eq!(bool_to_static_str(true), "true");
    assert_eq!(bool_to_static_str(false), "false");
}

#[test]
fn test_status_code_to_static_str() {
    assert_eq!(status_code_to_static_str(200), Some("200"));
    assert_eq!(status_code_to_static_str(404), Some("404"));
    assert_eq!(status_code_to_static_str(500), Some("500"));

    assert_eq!(status_code_to_static_str(418), None);
    assert_eq!(status_code_to_static_str(999), None);
}

#[test]
fn test_status_code_to_cow() {
    let cow_200 = status_code_to_cow(200);
    assert!(matches!(cow_200, Cow::Borrowed(_)));
    assert_eq!(cow_200, "200");

    let cow_418 = status_code_to_cow(418);
    assert!(matches!(cow_418, Cow::Owned(_)));
    assert_eq!(cow_418, "418");
}

#[test]
fn test_method_to_static_str() {
    assert_eq!(method_to_static_str("GET"), "GET");
    assert_eq!(method_to_static_str("POST"), "POST");
    assert_eq!(method_to_static_str("UNKNOWN"), "OTHER");
}

fn with_test_recorder<T>(f: impl FnOnce() -> T) -> (String, T) {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let result = metrics::with_local_recorder(&recorder, f);
    (handle.render(), result)
}

#[test]
fn test_record_pd_prefill_duration_emits_histogram() {
    let (rendered, ()) = with_test_recorder(|| {
        Metrics::record_pd_prefill_duration(
            metrics_labels::BACKEND_PD,
            "test-model",
            "vllm",
            Duration::from_millis(42),
        );
    });
    assert!(
        rendered.contains("smg_pd_prefill_duration_seconds_count{")
            && rendered.contains(r#"backend_type="pd""#)
            && rendered.contains(r#"model="test-model""#)
            && rendered.contains(r#"runtime="vllm""#),
        "prefill duration histogram not emitted; rendered:\n{rendered}"
    );
}

#[test]
fn test_record_pd_kv_transfer_duration_emits_histogram() {
    let (rendered, ()) = with_test_recorder(|| {
        Metrics::record_pd_kv_transfer_duration(
            metrics_labels::BACKEND_PD,
            "m",
            "vllm",
            Duration::from_millis(7),
        );
    });
    assert!(
        rendered.contains("smg_pd_kv_transfer_duration_seconds_count"),
        "kv transfer histogram not emitted; rendered:\n{rendered}"
    );
}

#[test]
fn test_record_pd_ttft_emits_histogram() {
    let (rendered, ()) = with_test_recorder(|| {
        Metrics::record_pd_ttft(
            metrics_labels::BACKEND_PD,
            "m",
            "sglang",
            Duration::from_millis(123),
        );
    });
    assert!(
        rendered.contains("smg_pd_ttft_seconds_count") && rendered.contains(r#"runtime="sglang""#),
        "pd ttft histogram not emitted; rendered:\n{rendered}"
    );
}

#[test]
fn test_record_pd_decode_ttft_emits_histogram() {
    let (rendered, ()) = with_test_recorder(|| {
        Metrics::record_pd_decode_ttft(
            metrics_labels::BACKEND_PD,
            "m",
            "vllm",
            Duration::from_millis(321),
        );
    });
    assert!(
        rendered.contains("smg_pd_decode_ttft_seconds_count")
            && rendered.contains(r#"runtime="vllm""#),
        "pd decode ttft histogram not emitted; rendered:\n{rendered}"
    );
}

#[test]
fn pd_phase_families_describe_what_they_measure() {
    let (rendered, ()) = with_test_recorder(|| {
        init_metrics();
        let sample = Duration::from_millis(5);
        Metrics::record_pd_prefill_duration(metrics_labels::BACKEND_PD, "m", "vllm", sample);
        Metrics::record_pd_kv_transfer_duration(metrics_labels::BACKEND_PD, "m", "vllm", sample);
        Metrics::record_pd_decode_ttft(metrics_labels::BACKEND_PD, "m", "vllm", sample);
        Metrics::record_pd_ttft(metrics_labels::BACKEND_PD, "m", "vllm", sample);
    });
    let help = |family: &str| -> String {
        rendered
            .lines()
            .find_map(|line| line.strip_prefix(&format!("# HELP {family} ")))
            .unwrap_or_else(|| panic!("no # HELP for {family}; rendered:\n{rendered}"))
            .to_owned()
    };
    let prefill = help("smg_pd_prefill_duration_seconds");
    assert!(
        prefill.contains("prefill dispatch to the end of the prefill response"),
        "{prefill}"
    );
    let relay = help("smg_pd_kv_transfer_duration_seconds");
    assert!(
        relay.contains("relay phase") && relay.contains("not the engines' KV transfer"),
        "{relay}"
    );
    let decode = help("smg_pd_decode_ttft_seconds");
    assert!(
        decode.contains("decode dispatch to the first decode token"),
        "{decode}"
    );
    let total = help("smg_pd_ttft_seconds");
    assert!(
        total.contains("prefill dispatch to the first decode token")
            && total.contains("add up to it"),
        "{total}"
    );
}

#[test]
fn router_stream_families_name_the_attempt_anchor() {
    let (rendered, ()) = with_test_recorder(|| {
        init_metrics();
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: None,
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: metrics_labels::BACKEND_REGULAR,
            model_id: "m",
            endpoint: "chat",
            ttft: Some(Duration::from_millis(5)),
            dispatch_wait: None,
            dispatch_wait_after_body: None,
            generation_duration: Duration::from_millis(9),
            input_tokens: None,
            cached_tokens: None,
            output_tokens: 2,
            selection: None,
        });
    });
    let help = |family: &str| -> String {
        rendered
            .lines()
            .find_map(|line| line.strip_prefix(&format!("# HELP {family} ")))
            .unwrap_or_else(|| panic!("no # HELP for {family}; rendered:\n{rendered}"))
            .to_owned()
    };
    for family in [
        "smg_router_ttft_seconds",
        TIME_TO_FIRST_TOKEN_SECONDS,
        "smg_router_generation_duration_seconds",
    ] {
        let text = help(family);
        assert!(
            text.contains("answering attempt's RPC dispatch"),
            "{family}: {text}"
        );
    }
    for family in [
        "smg_router_ttft_seconds",
        "smg_router_generation_duration_seconds",
    ] {
        let text = help(family);
        assert!(
            text.contains("smg_router_request_duration_seconds")
                && text.contains("after the encode call when encode pushes")
                && text.contains("smg_worker_retry_backoff_seconds")
                && text.contains("smg_worker_retries_total"),
            "{family}: {text}"
        );
    }
}

#[test]
fn the_dispatch_wait_help_names_its_clock_its_answers_and_its_sum_with_the_ttft() {
    let (rendered, ()) = with_test_recorder(|| {
        init_metrics();
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: None,
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: metrics_labels::BACKEND_REGULAR,
            model_id: "m",
            endpoint: "chat",
            ttft: Some(Duration::from_millis(5)),
            dispatch_wait: Some(Duration::from_millis(2)),
            dispatch_wait_after_body: None,
            generation_duration: Duration::from_millis(9),
            input_tokens: None,
            cached_tokens: None,
            output_tokens: 2,
            selection: None,
        });
    });
    let help = rendered
        .lines()
        .find_map(|line| line.strip_prefix(&format!("# HELP {DISPATCH_WAIT_SECONDS} ")))
        .unwrap_or_else(|| panic!("no # HELP for {DISPATCH_WAIT_SECONDS}; rendered:\n{rendered}"));
    for phrase in [
        "of streamed and collected answers by router_type, backend_type, model, endpoint",
        "none is recorded for a background Responses request that is not streamed",
        "from the request's entry at the edge to the answering attempt's RPC dispatch",
        "the prefill dispatch of a prefill-decode pair, after the encode call when encode pushes",
        "a refused attempt's wait and its backoff are here",
        "observed once per answer, under the labels of smg_router_ttft_seconds",
        "for a streamed answer the two add up to the time to first token from the request's receipt",
        "this family's count also holds the collected answers and is not the count of smg_router_ttft_seconds",
        "a Responses tool loop observes one per turn, streamed or collected",
        "a later turn's from that turn's start",
    ] {
        assert!(help.contains(phrase), "{phrase:?} is not in: {help}");
    }
}

#[test]
fn the_dispatch_wait_after_body_help_names_what_it_takes_off_and_what_each_family_holds() {
    let (rendered, ()) = with_test_recorder(|| {
        init_metrics();
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: None,
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: metrics_labels::BACKEND_REGULAR,
            model_id: "m",
            endpoint: "chat",
            ttft: Some(Duration::from_millis(5)),
            dispatch_wait: Some(Duration::from_millis(2)),
            dispatch_wait_after_body: Some(Duration::from_millis(1)),
            generation_duration: Duration::from_millis(9),
            input_tokens: None,
            cached_tokens: None,
            output_tokens: 2,
            selection: None,
        });
    });
    let family = DISPATCH_WAIT_AFTER_BODY_SECONDS;
    let help = rendered
        .lines()
        .find_map(|line| line.strip_prefix(&format!("# HELP {family} ")))
        .unwrap_or_else(|| panic!("no # HELP for {family}; rendered:\n{rendered}"));
    for phrase in [
        "by router_type, backend_type, model, endpoint (gRPC only; observed wherever smg_router_dispatch_wait_seconds is, under the same labels and buckets)",
        "smg_router_dispatch_wait_seconds less the time the read of the request body waited for the client",
        "authentication, the wait for an admission permit, the run of WASM modules, parsing, tokenizing, templating, worker selection, a refused attempt's wait and its backoff are in both",
        "the body's upload is in smg_router_dispatch_wait_seconds alone",
        "a body that came whole and a later turn of a Responses tool loop take nothing off and observe the same value in both",
        "a multipart upload is measured as any other body",
    ] {
        assert!(help.contains(phrase), "{phrase:?} is not in: {help}");
    }
}

#[test]
fn the_dispatch_wait_after_body_is_recorded_beside_the_dispatch_wait() {
    let records = || {
        let waits = Some((Duration::from_millis(17), Duration::from_millis(6)));
        for (model_id, ttft, waits) in [
            ("streamed", Some(Duration::from_millis(40)), waits),
            ("collected", None, waits),
            ("unstamped", Some(Duration::from_millis(40)), None),
        ] {
            Metrics::record_streaming_metrics(StreamingMetricsParams {
                request_id: None,
                router_type: metrics_labels::ROUTER_GRPC,
                backend_type: metrics_labels::BACKEND_PD,
                model_id,
                endpoint: metrics_labels::ENDPOINT_MESSAGES,
                ttft,
                dispatch_wait: waits.map(|(since_entry, _)| since_entry),
                dispatch_wait_after_body: waits.map(|(_, since_body)| since_body),
                generation_duration: Duration::from_millis(90),
                input_tokens: Some(4),
                cached_tokens: None,
                output_tokens: 2,
                selection: None,
            });
        }
    };
    let built = render_with_recorder(records);
    let kept = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        records();
        handles::reset();
    });
    assert_eq!(sorted_series(&kept), sorted_series(&built));
    let labels = |model: &str| {
        format!("router_type=\"grpc\",backend_type=\"pd\",model=\"{model}\",endpoint=\"messages\"")
    };
    for rendered in [&built, &kept] {
        for model in ["streamed", "collected"] {
            let labels = labels(model);
            for series in [
                format!("{DISPATCH_WAIT_SECONDS}_count{{{labels}}} 1"),
                format!("{DISPATCH_WAIT_SECONDS}_sum{{{labels}}} 0.017"),
                format!("{DISPATCH_WAIT_AFTER_BODY_SECONDS}_count{{{labels}}} 1"),
                format!("{DISPATCH_WAIT_AFTER_BODY_SECONDS}_sum{{{labels}}} 0.006"),
            ] {
                assert!(
                    rendered.lines().any(|line| line == series),
                    "{series} missing; rendered:\n{rendered}"
                );
            }
        }
        let unstamped = labels("unstamped");
        for family in [DISPATCH_WAIT_SECONDS, DISPATCH_WAIT_AFTER_BODY_SECONDS] {
            let wait = format!("{family}_count{{{unstamped}}}");
            assert!(
                !rendered.contains(&wait),
                "an answer with no wait recorded {family}; rendered:\n{rendered}"
            );
        }
    }
}

#[test]
fn the_dispatch_wait_is_recorded_whenever_an_answer_carries_one() {
    let record = |model_id: &str, ttft: Option<Duration>, dispatch_wait: Option<Duration>| {
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: None,
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: metrics_labels::BACKEND_PD,
            model_id,
            endpoint: metrics_labels::ENDPOINT_MESSAGES,
            ttft,
            dispatch_wait,
            dispatch_wait_after_body: None,
            generation_duration: Duration::from_millis(90),
            input_tokens: Some(4),
            cached_tokens: None,
            output_tokens: 2,
            selection: None,
        });
    };
    let (rendered, ()) = with_test_recorder(|| {
        let (ttft, wait) = (Duration::from_millis(40), Duration::from_millis(17));
        record("stamped", Some(ttft), Some(wait));
        record("collected", None, Some(wait));
        record("unstamped", Some(ttft), None);
    });
    let labels = |model: &str| {
        format!("router_type=\"grpc\",backend_type=\"pd\",model=\"{model}\",endpoint=\"messages\"")
    };
    let (stamped, collected) = (labels("stamped"), labels("collected"));
    for series in [
        format!("smg_router_ttft_seconds_count{{{stamped}}} 1"),
        format!("{DISPATCH_WAIT_SECONDS}_count{{{stamped}}} 1"),
        format!("{DISPATCH_WAIT_SECONDS}_sum{{{stamped}}} 0.017"),
        format!("{DISPATCH_WAIT_SECONDS}_count{{{collected}}} 1"),
        format!("{DISPATCH_WAIT_SECONDS}_sum{{{collected}}} 0.017"),
        format!("smg_router_ttft_seconds_count{{{}}} 1", labels("unstamped")),
    ] {
        assert!(
            rendered.lines().any(|line| line == series),
            "{series} missing; rendered:\n{rendered}"
        );
    }
    let wait = format!("{DISPATCH_WAIT_SECONDS}_count{{{}}}", labels("unstamped"));
    assert!(
        !rendered.contains(&wait),
        "an answer with no wait recorded one; rendered:\n{rendered}"
    );
    let ttft = format!("smg_router_ttft_seconds_count{{{collected}}}");
    assert!(
        !rendered.contains(&ttft),
        "an answer with no first token recorded a TTFT; rendered:\n{rendered}"
    );
}

#[test]
fn test_record_pd_kv_connector_mode_counts_by_mode() {
    let (rendered, ()) = with_test_recorder(|| {
        Metrics::record_pd_kv_connector_mode(metrics_labels::KV_CONNECTOR_MOONCAKE);
        Metrics::record_pd_kv_connector_mode(metrics_labels::KV_CONNECTOR_MOONCAKE);
        Metrics::record_pd_kv_connector_mode(metrics_labels::KV_CONNECTOR_NIXL);
        Metrics::record_pd_kv_connector_mode(metrics_labels::KV_CONNECTOR_NIXL_PUSH);
    });
    for sample in [
        r#"smg_pd_kv_connector_mode_total{mode="mooncake"} 2"#,
        r#"smg_pd_kv_connector_mode_total{mode="nixl"} 1"#,
        r#"smg_pd_kv_connector_mode_total{mode="nixl_push"} 1"#,
    ] {
        assert!(
            rendered.lines().any(|line| line == sample),
            "{sample} missing; rendered:\n{rendered}"
        );
    }
}

#[test]
fn test_record_pd_failure_counters() {
    let (rendered, ()) = with_test_recorder(|| {
        Metrics::record_pd_bootstrap_failure();
        Metrics::record_pd_kv_transfer_failure();
        Metrics::record_pd_kv_transfer_failure();
    });
    assert!(
        rendered.contains("smg_pd_bootstrap_failures_total 1"),
        "bootstrap failure counter wrong; rendered:\n{rendered}"
    );
    assert!(
        rendered.contains("smg_pd_kv_transfer_failures_total 2"),
        "kv transfer failure counter wrong; rendered:\n{rendered}"
    );
}

#[test]
fn test_record_pd_rendezvous_failure_by_side_and_phase() {
    let (rendered, ()) = with_test_recorder(|| {
        Metrics::record_pd_bootstrap_failure();
        WorkerMetrics::record_pd_rendezvous_failure(metrics_labels::WORKER_PREFILL, "probe");
        WorkerMetrics::record_pd_rendezvous_failure(metrics_labels::WORKER_DECODE, "bootstrap");
        WorkerMetrics::record_pd_rendezvous_failure(metrics_labels::WORKER_DECODE, "bootstrap");
    });
    assert!(
        rendered.contains("smg_pd_bootstrap_failures_total 1"),
        "{rendered}"
    );
    assert!(
        !rendered.contains("smg_pd_bootstrap_failures_total{"),
        "{rendered}"
    );
    let labelled: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with("smg_pd_rendezvous_failures_total{"))
        .collect();
    assert_eq!(labelled.len(), 2, "{rendered}");
    assert!(
        labelled.iter().any(|line| line.contains(r#"leg="prefill""#)
            && line.contains(r#"phase="probe""#)
            && line.ends_with(" 1")),
        "{rendered}"
    );
    assert!(
        labelled.iter().any(|line| line.contains(r#"leg="decode""#)
            && line.contains(r#"phase="bootstrap""#)
            && line.ends_with(" 2")),
        "{rendered}"
    );
}

#[path = "response_codes.rs"]
mod response_codes;

#[test]
fn kept_handles_update_the_recorders_series() {
    let rendered = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        for _ in 0..3 {
            Metrics::record_http_request("POST", "/v1/chat/completions");
        }
        Metrics::record_http_request("GET", "/v1/models");
        Metrics::record_http_duration("POST", "/v1/chat/completions", Duration::from_millis(5));
        Metrics::record_http_rate_limit("allowed");
        Metrics::record_http_rate_limit("allowed");
        Metrics::set_http_connections_active(7);
        Metrics::record_http_connection_rejected();
        handles::reset();
    });
    for expected in [
        "smg_http_requests_total{method=\"POST\",path=\"/v1/chat/completions\"} 3",
        "smg_http_requests_total{method=\"GET\",path=\"/v1/models\"} 1",
        "smg_http_rate_limit_total{result=\"allowed\"} 2",
        "smg_http_connections_active 7",
        "smg_http_connections_rejected_total 1",
    ] {
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing {expected} in:\n{rendered}"
        );
    }
    assert!(rendered.contains(
        "smg_http_request_duration_seconds_count{method=\"POST\",path=\"/v1/chat/completions\"} 1"
    ));
}

#[test]
#[ignore = "a timing, not a check"]
#[expect(clippy::print_stdout, reason = "the timing is the output")]
fn time_per_http_record() {
    use std::time::Instant;
    const ROUNDS: u32 = 200_000;
    let recorder = PrometheusBuilder::new().build_recorder();
    let time = |label: &str| {
        metrics::with_local_recorder(&recorder, || {
            let start = Instant::now();
            for _ in 0..ROUNDS {
                Metrics::record_http_request("POST", "/v1/chat/completions");
                Metrics::set_http_connections_active(3);
                Metrics::record_http_duration(
                    "POST",
                    "/v1/chat/completions",
                    Duration::from_millis(2),
                );
                Metrics::record_http_response("/v1/chat/completions", 200, "");
            }
            let per_request = start.elapsed().as_nanos() as f64 / f64::from(ROUNDS);
            println!("ns per request for the HTTP layer's four records, {label}: {per_request:.0}");
        });
    };
    time("keys built per record");
    handles::force_on_this_thread(Some(true));
    time("handles kept per worker");
    handles::reset();
}

#[test]
fn an_http_answer_has_its_times_and_joins_no_token_series() {
    let record = || {
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            router_type: metrics_labels::ROUTER_HTTP,
            backend_type: metrics_labels::BACKEND_REGULAR,
            model_id: "m1",
            endpoint: metrics_labels::ENDPOINT_CHAT,
            ttft: Some(Duration::from_millis(10)),
            generation_duration: Duration::from_millis(50),
            input_tokens: Some(7),
            cached_tokens: Some(3),
            output_tokens: 5,
            ..Default::default()
        });
    };
    let built = render_with_recorder(record);
    let kept = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        record();
        handles::reset();
    });
    for rendered in [built, kept] {
        for series in ["ttft", "tpot", "generation_duration"] {
            let line = format!("smg_router_{series}_seconds_count{{router_type=\"http\"");
            assert!(rendered.contains(&line), "missing {line} in:\n{rendered}");
        }
        assert!(!rendered.contains("smg_router_tokens_total"), "{rendered}");
    }
}

#[test]
fn the_stream_timing_set_renders_the_same_through_kept_handles() {
    let records = || {
        for (ttft, dispatch_wait, output_tokens, input_tokens) in [
            (
                Some(Duration::from_millis(10)),
                Some(Duration::from_millis(3)),
                5,
                Some(100),
            ),
            (None, Some(Duration::from_millis(4)), 1, None),
            (Some(Duration::from_millis(5)), None, 1, Some(7)),
        ] {
            Metrics::record_streaming_metrics(StreamingMetricsParams {
                request_id: None,
                router_type: metrics_labels::ROUTER_GRPC,
                backend_type: metrics_labels::BACKEND_REGULAR,
                model_id: "m1",
                endpoint: metrics_labels::ENDPOINT_CHAT,
                ttft,
                dispatch_wait,
                dispatch_wait_after_body: None,
                generation_duration: Duration::from_millis(50),
                input_tokens,
                cached_tokens: input_tokens.map(|input| input / 10),
                output_tokens,
                selection: None,
            });
        }
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: None,
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: metrics_labels::BACKEND_REGULAR,
            model_id: "m2",
            endpoint: metrics_labels::ENDPOINT_GENERATE,
            ttft: None,
            dispatch_wait: None,
            dispatch_wait_after_body: None,
            generation_duration: Duration::from_millis(20),
            input_tokens: None,
            cached_tokens: None,
            output_tokens: 1,
            selection: None,
        });
    };
    let built = render_with_recorder(records);
    let mut kept_label_sets = 0;
    let kept = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        records();
        kept_label_sets = handles::STREAMS
            .with_borrow(|by_labels| by_labels.values().map(HashMap::len).sum::<usize>());
        handles::reset();
    });
    assert_eq!(sorted_series(&kept), sorted_series(&built));
    assert_eq!(kept_label_sets, 2, "one bundle per label set and model");
    for expected in [
        "smg_router_tokens_total{router_type=\"grpc\",backend_type=\"regular\",model=\"m1\",endpoint=\"chat\",token_type=\"output\"} 7",
        "smg_router_tokens_total{router_type=\"grpc\",backend_type=\"regular\",model=\"m1\",endpoint=\"chat\",token_type=\"input\"} 107",
        "smg_router_tokens_total{router_type=\"grpc\",backend_type=\"regular\",model=\"m1\",endpoint=\"chat\",token_type=\"cached\"} 10",
        "smg_router_tokens_total{router_type=\"grpc\",backend_type=\"regular\",model=\"m2\",endpoint=\"generate\",token_type=\"output\"} 1",
        "smg_router_ttft_seconds_count{router_type=\"grpc\",backend_type=\"regular\",model=\"m1\",endpoint=\"chat\"} 2",
        "smg_router_dispatch_wait_seconds_count{router_type=\"grpc\",backend_type=\"regular\",model=\"m1\",endpoint=\"chat\"} 2",
        "smg_router_dispatch_wait_seconds_sum{router_type=\"grpc\",backend_type=\"regular\",model=\"m1\",endpoint=\"chat\"} 0.007",
        "smg_router_tpot_seconds_count{router_type=\"grpc\",backend_type=\"regular\",model=\"m1\",endpoint=\"chat\"} 1",
        "smg_router_time_to_first_token_seconds_count{router_type=\"grpc\",backend_type=\"regular\",model=\"m1\",endpoint=\"chat\"} 2",
        "smg_router_request_time_per_output_token_seconds_count{router_type=\"grpc\",backend_type=\"regular\",model=\"m1\",endpoint=\"chat\"} 1",
        "smg_router_generation_duration_seconds_count{router_type=\"grpc\",backend_type=\"regular\",model=\"m1\",endpoint=\"chat\"} 3",
        "smg_router_generation_duration_seconds_count{router_type=\"grpc\",backend_type=\"regular\",model=\"m2\",endpoint=\"generate\"} 1",
    ] {
        assert!(
            kept.lines().any(|line| line == expected),
            "missing {expected} in:\n{kept}"
        );
    }
    for absent in [
        "smg_router_ttft_seconds_count{router_type=\"grpc\",backend_type=\"regular\",model=\"m2\"",
        "smg_router_dispatch_wait_seconds_count{router_type=\"grpc\",backend_type=\"regular\",model=\"m2\"",
        "smg_router_tpot_seconds_count{router_type=\"grpc\",backend_type=\"regular\",model=\"m2\"",
        "smg_router_time_to_first_token_seconds_count{router_type=\"grpc\",backend_type=\"regular\",model=\"m2\"",
        "smg_router_request_time_per_output_token_seconds_count{router_type=\"grpc\",backend_type=\"regular\",model=\"m2\"",
        "model=\"m2\",endpoint=\"generate\",token_type=\"input\"",
        "model=\"m2\",endpoint=\"generate\",token_type=\"cached\"",
    ] {
        assert!(!kept.contains(absent), "unexpected {absent} in:\n{kept}");
    }
}

/// Two addresses keep separate handles for the same series.
#[test]
fn a_static_label_at_two_addresses_counts_into_one_series() {
    let copy = |label: &str| -> &'static str { String::from(label).leak() };
    // An overlong model's handle is not kept, but its labels leave an empty bucket: count
    // handles, not buckets.
    let overlong: &str = &"m".repeat(257);
    let streams = [("chat", "m"), (copy("chat"), "m"), ("generate", overlong)];
    let labels = [
        ("round_robin", "allowed", "pure_forward"),
        (copy("round_robin"), copy("allowed"), copy("pure_forward")),
    ];
    let (mut kept, mut rounds) = ([0; 4], 0);
    let rendered = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        // A spec another test applies mid-round may drop the selection handles: count again.
        loop {
            let specs = handles::SPECS_APPLIED.load(Ordering::Relaxed);
            rounds += 1;
            for (endpoint, model_id) in streams {
                Metrics::record_streaming_metrics(StreamingMetricsParams {
                    request_id: None,
                    router_type: "grpc",
                    backend_type: "regular",
                    model_id,
                    endpoint,
                    ttft: None,
                    dispatch_wait: None,
                    dispatch_wait_after_body: None,
                    generation_duration: Duration::from_millis(1),
                    input_tokens: None,
                    cached_tokens: None,
                    output_tokens: 1,
                    selection: None,
                });
            }
            for (policy, result, reason) in labels {
                Metrics::record_worker_selection("regular", "http", "m", policy);
                Metrics::record_http_rate_limit(result);
                Metrics::record_request_body_path("streamed", reason);
            }
            kept = [
                handles::STREAMS.with_borrow(|maps| maps.values().map(HashMap::len).sum()),
                selection_handles(),
                handles::HTTP_RATE_LIMITS.with_borrow(HashMap::len),
                handles::REQUEST_BODY_PATHS.with_borrow(HashMap::len),
            ];
            if handles::SPECS_APPLIED.load(Ordering::Relaxed) == specs {
                break;
            }
        }
        handles::reset();
    });
    assert_eq!(kept, [2, 2, 2, 2], "a kept handle for each address");
    let count = 2 * rounds;
    for series in [
        format!("smg_router_generation_duration_seconds_count{{router_type=\"grpc\",backend_type=\"regular\",model=\"m\",endpoint=\"chat\"}} {count}"),
        format!("smg_worker_selection_total{{worker_type=\"regular\",connection_mode=\"http\",model=\"m\",policy=\"round_robin\"}} {count}"),
        format!("smg_http_rate_limit_total{{result=\"allowed\"}} {count}"),
        format!("smg_router_request_body_path_total{{path=\"streamed\",reason=\"pure_forward\"}} {count}"),
    ] {
        assert!(
            rendered.lines().any(|line| line == series),
            "{series} missing; rendered:\n{rendered}"
        );
    }
}

#[test]
fn the_selection_series_render_the_same_through_kept_handles() {
    let deepest = PickClass {
        selection: "cache-aware-default",
        outcome: "deepest_holder",
    };
    let miss = PickClass {
        selection: "cache-aware-default",
        outcome: "miss",
    };
    let records = || {
        for (model_id, class, ttft_ms) in
            [("m1", deepest, 40), ("m1", deepest, 60), ("m2", miss, 90)]
        {
            Metrics::record_streaming_metrics(StreamingMetricsParams {
                request_id: None,
                router_type: metrics_labels::ROUTER_GRPC,
                backend_type: metrics_labels::BACKEND_REGULAR,
                model_id,
                endpoint: metrics_labels::ENDPOINT_CHAT,
                ttft: Some(Duration::from_millis(ttft_ms)),
                dispatch_wait: None,
                dispatch_wait_after_body: None,
                generation_duration: Duration::from_millis(100),
                input_tokens: None,
                cached_tokens: None,
                output_tokens: 1,
                selection: Some(class),
            });
        }
        Metrics::record_selection_decision(deepest);
        Metrics::record_selection_decision(deepest);
        Metrics::record_selection_decision(miss);
        Metrics::record_worker_cache_aware_policy_branch("cache-aware-default", "event_hit");
        Metrics::record_cache_aware_match_ratio("cache-aware-default", 1.0);
        Metrics::record_cache_aware_match_ratio("engine", 0.5);
    };
    let built = render_with_recorder(records);
    let kept = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        records();
        handles::reset();
    });
    assert_eq!(sorted_series(&kept), sorted_series(&built));
    for expected in [
        "smg_selection_time_to_first_token_seconds_count{model=\"m1\",selection=\"cache-aware-default\",outcome=\"deepest_holder\"} 2",
        "smg_selection_time_to_first_token_seconds_count{model=\"m2\",selection=\"cache-aware-default\",outcome=\"miss\"} 1",
        "smg_selection_decisions_total{selection=\"cache-aware-default\",outcome=\"deepest_holder\"} 2",
        "smg_selection_decisions_total{selection=\"cache-aware-default\",outcome=\"miss\"} 1",
        "smg_cache_aware_policy_branch_total{selection=\"cache-aware-default\",branch=\"event_hit\"} 1",
        "smg_cache_aware_match_ratio_count{selection=\"cache-aware-default\"} 1",
        "smg_cache_aware_match_ratio_count{selection=\"engine\"} 1",
    ] {
        assert!(
            kept.lines().any(|line| line == expected),
            "missing {expected} in:\n{kept}"
        );
    }
}

#[test]
fn upkeep_forgets_the_retired_addresses_whose_workers_are_gone() {
    let workers = Arc::new(WorkerSeries::new(DistributionBuilder::new(
        parse_quantiles(DEFAULT_SUMMARY_QUANTILES),
        None,
        None,
        None,
        None,
        None,
    )));
    for n in 0..3 {
        let url = format!("http://gone-{n}");
        workers.retire(&url, gone(&url));
    }
    let (held_worker, witness) = held("http://held");
    workers.retire("http://held", witness);
    assert_eq!(workers.retired_len(), 4);
    workers.run_upkeep();
    assert_eq!(workers.retired_len(), 1, "the held worker's address stays");
    drop(held_worker);
    workers.run_upkeep();
    assert_eq!(workers.retired_len(), 0);
}

#[test]
#[ignore = "a timing, not a check"]
#[expect(clippy::print_stdout, reason = "the timing is the output")]
fn time_per_router_record() {
    use std::time::Instant;
    const ROUNDS: u32 = 200_000;
    const WORKER: &str = "grpc://worker-1:20000";
    const MODEL: &str = "model-a";
    let worker = held(WORKER).0;
    let workers = Arc::new(WorkerSeries::new(DistributionBuilder::new(
        parse_quantiles(DEFAULT_SUMMARY_QUANTILES),
        None,
        None,
        None,
        None,
        None,
    )));
    let recorder = WorkerSeriesRecorder::new(PrometheusBuilder::new().build_recorder(), workers);
    let request = |streaming: &'static str| {
        Metrics::record_router_request(
            metrics_labels::ROUTER_GRPC,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_GRPC,
            MODEL,
            metrics_labels::ENDPOINT_CHAT,
            streaming,
        );
        WorkerMetrics::record_worker_request(worker.as_ref());
    };
    let duration = || {
        Metrics::record_router_duration(
            metrics_labels::ROUTER_GRPC,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_GRPC,
            MODEL,
            metrics_labels::ENDPOINT_CHAT,
            Duration::from_millis(20),
        );
    };
    let unary = || {
        request(STREAMING_FALSE);
        duration();
    };
    let streamed = |dispatch_wait: Option<Duration>| {
        request(STREAMING_TRUE);
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: None,
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: metrics_labels::BACKEND_REGULAR,
            model_id: MODEL,
            endpoint: metrics_labels::ENDPOINT_CHAT,
            ttft: Some(Duration::from_millis(50)),
            dispatch_wait,
            dispatch_wait_after_body: None,
            generation_duration: Duration::from_secs(1),
            input_tokens: Some(128),
            cached_tokens: Some(64),
            output_tokens: 128,
            selection: None,
        });
        duration();
    };
    let unstamped = || streamed(None);
    let stamped = || streamed(Some(Duration::from_millis(2)));
    let time = |label: &str| {
        metrics::with_local_recorder(&recorder, || {
            for (name, records) in [
                ("unary (3 records)", &unary as &dyn Fn()),
                ("streamed (8 records)", &unstamped as &dyn Fn()),
                (
                    "streamed (8 records and the dispatch wait)",
                    &stamped as &dyn Fn(),
                ),
            ] {
                let start = Instant::now();
                for _ in 0..ROUNDS {
                    records();
                }
                let per_request = start.elapsed().as_nanos() as f64 / f64::from(ROUNDS);
                println!("ns per {name} request, {label}: {per_request:.0}");
            }
        });
    };
    time("keys built per record");
    handles::force_on_this_thread(Some(true));
    time("handles kept per worker");
    handles::reset();
}

#[test]
#[ignore = "a timing, not a check"]
#[expect(clippy::print_stdout, reason = "the timing is the output")]
fn time_per_router_record_contended() {
    use std::time::Instant;
    const ROUNDS: u32 = 400_000;
    const THREADS: u32 = 8;
    const WORKER: &str = "grpc://worker-1:20000";
    const MODEL: &str = "model-a";
    let worker = held(WORKER).0;
    let workers = Arc::new(WorkerSeries::new(DistributionBuilder::new(
        parse_quantiles(DEFAULT_SUMMARY_QUANTILES),
        None,
        None,
        None,
        None,
        None,
    )));
    let recorder = WorkerSeriesRecorder::new(PrometheusBuilder::new().build_recorder(), workers);
    let unary = || {
        Metrics::record_router_request(
            metrics_labels::ROUTER_GRPC,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_GRPC,
            MODEL,
            metrics_labels::ENDPOINT_CHAT,
            STREAMING_FALSE,
        );
        WorkerMetrics::record_worker_request(worker.as_ref());
        Metrics::record_router_duration(
            metrics_labels::ROUTER_GRPC,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_GRPC,
            MODEL,
            metrics_labels::ENDPOINT_CHAT,
            Duration::from_millis(20),
        );
    };
    let time = |label: &str, keep: bool| {
        let start = Instant::now();
        std::thread::scope(|scope| {
            for _ in 0..THREADS {
                scope.spawn(|| {
                    handles::force_on_this_thread(Some(keep));
                    metrics::with_local_recorder(&recorder, || {
                        for _ in 0..ROUNDS / THREADS {
                            unary();
                        }
                    });
                });
            }
        });
        let per_request =
            start.elapsed().as_nanos() as f64 * f64::from(THREADS) / f64::from(ROUNDS);
        println!(
            "ns of thread time per unary request, {THREADS} threads at once, {label}: {per_request:.0}"
        );
    };
    time("keys built per record", false);
    time("handles kept per worker", true);
}

#[test]
fn the_per_request_records_render_the_same_through_kept_handles() {
    let records = || {
        for _ in 0..2 {
            Metrics::record_worker_selection(
                metrics_labels::WORKER_REGULAR,
                metrics_labels::CONNECTION_GRPC,
                "m1",
                "cache_aware",
            );
        }
        Metrics::record_worker_selection(
            metrics_labels::WORKER_PREFILL,
            metrics_labels::CONNECTION_GRPC,
            "m2",
            "random",
        );
        Metrics::record_worker_cache_aware_policy_branch("cache-aware-default", "tree_match");
        Metrics::record_worker_cache_aware_policy_branch("cache-aware-default", "tree_match");
        Metrics::record_worker_cache_aware_policy_branch("cache-aware-default", "spill");
        Metrics::record_worker_manual_policy_branch("occupied_hit");
        Metrics::record_worker_manual_policy_branch("occupied_hit");
        Metrics::record_worker_consistent_hashing_policy_branch("routing_key_hit");
        Metrics::record_worker_prefix_hash_policy_branch("ring_hit");
        Metrics::record_cache_aware_match_ratio("cache-aware-default", 0.25);
        Metrics::record_cache_aware_match_ratio("cache-aware-default", 0.75);
        Metrics::record_kv_index_lookup("chain", 0.000_002);
        Metrics::record_kv_index_lookup("chain", 0.000_004);
        Metrics::record_kv_index_lookup("reference", 0.000_008);
        Metrics::record_routing_key_source("header");
        Metrics::record_admission_queue_entered();
        Metrics::record_admission_inflight_acquired();
        Metrics::record_admission_inflight_acquired();
        Metrics::record_admission_inflight_released();
        Metrics::record_admission_queue_exited();
        Metrics::record_admission_queue_entered();
        Metrics::record_request_body_path("buffered", "no_available_worker");
        Metrics::record_request_body_path("streamed", "single_worker");
        Metrics::record_request_body_path("buffered", "no_available_worker");
        Metrics::record_request_buffers_released_early(300);
        Metrics::record_request_buffers_released_early(200);
        Metrics::record_mm_request_images("m1", "none", 0);
        Metrics::record_mm_request_images("m1", "none", 0);
        Metrics::record_mm_request_images("m2", "inline", 3);
    };
    let built = render_with_recorder(|| {
        handles::force_on_this_thread(Some(false));
        records();
        handles::reset();
    });
    let kept = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        records();
        handles::reset();
    });
    assert_eq!(sorted_series(&kept), sorted_series(&built));
    let kept_again = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        records();
        handles::reset();
    });
    assert_eq!(sorted_series(&kept_again), sorted_series(&built));
    for expected in [
        "smg_worker_selection_total{worker_type=\"regular\",connection_mode=\"grpc\",model=\"m1\",policy=\"cache_aware\"} 2",
        "smg_worker_selection_total{worker_type=\"prefill\",connection_mode=\"grpc\",model=\"m2\",policy=\"random\"} 1",
        "smg_cache_aware_policy_branch_total{selection=\"cache-aware-default\",branch=\"tree_match\"} 2",
        "smg_cache_aware_policy_branch_total{selection=\"cache-aware-default\",branch=\"spill\"} 1",
        "smg_manual_policy_branch_total{branch=\"occupied_hit\"} 2",
        "smg_consistent_hashing_policy_branch_total{branch=\"routing_key_hit\"} 1",
        "smg_prefix_hash_policy_branch_total{branch=\"ring_hit\"} 1",
        "smg_cache_aware_match_ratio_count{selection=\"cache-aware-default\"} 2",
        "smg_kv_index_lookup_seconds_count{index=\"chain\"} 2",
        "smg_kv_index_lookup_seconds_count{index=\"reference\"} 1",
        "smg_kv_index_lookup_seconds_sum{index=\"reference\"} 0.000008",
        "smg_mm_request_images_count{model=\"m1\",source_class=\"none\"} 2",
        "smg_mm_request_images_sum{model=\"m2\",source_class=\"inline\"} 3",
        "smg_routing_key_source_total{source=\"header\"} 1",
        "smg_admission_queue_depth 1",
        "smg_admission_inflight 1",
        "smg_router_request_body_path_total{path=\"buffered\",reason=\"no_available_worker\"} 2",
        "smg_router_request_body_path_total{path=\"streamed\",reason=\"single_worker\"} 1",
        "smg_router_request_buffers_released_early_bytes_total 500",
    ] {
        assert!(
            kept.lines().any(|line| line == expected),
            "missing {expected} in:\n{kept}"
        );
    }
}

fn spec_of_profile(profile: &str, generation: u64) -> (PolicySpec, AppliedSpec) {
    let mut document = PolicySpec::preset("round_robin").expect("a stock preset");
    let stages = document.profiles.remove("round_robin");
    document
        .profiles
        .insert(profile.to_owned(), stages.expect("the preset's profile"));
    document.bindings[0].profile = Some(profile.into());
    document.generation = generation;
    let applied = AppliedSpec::validate(&document).expect("a valid policy document");
    (document, applied)
}

fn gateway_under(model: &str, profile: &str) -> (WorkerRegistry, PolicyRegistry) {
    let workers = WorkerRegistry::new();
    let registered = workers.register(ready_worker("http://h:1", model));
    assert!(registered.is_some(), "the worker registers");
    let policies = engine_registry();
    let (_, spec) = spec_of_profile(profile, 1);
    policies.set_engine(Box::leak(Box::new(InProcess::new(spec))));
    (workers, policies)
}

fn reload(workers: &WorkerRegistry, policies: &PolicyRegistry, profile: &str, generation: u64) {
    let engine = policies.engine().expect("the gateway's engine");
    let (document, spec) = spec_of_profile(profile, generation);
    let put = policies.put_pushed(engine, workers, document, spec);
    put.expect("a spec above the standing one");
}

fn select_one(workers: &WorkerRegistry, policies: &PolicyRegistry, model: &str) {
    let pool = RoutingPool::HttpRegular;
    let inputs = PlacementInputs::default();
    let placed = select_single(
        workers,
        policies,
        model,
        pool,
        None,
        inputs,
        Stated::nothing,
    );
    placed.expect("the engine places the request");
}

fn selection_handles() -> usize {
    handles::WORKER_SELECTIONS.with_borrow(handles::SelectionCache::len)
}

fn selections_line(model: &str, profile: &str, count: usize) -> String {
    format!(
        "smg_worker_selection_total{{worker_type=\"regular\",connection_mode=\"http\",\
         model=\"{model}\",policy=\"{profile}\"}} {count}"
    )
}

#[test]
fn reloads_that_rename_the_profile_leave_a_thread_one_selection_handle() {
    let model = "m_handles_reloaded";
    let (workers, policies) = gateway_under(model, "round_robin");
    let renamed = [
        "repro_profile_1",
        "repro_profile_2",
        "repro_profile_3",
        "repro_profile_4",
        "repro_profile_5",
        "round_robin",
    ];
    let mut kept = Vec::new();
    render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        for (generation, profile) in (2..).zip(renamed) {
            reload(&workers, &policies, profile, generation);
            select_one(&workers, &policies, model);
            kept.push(selection_handles());
        }
        handles::reset();
    });
    assert_eq!(kept, [1; 6], "the handles kept behind each reload");
}

#[test]
fn a_selection_counted_behind_a_reload_lands_in_its_profiles_series() {
    let model = "m_counts_reloaded";
    let (workers, policies) = gateway_under(model, "returning_profile");
    let mut kept = Vec::new();
    let rendered = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        for _ in 0..2 {
            select_one(&workers, &policies, model);
        }
        reload(&workers, &policies, "passing_profile", 2);
        select_one(&workers, &policies, model);
        kept.push(selection_handles());
        reload(&workers, &policies, "returning_profile", 3);
        for _ in 0..3 {
            select_one(&workers, &policies, model);
        }
        kept.push(selection_handles());
        handles::reset();
    });
    for expected in [
        selections_line(model, "returning_profile", 5),
        selections_line(model, "passing_profile", 1),
    ] {
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing {expected} in:\n{rendered}"
        );
    }
    assert_eq!(kept, [1; 2], "each reload dropped the handle kept before");
}

#[test]
fn a_reload_leaves_a_thread_the_handles_of_labels_it_holds() {
    let selected = |model| {
        Metrics::record_worker_selection(
            metrics_labels::WORKER_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            model,
            "held_profile",
        );
    };
    let mut kept = 0;
    render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        selected("m_held_a");
        selected("m_held_b");
        Metrics::policy_spec_applied();
        selected("m_held_a");
        kept = selection_handles();
        handles::reset();
    });
    assert_eq!(kept, 2);
}

/// Runs in a process of its own: another test's spec would empty the cache midway.
#[test]
fn a_thread_keeps_the_handles_of_no_more_label_sets_than_the_cap() {
    use std::{env, process::Command};

    const NAME: &str = "observability::metrics::tests::\
                        a_thread_keeps_the_handles_of_no_more_label_sets_than_the_cap";
    const ALONE: &str = "SMG_GATEWAY_SELECTION_CAP_ALONE";

    if env::var_os(ALONE).is_none() {
        let child = Command::new(env::current_exe().expect("this test binary"))
            .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
            .env(ALONE, "1")
            .output()
            .expect("the case's own process");
        let mut said = String::from_utf8_lossy(&child.stdout).into_owned();
        said.push_str(&String::from_utf8_lossy(&child.stderr));
        assert!(
            child.status.success() && said.contains("1 passed"),
            "{said}"
        );
        return;
    }
    let model = "m_handles_capped";
    let profiles = handles::MAX_KEPT_PER_MAP + 5;
    let selected = |profile: &'static str| {
        Metrics::record_worker_selection(
            metrics_labels::WORKER_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            model,
            profile,
        );
    };
    let (mut kept, mut left) = (0, 0);
    let rendered = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        for at in 0..profiles {
            selected(Box::leak(format!("capped_profile_{at}").into_boxed_str()));
        }
        kept = selection_handles();
        Metrics::policy_spec_applied();
        selected("capped_profile_next");
        left = selection_handles();
        handles::reset();
    });
    assert_eq!(kept, handles::MAX_KEPT_PER_MAP);
    assert_eq!(left, 1, "the handles left behind a later spec");
    for at in 0..profiles {
        let expected = selections_line(model, &format!("capped_profile_{at}"), 1);
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing {expected}"
        );
    }
}

/// Runs in a process of its own so filling the global custom profile table does not affect sibling tests.
#[test]
fn reloading_over_cap_custom_profiles_bounds_selection_handles_and_series() {
    use std::{env, process::Command};

    const NAME: &str = "observability::metrics::tests::\
                        reloading_over_cap_custom_profiles_bounds_selection_handles_and_series";
    const ALONE: &str = "SMG_GATEWAY_PROFILE_SERIES_CAP_ALONE";

    if env::var_os(ALONE).is_none() {
        let child = Command::new(env::current_exe().expect("this test binary"))
            .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
            .env(ALONE, "1")
            .output()
            .expect("the case's own process");
        let mut said = String::from_utf8_lossy(&child.stdout).into_owned();
        said.push_str(&String::from_utf8_lossy(&child.stderr));
        assert!(
            child.status.success() && said.contains("1 passed"),
            "{said}"
        );
        return;
    }

    const CUSTOM_CAP: usize = 1024;
    const TOTAL_CUSTOM: usize = 1050;
    let model = "m_profile_series_capped";
    let (workers, policies) = gateway_under(model, "overflow_profile_0");
    let mut max_kept = 0;
    let rendered = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        select_one(&workers, &policies, model);
        max_kept = max_kept.max(selection_handles());
        for at in 1..TOTAL_CUSTOM {
            reload(
                &workers,
                &policies,
                &format!("overflow_profile_{at}"),
                (at + 1) as u64,
            );
            select_one(&workers, &policies, model);
            max_kept = max_kept.max(selection_handles());
        }
        reload(
            &workers,
            &policies,
            "overflow_profile_0",
            (TOTAL_CUSTOM + 1) as u64,
        );
        select_one(&workers, &policies, model);
        max_kept = max_kept.max(selection_handles());
        reload(
            &workers,
            &policies,
            "round_robin",
            (TOTAL_CUSTOM + 2) as u64,
        );
        select_one(&workers, &policies, model);
        max_kept = max_kept.max(selection_handles());
        handles::reset();
    });

    assert_eq!(
        max_kept, 1,
        "reloads must keep at most one selection handle"
    );
    let prefix = format!(
        "smg_worker_selection_total{{worker_type=\"regular\",connection_mode=\"http\",\
         model=\"{model}\",policy=\""
    );
    let series: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with(&prefix))
        .collect();
    assert_eq!(
        series.len(),
        CUSTOM_CAP + 2,
        "expected {CUSTOM_CAP} custom + other + round_robin series, got {}",
        series.len()
    );
    for expected in [
        selections_line(model, "overflow_profile_0", 2),
        selections_line(model, "other", TOTAL_CUSTOM - CUSTOM_CAP),
        selections_line(model, "round_robin", 1),
    ] {
        assert!(
            series.contains(&expected.as_str()),
            "missing {expected} among {} series",
            series.len()
        );
    }
}

#[test]
#[ignore = "a timing, not a check"]
#[expect(clippy::print_stdout, reason = "the timing is the output")]
fn time_per_request_records() {
    use std::time::Instant;
    const ROUNDS: u32 = 200_000;
    let recorder = PrometheusBuilder::new().build_recorder();
    let breaker = WorkerHandles::new("http://w1");
    let time = |label: &str| {
        metrics::with_local_recorder(&recorder, || {
            let start = Instant::now();
            for _ in 0..ROUNDS {
                Metrics::record_admission_inflight_acquired();
                Metrics::record_worker_selection(
                    metrics_labels::WORKER_REGULAR,
                    metrics_labels::CONNECTION_GRPC,
                    "m1",
                    "cache_aware",
                );
                Metrics::record_worker_cache_aware_policy_branch(
                    "cache-aware-default",
                    "tree_match",
                );
                Metrics::record_cache_aware_match_ratio("cache-aware-default", 0.5);
                Metrics::record_request_body_path("buffered", "single_worker");
                Metrics::record_request_buffers_released_early(300);
                WorkerMetrics::record_worker_cb_outcome(&breaker, "success");
                Metrics::record_admission_inflight_released();
            }
            let per_request = start.elapsed().as_nanos() as f64 / f64::from(ROUNDS);
            println!("ns per request for the eight per-request records, {label}: {per_request:.0}");
        });
    };
    handles::force_on_this_thread(Some(false));
    time("keys built per record");
    handles::force_on_this_thread(Some(true));
    time("handles kept");
    handles::reset();
}

#[test]
fn a_duration_bucket_list_is_refused_unless_finite_positive_and_strictly_ascending() {
    for (buckets, reason) in [
        (vec![0.5, f64::NAN], "finite number above 0"),
        (vec![0.5, f64::INFINITY], "finite number above 0"),
        (vec![0.0, 1.0], "finite number above 0"),
        (vec![-1.0], "finite number above 0"),
        (vec![1.0, 1.0], "ascend strictly"),
        (vec![2.0, 1.0], "ascend strictly"),
    ] {
        let err = PrometheusConfig::validate_duration_buckets(&buckets)
            .expect_err("the list is refused")
            .to_string();
        assert!(err.contains(reason), "{buckets:?}: {err}");
    }
    for buckets in [&[][..], &[0.1, 0.5, 2.0][..]] {
        PrometheusConfig::validate_duration_buckets(buckets)
            .expect("an empty or strictly ascending list is accepted");
    }
}

#[test]
fn the_multimodal_harness_repeats_the_malloc_conf() {
    // The harness sits below this crate and cannot import the constant: it
    // repeats the bytes by hand, and this is what keeps that copy equal.
    let harness = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../crates/multimodal/examples/mm_baseline.rs"
    ));
    let conf = std::str::from_utf8(&SERVER_MALLOC_CONF[..SERVER_MALLOC_CONF.len() - 1])
        .expect("the malloc conf is ASCII");
    assert!(
        harness.contains(conf),
        "crates/multimodal/examples/mm_baseline.rs no longer carries SERVER_MALLOC_CONF ({conf})"
    );
}

#[test]
fn tenant_token_records_through_kept_handles_match_built_keys_and_respect_cap() {
    let records = || {
        Metrics::record_tenant_tokens(
            "t-a",
            "m1",
            metrics_labels::ENDPOINT_CHAT,
            100,
            20,
            Some(50),
            None,
        );
        Metrics::record_tenant_tokens(
            "t-a",
            "m1",
            metrics_labels::ENDPOINT_CHAT,
            10,
            5,
            None,
            None,
        );
        Metrics::record_tenant_usage_outcome(
            "t-a",
            "m1",
            metrics_labels::ENDPOINT_CHAT,
            metrics_labels::USAGE_OUTCOME_REPORTED,
        );
        Metrics::record_tenant_usage_outcome(
            "t-a",
            "m1",
            metrics_labels::ENDPOINT_CHAT,
            metrics_labels::USAGE_OUTCOME_UNREPORTED,
        );
        Metrics::record_tenant_tokens(
            "t-b",
            "m2",
            metrics_labels::ENDPOINT_MESSAGES,
            80,
            12,
            Some(30),
            Some(10),
        );
        Metrics::record_tenant_usage_outcome(
            "t-b",
            "m2",
            metrics_labels::ENDPOINT_MESSAGES,
            metrics_labels::USAGE_OUTCOME_INTERRUPTED,
        );
    };

    let built = render_with_recorder(|| {
        handles::force_on_this_thread(Some(false));
        records();
        handles::reset();
    });

    let mut kept_entries = 0usize;
    let kept = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        records();
        kept_entries = handles::TENANT_TOKENS.with_borrow(handles::TenantTokenCache::len);
        handles::reset();
    });
    assert_eq!(sorted_series(&kept), sorted_series(&built));
    assert_eq!(kept_entries, 2);
    assert_eq!(
        handles::TENANT_TOKENS.with_borrow(handles::TenantTokenCache::len),
        0
    );

    for expected in [
        "smg_tenant_tokens_total{tenant=\"t-a\",model=\"m1\",endpoint=\"chat\",token_type=\"input\"} 110",
        "smg_tenant_tokens_total{tenant=\"t-a\",model=\"m1\",endpoint=\"chat\",token_type=\"output\"} 25",
        "smg_tenant_tokens_total{tenant=\"t-a\",model=\"m1\",endpoint=\"chat\",token_type=\"cached\"} 50",
        "smg_tenant_tokens_total{tenant=\"t-b\",model=\"m2\",endpoint=\"messages\",token_type=\"cache_write\"} 10",
        "smg_tenant_token_usage_outcomes_total{tenant=\"t-a\",model=\"m1\",endpoint=\"chat\",outcome=\"reported\"} 1",
        "smg_tenant_token_usage_outcomes_total{tenant=\"t-a\",model=\"m1\",endpoint=\"chat\",outcome=\"unreported\"} 1",
        "smg_tenant_token_usage_outcomes_total{tenant=\"t-b\",model=\"m2\",endpoint=\"messages\",outcome=\"interrupted\"} 1",
    ] {
        assert!(
            kept.lines().any(|line| line == expected),
            "missing {expected} in:\n{kept}"
        );
    }
    assert!(
        !kept.lines().any(|line| {
            line.contains("tenant=\"t-a\"") && line.contains("token_type=\"cache_write\"")
        }),
        "absent cache_write_tokens must not materialize a series:\n{kept}"
    );

    let overflow = handles::MAX_KEPT_PER_MAP + 5;
    let capped = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        for i in 0..overflow {
            let tenant = format!("cap-tenant-{i}");
            Metrics::record_tenant_usage_outcome(
                &tenant,
                "m1",
                metrics_labels::ENDPOINT_CHAT,
                metrics_labels::USAGE_OUTCOME_REPORTED,
            );
        }
        kept_entries = handles::TENANT_TOKENS.with_borrow(handles::TenantTokenCache::len);
        handles::reset();
    });
    assert_eq!(kept_entries, handles::MAX_KEPT_PER_MAP);
    assert!(
        capped.lines().any(|line| {
            line == format!(
                "smg_tenant_token_usage_outcomes_total{{tenant=\"cap-tenant-{}\",model=\"m1\",endpoint=\"chat\",outcome=\"reported\"}} 1",
                overflow - 1
            )
        }),
        "metrics past the cache cap must still be recorded"
    );
}

#[test]
fn init_startup_series_registers_embeddings_and_classify_retry_series() {
    let rendered = render_with_recorder(init_startup_series);
    for worker_type in ["regular", "prefill", "decode"] {
        let worker_label = format!("worker_type=\"{worker_type}\"");
        for endpoint in ["embeddings", "classify"] {
            let endpoint_label = format!("endpoint=\"{endpoint}\"");
            for family in [
                "smg_worker_retries_total",
                "smg_worker_retries_exhausted_total",
            ] {
                let prefix = format!("{family}{{");
                assert!(
                    rendered.lines().any(|line| {
                        line.starts_with(&prefix)
                            && line.contains(&worker_label)
                            && line.contains(&endpoint_label)
                            && line.ends_with(" 0")
                    }),
                    "missing {family} for {worker_label} {endpoint_label}:\n{rendered}"
                );
            }
        }
    }
}
