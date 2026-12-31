use std::collections::BTreeMap;

use openai_protocol::{
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus},
};
use smg_grand_central::{
    document::AppliedSpec,
    engine::Identity,
    store::{EncodeHandoff, EncodeOffer},
};

use super::{
    tests::{engine_on, pairs_of, pd_registry, MODEL, UNDER_BOTH},
    *,
};
use crate::{
    app_context::AppContextBuilder,
    config::{
        types::{ManualAssignmentMode, PolicyConfig, RoutingKeyOverrideConfig},
        RouterConfig, RoutingMode,
    },
    policies::Side,
    routers::{
        common::{
            prefill_admission::{PrefillAdmission, PrefillAdmissionAttempt},
            snapshot::WorkerMonitor,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
};

fn regular_fleet() -> WorkerRegistry {
    let registry = WorkerRegistry::new();
    for url in ["http://h:1", "http://h:2"] {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::Sglang)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        registry
            .register(Arc::new(worker))
            .expect("worker registers");
    }
    registry
}

fn pair_fleet() -> WorkerRegistry {
    pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ])
}

fn encode_fleet() -> WorkerRegistry {
    pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://e:1", WorkerType::Encode, None),
    ])
}

fn rendezvous(_: &dyn Worker) -> EncodeOffer {
    let mut offer = EncodeOffer::default();
    offer.handoff = EncodeHandoff::Rendezvous;
    offer
}

fn settings(
    main: PolicyConfig,
    sides: Option<[PolicyConfig; 2]>,
    overridden: bool,
) -> RouterConfig {
    let mut settings = RouterConfig {
        policy: main,
        routing_key_override: RoutingKeyOverrideConfig {
            enabled: overridden,
            ..Default::default()
        },
        // No worker reports a load here: no load limit stands.
        worker_overload_protection: false,
        ..Default::default()
    };
    if let Some([prefill, decode]) = sides {
        settings.mode = RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: Some(prefill),
            decode_policy: Some(decode),
        };
    }
    settings
}

fn encode_settings() -> RouterConfig {
    let mut settings = settings(PolicyConfig::RoundRobin, None, true);
    settings.mode = RoutingMode::EncodePrefillDecode {
        encode_urls: Vec::new(),
        prefill_urls: Vec::new(),
        decode_urls: Vec::new(),
        encode_policy: None,
        prefill_policy: Some(PolicyConfig::RoundRobin),
        decode_policy: Some(PolicyConfig::RoundRobin),
    };
    settings
}

fn gateway(settings: &RouterConfig, grand_central: bool) -> PolicyRegistry {
    let config = RouterConfig {
        grand_central,
        ..settings.clone()
    };
    let (main, mode) = (&config.policy, &config.mode);
    let policies = PolicyRegistry::of_config(&config);
    if !matches!(mode, RoutingMode::Regular { .. }) {
        policies.set_side_policy(Side::Prefill, mode.get_prefill_policy(main));
        policies.set_side_policy(Side::Decode, mode.get_decode_policy(main));
    }
    assert_eq!(policies.keeps_classic_policies(), !grand_central);
    if grand_central {
        let document = config.policy_document_in_force();
        let document = document.expect("the document in force");
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        engine_on(&policies, spec);
    }
    policies
}

fn started(
    settings: &RouterConfig,
    grand_central: bool,
) -> (Arc<PolicyRegistry>, Arc<WorkerRegistry>) {
    let config = RouterConfig {
        grand_central,
        ..settings.clone()
    };
    let policies = Arc::new(PolicyRegistry::of_config(&config));
    let workers = Arc::new(regular_fleet());
    if grand_central {
        let monitor =
            WorkerMonitor::new(Arc::clone(&workers), Arc::clone(&policies), 1, false, true);
        AppContextBuilder::start_engine_by_hand(&config, None, &policies, &workers, &monitor)
            .expect("the settings' own spec");
    }
    (policies, workers)
}

fn by_source(rendered: &str) -> BTreeMap<String, u64> {
    let line = "smg_routing_key_source_total{source=\"";
    let sample = |rest: &str| {
        let (source, count) = rest.split_once("\"} ").expect("a sample's value");
        (source.to_owned(), count.parse().expect("a count"))
    };
    let samples = rendered.lines().filter_map(|l| l.strip_prefix(line));
    samples.map(sample).collect()
}

fn gains_of(placing: impl FnOnce()) -> BTreeMap<String, u64> {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, placing);
    by_source(&handle.render())
}

fn keyed() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-routing-key", HeaderValue::from_static("session-A"));
    headers
}

fn gained_over(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    pair: bool,
) -> BTreeMap<String, u64> {
    let headers = keyed();
    gains_of(|| {
        for (header, rid) in [(true, false), (false, true), (true, true), (false, false)] {
            let rid = rid.then_some("session-B");
            let inputs = PlacementInputs {
                headers: header.then_some(&headers),
                rid_key: policies.derive_rid_key(rid),
                rid,
                ..Default::default()
            };
            let placed = if pair {
                let pairs = pairs_of(registry, policies);
                let stated = Stated::nothing;
                select_pair(
                    registry, policies, MODEL, &pairs, None, None, inputs, stated, None,
                )
                .is_ok()
            } else {
                let pool = RoutingPool::HttpRegular;
                select_single(
                    registry,
                    policies,
                    MODEL,
                    pool,
                    None,
                    inputs,
                    Stated::nothing,
                )
                .is_ok()
            };
            assert!(placed, "a key in the header {header}, an id {rid:?}");
        }
    })
}

fn gained(policies: &PolicyRegistry, pair: bool) -> BTreeMap<String, u64> {
    let registry = if pair { pair_fleet() } else { regular_fleet() };
    gained_over(&registry, policies, pair)
}

fn one_keyed(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    pair: bool,
) -> (BTreeMap<String, u64>, bool) {
    let headers = keyed();
    let inputs = PlacementInputs {
        headers: Some(&headers),
        ..Default::default()
    };
    let mut placed = false;
    let gains = gains_of(|| {
        let stated = Stated::nothing;
        placed = if pair {
            let pairs = pairs_of(registry, policies);
            select_pair(
                registry, policies, MODEL, &pairs, None, None, inputs, stated, None,
            )
            .is_ok()
        } else {
            let pool = RoutingPool::HttpRegular;
            select_single(registry, policies, MODEL, pool, None, inputs, stated).is_ok()
        };
    });
    (gains, placed)
}

fn counted(header: u64, rid: u64) -> BTreeMap<String, u64> {
    BTreeMap::from([("header".to_owned(), header), ("rid".to_owned(), rid)])
}

fn by_header(count: u64) -> BTreeMap<String, u64> {
    BTreeMap::from([("header".to_owned(), count)])
}

#[test]
fn a_single_requests_key_is_counted_as_its_policy_reads_it_under_both() {
    let manual = PolicyConfig::Manual {
        eviction_interval_secs: 0,
        max_idle_secs: 0,
        assignment_mode: ManualAssignmentMode::MinLoad,
    };
    let cells = [
        (PolicyConfig::RoundRobin, true, counted(2, 1)),
        (PolicyConfig::RoundRobin, false, BTreeMap::new()),
        (manual, true, BTreeMap::new()),
        (PolicyConfig::ConsistentHashing, true, BTreeMap::new()),
    ];
    for (main, overridden, gains) in cells {
        let cell = format!("{}, the override on: {overridden}", main.name());
        let settings = settings(main, None, overridden);
        for grand_central in UNDER_BOTH {
            let gained = gained(&gateway(&settings, grand_central), false);
            assert_eq!(gained, gains, "{cell}, the option on: {grand_central}");
        }
    }
}

#[test]
fn a_pairs_key_is_counted_once_a_side_the_rule_places() {
    let round_robin = || PolicyConfig::RoundRobin;
    let manual = || PolicyConfig::Manual {
        eviction_interval_secs: 0,
        max_idle_secs: 0,
        assignment_mode: ManualAssignmentMode::MinLoad,
    };
    // The settings refuse a pair of a `manual` side and a rotation beside the override, so those
    // cells run with the override off.
    let cells = [
        ([round_robin(), round_robin()], true, counted(4, 2)),
        (
            [PolicyConfig::ConsistentHashing, round_robin()],
            true,
            counted(2, 1),
        ),
        ([manual(), manual()], true, BTreeMap::new()),
        ([round_robin(), round_robin()], false, BTreeMap::new()),
        ([round_robin(), manual()], false, BTreeMap::new()),
        ([manual(), round_robin()], false, BTreeMap::new()),
    ];
    for (sides, overridden, gains) in cells {
        let names = [sides[0].name(), sides[1].name()];
        let cell = format!("{names:?}, the override on: {overridden}");
        let settings = settings(round_robin(), Some(sides), overridden);
        for grand_central in UNDER_BOTH {
            let gained = gained(&gateway(&settings, grand_central), true);
            assert_eq!(gained, gains, "{cell}, the option on: {grand_central}");
        }
    }
}

#[test]
fn a_pair_that_waits_at_the_prefills_limit_counts_once_it_is_placed() {
    let round_robin = || PolicyConfig::RoundRobin;
    let settings = settings(round_robin(), Some([round_robin(), round_robin()]), true);
    let headers = keyed();
    let inputs = PlacementInputs {
        headers: Some(&headers),
        ..Default::default()
    };
    let runtime = tokio::runtime::Builder::new_current_thread().build();
    let runtime = runtime.expect("a runtime");
    for grand_central in UNDER_BOTH {
        let cell = format!("the option on: {grand_central}");
        let policies = gateway(&settings, grand_central);
        let registry = pair_fleet();
        let pairs = pairs_of(&registry, &policies);
        let admission = PrefillAdmission::new(1, 0, Duration::ZERO);
        let waits = || {
            let mut waits = None;
            let asked = admission.admit(None, |limit: &PrefillSelectionContext<'_>| {
                let stated = Stated::nothing;
                let limit = Some(limit);
                let pair = select_pair(
                    &registry, &policies, MODEL, &pairs, None, limit, inputs, stated, None,
                );
                waits = Some(pair.err().is_some_and(|failure| failure.is_at_capacity()));
                PrefillAdmissionAttempt::<()>::Unavailable
            });
            assert!(runtime.block_on(asked).is_err());
            waits
        };
        for prefill in pairs.prefill.iter() {
            prefill.increment_load();
        }
        let waiting = gains_of(|| {
            for _ in 0..3 {
                assert_eq!(waits(), Some(true), "{cell}: the pair waits");
            }
        });
        assert_eq!(waiting, BTreeMap::new(), "{cell}: three asks of the wait");
        for prefill in pairs.prefill.iter() {
            prefill.decrement_load();
        }
        let placed = gains_of(|| assert_eq!(waits(), Some(false), "{cell}: the pair is placed"));
        assert_eq!(placed, by_header(2), "{cell}: the pair placed");
    }
}

#[test]
fn an_encode_request_counts_its_pairs_two_sides_once() {
    let settings = encode_settings();
    for encoder in [true, false] {
        let cell = format!("an encoder stands: {encoder}");
        let registry = if encoder {
            encode_fleet()
        } else {
            pair_fleet()
        };
        let policies = gateway(&settings, true);
        let engine = policies.engine().expect("the engine is on");
        let held = registry.get_routing_snapshot(MODEL);
        let pairs = pairs_of(&registry, &policies);
        let keys = [Identity::plain("an item")];
        let mut items = EncodeItems::default();
        items.keys = &keys;
        let encode = EncodeAsk {
            retained: None,
            generation: &held,
            columns: held.encode_columns(false, false, rendezvous),
            items,
            media: MediaCounts::default(),
            references: References::None,
            kept: None,
        };
        let headers = keyed();
        let inputs = PlacementInputs {
            headers: Some(&headers),
            ..Default::default()
        };
        let stated = Stated::nothing;
        let mut encoders = 0;
        let asked = gains_of(|| {
            let placed = pair_and_encoders_by_engine(
                engine,
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                inputs,
                stated,
                Some(encode),
                |placement| encoders = placement.encoders.workers().len(),
                None,
            );
            let verdict = placed.err().map(|miss| miss.into_failure(MODEL).verdict);
            let missed = matches!(verdict, Some(PlacementFailure::Unavailable));
            assert_eq!(verdict.is_none(), encoder, "{cell}: {verdict:?}");
            assert_eq!(missed, !encoder, "{cell}: {verdict:?}");
        });
        if encoder {
            assert_eq!(encoders, 1, "{cell}: an encoder an item");
            assert_eq!(asked, by_header(2), "{cell}: the engine's one call");
            continue;
        }
        assert_eq!(asked, BTreeMap::new(), "{cell}: the engine's miss");
        let alone = one_keyed(&registry, &policies, true);
        assert_eq!(alone, (by_header(2), true), "{cell}: the pair's own ask");
    }
}

#[test]
fn classic_an_encode_request_counts_its_pairs_two_sides() {
    let policies = gateway(&encode_settings(), false);
    let own = one_keyed(&encode_fleet(), &policies, true);
    assert_eq!(own, (by_header(2), true));
}

#[test]
fn a_single_request_refused_ahead_of_its_policy_counts_nothing() {
    let prefix_hash = PolicyConfig::PrefixHash {
        prefix_token_count: 256,
        load_factor: 1.25,
        balance_abs_threshold: 10,
        cache_boundaries: Vec::new(),
    };
    let cells = [(PolicyConfig::RoundRobin, false), (prefix_hash, true)];
    for (main, served) in cells {
        let name = main.name();
        let settings = settings(main, None, true);
        for grand_central in UNDER_BOTH {
            let cell = format!("{name}, a worker serves: {served}, the option on: {grand_central}");
            let policies = gateway(&settings, grand_central);
            let registry = if served {
                regular_fleet()
            } else {
                WorkerRegistry::new()
            };
            if served {
                let placed = one_keyed(&registry, &policies, false);
                assert_eq!(placed, (by_header(1), true), "{cell}: placed");
            }
            for worker in registry.get_all() {
                worker.set_status(WorkerStatus::NotReady);
            }
            let refused = one_keyed(&registry, &policies, false);
            assert_eq!(refused, (BTreeMap::new(), false), "{cell}: refused");
        }
    }
}

#[test]
fn a_pair_an_overloaded_pools_default_places_counts_no_side_the_default_placed() {
    let round_robin = || PolicyConfig::RoundRobin;
    let settings = settings(round_robin(), Some([round_robin(), round_robin()]), true);
    let cells = [
        (["grpc://p:1", "grpc://p:2"], BTreeMap::new()),
        (["grpc://d:1", "grpc://d:2"], by_header(1)),
    ];
    for (over, gains) in cells {
        for grand_central in UNDER_BOTH {
            let cell = format!("{over:?} over the thresholds, the option on: {grand_central}");
            let policies = gateway(&settings, grand_central);
            let registry = pair_fleet();
            for url in over {
                let worker = registry.get_by_url(url).expect("registered");
                registry.set_worker_overloaded(&worker, true);
            }
            let (gained, placed) = one_keyed(&registry, &policies, true);
            assert!(placed, "{cell}: the pair is placed");
            assert_eq!(gained, gains, "{cell}");
        }
    }
}

#[tokio::test]
async fn a_labelled_models_key_is_counted_by_the_models_own_policy() {
    let cells = [
        (
            PolicyConfig::RoundRobin,
            "consistent_hashing",
            BTreeMap::new(),
            counted(2, 1),
        ),
        (
            PolicyConfig::ConsistentHashing,
            "round_robin",
            counted(2, 1),
            BTreeMap::new(),
        ),
    ];
    for (main, label, labelled, unlabelled) in cells {
        let cell = format!("{} with a label of {label}", main.name());
        let settings = settings(main, None, true);
        for grand_central in UNDER_BOTH {
            let (policies, workers) = started(&settings, grand_central);
            policies.on_worker_added(MODEL, Some(label));
            let with_label = gained_over(&workers, &policies, false);
            policies.on_model_unserved(MODEL);
            policies.on_worker_added(MODEL, None);
            let without = gained_over(&workers, &policies, false);
            let cell = format!("{cell}, the option on: {grand_central}");
            assert_eq!(with_label, labelled, "{cell}");
            assert_eq!(without, unlabelled, "{cell}, the label gone");
        }
    }
}

fn overridden_and_default_beside_a_spec() -> [RouterConfig; 2] {
    let mut overridden = settings(PolicyConfig::RoundRobin, None, true);
    overridden.worker_overload_protection = true;
    let document = overridden.unreported().policy_document();
    let document = document.expect("the settings' own document");
    overridden.policy_spec = Some(document.clone());
    let defaults = RouterConfig {
        policy_spec: Some(document),
        ..Default::default()
    };
    [overridden, defaults]
}

#[test]
fn beside_a_supplied_spec_the_key_is_counted_as_the_specs_rule_reads_it() {
    let [overridden, defaults] = overridden_and_default_beside_a_spec();
    let gained = gained(&gateway(&overridden, true), false);
    assert_eq!(gained, counted(2, 1), "the settings' own document");
    let engine = one_keyed(&regular_fleet(), &gateway(&defaults, true), false);
    assert_eq!(engine, (by_header(1), true), "the supplied spec's rule");
}

#[test]
fn classic_beside_a_supplied_spec_the_key_is_counted_as_the_settings_read_it() {
    let [overridden, defaults] = overridden_and_default_beside_a_spec();
    let gained = gained(&gateway(&overridden, false), false);
    assert_eq!(gained, counted(2, 1));
    let own = one_keyed(&regular_fleet(), &gateway(&defaults, false), false);
    assert_eq!(own, (BTreeMap::new(), true), "the default settings");
}

/// What a keyed request counts over a pool that is down, or over its thresholds.
fn answered_ahead_of_the_rules_read(
    grand_central: bool,
    pair: bool,
    over: bool,
) -> BTreeMap<String, u64> {
    let round_robin = || PolicyConfig::RoundRobin;
    let registry = if pair { pair_fleet() } else { regular_fleet() };
    for worker in registry.get_all() {
        if over {
            registry.set_worker_overloaded(&worker, true);
        } else {
            worker.set_status(WorkerStatus::NotReady);
        }
    }
    let sides = pair.then(|| [round_robin(), round_robin()]);
    let policies = gateway(&settings(round_robin(), sides, true), grand_central);
    let (gained, placed) = one_keyed(&registry, &policies, pair);
    assert_eq!(placed, over, "a pair: {pair}, over the thresholds: {over}");
    gained
}

#[test]
fn a_single_request_answered_ahead_of_the_rules_read_counts_nothing() {
    for (pair, over) in [(false, false), (false, true), (true, false)] {
        let gained = answered_ahead_of_the_rules_read(true, pair, over);
        assert_eq!(gained, BTreeMap::new(), "a pair: {pair}, over: {over}");
    }
}

#[test]
fn classic_a_single_request_answered_ahead_of_the_rules_read_counts_in_its_own_pass() {
    let of = |pair, over| answered_ahead_of_the_rules_read(false, pair, over);
    assert_eq!(of(false, false), by_header(1), "the pool is down");
    assert_eq!(of(false, true), by_header(1), "the pool is over");
    assert_eq!(of(true, false), BTreeMap::new(), "a pair, its pools down");
}
