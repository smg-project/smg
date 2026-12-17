//! The sticky override's count of a routing key's source
//! (`smg_routing_key_source_total`) where Grand Central places a request:
//! the gateway counts by what the engine's answer states of each side it
//! placed. A case here places the same requests under the gateway's own
//! policies and under the engine, and holds what the series gains equal by
//! source. The last case holds one family where the two differ.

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
    tests::{engine_on, pairs_of, pd_registry, MODEL},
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

/// Two regular workers.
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

/// Two prefills and two decodes on one KV transport.
fn pair_fleet() -> WorkerRegistry {
    pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ])
}

/// The workers of [`pair_fleet`] with one encoder beside them.
fn encode_fleet() -> WorkerRegistry {
    pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://e:1", WorkerType::Encode, None),
    ])
}

/// The end of the encode handoff each worker of [`encode_fleet`] states:
/// an encoder and a prefill meet at a rendezvous.
fn rendezvous(_: &dyn Worker) -> EncodeOffer {
    let mut offer = EncodeOffer::default();
    offer.handoff = EncodeHandoff::Rendezvous;
    offer
}

/// The settings of a cell: its main policy, the policies of a pair's two
/// sides where it places pairs, and the sticky override on or off.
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

/// The settings of a gateway that places encode requests under the
/// override: round robin on a pair's two sides, and the encode side's
/// default policy.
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

/// The registry a gateway's start makes of `settings` with the option on
/// or off, a pair's sides named as its routers name them at their build.
/// Under the option it is handed an engine over the spec in force: the
/// settings' own, or the one the settings were supplied.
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

/// The registry of a gateway started over `settings` as a start starts
/// it, with its two regular workers. Under the option the start hands the
/// maker of the specs a worker's `policy` label builds.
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

/// The series' count by source as a recorder renders it.
fn by_source(rendered: &str) -> BTreeMap<String, u64> {
    let line = "smg_routing_key_source_total{source=\"";
    let sample = |rest: &str| {
        let (source, count) = rest.split_once("\"} ").expect("a sample's value");
        (source.to_owned(), count.parse().expect("a count"))
    };
    let samples = rendered.lines().filter_map(|l| l.strip_prefix(line));
    samples.map(sample).collect()
}

/// What the series gains while `placing` runs, by source.
fn gains_of(placing: impl FnOnce()) -> BTreeMap<String, u64> {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, placing);
    by_source(&handle.render())
}

/// A request's headers with a key in the routing-key header.
fn keyed() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-routing-key", HeaderValue::from_static("session-A"));
    headers
}

/// What four requests over `registry` gain the series under `policies`,
/// by source: a key in the routing-key header, a request with an id of its
/// own, both, and neither. A request states its id as a route states it:
/// the key the gateway's override derives from it, and the id itself, from
/// which the engine derives its own. Each is a single request, or a pair
/// where `pair`, and each is placed.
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

/// [`gained_over`] a fleet of its own: two regular workers, or two pairs
/// where `pair`.
fn gained(policies: &PolicyRegistry, pair: bool) -> BTreeMap<String, u64> {
    let registry = if pair { pair_fleet() } else { regular_fleet() };
    gained_over(&registry, policies, pair)
}

/// What one request with a key in the routing-key header gains the series
/// under `policies` over `registry`, by source, and whether it was placed:
/// a single request, or a pair where `pair`.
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

/// A count of the two sources.
fn counted(header: u64, rid: u64) -> BTreeMap<String, u64> {
    BTreeMap::from([("header".to_owned(), header), ("rid".to_owned(), rid)])
}

/// A count of a header's key alone.
fn by_header(count: u64) -> BTreeMap<String, u64> {
    BTreeMap::from([("header".to_owned(), count)])
}

/// A single request's key is counted by its source where the override's
/// rule places the settings' main policy, and a header's key goes before
/// the id's. Nothing is counted with the override off, nor under either
/// policy that reads the key itself. Under the option the series gains
/// what it gains under the gateway's own policy.
#[test]
fn a_single_requests_key_is_counted_as_the_gateways_own_policy_counts_it() {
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
        let own = gained(&gateway(&settings, false), false);
        assert_eq!(own, gains, "{cell}: the gateway's own policy");
        let engine = gained(&gateway(&settings, true), false);
        assert_eq!(engine, own, "{cell}: under the option");
    }
}

/// A pair's key is counted once for each side whose policy the override's
/// rule places: twice a request where both sides run such a policy, once
/// where one side reads the key itself, and never where both sides do or
/// with the override off. Under the option the series gains what it gains
/// under the gateway's own policies.
///
/// Two cells part the two sides' pickers: one side runs `manual`, whose
/// own rule places it, and the other a rotation, with the override off
/// (beside the override the settings refuse such a pair). The engine reads
/// each side under that side's own profile, so neither states the key.
#[test]
fn a_pairs_key_is_counted_once_a_side_the_rule_places() {
    let round_robin = || PolicyConfig::RoundRobin;
    let manual = || PolicyConfig::Manual {
        eviction_interval_secs: 0,
        max_idle_secs: 0,
        assignment_mode: ManualAssignmentMode::MinLoad,
    };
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
        let own = gained(&gateway(&settings, false), true);
        assert_eq!(own, gains, "{cell}: the gateway's own policies");
        let engine = gained(&gateway(&settings, true), true);
        assert_eq!(engine, own, "{cell}: under the option");
    }
}

/// A keyed pair asked while every prefill stands at its admission limit
/// counts nothing, however often its route asks: the gateway's own pass
/// asks no policy of such a pair, and under the option the wait's answer
/// states no key. Placed at last, the pair counts once a side. Under the
/// option the series gains what it gains under the gateway's own policies.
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
    for grand_central in [false, true] {
        let cell = format!("the option on: {grand_central}");
        let policies = gateway(&settings, grand_central);
        let registry = pair_fleet();
        let pairs = pairs_of(&registry, &policies);
        let admission = PrefillAdmission::new(1, 0, Duration::ZERO);
        // One ask under the admission's limit: whether the pair waits for a
        // prefill's slot.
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

/// An encode request's key is counted once for each side of its pair the
/// rule places, and no item counts. The gateway's own stage asks the
/// pair's placement for the pair, and its encode policy for each item with
/// no key of the request's. Under the option one call of the engine places
/// the pair and each item's encoder, and its answer states the pair's two
/// sides. An encode request the engine misses counts nothing at that ask:
/// its stage names a gap of the fleet or asks for the request's pair
/// alone, and that ask counts the pair's two sides, once.
#[test]
fn an_encode_request_counts_its_pairs_two_sides_once() {
    let settings = encode_settings();
    let own = one_keyed(&encode_fleet(), &gateway(&settings, false), true);
    assert_eq!(own, (by_header(2), true), "the gateway's own pair");
    // With an encoder the engine places the item, and with none it misses.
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

/// A keyed single request refused ahead of its policy counts nothing: a
/// model no worker serves, and a fleet with no worker ready under a policy
/// the gateway's own pass filters the candidates for, which is then asked
/// of nobody. Under the option a refusal states no key. The same fleet,
/// ready, counts the request once either way.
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
        for grand_central in [false, true] {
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

/// A keyed pair with a pool whose every worker is over the overload
/// thresholds counts the side a policy placed and no side the load default
/// placed. With every prefill over them the gateway's own pass pairs by
/// load and asks neither policy: nothing is counted. With every decode
/// over them it asks the prefill's policy and takes the least loaded of
/// the pick's partners: the prefill's side is counted alone. Under the
/// option the series gains what it gains under the gateway's own policies.
#[test]
fn a_pair_an_overloaded_pools_default_places_counts_no_side_the_default_placed() {
    let round_robin = || PolicyConfig::RoundRobin;
    let settings = settings(round_robin(), Some([round_robin(), round_robin()]), true);
    let cells = [
        (["grpc://p:1", "grpc://p:2"], BTreeMap::new()),
        (["grpc://d:1", "grpc://d:2"], by_header(1)),
    ];
    for (over, gains) in cells {
        let placed = [false, true].map(|grand_central| {
            let cell = format!("{over:?} over the thresholds, the option on: {grand_central}");
            let policies = gateway(&settings, grand_central);
            let registry = pair_fleet();
            for url in over {
                let worker = registry.get_by_url(url).expect("registered");
                registry.set_worker_overloaded(&worker, true);
            }
            let (gained, placed) = one_keyed(&registry, &policies, true);
            assert!(placed, "{cell}: the pair is placed");
            gained
        });
        let [own, engine] = placed;
        assert_eq!(own, gains, "{over:?}: the gateway's own");
        assert_eq!(engine, own, "{over:?}: under the option");
    }
}

/// A model whose workers' `policy` label gives it a policy of its own is
/// counted by that policy, as the gateway's own pass asks the model's
/// policy. A label of a policy that reads the key itself silences the
/// model under a main policy the rule places, and a label the rule places
/// counts the model under a main policy that reads the key itself. The
/// model's last worker takes the label with it. Under the option the
/// series gains what it gains under the gateway's own policies.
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
        let gains = [false, true].map(|grand_central| {
            let (policies, workers) = started(&settings, grand_central);
            policies.on_worker_added(MODEL, Some(label));
            let with_label = gained_over(&workers, &policies, false);
            policies.on_model_unserved(MODEL);
            policies.on_worker_added(MODEL, None);
            (with_label, gained_over(&workers, &policies, false))
        });
        let [own, engine] = gains;
        assert_eq!(own, (labelled, unlabelled), "{cell}: the gateway's own");
        assert_eq!(engine, own, "{cell}: under the option");
    }
}

/// Beside a supplied policy spec the series counts what that spec's rule
/// reads. Supplied the spec the settings mean themselves, a gateway counts
/// under the option what its own policy counts. Supplied that spec beside
/// the default settings, which leave the override off, it counts by the
/// spec, where its own policy reads no spec and counts nothing.
#[test]
fn beside_a_supplied_spec_the_key_is_counted_as_the_specs_rule_reads_it() {
    let mut overridden = settings(PolicyConfig::RoundRobin, None, true);
    overridden.worker_overload_protection = true;
    let document = overridden.unreported().policy_document();
    let document = document.expect("the settings' own document");
    overridden.policy_spec = Some(document.clone());
    let own = gained(&gateway(&overridden, false), false);
    assert_eq!(own, counted(2, 1), "the gateway's own policy");
    let engine = gained(&gateway(&overridden, true), false);
    assert_eq!(engine, own, "under the option");

    let defaults = RouterConfig {
        policy_spec: Some(document),
        ..Default::default()
    };
    let own = one_keyed(&regular_fleet(), &gateway(&defaults, false), false);
    assert_eq!(own, (BTreeMap::new(), true), "the default settings' own");
    let engine = one_keyed(&regular_fleet(), &gateway(&defaults, true), false);
    assert_eq!(engine, (by_header(1), true), "the supplied spec's rule");
}

/// Where the two differ, held as it stands: a keyed single request that
/// is answered ahead of the override's read, under a policy that filters
/// availability itself. The gateway's own pass hands such a policy the
/// candidates as they were drawn, and its sticky selection counts the key
/// at its entry, whatever follows: a refusal where no worker is ready, and
/// the load default's worker where every worker is over the overload
/// thresholds. Under the option the engine answers both ahead of its
/// rule's read, and neither answer states a key. A pair no worker is open
/// for counts nothing either way: the gateway's own pass asks its policies
/// of open workers alone.
#[test]
fn a_single_request_answered_ahead_of_the_rules_read_counts_by_the_gateways_own_pass_alone() {
    let round_robin = || PolicyConfig::RoundRobin;
    // A cell's fleet: no worker ready, or every worker over the thresholds.
    let fleet = |pair: bool, over: bool| {
        let registry = if pair { pair_fleet() } else { regular_fleet() };
        for worker in registry.get_all() {
            if over {
                registry.set_worker_overloaded(&worker, true);
            } else {
                worker.set_status(WorkerStatus::NotReady);
            }
        }
        registry
    };
    let cells = [
        (false, false, by_header(1)),
        (false, true, by_header(1)),
        (true, false, BTreeMap::new()),
    ];
    for (pair, over, own_gains) in cells {
        let cell = format!("a pair: {pair}, over the thresholds: {over}");
        let sides = pair.then(|| [round_robin(), round_robin()]);
        let settings = settings(round_robin(), sides, true);
        let answered = [false, true].map(|grand_central| {
            let policies = gateway(&settings, grand_central);
            let (gained, placed) = one_keyed(&fleet(pair, over), &policies, pair);
            assert_eq!(placed, over, "{cell}, the option on: {grand_central}");
            gained
        });
        let [own, engine] = answered;
        assert_eq!(own, own_gains, "{cell}: the gateway's own");
        assert_eq!(engine, BTreeMap::new(), "{cell}: under the option");
    }
}
