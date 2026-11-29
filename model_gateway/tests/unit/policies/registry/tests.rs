use std::time::{Duration, Instant};

use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};
use smg_grand_central::document::{AppliedSpec, Pairing, PolicySpec};
use smg_worker::{
    identity::basic::{Worker, WorkerLoadGuard, WorkerType},
    load::state::LoadSnapshot,
    test_support::{ready_worker, worker_with_model_aliases},
};
use tokio::sync::watch;
use tracing_test::traced_test;

use super::*;
use crate::{
    config::RoutingMode,
    policies::{
        hash_ring::HashRing, test_support::headers_with_routing_key, BucketConfig, BucketPolicy,
        CacheAwareConfig, CacheAwarePolicy, LeastLoadPolicy, SelectWorkerInfo,
    },
    routers::common::snapshot::test_support::worker_of,
};

/// Every step that makes a classic policy or hands the registry one: a
/// model's own policy by a worker's label, a model that takes the
/// default, each side's policy, a policy handed whole and the rank
/// policy.
fn every_making_step(registry: &PolicyRegistry) {
    registry.on_worker_added("labelled", Some("power_of_two"));
    registry.on_worker_added("plain", None);
    for side in [Side::Prefill, Side::Decode, Side::Encode] {
        registry.set_side_policy(side, &PolicyConfig::RoundRobin);
    }
    registry.set_decode_policy(PolicyFactory::create_from_config(&PolicyConfig::Random));
    registry.set_dp_rank_policy(Arc::new(crate::policies::MinimumTokensPolicy::new(None)));
}

/// Where Grand Central places the requests the registry makes no
/// classic policy object and keeps none it is handed. The same steps
/// count eight under the classic policies: the default and the
/// override's pin table at the start, then the labelled model's policy,
/// the three sides', the one handed whole and the rank policy.
#[test]
fn a_registry_made_for_the_engine_makes_no_classic_policy_object() {
    let classic = PolicyRegistry::with_override(PolicyConfig::RoundRobin, enabled_override());
    assert_eq!(classic.classic_made_or_asked(), 2);
    every_making_step(&classic);
    assert_eq!(classic.classic_made_or_asked(), 8);

    let engine = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, enabled_override());
    every_making_step(&engine);
    assert_eq!(engine.classic_made_or_asked(), 0);
    assert!(engine.get_policy("labelled").is_none());
    assert!(engine.get_dp_rank_policy().is_none());
    // The settings' word on the routing-key override stands, with no
    // pin table behind it.
    assert!(engine.routing_key_override_enabled());
    assert_eq!(engine.derive_rid_key(Some("session-A")), Some("session-A"));
    assert_eq!(classic.derive_rid_key(Some("session-A")), Some("session-A"));
    // A worker's guard tells a policy of the request's end under the
    // classic policies alone.
    assert!(Arc::new(classic).worker_completion_sink().is_some());
    assert!(Arc::new(engine).worker_completion_sink().is_none());
}

/// A request that reaches the stand-in is placed nowhere, whichever
/// accessor handed the stand-in out: its route answers that no worker
/// is available and sends nothing, and the registry counts it. A
/// classic policy places the same workers.
#[test]
fn the_stand_in_of_a_registry_made_for_the_engine_places_no_request() {
    let workers = vec![
        worker_of("http://w1", WorkerType::Regular),
        worker_of("http://w2", WorkerType::Regular),
    ];
    let info = SelectWorkerInfo::default();
    let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let placed = classic.get_default_policy().select_worker(&workers, &info);
    assert!(placed.is_some());

    let engine = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, enabled_override());
    for policy in [
        engine.get_default_policy(),
        engine.get_policy_or_default("any-model"),
        engine.get_prefill_policy(),
        engine.get_decode_policy(),
        engine.get_encode_policy(),
        engine.on_worker_added("any-model", Some("round_robin")),
    ] {
        let before = engine.classic_made_or_asked();
        assert_eq!(policy.select_worker(&workers, &info), None);
        assert_eq!(engine.select_worker(&policy, &workers, &info), None);
        assert_eq!(engine.classic_made_or_asked(), before + 2);
    }
}

/// The stand-in answers the two text questions from the registry's
/// stored bits, so a reader that asks the object a getter handed it
/// reads what the registry stored. The one in the two side slots reads
/// the pairs' own bits: the pair's text question, which asks the two
/// side getters' objects, follows those and not the document's.
#[test]
fn the_stand_in_answers_the_text_questions_from_the_registrys_stored_bits() {
    let engine = PolicyRegistry::for_engine(
        PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096),
        RoutingKeyOverrideConfig::default(),
    );
    let stand_in = engine.get_default_policy();
    let sides = [engine.get_prefill_policy(), engine.get_decode_policy()];
    let answers = |policy: &Arc<dyn LoadBalancingPolicy>| {
        (
            policy.needs_request_text(),
            policy.needs_request_text_with_tokens(),
        )
    };
    assert_eq!(answers(&stand_in), (false, false));
    assert!(!engine.pair_needs_request_text());

    // The document's bits: a pair's two sides do not read them.
    engine.text_needs.store(TextNeeds::TEXT, Ordering::Release);
    assert_eq!(answers(&stand_in), (true, false));
    assert!(engine.any_policy_needs_request_text(None));
    assert_eq!(sides.each_ref().map(answers), [(false, false); 2]);
    assert!(!engine.pair_needs_request_text());

    // The pairs' own bits: each side's object reads them.
    let text = TextNeeds::TEXT;
    engine.pair_text_needs.store(text, Ordering::Release);
    assert_eq!(sides.each_ref().map(answers), [(true, false); 2]);
    assert!(engine.pair_needs_request_text());

    let both = TextNeeds::TEXT | TextNeeds::TEXT_WITH_TOKENS;
    engine.text_needs.store(both, Ordering::Release);
    assert_eq!(answers(&engine.get_encode_policy()), (true, true));
    assert_eq!(engine.classic_made_or_asked(), 0);
}

/// Under Grand Central the load poll follows what the document in
/// force reads and a worker's cache-event stream what its own binding
/// reads, whatever policy the classic settings name, and nothing is
/// asked before an engine stands.
#[test]
fn under_the_engine_loads_and_cache_events_follow_the_document() {
    let asked = |settings: PolicyConfig, preset: &str| {
        let registry = PolicyRegistry::for_engine(settings, RoutingKeyOverrideConfig::default());
        let worker = worker_of("http://w1:8000", WorkerType::Regular);
        let ask = |registry: &PolicyRegistry| {
            (
                LoadConsumer::needs_loads(registry),
                registry.worker_needs_kv_events(worker.as_ref()),
            )
        };
        assert_eq!(ask(&registry), (false, false));
        let document = PolicySpec::preset(preset).expect("a stock preset");
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        registry.set_engine(Box::leak(Box::new(InProcess::new(spec))));
        assert_eq!(registry.classic_made_or_asked(), 0);
        ask(&registry)
    };
    let cache_aware = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
    assert_eq!(asked(cache_aware, "round_robin"), (false, false));
    assert_eq!(asked(PolicyConfig::RoundRobin, "cache_aware"), (true, true));
}

/// Under Grand Central a supplied document's pairing is the mode
/// the registry answers, by which every pair route reads its pair
/// index: the engine pairs within the classes that index states. The
/// configuration's own mode stands with the option off, and under the
/// document the routing settings mean, which states that mode.
#[test]
fn under_the_engine_a_supplied_documents_pairing_is_the_registrys() {
    let pair_mode = || RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: None,
        decode_policy: None,
    };
    assert_eq!(
        RouterConfig::default().pd_pairing_mode,
        PdPairingMode::Lenient
    );
    for (pairing, mode) in [
        (Pairing::Off, PdPairingMode::Off),
        (Pairing::Lenient, PdPairingMode::Lenient),
        (Pairing::Strict, PdPairingMode::Strict),
    ] {
        let mut document =
            PolicySpec::pair_presets("round_robin", "round_robin").expect("paired presets");
        document.plans.pd_pair.pairing = pairing;
        let supplied = RouterConfig {
            mode: pair_mode(),
            grand_central: true,
            policy_spec: Some(document.clone()),
            ..RouterConfig::default()
        };
        // The document is the one in force beside the default settings.
        assert_eq!(supplied.policy_document_in_force(), Ok(document));
        assert_eq!(PolicyRegistry::of_config(&supplied).pd_pairing_mode(), mode);
        // With the option off no document is in force.
        let off = RouterConfig {
            grand_central: false,
            ..supplied
        };
        assert_eq!(
            PolicyRegistry::of_config(&off).pd_pairing_mode(),
            PdPairingMode::Lenient
        );
    }
    let settings = RouterConfig {
        mode: pair_mode(),
        grand_central: true,
        pd_pairing_mode: PdPairingMode::Strict,
        ..RouterConfig::default()
    };
    assert_eq!(
        PolicyRegistry::of_config(&settings).pd_pairing_mode(),
        PdPairingMode::Strict
    );
}

/// The registry of a gateway that was supplied a policy document knows
/// it ([`PolicyRegistry::runs_supplied_document`]), with the document's
/// path beside it or without. One made of the routing settings alone
/// does not, with Grand Central on or off. Neither does one
/// beside a document that the option leaves unread, nor one beside a
/// path whose document was not loaded: the document in force there is
/// the one the routing settings mean.
#[test]
fn a_registry_knows_whether_its_gateway_runs_a_supplied_document() {
    let on = RouterConfig {
        grand_central: true,
        ..RouterConfig::default()
    };
    let supplied = RouterConfig {
        policy_spec: Some(PolicySpec::preset("round_robin").expect("a stock preset")),
        ..on.clone()
    };
    let path = || Some("policy.yaml".to_owned());
    let read_from_its_path = RouterConfig {
        policy_spec_path: path(),
        ..supplied.clone()
    };
    let not_loaded = RouterConfig {
        policy_spec_path: path(),
        ..on.clone()
    };
    assert_eq!(
        not_loaded.policy_document_in_force(),
        not_loaded.policy_document(),
        "the settings' document"
    );
    let unread = RouterConfig {
        grand_central: false,
        ..supplied.clone()
    };
    let knows = |config: &RouterConfig| PolicyRegistry::of_config(config).runs_supplied_document();
    assert_eq!([&supplied, &read_from_its_path].map(knows), [true, true]);
    let settings_alone = [&on, &RouterConfig::default(), &unread, &not_loaded].map(knows);
    assert_eq!(settings_alone, [false; 4]);
    assert!(!PolicyRegistry::new(PolicyConfig::RoundRobin).runs_supplied_document());
}

/// The static needs the host answers before any request exists: a
/// cache-aware default policy reads the request text, the load poll and
/// a regular worker's KV events, and the pair's text question is the two
/// pair policies'.
#[test]
fn a_cache_aware_default_needs_the_text_the_load_poll_and_the_kv_events() {
    let registry = PolicyRegistry::new(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
    let regular = worker_of("http://w1:8000", WorkerType::Regular);
    assert!(registry.any_policy_needs_request_text(None));
    assert!(registry.needs_backend_loads());
    assert!(registry.worker_needs_kv_events(regular.as_ref()));
    assert!(registry.pair_needs_request_text());
}

/// Under Grand Central a worker's stream and a pair request's text
/// follow what their own decisions read, a side at a time, as the
/// classic answers follow the side policies. Under a document of two
/// families the pair's binding asks nothing of a regular worker, and the
/// binding behind it nothing of a pair. The stored text answer, which a
/// single route reads with no model at hand, stays the document's.
#[test]
fn under_the_engine_a_stream_and_a_pairs_text_follow_their_own_decisions() {
    let cache_aware = || PolicyConfig::cache_aware(0.3, 64, 1.5, 120, 67_108_864);
    let round_robin = || PolicyConfig::RoundRobin;
    let under = |mode: RoutingMode, main: PolicyConfig, pairs_of: Option<&str>| {
        let settings = RouterConfig {
            mode,
            policy: main,
            ..RouterConfig::default()
        };
        let registry = PolicyRegistry::for_engine(
            settings.policy.clone(),
            settings.routing_key_override.clone(),
        );
        let mut document = settings.policy_document().expect("the settings' document");
        if let Some(model) = pairs_of {
            document.bindings[0].matcher.model = model.to_owned();
        }
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        registry.set_engine(Box::leak(Box::new(InProcess::new(spec))));
        registry
    };
    let pairs = |prefill: PolicyConfig, decode: PolicyConfig| RoutingMode::PrefillDecode {
        prefill_urls: Vec::new(),
        decode_urls: Vec::new(),
        prefill_policy: Some(prefill),
        decode_policy: Some(decode),
    };
    let asked = |registry: &PolicyRegistry| {
        let stream =
            |kind| registry.worker_needs_kv_events(worker_of("grpc://w:9000", kind).as_ref());
        (
            [
                stream(WorkerType::Prefill),
                stream(WorkerType::Decode),
                stream(WorkerType::Regular),
                stream(WorkerType::Encode),
            ],
            registry.pair_needs_request_text(),
            registry.any_policy_needs_request_text(None),
        )
    };
    // Round-robin sides under a cache-aware main policy: the pair reads
    // no cache event and no text. The binding behind it is every other
    // phase's, and reads both.
    let quiet_pairs = under(pairs(round_robin(), round_robin()), cache_aware(), None);
    let streams = [false, false, true, true];
    assert_eq!(asked(&quiet_pairs), (streams, false, true));
    // The other way round.
    let reading_pairs = under(pairs(cache_aware(), cache_aware()), round_robin(), None);
    let streams = [true, true, false, false];
    assert_eq!(asked(&reading_pairs), (streams, true, true));
    assert_eq!(quiet_pairs.classic_made_or_asked(), 0);
    // One side that reads: its own workers stream, and the pair's text is
    // read whichever side it is.
    let reading_prefill = under(pairs(cache_aware(), round_robin()), round_robin(), None);
    let streams = [true, false, false, false];
    assert_eq!(asked(&reading_prefill), (streams, true, true));
    let reading_decode = under(pairs(round_robin(), cache_aware()), round_robin(), None);
    let streams = [false, true, false, false];
    assert_eq!(asked(&reading_decode), (streams, true, true));
    // A second engine is not taken: every answer stays the first one's.
    let quiet = RouterConfig {
        mode: pairs(round_robin(), round_robin()),
        policy: cache_aware(),
        ..RouterConfig::default()
    };
    let document = quiet.policy_document().expect("the settings' document");
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    reading_decode.set_engine(Box::leak(Box::new(InProcess::new(spec))));
    assert_eq!(asked(&reading_decode), (streams, true, true));

    // A pair binding of one model that reads, ahead of a quiet binding
    // of every model. The pair's answer names no model, so the text is
    // read. A stream is its worker's model's: a prefill worker of that
    // model streams, and one of another model does not.
    let one_models = under(
        pairs(cache_aware(), cache_aware()),
        round_robin(),
        Some("m"),
    );
    assert_eq!(asked(&one_models), ([false; 4], true, true));
    let its_own = worker_with_model_aliases("grpc://m:9000", "m", &[], WorkerType::Prefill);
    assert!(one_models.worker_needs_kv_events(its_own.as_ref()));

    // Three sides are one binding, and its encode phase is the encode
    // side's own: an encode worker alone streams.
    let three_sides = RoutingMode::EncodePrefillDecode {
        encode_urls: Vec::new(),
        prefill_urls: Vec::new(),
        decode_urls: Vec::new(),
        encode_policy: Some(cache_aware()),
        prefill_policy: Some(round_robin()),
        decode_policy: Some(round_robin()),
    };
    let reading_encode = under(three_sides, round_robin(), None);
    let streams = [false, false, false, true];
    assert_eq!(asked(&reading_encode), (streams, false, true));
}

/// An encode worker's KV-event question is the encode policy's own
/// answer, not the default policy's: the encode policy places the
/// requests on it.
#[test]
fn an_encode_workers_kv_event_need_is_the_encode_policys_own() {
    let encode = worker_of("grpc://encode:9000", WorkerType::Encode);
    let regular = worker_of("http://w1:8000", WorkerType::Regular);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    // The encode router publishes the mode's encode policy at start-up.
    policies.set_encode_policy(cache_aware_policy());
    assert!(
        policies.worker_needs_kv_events(encode.as_ref()),
        "the encode policy reads the KV events"
    );
    assert!(
        !policies.worker_needs_kv_events(regular.as_ref()),
        "the round-robin default reads none"
    );
}

fn cache_aware_policy() -> Arc<dyn LoadBalancingPolicy> {
    Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    }))
}

#[test]
fn override_eligibility_skips_key_native_policies() {
    // Policies that already honor X-SMG-Routing-Key are skipped; others (incl.
    // prefix_hash, which routes by tokens) get the sticky override.
    let honors = |name: &str| {
        PolicyFactory::create_by_name(name)
            .expect("a policy's name")
            .honors_routing_key()
    };
    assert!(!honors("cache_aware"));
    assert!(!honors("prefix_hash"));
    assert!(!honors("least_load"));
    assert!(honors("manual"));
    assert!(honors("consistent_hashing"));
}

#[test]
fn override_routes_keyed_request_stickily() {
    let reg = PolicyRegistry::with_override(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig {
            enabled: true,
            ..Default::default()
        },
    );
    let policy = reg.get_default_policy();
    let workers = vec![
        worker_of("http://w1", WorkerType::Regular),
        worker_of("http://w2", WorkerType::Regular),
        worker_of("http://w3", WorkerType::Regular),
    ];
    let headers = headers_with_routing_key("session-A");
    let info = SelectWorkerInfo {
        headers: Some(&headers),
        ..Default::default()
    };
    let first = reg.select_worker(&policy, &workers, &info).unwrap();
    for _ in 0..5 {
        assert_eq!(reg.select_worker(&policy, &workers, &info), Some(first));
    }
}

#[test]
fn routing_key_override_keeps_model_pins_independent() {
    let reg = PolicyRegistry::with_override(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig {
            enabled: true,
            assignment_mode: ManualAssignmentMode::Delegate,
            ..Default::default()
        },
    );
    let policy = reg.get_default_policy();
    let pools = [
        vec![
            worker_of("http://a1", WorkerType::Regular),
            worker_of("http://a2", WorkerType::Regular),
        ],
        vec![worker_of("http://b1", WorkerType::Regular)],
        vec![worker_of("http://c1", WorkerType::Regular)],
    ];
    let info = SelectWorkerInfo {
        rid_key: Some("session-42"),
        ..Default::default()
    };

    let first_a = reg
        .select_worker_for_model(&policy, "model-a", &pools[0], &info)
        .unwrap();
    reg.select_worker_for_model(&policy, "model-b", &pools[1], &info)
        .unwrap();
    reg.select_worker_for_model(&policy, "model-c", &pools[2], &info)
        .unwrap();

    assert_eq!(
        reg.select_worker_for_model(&policy, "model-a", &pools[0], &info),
        Some(first_a),
        "other models must not consume this model's bounded failover slots"
    );
}

/// `--routing-key-override` means the same thing under every policy:
/// the routing-key header outranks the body rid. Key-native policies
/// skip the sticky override, so they must apply that precedence themselves.
#[test]
fn header_key_outranks_rid_under_key_native_policies() {
    for config in [
        PolicyConfig::Manual {
            eviction_interval_secs: 60,
            max_idle_secs: 3600,
            assignment_mode: ManualAssignmentMode::Random,
        },
        PolicyConfig::ConsistentHashing,
    ] {
        let reg = PolicyRegistry::with_override(
            config,
            RoutingKeyOverrideConfig {
                enabled: true,
                ..Default::default()
            },
        );
        let policy = reg.get_default_policy();
        let name = policy.name();
        assert!(policy.honors_routing_key(), "{name}");
        let workers = vec![
            worker_of("http://w1", WorkerType::Regular),
            worker_of("http://w2", WorkerType::Regular),
            worker_of("http://w3", WorkerType::Regular),
            worker_of("http://w4", WorkerType::Regular),
        ];
        let hash_ring = Some(Arc::new(HashRing::new(workers.iter().map(|w| w.url()))));
        let headers = headers_with_routing_key("conversation-42");
        let pinned = reg
            .select_worker(
                &policy,
                &workers,
                &SelectWorkerInfo {
                    headers: Some(&headers),
                    routing_key: reg.resolve_routing_key(Some(&headers)),
                    hash_ring: hash_ring.clone(),
                    ..Default::default()
                },
            )
            .unwrap();

        for request in 0..4 {
            let rid = format!("request:group:request-{request}");
            let info = SelectWorkerInfo {
                headers: Some(&headers),
                routing_key: reg.resolve_routing_key(Some(&headers)),
                rid_key: reg.derive_rid_key(Some(&rid)),
                hash_ring: hash_ring.clone(),
                ..Default::default()
            };
            assert_eq!(
                reg.select_worker(&policy, &workers, &info),
                Some(pinned),
                "{name}: header must outrank body rid {rid}"
            );
        }
        if let Some(manual) = policy.as_any().downcast_ref::<ManualPolicy>() {
            assert_eq!(manual.entry_count(), 1);
        }
    }
}

#[test]
fn override_without_key_uses_configured_policy() {
    let reg = PolicyRegistry::with_override(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig {
            enabled: true,
            ..Default::default()
        },
    );
    let policy = reg.get_default_policy();
    let workers = vec![
        worker_of("http://w1", WorkerType::Regular),
        worker_of("http://w2", WorkerType::Regular),
    ];
    let info = SelectWorkerInfo::default(); // no key header
                                            // RoundRobin alternates -> proves the configured policy is used, not sticky.
    let a = reg.select_worker(&policy, &workers, &info).unwrap();
    let b = reg.select_worker(&policy, &workers, &info).unwrap();
    assert_ne!(a, b);
}

fn cache_aware_config() -> PolicyConfig {
    PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096)
}

fn headers_with_tokens(value: &str) -> HeaderMap {
    let mut h = HeaderMap::new();
    h.insert("x-smg-routing-tokens", value.parse().unwrap());
    h
}

fn enabled_override() -> RoutingKeyOverrideConfig {
    RoutingKeyOverrideConfig {
        enabled: true,
        ..Default::default()
    }
}

#[test]
fn request_text_scan_is_false_for_text_free_policies() {
    let reg = PolicyRegistry::new(PolicyConfig::RoundRobin);
    assert!(!reg.any_policy_needs_request_text(None));
    assert!(!reg.any_policy_needs_request_text(Some(&headers_with_routing_key("k"))));
}

#[test]
fn tokens_hint_lifts_text_requirement_only_when_valid() {
    let reg = PolicyRegistry::new(cache_aware_config());
    assert!(reg.any_policy_needs_request_text(None));
    assert!(!reg.any_policy_needs_request_text(Some(&headers_with_tokens("1,2,3"))));
    // Malformed and over-cap hints are ignored, exactly like selection.
    assert!(reg.any_policy_needs_request_text(Some(&headers_with_tokens("1,,3"))));
    let over_cap = vec!["7"; 513].join(",");
    assert!(reg.any_policy_needs_request_text(Some(&headers_with_tokens(&over_cap))));
}

#[test]
fn key_hint_lifts_text_requirement_only_under_enabled_override() {
    let without = PolicyRegistry::new(cache_aware_config());
    assert!(without.any_policy_needs_request_text(Some(&headers_with_routing_key("session-A"))));

    let with = PolicyRegistry::with_override(cache_aware_config(), enabled_override());
    assert!(with.any_policy_needs_request_text(None));
    assert!(!with.any_policy_needs_request_text(Some(&headers_with_routing_key("session-A"))));
    let over_cap = "k".repeat(129);
    assert!(with.any_policy_needs_request_text(Some(&headers_with_routing_key(&over_cap))));
}

#[test]
fn per_model_text_policy_scanned_with_the_same_hint_rules() {
    let reg = PolicyRegistry::with_override(PolicyConfig::RoundRobin, enabled_override());
    assert!(!reg.any_policy_needs_request_text(None));
    reg.on_worker_added("llama-3", Some("cache_aware"));
    assert!(reg.any_policy_needs_request_text(None));
    assert!(!reg.any_policy_needs_request_text(Some(&headers_with_tokens("1,2,3"))));
    assert!(!reg.any_policy_needs_request_text(Some(&headers_with_routing_key("session-A"))));
}

/// The answer follows the per-model map: a text policy's model lifts the
/// requirement while one of its workers stands, its last worker's removal
/// drops it, and so does clearing the registry. A model on the text-free
/// default policy changes nothing either way.
#[test]
fn text_requirement_follows_the_per_model_policies() {
    let reg = PolicyRegistry::new(PolicyConfig::RoundRobin);
    reg.on_worker_added("plain", None);
    assert!(!reg.any_policy_needs_request_text(None));

    reg.on_worker_added("affine", Some("cache_aware"));
    reg.on_worker_added("affine", Some("cache_aware"));
    assert!(reg.any_policy_needs_request_text(None));
    reg.on_model_unserved("affine");
    assert!(!reg.any_policy_needs_request_text(None));
    reg.on_model_unserved("plain");
    assert!(!reg.any_policy_needs_request_text(None));

    reg.on_worker_added("affine", Some("cache_aware"));
    assert!(reg.any_policy_needs_request_text(None));
    reg.clear();
    assert!(!reg.any_policy_needs_request_text(None));
}

/// The override's exemption is per policy: a sticky-exempt text policy
/// (`consistent_hashing` honours the key itself and reads no text, so the
/// stand-in here is a test policy that says the same of itself) keeps the
/// requirement under a valid key where `cache_aware` loses it, as a
/// per-model policy beside the default; the requirement leaves with it.
/// (No hint names the stand-in, so it goes into the map directly and the
/// test refreshes what registration and removal refresh.)
#[test]
fn text_requirement_under_a_key_counts_the_exempt_policies_only() {
    let reg = PolicyRegistry::with_override(cache_aware_config(), enabled_override());
    let keyed = headers_with_routing_key("session-A");
    assert!(reg.any_policy_needs_request_text(None));
    assert!(!reg.any_policy_needs_request_text(Some(&keyed)));
    assert!(!reg.any_policy_needs_request_text_with_tokens(None));
    assert_eq!(
        TextNeeds(reg.text_needs.load(Ordering::Relaxed)),
        TextNeeds(TextNeeds::TEXT)
    );

    reg.model_policies
        .insert("keyed-text".to_string(), Arc::new(TextBesideIdsExempt));
    reg.refresh_text_needs();
    assert!(reg.any_policy_needs_request_text(Some(&keyed)));
    assert!(reg.any_policy_needs_request_text_with_tokens(Some(&keyed)));
    assert!(reg.any_policy_needs_request_text_with_tokens(None));
    assert!(!reg.any_policy_needs_request_text(Some(&headers_with_tokens("1,2,3"))));
    assert_eq!(
        TextNeeds(reg.text_needs.load(Ordering::Relaxed)),
        TextNeeds(
            TextNeeds::TEXT
                | TextNeeds::TEXT_UNDER_KEY
                | TextNeeds::TEXT_WITH_TOKENS
                | TextNeeds::TEXT_WITH_TOKENS_UNDER_KEY
        )
    );

    reg.model_policies.remove("keyed-text");
    reg.refresh_text_needs();
    assert!(!reg.any_policy_needs_request_text(Some(&keyed)));
    assert!(!reg.any_policy_needs_request_text_with_tokens(None));
    assert_eq!(
        TextNeeds(reg.text_needs.load(Ordering::Relaxed)),
        TextNeeds(TextNeeds::TEXT)
    );
}

/// A text policy the routing-key override leaves alone: it says it
/// places a keyed request by the key itself.
#[derive(Debug)]
struct TextBesideIdsExempt;

impl LoadBalancingPolicy for TextBesideIdsExempt {
    fn select_worker(
        &self,
        workers: &[Arc<dyn Worker>],
        _info: &SelectWorkerInfo,
    ) -> Option<usize> {
        (!workers.is_empty()).then_some(0)
    }

    fn name(&self) -> &'static str {
        "text_by_its_own_key"
    }

    fn honors_routing_key(&self) -> bool {
        true
    }

    fn needs_request_text(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A policy that reads the text beside the ids; none of the built-in
/// ones does, so the trait's default is what such a policy gets.
#[derive(Debug)]
struct TextBesideIds;

impl LoadBalancingPolicy for TextBesideIds {
    fn select_worker(
        &self,
        workers: &[Arc<dyn Worker>],
        _info: &SelectWorkerInfo,
    ) -> Option<usize> {
        (!workers.is_empty()).then_some(0)
    }

    fn name(&self) -> &'static str {
        "text_beside_ids"
    }

    fn needs_request_text(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Beside token ids the text is wanted only by a policy that reads it
/// there: `cache_aware` and `bucket` route on the ids and answer no, as
/// the default and as a per-model policy, with the same hint rules; a
/// policy that says nothing about the ids keeps its text answer.
#[test]
fn text_beside_token_ids_is_wanted_only_by_a_policy_that_reads_it_there() {
    let reg = PolicyRegistry::new(cache_aware_config());
    assert!(reg.any_policy_needs_request_text(None));
    assert!(!reg.any_policy_needs_request_text_with_tokens(None));
    assert!(!reg.any_policy_needs_request_text_with_tokens(Some(&headers_with_tokens("1,2,3"))));
    for policy in ["cache_aware", "bucket"] {
        let reg = PolicyRegistry::with_override(PolicyConfig::RoundRobin, enabled_override());
        reg.on_worker_added("llama-3", Some(policy));
        assert!(reg.any_policy_needs_request_text(None), "{policy}");
        assert!(
            !reg.any_policy_needs_request_text_with_tokens(None),
            "{policy}"
        );
    }
    // A per-model policy that reads text beside the ids makes the
    // registry ask for it, under the same hint rule. (The policy goes
    // into the map directly, as no hint names it, so the test refreshes
    // what `on_worker_added` refreshes after its insert.)
    let reg = PolicyRegistry::new(PolicyConfig::RoundRobin);
    reg.model_policies
        .insert("llama-text".to_string(), Arc::new(TextBesideIds));
    reg.refresh_text_needs();
    assert!(reg.any_policy_needs_request_text_with_tokens(None));
    assert!(!reg.any_policy_needs_request_text_with_tokens(Some(&headers_with_tokens("1,2,3"))));
}

#[test]
fn override_disabled_ignores_key() {
    let reg = PolicyRegistry::new(PolicyConfig::RoundRobin); // override off
    let policy = reg.get_default_policy();
    let workers = vec![
        worker_of("http://w1", WorkerType::Regular),
        worker_of("http://w2", WorkerType::Regular),
    ];
    let headers = headers_with_routing_key("session-A");
    let info = SelectWorkerInfo {
        headers: Some(&headers),
        ..Default::default()
    };
    // Override off -> the key is ignored, RoundRobin alternates.
    let a = reg.select_worker(&policy, &workers, &info).unwrap();
    let b = reg.select_worker(&policy, &workers, &info).unwrap();
    assert_ne!(a, b);
}

fn override_with_headers(names: &[&str]) -> RoutingKeyOverrideConfig {
    RoutingKeyOverrideConfig {
        enabled: true,
        headers: names.iter().map(|n| n.to_string()).collect(),
        ..Default::default()
    }
}

fn headers_with(name: &str, key: &str) -> HeaderMap {
    let mut h = HeaderMap::new();
    h.insert(HeaderName::try_from(name).unwrap(), key.parse().unwrap());
    h
}

#[test]
fn resolve_routing_key_first_present_and_valid_wins() {
    let reg = PolicyRegistry::with_override(
        PolicyConfig::RoundRobin,
        override_with_headers(&["x-routing-key", "x-smg-routing-key"]),
    );

    let mut both = headers_with("x-routing-key", "primary");
    both.insert("x-smg-routing-key", "legacy".parse().unwrap());
    assert_eq!(reg.resolve_routing_key(Some(&both)), Some("primary"));

    let legacy_only = headers_with_routing_key("legacy");
    assert_eq!(reg.resolve_routing_key(Some(&legacy_only)), Some("legacy"));

    // An invalid value under the first name falls through to the next.
    let mut over_cap_first = headers_with("x-routing-key", &"k".repeat(129));
    over_cap_first.insert("x-smg-routing-key", "legacy".parse().unwrap());
    assert_eq!(
        reg.resolve_routing_key(Some(&over_cap_first)),
        Some("legacy")
    );

    assert_eq!(reg.resolve_routing_key(None), None);
}

#[test]
fn default_headers_ignore_unconfigured_names() {
    let reg = PolicyRegistry::with_override(PolicyConfig::RoundRobin, enabled_override());
    assert_eq!(
        reg.resolve_routing_key(Some(&headers_with("x-routing-key", "primary"))),
        None
    );
    assert_eq!(
        reg.resolve_routing_key(Some(&headers_with_routing_key("legacy"))),
        Some("legacy")
    );
}

#[test]
fn invalid_configured_header_names_are_skipped() {
    let reg = PolicyRegistry::with_override(
        PolicyConfig::RoundRobin,
        override_with_headers(&["not a header", "x-routing-key"]),
    );
    assert_eq!(
        reg.resolve_routing_key(Some(&headers_with("x-routing-key", "primary"))),
        Some("primary")
    );
}

#[test]
fn header_keys_share_rid_lineage_stripping() {
    let reg = PolicyRegistry::with_override(PolicyConfig::RoundRobin, enabled_override());
    assert_eq!(
        reg.sticky_header_key(Some(&headers_with_routing_key("conv_t2"))),
        Some("conv")
    );
    assert_eq!(
        reg.sticky_header_key(Some(&headers_with_routing_key("conv_t2_r1"))),
        Some("conv")
    );
    // A key that is nothing but suffix keys as itself.
    assert_eq!(
        reg.sticky_header_key(Some(&headers_with_routing_key("_t1"))),
        Some("_t1")
    );

    // Override disabled: raw key, no stripping.
    let disabled = PolicyRegistry::new(PolicyConfig::RoundRobin);
    assert_eq!(
        disabled.sticky_header_key(Some(&headers_with_routing_key("conv_t2"))),
        Some("conv_t2")
    );
}

#[test]
fn header_turns_pin_the_same_sticky_entry() {
    let reg = PolicyRegistry::with_override(PolicyConfig::RoundRobin, enabled_override());
    let policy = reg.get_default_policy();
    let workers = vec![
        worker_of("http://w1", WorkerType::Regular),
        worker_of("http://w2", WorkerType::Regular),
        worker_of("http://w3", WorkerType::Regular),
    ];
    let t1 = headers_with_routing_key("conv_t1");
    let info_t1 = SelectWorkerInfo {
        headers: Some(&t1),
        ..Default::default()
    };
    let first = reg.select_worker(&policy, &workers, &info_t1).unwrap();
    let t2 = headers_with_routing_key("conv_t2");
    let info_t2 = SelectWorkerInfo {
        headers: Some(&t2),
        ..Default::default()
    };
    for _ in 0..5 {
        assert_eq!(reg.select_worker(&policy, &workers, &info_t2), Some(first));
    }
}

#[test]
fn alternate_header_routes_stickily() {
    let reg = PolicyRegistry::with_override(
        PolicyConfig::RoundRobin,
        override_with_headers(&["x-routing-key", "x-smg-routing-key"]),
    );
    let policy = reg.get_default_policy();
    let workers = vec![
        worker_of("http://w1", WorkerType::Regular),
        worker_of("http://w2", WorkerType::Regular),
        worker_of("http://w3", WorkerType::Regular),
    ];
    let headers = headers_with("x-routing-key", "session-A");
    let info = SelectWorkerInfo {
        headers: Some(&headers),
        ..Default::default()
    };
    let first = reg.select_worker(&policy, &workers, &info).unwrap();
    for _ in 0..5 {
        assert_eq!(reg.select_worker(&policy, &workers, &info), Some(first));
    }
}

#[test]
fn alternate_header_lifts_text_gate() {
    let reg = PolicyRegistry::with_override(
        cache_aware_config(),
        override_with_headers(&["x-routing-key", "x-smg-routing-key"]),
    );
    assert!(!reg.any_policy_needs_request_text(Some(&headers_with("x-routing-key", "session-A"))));
    // A name outside the configured list lifts nothing.
    assert!(reg.any_policy_needs_request_text(Some(&headers_with("x-other-key", "session-A"))));
}

fn rid_override(assignment_mode: ManualAssignmentMode) -> RoutingKeyOverrideConfig {
    RoutingKeyOverrideConfig {
        enabled: true,
        assignment_mode,
        ..Default::default()
    }
}

/// A round-robin registry whose routing-key override delegates the assignment, its
/// default policy and the two regular workers the sticky-selection tests route over.
fn delegating_registry_with_two_workers() -> (
    PolicyRegistry,
    Arc<dyn LoadBalancingPolicy>,
    Vec<Arc<dyn Worker>>,
) {
    let reg = PolicyRegistry::with_override(
        PolicyConfig::RoundRobin,
        rid_override(ManualAssignmentMode::Delegate),
    );
    let policy = reg.get_default_policy();
    let workers = vec![
        worker_of("http://w1", WorkerType::Regular),
        worker_of("http://w2", WorkerType::Regular),
    ];
    (reg, policy, workers)
}

#[test]
fn derive_rid_key_strips_turn_and_retry_suffixes() {
    let reg = PolicyRegistry::with_override(
        PolicyConfig::RoundRobin,
        rid_override(ManualAssignmentMode::Delegate),
    );
    assert_eq!(reg.derive_rid_key(Some("conv123_t1")), Some("conv123"));
    assert_eq!(reg.derive_rid_key(Some("conv123_t12")), Some("conv123"));
    assert_eq!(reg.derive_rid_key(Some("conv123_t2_r1")), Some("conv123"));
    assert_eq!(reg.derive_rid_key(Some("conv123_r1")), Some("conv123"));
    assert_eq!(reg.derive_rid_key(Some("conv_t1_t2")), Some("conv_t1"));
    assert_eq!(
        reg.derive_rid_key(Some("under_scored_id")),
        Some("under_scored_id")
    );
    assert_eq!(reg.derive_rid_key(Some("no-suffix")), Some("no-suffix"));
    assert_eq!(reg.derive_rid_key(Some("conv_tx1")), Some("conv_tx1"));
    assert_eq!(reg.derive_rid_key(Some("conv_t")), Some("conv_t"));
    // A rid that is nothing but suffix keys as itself.
    assert_eq!(reg.derive_rid_key(Some("_t1")), Some("_t1"));
    assert_eq!(reg.derive_rid_key(None), None);
    let over_cap = format!("{}_t1", "k".repeat(200));
    assert_eq!(reg.derive_rid_key(Some(&over_cap)), None);

    // Override disabled: rid never yields a key.
    let disabled = PolicyRegistry::new(PolicyConfig::RoundRobin);
    assert_eq!(disabled.derive_rid_key(Some("conv123_t1")), None);
}

#[test]
fn header_key_wins_over_rid_and_rid_is_fallback() {
    let (reg, policy, workers) = delegating_registry_with_two_workers();

    let headers = headers_with_routing_key("conversation-42");
    let first = reg
        .select_worker(
            &policy,
            &workers,
            &SelectWorkerInfo {
                headers: Some(&headers),
                rid_key: Some("request:group:request-1"),
                ..Default::default()
            },
        )
        .unwrap();
    for rid in ["request:group:request-2", "request:group:request-3"] {
        assert_eq!(
            reg.select_worker(
                &policy,
                &workers,
                &SelectWorkerInfo {
                    headers: Some(&headers),
                    rid_key: Some(rid),
                    ..Default::default()
                },
            ),
            Some(first)
        );
    }

    assert_eq!(reg.routing_key_sticky.as_ref().unwrap().entry_count(), 1);

    // No header: request-ID lineage still gets its own stable pin.
    let rid_info = SelectWorkerInfo {
        rid_key: reg.derive_rid_key(Some("conv42_t1")),
        ..Default::default()
    };
    let pinned = reg.select_worker(&policy, &workers, &rid_info).unwrap();
    assert_ne!(pinned, first);
    assert_eq!(
        reg.select_worker(
            &policy,
            &workers,
            &SelectWorkerInfo {
                rid_key: reg.derive_rid_key(Some("conv42_t2_r1")),
                ..Default::default()
            },
        ),
        Some(pinned)
    );
}

#[test]
fn invalid_header_keys_fall_back_to_rid_for_selection_and_accounting() {
    let reg = PolicyRegistry::with_override(PolicyConfig::RoundRobin, enabled_override());
    let rid_key = reg.derive_rid_key(Some("conversation_t2_r1"));
    let mut invalid_utf8 = HeaderMap::new();
    invalid_utf8.insert(
        "x-smg-routing-key",
        http::HeaderValue::from_bytes(&[0xff]).unwrap(),
    );
    for headers in [
        HeaderMap::new(),
        headers_with_routing_key(""),
        headers_with_routing_key(&"k".repeat(ROUTING_KEY_HINT_MAX_BYTES + 1)),
        invalid_utf8,
    ] {
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            rid_key,
            ..Default::default()
        };
        assert_eq!(
            reg.effective_sticky_key(&info),
            Some(("conversation", "rid"))
        );
        assert_eq!(
            reg.sticky_key(Some(&headers), rid_key),
            Some("conversation")
        );
    }
}

#[test]
fn header_priority_accounts_inflight_requests_under_the_selected_key() {
    let (reg, policy, workers) = delegating_registry_with_two_workers();
    let headers = headers_with_routing_key("conversation_t1");
    let mut guards = Vec::new();
    for rid in ["request-1", "request-2", "request-3"] {
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            rid_key: Some(rid),
            ..Default::default()
        };
        assert_eq!(
            reg.effective_sticky_key(&info),
            Some(("conversation", "header"))
        );
        let selected = reg.select_worker(&policy, &workers, &info).unwrap();
        assert_eq!(
            selected,
            usize::from(guards.len() == usize::from(STICKY_INFLIGHT_CAP))
        );
        guards.push(WorkerLoadGuard::with_key(
            workers[selected].clone(),
            reg.sticky_key(Some(&headers), info.rid_key),
        ));
        assert_eq!(workers[selected].routing_key_inflight(rid), 0);
    }
    assert_eq!(workers[0].routing_key_inflight("conversation"), 2);
    assert_eq!(workers[1].routing_key_inflight("conversation"), 1);
    drop(guards);
    assert_eq!(workers[0].routing_key_inflight("conversation"), 0);
    assert_eq!(workers[1].routing_key_inflight("conversation"), 0);
}

#[test]
fn delegate_assignment_routes_via_underlying_policy_then_pins() {
    let reg = PolicyRegistry::with_override(
        PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 10000),
        rid_override(ManualAssignmentMode::Delegate),
    );
    let policy = reg.get_default_policy();
    let workers = vec![
        worker_of("http://w1", WorkerType::Regular),
        worker_of("http://w2", WorkerType::Regular),
    ];
    as_cache_aware(policy.as_ref())
        .unwrap()
        .init_workers(&workers);

    let turn1_text = "conversation opening with a long shared instruction block";
    let seeded = reg
        .select_worker(
            &policy,
            &workers,
            &SelectWorkerInfo {
                request_text: Some(turn1_text),
                ..Default::default()
            },
        )
        .unwrap();

    // First keyed request delegates to the policy: the tree match must
    // send it to the seeded worker, not a random pick.
    let key = reg.derive_rid_key(Some("conv42_t1")).unwrap();
    let keyed_turn1 = SelectWorkerInfo {
        request_text: Some(turn1_text),
        rid_key: Some(key),
        ..Default::default()
    };
    assert_eq!(
        reg.select_worker(&policy, &workers, &keyed_turn1),
        Some(seeded)
    );

    // The follow-up shares no routable text; only the pin can send it
    // back. The policy alone would pick the other worker (its tie-break
    // counts prior selections), so equality proves the pin decided.
    let keyed_turn2 = SelectWorkerInfo {
        request_text: Some("unrelated follow-up tail"),
        rid_key: reg.derive_rid_key(Some("conv42_t2")),
        ..Default::default()
    };
    assert_eq!(
        reg.select_worker(&policy, &workers, &keyed_turn2),
        Some(seeded)
    );
}

#[test]
#[traced_test]
fn sticky_selection_emits_decision_line_per_request() {
    let (reg, policy, workers) = delegating_registry_with_two_workers();
    let info = SelectWorkerInfo {
        rid_key: Some("conv1"),
        ..Default::default()
    };
    reg.select_worker(&policy, &workers, &info).unwrap();
    assert!(logs_contain("Sticky routing decision"));
    assert!(logs_contain("vacant"));
    reg.select_worker(&policy, &workers, &info).unwrap();
    assert!(logs_contain("occupied_hit"));
}

/// The sticky decision line and the two removal lines name a worker
/// registered with a password and a query token by its masked address.
#[test]
fn the_debug_lines_name_a_worker_masked() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    // What tells each line among the test's lines.
    const LINES: [(&str, &str); 3] = [
        ("the sticky decision", "Sticky routing decision"),
        (
            "the removal from a model's policy",
            "from cache-aware policy for model",
        ),
        (
            "the removal from a role's policy",
            "from prefill cache-aware policy",
        ),
    ];
    let address = |host: &str| format!("http://user:s3cret@{host}:8000/v1?token=s3cret");

    let registry = PolicyRegistry::with_override(
        PolicyConfig::RoundRobin,
        rid_override(ManualAssignmentMode::Delegate),
    );
    let workers = vec![
        worker_of(&address("w1"), WorkerType::Regular),
        worker_of(&address("w2"), WorkerType::Regular),
    ];
    let info = SelectWorkerInfo {
        rid_key: Some("conv1"),
        ..Default::default()
    };
    registry
        .select_worker(&registry.get_default_policy(), &workers, &info)
        .unwrap();

    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
    registry.on_worker_added("llama-3", Some("cache_aware"));
    registry.remove_worker_from_cache_aware("llama-3", &address("w3"));
    registry.set_prefill_policy(cache_aware_policy());
    registry.remove_worker_from_pd_cache_aware(&address("w4"));

    logs.assert(|lines: &[&str]| {
        let written = |told_by: &str| -> Vec<&str> {
            lines
                .iter()
                .copied()
                .filter(|line| line.contains(told_by))
                .collect()
        };
        let unwritten: Vec<&str> = LINES
            .iter()
            .filter(|(_, told_by)| written(told_by).is_empty())
            .map(|(line, _)| *line)
            .collect();
        if !unwritten.is_empty() {
            return Err(format!("lines nothing wrote: {unwritten:#?}"));
        }
        let whole: Vec<&str> = LINES
            .iter()
            .filter(|(_, told_by)| {
                written(told_by)
                    .iter()
                    .any(|line| !line.contains("http://***@") || line.contains("s3cret"))
            })
            .map(|(line, _)| *line)
            .collect();
        if whole.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "lines that do not name their worker masked: {whole:#?}"
            ))
        }
    });
}

/// An overloaded pin must respill through the existing reassignment path.
///
/// Every router hands `select_worker` a slice already filtered by
/// `is_available()`, so a vetoed worker is simply absent from the
/// candidates — the pin resolves to nothing and takes the same
/// `occupied_miss` respill a stale pin takes. The test mirrors that call
/// shape rather than passing a raw pool no router builds.
#[test]
#[traced_test]
fn overloaded_sticky_pin_respills_through_the_stale_path() {
    let (reg, policy, fleet) = delegating_registry_with_two_workers();
    let available = |fleet: &[Arc<dyn Worker>]| -> Vec<Arc<dyn Worker>> {
        fleet.iter().filter(|w| w.is_available()).cloned().collect()
    };
    let info = SelectWorkerInfo {
        rid_key: Some("convOverload"),
        ..Default::default()
    };

    let workers = available(&fleet);
    let pinned_url = {
        let idx = reg.select_worker(&policy, &workers, &info).unwrap();
        assert_eq!(
            reg.select_worker(&policy, &workers, &info),
            Some(idx),
            "the pin holds while the worker is eligible"
        );
        workers[idx].url().to_string()
    };

    fleet
        .iter()
        .find(|w| w.url() == pinned_url)
        .unwrap()
        .set_overloaded(true);
    let workers = available(&fleet);
    assert_eq!(workers.len(), 1, "the veto removes the pinned worker");
    let respilled = reg.select_worker(&policy, &workers, &info).unwrap();
    assert_ne!(
        workers[respilled].url(),
        pinned_url,
        "an overloaded pin must be abandoned"
    );
    assert!(logs_contain("occupied_miss"));

    // Recovery re-admits the worker as a candidate; the pin now follows the
    // respill target, so only eligibility is asserted here.
    fleet
        .iter()
        .find(|w| w.url() == pinned_url)
        .unwrap()
        .set_overloaded(false);
    let workers = available(&fleet);
    assert!(reg.select_worker(&policy, &workers, &info).is_some());
}

/// Every worker vetoed leaves the sticky selector with nothing to pin.
#[test]
#[traced_test]
fn all_overloaded_leaves_sticky_selection_empty() {
    let (reg, policy, workers) = delegating_registry_with_two_workers();
    for w in &workers {
        w.set_overloaded(true);
    }
    let info = SelectWorkerInfo {
        rid_key: Some("convShed"),
        ..Default::default()
    };

    assert_eq!(reg.select_worker(&policy, &workers, &info), None);
    assert!(logs_contain("no_healthy_workers"));
}

#[test]
fn cap_respill_reassigns_and_pin_follows_strict_improvement() {
    let (reg, policy, workers) = delegating_registry_with_two_workers();
    let info = SelectWorkerInfo {
        rid_key: Some("convA"),
        ..Default::default()
    };

    let pinned = reg.select_worker(&policy, &workers, &info).unwrap();
    assert_eq!(reg.select_worker(&policy, &workers, &info), Some(pinned));

    // At the cap (2 of this key in flight on its pin) the key reassigns
    // to the idle worker and the pin follows it, even after the original
    // drains.
    let guards = [
        WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convA")),
        WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convA")),
    ];
    let respilled = reg.select_worker(&policy, &workers, &info).unwrap();
    assert_ne!(respilled, pinned);
    drop(guards);
    assert_eq!(reg.select_worker(&policy, &workers, &info), Some(respilled));
}

#[test]
fn cap_respill_keeps_pin_when_no_strictly_better_pick() {
    let (reg, policy, workers) = delegating_registry_with_two_workers();
    let info = SelectWorkerInfo {
        rid_key: Some("convB"),
        ..Default::default()
    };

    let pinned = reg.select_worker(&policy, &workers, &info).unwrap();
    // Saturate BOTH workers with this key: the reassignment cannot
    // strictly improve (every pick is at the key cap), so the request
    // dispatches wherever the policy says but the pin must survive.
    let mut guards = Vec::new();
    for w in &workers {
        guards.push(WorkerLoadGuard::with_key(w.clone(), Some("convB")));
        guards.push(WorkerLoadGuard::with_key(w.clone(), Some("convB")));
    }
    for _ in 0..4 {
        reg.select_worker(&policy, &workers, &info).unwrap();
    }
    drop(guards);
    assert_eq!(
        reg.select_worker(&policy, &workers, &info),
        Some(pinned),
        "pin must not move to an equally saturated worker"
    );
}

#[test]
fn cap_respill_under_legacy_assignment() {
    let reg = PolicyRegistry::with_override(
        PolicyConfig::RoundRobin,
        rid_override(ManualAssignmentMode::MinLoad),
    );
    let policy = reg.get_default_policy();
    let workers = vec![
        worker_of("http://w1", WorkerType::Regular),
        worker_of("http://w2", WorkerType::Regular),
    ];
    let info = SelectWorkerInfo {
        rid_key: Some("convC"),
        ..Default::default()
    };

    let pinned = reg.select_worker(&policy, &workers, &info).unwrap();
    let guards = [
        WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convC")),
        WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convC")),
    ];
    let respilled = reg.select_worker(&policy, &workers, &info).unwrap();
    assert_ne!(respilled, pinned);
    drop(guards);
    assert_eq!(reg.select_worker(&policy, &workers, &info), Some(respilled));
}

#[test]
fn busy_worker_does_not_respill_idle_key() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let (reg, policy, workers) = delegating_registry_with_two_workers();
    let info = SelectWorkerInfo {
        rid_key: Some("convD"),
        ..Default::default()
    };

    let pinned = reg.select_worker(&policy, &workers, &info).unwrap();
    // Unrelated traffic on the pin, total load far past the cap: the
    // returning key has nothing in flight and must keep its pin.
    let _unrelated = [
        WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convZ")),
        WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convZ")),
        WorkerLoadGuard::with_key(workers[pinned].clone(), None),
        WorkerLoadGuard::with_key(workers[pinned].clone(), None),
    ];
    assert_eq!(reg.select_worker(&policy, &workers, &info), Some(pinned));
    assert!(logs.contain("occupied_hit"));
    assert!(!logs.contain("cap_respill"));
}

#[test]
#[traced_test]
fn two_inflight_same_key_respill_the_third() {
    let (reg, policy, workers) = delegating_registry_with_two_workers();
    let info = SelectWorkerInfo {
        rid_key: Some("convE"),
        ..Default::default()
    };

    let pinned = reg.select_worker(&policy, &workers, &info).unwrap();
    let _g1 = WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convE"));
    let _g2 = WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convE"));
    assert_ne!(reg.select_worker(&policy, &workers, &info), Some(pinned));
    assert!(logs_contain("cap_respill"));
}

#[test]
#[traced_test]
fn cap_lifts_when_key_inflight_drains() {
    let reg = PolicyRegistry::with_override(
        PolicyConfig::RoundRobin,
        rid_override(ManualAssignmentMode::Delegate),
    );
    let policy = reg.get_default_policy();
    // Single worker: the respill has nowhere to go, so the branch flips
    // purely on the key's in-flight count.
    let workers = vec![worker_of("http://w1", WorkerType::Regular)];
    let info = SelectWorkerInfo {
        rid_key: Some("convF"),
        ..Default::default()
    };

    assert_eq!(reg.select_worker(&policy, &workers, &info), Some(0));
    let guards = [
        WorkerLoadGuard::with_key(workers[0].clone(), Some("convF")),
        WorkerLoadGuard::with_key(workers[0].clone(), Some("convF")),
    ];
    assert_eq!(reg.select_worker(&policy, &workers, &info), Some(0));
    assert!(logs_contain("cap_respill"));
    drop(guards);
    assert_eq!(reg.select_worker(&policy, &workers, &info), Some(0));
    assert!(logs_contain("occupied_hit"));
}

#[test]
fn test_policy_registry_basic() {
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

    // First worker of a model sets the policy
    let policy1 = registry.on_worker_added("llama-3", Some("cache_aware"));
    assert_eq!(policy1.name(), "cache_aware");

    // Second worker of same model uses existing policy
    let policy2 = registry.on_worker_added("llama-3", Some("round_robin"));
    assert_eq!(policy2.name(), "cache_aware"); // Ignores hint, uses existing

    // Different model can have different policy
    let policy3 = registry.on_worker_added("gpt-4", Some("random"));
    assert_eq!(policy3.name(), "random");

    // Check mappings
    let mappings = registry.get_all_mappings();
    assert_eq!(mappings.get("llama-3").unwrap(), "cache_aware");
    assert_eq!(mappings.get("gpt-4").unwrap(), "random");
}

#[test]
fn test_policy_registry_cleanup() {
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

    // A model's policy outlives any number of adds: a registration or a
    // replacement of a worker adds again.
    registry.on_worker_added("llama-3", Some("cache_aware"));
    registry.on_worker_added("llama-3", None);
    registry.on_worker_added("llama-3", None);
    assert!(registry.get_policy("llama-3").is_some());

    // It goes once no worker serves the model, and the next first
    // worker's hint builds the next one.
    registry.on_model_unserved("llama-3");
    assert!(registry.get_policy("llama-3").is_none());
    let policy = registry.on_worker_added("llama-3", Some("round_robin"));
    assert_eq!(policy.name(), "round_robin");
}

/// A policy shared between slots is visited once: a model with no hint
/// takes the registry's default, so one worker's removal reaches that
/// policy once, however many models stand on it, not once per model.
#[test]
fn a_policy_shared_between_slots_is_visited_once() {
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
    for model in ["m1", "m2", "m3"] {
        registry.on_worker_added(model, None);
    }
    registry.on_worker_added("hinted", Some("least_load"));
    let mut visits: Vec<*const ()> = Vec::new();
    registry.each_policy(|policy| visits.push(Arc::as_ptr(policy) as *const ()));
    assert_eq!(
        visits.len(),
        2,
        "the shared default once, the hinted policy once"
    );
    let default = Arc::as_ptr(&registry.default_policy) as *const ();
    assert_eq!(visits.iter().filter(|p| **p == default).count(), 1);
}

/// What the load monitor is told through `LoadConsumer`: loads are wanted
/// when a policy reads them, and when a DP-rank policy is set though no
/// policy reads them.
#[test]
fn loads_are_wanted_for_a_policy_that_reads_them_or_a_dp_rank_policy() {
    let plain = PolicyRegistry::new(PolicyConfig::RoundRobin);
    assert!(!LoadConsumer::needs_loads(&plain));

    let reading = PolicyRegistry::new(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
    assert!(LoadConsumer::needs_loads(&reading));

    let ranked = PolicyRegistry::new(PolicyConfig::RoundRobin);
    ranked.set_dp_rank_policy(Arc::new(crate::policies::MinimumTokensPolicy::new(None)));
    assert!(!ranked.needs_backend_loads());
    assert!(LoadConsumer::needs_loads(&ranked));
}

#[test]
fn test_passthrough_is_not_load_aware() {
    // Passthrough must not be polled by the WorkerMonitor: with it as the
    // default policy (and a passthrough model policy too), the load-aware
    // set stays empty.
    let registry = PolicyRegistry::new(PolicyConfig::Passthrough);
    registry.on_worker_added("m", Some("passthrough"));
    assert!(!registry.needs_backend_loads());
}

/// The load feed reaches every policy that scores on it, not only the
/// cache-aware ones: a power-of-two default routes on the snapshot the
/// registry handed it, and a model policy created afterwards takes the
/// feed from the registry.
#[test]
fn the_load_feed_reaches_every_policy_that_scores_on_it() {
    fn report(queued_tokens: i32) -> WorkerLoadResponse {
        WorkerLoadResponse {
            loads: vec![SchedulerLoadSnapshot {
                num_waiting_uncached_tokens: queued_tokens,
                gen_throughput: 100.0,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    let registry = PolicyRegistry::new(PolicyConfig::PowerOfTwo {
        load_metric: Default::default(),
    });
    let (_tx, rx) = watch::channel(LoadSnapshot::from_loads_for_test(vec![
        ("http://a:8000".to_string(), report(100_000)),
        ("http://b:8000".to_string(), report(0)),
    ]));
    registry.set_load_receiver(Some(rx));
    let later = registry.on_worker_added("m", Some("least_load"));

    let workers = vec![
        worker_of("http://a:8000", WorkerType::Regular),
        worker_of("http://b:8000", WorkerType::Regular),
    ];
    for policy in [registry.get_default_policy(), later] {
        for _ in 0..20 {
            assert_eq!(
                policy.select_worker(&workers, &SelectWorkerInfo::default()),
                Some(1),
                "{} did not route on the feed",
                policy.name()
            );
        }
    }
}

#[test]
fn cache_aware_is_always_load_aware_for_expected_wait() {
    fn cache_aware(
        overlap_decay: f32,
        balance_token_usage_threshold: f32,
        overload_token_usage_threshold: f32,
    ) -> PolicyConfig {
        PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 0,
            max_tree_size: 4096,
            block_size: 16,
            balance_token_usage_threshold,
            overload_token_usage_threshold,
            overlap_decay,
            selection_temperature: 0.0,
            cache_index: Default::default(),
            cache_ttl_secs: 180,
            cache_boundaries: Vec::new(),
            selection_policy: None,
            selection_accounting_ttl_ms: 0,
            balance_prefix_margin_tokens: 0,
            balance_uncached_credit: false,
        }
    }

    // Even without pressure tuning, misses, spills, and equal-affinity
    // ties use LeastLoad's expected-wait snapshots.
    let plain = PolicyRegistry::new(cache_aware(0.0, 1.0, 1.0));
    assert!(plain.needs_backend_loads());

    // Pressure knobs do not change that load-aware membership.
    for pressured in [
        cache_aware(1.0, 1.0, 1.0),
        cache_aware(0.0, 0.5, 1.0),
        cache_aware(0.0, 1.0, 0.9),
    ] {
        let registry = PolicyRegistry::new(pressured);
        assert!(registry.needs_backend_loads());
    }
}

#[test]
fn test_default_policy() {
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

    // No hint, no template - uses default
    let policy = registry.on_worker_added("unknown-model", None);
    assert_eq!(policy.name(), "round_robin");

    // Get default directly
    let default = registry.get_default_policy();
    assert_eq!(default.name(), "round_robin");
}

#[test]
fn hinted_policy_inherits_operator_cache_aware_config() {
    let registry = PolicyRegistry::new(PolicyConfig::CacheAware {
        cache_threshold: 0.9,
        balance_abs_threshold: 64,
        balance_rel_threshold: 2.5,
        eviction_interval_secs: 0,
        max_tree_size: 4096,
        block_size: 32,
        balance_token_usage_threshold: 0.5,
        overload_token_usage_threshold: 0.8,
        overlap_decay: 0.0,
        selection_temperature: 0.0,
        cache_index: Default::default(),
        cache_ttl_secs: 180,
        cache_boundaries: Vec::new(),
        selection_policy: None,
        selection_accounting_ttl_ms: 0,
        balance_prefix_margin_tokens: 0,
        balance_uncached_credit: false,
    });

    // Hinted policy is a fresh per-model instance, not the shared default.
    let policy = registry.on_worker_added("llama-3", Some("cache_aware"));
    assert!(!Arc::ptr_eq(&policy, &registry.get_default_policy()));

    let config = as_cache_aware(policy.as_ref()).unwrap().config_for_test();
    assert_eq!(config.cache_threshold, 0.9);
    assert_eq!(config.balance_abs_threshold, 64);
    assert_eq!(config.balance_rel_threshold, 2.5);
    assert_eq!(config.eviction_interval_secs, 0);
    assert_eq!(config.max_tree_size, 4096);
    assert_eq!(config.block_size, 32);
    assert_eq!(config.balance_token_usage_threshold, 0.5);
    assert_eq!(config.overload_token_usage_threshold, 0.8);

    // Aliases accepted by create_by_name inherit too.
    let alias = registry.on_worker_added("llama-4", Some("CacheAware"));
    let alias_config = as_cache_aware(alias.as_ref()).unwrap().config_for_test();
    assert_eq!(alias_config.max_tree_size, 4096);
}

#[test]
fn hinted_policy_inherits_operator_least_load_config() {
    let registry = PolicyRegistry::new(PolicyConfig::LeastLoad {
        kv_pressure_weight: 0.4,
        mean_prefill_tokens: 2048,
        default_throughput: 555.0,
    });

    let policy = registry.on_worker_added("llama-3", Some("least_load"));
    assert!(!Arc::ptr_eq(&policy, &registry.get_default_policy()));
    let least_load = policy.as_any().downcast_ref::<LeastLoadPolicy>().unwrap();
    assert_eq!(least_load.params_for_test(), (0.4, 2048, 555.0));
}

/// An integration setter racing policy publication must never be
/// missed: publication injects and inserts under the integration
/// guards, so the setter either wrote first (its value is injected)
/// or its propagation scan runs after the insert.
#[test]
fn hinted_policy_publication_races_integration_setter() {
    use std::sync::Barrier;

    use crate::policies::kv_index::event_monitor::KvEventMonitor;

    const ADDERS: usize = 4;

    let registry = Arc::new(PolicyRegistry::new(PolicyConfig::cache_aware(
        0.5, 32, 1.5, 0, 128,
    )));

    for round in 0..64 {
        let monitor = Arc::new(KvEventMonitor::new());
        let barrier = Arc::new(Barrier::new(ADDERS + 1));
        let handles: Vec<_> = (0..ADDERS)
            .map(|k| {
                let registry = Arc::clone(&registry);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    registry.on_worker_added(&format!("model-{round}-{k}"), Some("cache_aware"));
                })
            })
            .collect();
        barrier.wait();
        registry.set_kv_event_monitor(Some(monitor));
        for handle in handles {
            handle.join().unwrap();
        }
        for entry in registry.model_policies.iter() {
            let cache_aware = as_cache_aware(entry.value().as_ref()).unwrap();
            assert!(
                cache_aware.kv_event_monitor_is_set_for_test(),
                "policy for {} missed the concurrently-set monitor",
                entry.key()
            );
        }
        registry.set_kv_event_monitor(None);
        registry.clear();
    }
}

/// The registry builds a pair's side policies, from the side and the
/// side's settings.
#[test]
fn the_registry_builds_a_pairs_sides_from_their_settings() {
    use crate::policies::RoundRobinPolicy;

    let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
    classic.set_side_policy(Side::Prefill, &PolicyConfig::RoundRobin);
    classic.set_side_policy(Side::Decode, &PolicyConfig::Random);
    assert!(classic
        .get_prefill_policy()
        .as_any()
        .is::<RoundRobinPolicy>());
    assert_eq!(classic.get_decode_policy().name(), "random");
}

/// The PD/EPD policies are set after the app context wired the shared state
/// into the registry (the KV event monitor, the load feed, and the mesh
/// tree bridge that `MeshAdapters::start` attaches), so the policy setters
/// hand all of it over themselves.
#[tokio::test]
async fn pd_role_policies_receive_the_shared_state_set_before_them() {
    use std::collections::BTreeMap;

    use smg_mesh::MeshKV;

    use crate::{mesh::MeshAdapters, routers::common::snapshot::WorkerRegistry};

    let registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    registry.set_kv_event_monitor(Some(Arc::new(KvEventMonitor::new())));
    let (_load_tx, load_rx) = watch::channel(LoadSnapshot::from_loads_for_test(Vec::new()));
    registry.set_load_receiver(Some(load_rx));
    let mesh = MeshKV::new("node-a".into());
    let _adapters = MeshAdapters::start(
        &mesh,
        "node-a".into(),
        Arc::new(WorkerRegistry::new()),
        Arc::new(RwLock::new(BTreeMap::new())),
        Arc::clone(&registry),
    );

    let prefill = cache_aware_policy();
    let decode = cache_aware_policy();
    let encode = cache_aware_policy();
    registry.set_prefill_policy(Arc::clone(&prefill));
    registry.set_decode_policy(Arc::clone(&decode));
    registry.set_encode_policy(Arc::clone(&encode));

    for (role, policy) in [("prefill", prefill), ("decode", decode), ("encode", encode)] {
        let cache_aware = as_cache_aware(policy.as_ref()).unwrap();
        assert!(
            cache_aware.kv_event_monitor_is_set_for_test(),
            "{role} policy missed the KV event monitor"
        );
        assert!(
            cache_aware.has_load_receiver_for_test(),
            "{role} policy missed the load feed"
        );
        assert!(
            cache_aware.mesh_attached_for_test(),
            "{role} policy missed the mesh tree bridge"
        );
    }
}

#[test]
fn hinted_policy_without_operator_config_uses_type_defaults() {
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let policy = registry.on_worker_added("llama-3", Some("cache_aware"));
    let config = as_cache_aware(policy.as_ref()).unwrap().config_for_test();
    let defaults = CacheAwareConfig::default();
    assert_eq!(config.cache_threshold, defaults.cache_threshold);
    assert_eq!(config.max_tree_size, defaults.max_tree_size);
    assert_eq!(
        config.eviction_interval_secs,
        defaults.eviction_interval_secs
    );
}

#[test]
fn test_pd_cache_aware_policy_initialization() {
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
    registry.set_prefill_policy(cache_aware_policy());
    registry.set_decode_policy(cache_aware_policy());

    let prefill_workers = vec![
        worker_of("http://prefill-1:8000", WorkerType::Prefill),
        worker_of("http://prefill-2:8000", WorkerType::Prefill),
    ];
    let decode_workers = vec![
        worker_of("http://decode-1:8000", WorkerType::Decode),
        worker_of("http://decode-2:8000", WorkerType::Decode),
    ];

    registry.init_pd_cache_aware_policies(&prefill_workers, &decode_workers);

    let prefill_policy = registry.get_prefill_policy();
    let decode_policy = registry.get_decode_policy();
    let info = SelectWorkerInfo {
        request_text: Some("shared prefix request"),
        ..Default::default()
    };

    let prefill_first = prefill_policy.select_worker(&prefill_workers, &info);
    let prefill_second = prefill_policy.select_worker(&prefill_workers, &info);
    assert!(prefill_first.is_some());
    assert_eq!(prefill_first, prefill_second);

    let decode_first = decode_policy.select_worker(&decode_workers, &info);
    let decode_second = decode_policy.select_worker(&decode_workers, &info);
    assert!(decode_first.is_some());
    assert_eq!(decode_first, decode_second);

    registry.remove_worker_from_pd_cache_aware("http://prefill-1:8000");
    registry.remove_worker_from_pd_cache_aware("http://decode-1:8000");
}

/// The worker URLs a cache-aware policy's string tree routes to for `model`.
fn tree_of(policy: &Arc<dyn LoadBalancingPolicy>, model: &str) -> Vec<String> {
    as_cache_aware(policy.as_ref())
        .expect("a cache-aware policy")
        .tree_tenants_for_test(model)
}

/// A registry whose policy for `llama-3` is cache-aware, and two of that
/// model's workers, routed by `init_cache_aware_policy`.
fn cache_aware_model() -> (
    PolicyRegistry,
    Arc<dyn LoadBalancingPolicy>,
    Vec<Arc<dyn Worker>>,
) {
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let policy = registry.on_worker_added("llama-3", Some("cache_aware"));
    let workers = vec![
        ready_worker("http://w1:8000", "llama-3"),
        ready_worker("http://w2:8000", "llama-3"),
    ];
    assert!(
        tree_of(&policy, "llama-3").is_empty(),
        "a fresh tree is empty"
    );
    registry.init_cache_aware_policy("llama-3", &workers);
    (registry, policy, workers)
}

#[test]
fn init_cache_aware_policy_fills_the_models_tree() {
    let (_registry, policy, _workers) = cache_aware_model();
    assert_eq!(
        tree_of(&policy, "llama-3"),
        ["http://w1:8000", "http://w2:8000"]
    );
}

#[test]
fn remove_worker_from_cache_aware_drops_the_worker_from_the_tree() {
    let (registry, policy, _workers) = cache_aware_model();
    registry.remove_worker_from_cache_aware("llama-3", "http://w1:8000");
    assert_eq!(tree_of(&policy, "llama-3"), ["http://w2:8000"]);
}

#[test]
fn remove_workers_from_cache_aware_empties_the_models_tree() {
    let (registry, policy, workers) = cache_aware_model();
    let urls: HashSet<String> = workers.iter().map(|w| w.url().to_string()).collect();
    registry.remove_workers_from_cache_aware("llama-3", &urls);
    assert!(tree_of(&policy, "llama-3").is_empty());
}

/// A registry made for Grand Central keeps the token trees the
/// engine is lent: none until the start asks, one owner however often
/// it asks, under the numbers of the document the start hands it. The
/// trees are made with their task: a worker the worker registry lost is
/// taken out of them, and the call that takes a worker out of a
/// cache-aware policy's trees finds no policy in such a registry.
#[tokio::test]
async fn a_worker_that_left_is_taken_out_of_the_lent_trees() {
    let config = RouterConfig {
        policy: cache_aware_config(),
        ..RouterConfig::default()
    };
    let document = config.policy_document().expect("the settings' document");
    let registry =
        PolicyRegistry::for_engine(config.policy.clone(), RoutingKeyOverrideConfig::default());
    let workers = WorkerRegistry::new();
    for url in ["http://w1:8000", "http://w2:8000"] {
        workers.register(ready_worker(url, "llama-3"));
    }
    assert!(registry.lent_trees().is_none());
    let trees = registry.lend_trees(&document, 8, &workers);
    assert!(Arc::ptr_eq(
        &trees,
        &registry.lend_trees(&document, 8, &workers)
    ));
    let tokens: Vec<u32> = (0..64).collect();
    let tree = trees.token_tree("llama-3");
    assert_eq!(tree.page_size(), 8, "the block size the start handed");
    tree.insert_tokens(&tokens, "http://w1:8000");
    tree.insert_tokens(&tokens, "http://w2:8000");

    workers
        .remove_by_url("http://w1:8000")
        .expect("the removal");
    let bound = Instant::now() + Duration::from_secs(60);
    while tree.get_tenant_token_counts().len() > 1 {
        assert!(Instant::now() < bound, "the trees' task never purged");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let kept: Vec<String> = tree.get_tenant_token_counts().into_keys().collect();
    assert_eq!(kept, ["http://w2:8000"]);
    // The removal step makes its call with the engine on too.
    let left = HashSet::from(["http://w1:8000".to_owned()]);
    registry.remove_workers_from_cache_aware("llama-3", &left);
    assert_eq!(registry.classic_made_or_asked(), 0);
}

#[test]
fn init_pd_cache_aware_policies_fills_both_role_trees() {
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
    registry.set_prefill_policy(cache_aware_policy());
    registry.set_decode_policy(cache_aware_policy());
    let prefill = vec![worker_of("http://prefill-1:8000", WorkerType::Prefill)];
    let decode = vec![worker_of("http://decode-1:8000", WorkerType::Decode)];
    registry.init_pd_cache_aware_policies(&prefill, &decode);
    assert_eq!(
        tree_of(&registry.get_prefill_policy(), prefill[0].model_id()),
        ["http://prefill-1:8000"]
    );
    assert_eq!(
        tree_of(&registry.get_decode_policy(), decode[0].model_id()),
        ["http://decode-1:8000"]
    );
}

/// A policy that remembers completions and reconciliation ticks.
#[derive(Debug, Default)]
struct CompletionRecorder {
    completed: std::sync::Mutex<Vec<String>>,
    reconciled: std::sync::Mutex<Vec<(String, usize)>>,
}

impl LoadBalancingPolicy for CompletionRecorder {
    fn select_worker(
        &self,
        workers: &[Arc<dyn Worker>],
        _info: &SelectWorkerInfo,
    ) -> Option<usize> {
        (!workers.is_empty()).then_some(0)
    }

    fn on_request_complete(&self, worker_url: &str) {
        self.completed.lock().unwrap().push(worker_url.to_string());
    }

    fn reconcile_in_flight(&self, worker_url: &str, in_flight: usize) {
        self.reconciled
            .lock()
            .unwrap()
            .push((worker_url.to_string(), in_flight));
    }

    fn name(&self) -> &'static str {
        "completion_recorder"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[test]
fn completion_sink_reports_to_the_policy_that_owns_the_worker_type() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let prefill_policy = Arc::new(CompletionRecorder::default());
    let decode_policy = Arc::new(CompletionRecorder::default());
    registry.set_prefill_policy(Arc::clone(&prefill_policy) as Arc<dyn LoadBalancingPolicy>);
    registry.set_decode_policy(Arc::clone(&decode_policy) as Arc<dyn LoadBalancingPolicy>);
    let sink = registry.completion_sink();

    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill:9000")
            .worker_type(WorkerType::Prefill)
            .build(),
    );
    let decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode:9000")
            .worker_type(WorkerType::Decode)
            .build(),
    );
    let regular: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://regular:9000")
            .worker_type(WorkerType::Regular)
            .build(),
    );
    for worker in [&prefill, &decode, &regular] {
        worker.set_completion_sink(Some(Arc::clone(&sink)));
    }

    drop(WorkerLoadGuard::with_key(Arc::clone(&prefill), None));
    drop(WorkerLoadGuard::with_key(Arc::clone(&decode), None));
    // The regular worker's model policy (random) accepts the completion silently.
    drop(WorkerLoadGuard::with_key(Arc::clone(&regular), None));

    assert_eq!(
        prefill_policy.completed.lock().unwrap().as_slice(),
        ["grpc://prefill:9000"]
    );
    assert_eq!(
        decode_policy.completed.lock().unwrap().as_slice(),
        ["grpc://decode:9000"]
    );

    // A worker that outlives its registry reports to nobody.
    drop(registry);
    drop(WorkerLoadGuard::with_key(Arc::clone(&prefill), None));
    assert_eq!(prefill_policy.completed.lock().unwrap().len(), 1);
}

/// A [`CompletionRecorder`] that says it hears no request's end.
#[derive(Debug, Default)]
struct SaysNo(CompletionRecorder);

impl LoadBalancingPolicy for SaysNo {
    fn select_worker(&self, workers: &[Arc<dyn Worker>], info: &SelectWorkerInfo) -> Option<usize> {
        self.0.select_worker(workers, info)
    }

    fn on_request_complete(&self, worker_url: &str) {
        self.0.on_request_complete(worker_url);
    }

    fn hears_request_complete(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "says_no"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// While no policy of the registry hears a request's end, the sink
/// reports to none, and a sink made in that time reports again from the
/// entry of a policy that hears: to the policy that owns the worker, as
/// before.
#[test]
fn completion_sink_reports_to_no_policy_until_one_that_hears_enters() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let prefill_policy = Arc::new(SaysNo::default());
    registry.set_prefill_policy(Arc::clone(&prefill_policy) as Arc<dyn LoadBalancingPolicy>);
    let sink = registry.completion_sink();
    let worker_of = |url: &str, worker_type| -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .build(),
        );
        worker.set_completion_sink(Some(Arc::clone(&sink)));
        worker
    };
    let prefill = worker_of("grpc://prefill:9000", WorkerType::Prefill);
    let decode = worker_of("grpc://decode:9000", WorkerType::Decode);

    drop(WorkerLoadGuard::with_key(Arc::clone(&prefill), None));
    assert!(
        prefill_policy.0.completed.lock().unwrap().is_empty(),
        "no policy of the registry hears"
    );

    let decode_policy = Arc::new(CompletionRecorder::default());
    registry.set_decode_policy(Arc::clone(&decode_policy) as Arc<dyn LoadBalancingPolicy>);
    drop(WorkerLoadGuard::with_key(Arc::clone(&decode), None));
    drop(WorkerLoadGuard::with_key(Arc::clone(&prefill), None));
    assert_eq!(
        decode_policy.completed.lock().unwrap().as_slice(),
        ["grpc://decode:9000"]
    );
    assert_eq!(
        prefill_policy.0.completed.lock().unwrap().as_slice(),
        ["grpc://prefill:9000"]
    );
}

/// Of the stock policies cache_aware alone hears a request's end, and
/// only while it books dispatches (`selection_accounting_ttl_ms` above
/// 0). A policy that hears is noted on every road it enters the registry
/// by: as the default, for a model's hint and on each side.
#[test]
fn a_policy_that_hears_is_noted_on_every_road_it_enters_by() {
    let heard = |registry: &PolicyRegistry| registry.completion_heard.load(Ordering::Acquire);
    let quiet = || PolicyRegistry::new(PolicyConfig::Random);

    for name in [
        "random",
        "round_robin",
        "passthrough",
        "power_of_two",
        "least_load",
        "bucket",
        "manual",
        "consistent_hashing",
        "prefix_hash",
        "cache_aware",
    ] {
        let registry = quiet();
        let policy = registry.on_worker_added("model", Some(name));
        assert_eq!(policy.name(), name);
        assert!(!heard(&registry), "{name}");
    }

    // A cache_aware that books nothing, the default, is the tenth that
    // does not hear.
    assert!(!heard(&PolicyRegistry::new(cache_aware_config())));

    let booking = || {
        let mut config = cache_aware_config();
        if let PolicyConfig::CacheAware {
            selection_accounting_ttl_ms,
            ..
        } = &mut config
        {
            *selection_accounting_ttl_ms = 500;
        }
        PolicyRegistry::new(config)
    };
    assert!(heard(&booking()));

    // A hinted cache_aware takes the operator's settings and so books
    // too. The default policy set the word already: it is cleared to
    // show the hint's road alone.
    let by_hint = booking();
    by_hint.completion_heard.store(false, Ordering::Release);
    assert_eq!(
        by_hint.on_worker_added("model", Some("cache_aware")).name(),
        "cache_aware"
    );
    assert!(heard(&by_hint));

    for set in [
        PolicyRegistry::set_prefill_policy,
        PolicyRegistry::set_decode_policy,
        PolicyRegistry::set_encode_policy,
    ] {
        let registry = quiet();
        set(&registry, Arc::new(CompletionRecorder::default()));
        assert!(heard(&registry));
    }
}

#[test]
fn reconcile_in_flight_reaches_the_policy_that_owns_the_worker_type() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let decode_policy = Arc::new(CompletionRecorder::default());
    registry.set_decode_policy(Arc::clone(&decode_policy) as Arc<dyn LoadBalancingPolicy>);
    let decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode:9000")
            .worker_type(WorkerType::Decode)
            .build(),
    );

    // The count handed over is the router's live one: two guards held,
    // then none.
    let held = [
        WorkerLoadGuard::with_key(Arc::clone(&decode), None),
        WorkerLoadGuard::with_key(Arc::clone(&decode), None),
    ];
    registry.reconcile_in_flight(decode.as_ref());
    drop(held);
    // The second time as the worker's monitor asks it: through the trait.
    let consumer: &dyn LoadConsumer = registry.as_ref();
    consumer.reconcile_in_flight(decode.as_ref());
    assert_eq!(
        decode_policy.reconciled.lock().unwrap().as_slice(),
        [
            ("grpc://decode:9000".to_string(), 2),
            ("grpc://decode:9000".to_string(), 0)
        ]
    );
}

/// A policy that remembers which workers it was told to forget and
/// consumes no load reports.
#[derive(Debug, Default)]
struct RemovalRecorder {
    removed: std::sync::Mutex<Vec<String>>,
}

impl LoadBalancingPolicy for RemovalRecorder {
    fn select_worker(
        &self,
        workers: &[Arc<dyn Worker>],
        _info: &SelectWorkerInfo,
    ) -> Option<usize> {
        (!workers.is_empty()).then_some(0)
    }

    fn remove_worker(&self, url: &str) {
        self.removed.lock().unwrap().push(url.to_string());
    }

    fn name(&self) -> &'static str {
        "removal_recorder"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A worker's removal reaches every policy instance once: the ones that
/// consume load reports and the ones that do not, a shared instance once
/// however many roles it serves.
#[test]
fn worker_removal_reaches_every_policy_once() {
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let shared = Arc::new(RemovalRecorder::default());
    registry.set_prefill_policy(Arc::clone(&shared) as Arc<dyn LoadBalancingPolicy>);
    registry.set_decode_policy(Arc::clone(&shared) as Arc<dyn LoadBalancingPolicy>);
    let per_model = Arc::new(RemovalRecorder::default());
    registry.model_policies.insert(
        "m1".to_string(),
        Arc::clone(&per_model) as Arc<dyn LoadBalancingPolicy>,
    );

    registry.remove_worker_from_policies("http://w2:8000");

    assert_eq!(
        shared.removed.lock().unwrap().as_slice(),
        ["http://w2:8000"]
    );
    assert_eq!(
        per_model.removed.lock().unwrap().as_slice(),
        ["http://w2:8000"]
    );
}

/// The PD bucket init reaches a bucket prefill policy by its type: the
/// partition exists after it, so the largest size is placed in the last
/// range and not by the no-partition fallback.
#[test]
fn init_pd_bucket_policies_reaches_the_bucket_policy() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
    registry.set_prefill_policy(Arc::new(BucketPolicy::with_config(BucketConfig {
        balance_abs_threshold: usize::MAX,
        bucket_adjust_interval_secs: 3600,
        ..Default::default()
    })));
    let prefill = vec![
        worker_of("http://prefill-1:8000", WorkerType::Prefill),
        worker_of("http://prefill-2:8000", WorkerType::Prefill),
        worker_of("http://prefill-3:8000", WorkerType::Prefill),
    ];

    registry.init_pd_bucket_policies(&prefill);

    assert!(logs.contain("Initializing prefill bucket policy with 3 workers"));
    let text = "a".repeat(10_000);
    let info = SelectWorkerInfo {
        request_text: Some(&text),
        ..Default::default()
    };
    let selected = registry
        .get_prefill_policy()
        .select_worker(&prefill, &info)
        .unwrap_or_else(|| panic!("a request of 10000 chars selects no prefill worker"));
    assert_eq!(
        prefill[selected].url(),
        "http://prefill-3:8000",
        "the largest size falls in the last range of the even split"
    );
    assert!(!logs.contain("No bucket found for model"));
}

/// Every kind the factory builds by name, set on both sides of a pair:
/// the sides [`PolicyRegistry::pd_lists_read`] names are the sides the
/// two init calls hand their workers, so a registration lists a side's
/// workers for every kind that reads them. A kind the factory learns is
/// added to the list here.
#[test]
fn pd_lists_read_names_the_sides_the_init_calls_hand_their_workers() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    const KINDS: [&str; 10] = [
        "random",
        "round_robin",
        "passthrough",
        "power_of_two",
        "least_load",
        "cache_aware",
        "bucket",
        "manual",
        "consistent_hashing",
        "prefix_hash",
    ];
    for (at, kind) in KINDS.into_iter().enumerate() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        for set in [
            PolicyRegistry::set_prefill_policy,
            PolicyRegistry::set_decode_policy,
        ] {
            let policy = PolicyFactory::create_by_name(kind)
                .unwrap_or_else(|| panic!("the factory builds no {kind} policy"));
            set(&registry, policy);
        }
        // A list length of the kind's own tells its debug lines from the
        // lines of the kinds before it.
        let count = at + 2;
        let side = |role: &str, worker_type: WorkerType| -> Vec<Arc<dyn Worker>> {
            (0..count)
                .map(|i| worker_of(&format!("http://{role}-{i}:8000"), worker_type))
                .collect()
        };
        let prefill = side("prefill", WorkerType::Prefill);
        let decode = side("decode", WorkerType::Decode);

        registry.init_pd_cache_aware_policies(&prefill, &decode);
        registry.init_pd_bucket_policies(&prefill);

        let read = registry.pd_lists_read();
        logs.assert(|lines: &[&str]| {
            let handed = |role: &str| {
                let start = format!("Initializing {role} ");
                let end = format!("policy with {count} workers");
                lines
                    .iter()
                    .any(|line| line.contains(&start) && line.contains(&end))
            };
            let handed = (handed("prefill"), handed("decode"));
            if handed == read {
                Ok(())
            } else {
                Err(format!(
                    "{kind}: the init calls hand the sides {handed:?} and pd_lists_read says {read:?}"
                ))
            }
        });
    }
}

/// A prefill worker's removal reaches the bucket policy, which keeps the
/// prefill workers' size partition without consuming load reports: every
/// request size still selects one of the workers left.
#[test]
fn removing_a_prefill_worker_reaches_the_bucket_policy() {
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
    registry.set_prefill_policy(Arc::new(BucketPolicy::with_config(BucketConfig {
        balance_abs_threshold: usize::MAX,
        bucket_adjust_interval_secs: 3600,
        ..Default::default()
    })));
    let prefill = vec![
        worker_of("http://prefill-1:8000", WorkerType::Prefill),
        worker_of("http://prefill-2:8000", WorkerType::Prefill),
        worker_of("http://prefill-3:8000", WorkerType::Prefill),
    ];
    registry.init_pd_bucket_policies(&prefill);

    registry.remove_worker_from_policies("http://prefill-2:8000");

    let remaining = [Arc::clone(&prefill[0]), Arc::clone(&prefill[2])];
    let policy = registry.get_prefill_policy();
    for size in [0, 1364, 1365, 2000, 2729, 2730, 10_000] {
        let text = "a".repeat(size);
        let info = SelectWorkerInfo {
            request_text: Some(&text),
            ..Default::default()
        };
        let selected = policy
            .select_worker(&remaining, &info)
            .unwrap_or_else(|| panic!("a request of {size} chars selects no prefill worker"));
        assert_ne!(
            remaining[selected].url(),
            "http://prefill-2:8000",
            "size {size}"
        );
    }
}

/// The keyed decisions of a replay under the delegating override: eight
/// regular workers behind a round-robin registry, sixteen session keys
/// picked over three rounds, two workers vetoed for the second round and
/// back for the third (a pin whose worker is vetoed respills and
/// follows the respill). The sequence was recorded from the override
/// that built its eligible list before reading the pin and copied the
/// key per lookup; the override that reads the pin borrowed and lists
/// only to assign must pick the same.
#[test]
fn the_replayed_keyed_requests_pick_the_recorded_sequence() {
    const RECORDED: [usize; 48] = [
        0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 1, 3, 4, 3, 6, 7, 0, 1, 4, 3, 4, 6,
        6, 7, 0, 1, 1, 3, 4, 3, 6, 7, 0, 1, 4, 3, 4, 6, 6, 7,
    ];
    let reg = PolicyRegistry::with_override(
        PolicyConfig::RoundRobin,
        rid_override(ManualAssignmentMode::Delegate),
    );
    let policy = reg.get_default_policy();
    let workers: Vec<Arc<dyn Worker>> = (0..8)
        .map(|i| worker_of(&format!("http://w{i}"), WorkerType::Regular))
        .collect();
    let keys: Vec<String> = (0..16).map(|i| format!("conv{i}_t{}", i % 3)).collect();
    let mut picks = Vec::with_capacity(RECORDED.len());
    for round in 0..3 {
        for vetoed in [2, 5] {
            workers[vetoed].set_overloaded(round == 1);
        }
        for key in &keys {
            let info = SelectWorkerInfo {
                rid_key: Some(key),
                ..Default::default()
            };
            picks.push(
                reg.select_worker(&policy, &workers, &info)
                    .expect("six workers stay eligible"),
            );
        }
    }
    assert_eq!(
        picks, RECORDED,
        "the replay picked {picks:?}; the recorded sequence is the decision"
    );
}

/// Hands `reg` an engine over a stock preset's document, as the
/// gateway's start hands the one it started.
fn preset_engine_on(reg: &PolicyRegistry, preset: &str) {
    use smg_grand_central::document::{AppliedSpec, PolicySpec};

    use crate::routers::common::placement::tests::engine_on;

    let document = PolicySpec::preset(preset).expect("a stock preset");
    engine_on(
        reg,
        AppliedSpec::validate(&document).expect("a valid document"),
    );
}

/// Where Grand Central places every request its document answers
/// the text questions, from the call that sets the engine on, and the
/// settings' policy is asked nothing: each row's settings say the
/// opposite of its document. A document reads the text of a request
/// that carries no token ids where a stage hashes the text's windows
/// (`cache_aware`, `prefix_hash`) or places by the prompt's size
/// (`bucket`), and no stock stage reads the text beside token ids. A
/// routing key under the sticky override lifts nothing: the document's
/// stages place a key that follows no session yet. A valid
/// routing-tokens hint lifts the need as it does under a classic
/// policy, and a change of the membership keeps the document's answer.
///
/// Both registries answer so: the one a gateway makes where Grand
/// Central runs, and a classic one handed an engine. The first
/// answers nothing before its engine is set, hands the pair's question
/// the pairs' own stored answer through its stand-in, and makes no
/// classic policy object. Under one binding of every phase that answer
/// is the document's. The second asks its two side policies.
#[test]
fn an_engines_document_answers_the_text_questions() {
    type Made = fn(PolicyConfig, RoutingKeyOverrideConfig) -> PolicyRegistry;
    let kinds: [(Made, bool); 2] = [
        (PolicyRegistry::for_engine, false),
        (PolicyRegistry::with_override, true),
    ];
    let keyed = headers_with_routing_key("session-A");
    let hinted = headers_with_tokens("1,2,3");
    for (preset, reads) in [
        ("round_robin", false),
        ("consistent_hashing", false),
        ("cache_aware", true),
        ("prefix_hash", true),
        ("bucket", true),
    ] {
        for (made, classic) in kinds {
            let settings = if reads {
                PolicyConfig::RoundRobin
            } else {
                cache_aware_config()
            };
            let reg = made(settings, enabled_override());
            let before = classic && !reads;
            assert_eq!(reg.any_policy_needs_request_text(None), before, "{preset}");
            preset_engine_on(&reg, preset);
            let answers = |reg: &PolicyRegistry| {
                [
                    reg.any_policy_needs_request_text(None),
                    reg.any_policy_needs_request_text(Some(&keyed)),
                    reg.any_policy_needs_request_text(Some(&hinted)),
                    reg.any_policy_needs_request_text_with_tokens(None),
                    reg.any_policy_needs_request_text_with_tokens(Some(&keyed)),
                ]
            };
            let documents = [reads, reads, false, false, false];
            assert_eq!(answers(&reg), documents, "{preset}");
            // A model's first worker and its model's leaving refresh
            // the stored answer: it stays the document's.
            let _ = reg.on_worker_added("m", Some("cache_aware"));
            assert_eq!(answers(&reg), documents, "{preset}: a worker added");
            reg.on_model_unserved("m");
            assert_eq!(answers(&reg), documents, "{preset}: its model unserved");
            // A classic registry asks its two side policies, here the
            // settings' one: the pairs' stored answer is never its own.
            let pairs = if classic { !reads } else { reads };
            assert_eq!(reg.pair_needs_request_text(), pairs, "{preset}");
            if !classic {
                assert_eq!(reg.classic_made_or_asked(), 0, "{preset}");
            }
        }
    }
}

/// A document that takes a routing key from a request's own id asks for
/// the body of a request that carries no token ids: the id stands
/// there, and a route that sent the body on unread would hand the
/// engine no id. The answer stands under a routing key of the sticky
/// override, and a valid routing-tokens hint lifts the need as it
/// lifts a classic policy's. The stock document reads its key from
/// headers and asks for no body. The id is found in whichever binding
/// reads it: in the third row one model's, behind another model's and
/// ahead of the rest's, which read headers. A document whose stage
/// reads the text asks for the body as it asks for the text.
///
/// No text question reads the id: the registry's, the main policy's
/// and the pair routers' answer for the text alone under each
/// document, so a route that holds a request's body renders no text
/// for an id.
#[test]
fn a_document_keyed_by_the_request_id_asks_for_the_body() {
    use smg_grand_central::document::{AppliedSpec, KeySourceSpec, PolicySpec, RoutingKeySpec};

    use crate::routers::common::placement::tests::engine_on;

    let stock = PolicySpec::preset("consistent_hashing").expect("a stock preset");
    let binding = |model: &str, by_request_id: bool| {
        let mut binding = stock.bindings[0].clone();
        binding.matcher.model = model.to_string();
        if by_request_id {
            let mut source = KeySourceSpec::default();
            source.rid = true;
            binding.routing_key = Some(RoutingKeySpec::of(vec![source]));
        }
        binding
    };
    let of = |bindings| {
        let mut document = stock.clone();
        document.bindings = bindings;
        document
    };
    let some_model = vec![
        binding("m", false),
        binding("chat-*", true),
        binding("*", false),
    ];
    let reads_text = PolicySpec::preset("cache_aware").expect("a stock preset");
    let keyed = headers_with_routing_key("session-A");
    let hinted = headers_with_tokens("1,2,3");
    let asked = [None, Some(&keyed), Some(&hinted)];
    for (name, document, id, text) in [
        ("headers", of(vec![binding("*", false)]), false, false),
        ("the id", of(vec![binding("*", true)]), true, false),
        ("one model's id", of(some_model), true, false),
        ("the text", reads_text, false, true),
    ] {
        let reg = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, enabled_override());
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        engine_on(&reg, spec);
        let body = asked.map(|headers| reg.any_policy_needs_request_body(headers));
        assert_eq!(body, [id || text, id || text, false], "{name}");
        let texts = asked.map(|headers| reg.any_policy_needs_request_text(headers));
        assert_eq!(texts, [text, text, false], "{name}");
        assert!(
            !reg.any_policy_needs_request_text_with_tokens(None),
            "{name}"
        );
        // The object a getter hands out answers the text question from
        // the stored bits, and the pair routes ask the two side slots'.
        let main = reg.get_policy_or_default("m");
        assert_eq!(main.needs_request_text(), text, "{name}");
        assert_eq!(reg.pair_needs_request_text(), text, "{name}");
        assert_eq!(reg.classic_made_or_asked(), 0, "{name}");
    }
}

/// The name the registry answers for a pair's side is the one the
/// settings give the side's policy, kept where the side is set, and the
/// first name set stands as the first policy does. A side the settings
/// give no policy answers what its getter falls back to: the main
/// policy, and `consistent_hashing` for an encode side. Under the
/// classic policies the name is the one the side's policy object
/// answers for itself. A registry made for Grand Central answers
/// the same names and makes no policy object for them.
#[test]
fn the_settings_name_each_side_of_a_pair() {
    let sides = [Side::Prefill, Side::Decode, Side::Encode];
    let names = |reg: &PolicyRegistry| sides.map(|side| reg.side_policy_name(side));
    let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let engine = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    for reg in [&classic, &engine] {
        assert_eq!(
            names(reg),
            ["round_robin", "round_robin", "consistent_hashing"]
        );
        reg.set_side_policy(Side::Prefill, &PolicyConfig::Random);
        reg.set_side_policy(Side::Decode, &PolicyConfig::ConsistentHashing);
        reg.set_side_policy(Side::Encode, &PolicyConfig::Passthrough);
        let set = ["random", "consistent_hashing", "passthrough"];
        assert_eq!(names(reg), set);
        for side in sides {
            reg.set_side_policy(side, &PolicyConfig::RoundRobin);
        }
        assert_eq!(names(reg), set, "the first name set stands");
    }
    let objects = [
        classic.get_prefill_policy().name(),
        classic.get_decode_policy().name(),
        classic.get_encode_policy().name(),
    ];
    assert_eq!(names(&classic), objects);
    assert_eq!(engine.classic_made_or_asked(), 0);
}

/// The name the registry answers for the settings' main policy is the
/// name that policy's object answers for itself, for every policy the
/// settings can name: a selection Grand Central counts under the
/// settings' name is counted where a classic selection counts it.
#[test]
fn the_settings_name_each_policy_as_it_names_itself() {
    for name in [
        "random",
        "round_robin",
        "passthrough",
        "cache_aware",
        "power_of_two",
        "least_load",
        "bucket",
        "manual",
        "consistent_hashing",
        "prefix_hash",
    ] {
        // The two policies whose settings name fields with no default.
        let mut settings = serde_json::json!({
            "type": name,
            "balance_abs_threshold": 32,
            "balance_rel_threshold": 1.1,
        });
        match name {
            "cache_aware" => {
                settings["cache_threshold"] = 0.5.into();
                settings["eviction_interval_secs"] = 0.into();
                settings["max_tree_size"] = 4096.into();
            }
            "bucket" => settings["bucket_adjust_interval_secs"] = 5.into(),
            _ => settings = serde_json::json!({ "type": name }),
        }
        let settings: PolicyConfig =
            serde_json::from_value(settings).expect("the policy's settings");
        let reg = PolicyRegistry::new(settings);
        assert_eq!(reg.policy_name(), name);
        assert_eq!(reg.policy_name(), reg.get_default_policy().name());
    }
}
