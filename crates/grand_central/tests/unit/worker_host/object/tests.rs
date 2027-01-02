use std::{
    collections::{BTreeMap, HashMap},
    time::Instant,
};

use smg_worker::worker::RuntimeType;

use super::*;
use crate::{
    engine::view::threshold_permille,
    store::{identity, Registrant},
};

const URL: &str = "http://w:8000";

fn row(facts: WorkerFacts) -> WorkerRow {
    WorkerRow {
        id: identity(&facts.key, facts.incarnation),
        facts,
        status: WorkerStatus::Pending,
        overloaded: false,
        revision: 1,
        admitted_at: Instant::now(),
        maker: Registrant::Control,
    }
}

fn at(key: &str) -> WorkerFacts {
    WorkerFacts {
        key: key.to_string(),
        ..WorkerFacts::default()
    }
}

fn ids(object: &Arc<dyn Worker>) -> Vec<String> {
    object.models().into_iter().map(|card| card.id).collect()
}

#[test]
fn a_rows_thresholds_read_back_from_the_ratio_an_object_states() {
    for permille in 1..=1_000_u16 {
        let stated = thresholds(&Overload {
            kv_usage_permille: Some(permille),
            waiting_requests: Some(u32::from(permille)),
        });
        assert_eq!(stated.waiting_requests, Some(usize::from(permille)));
        let usage = stated.token_usage.expect("a usage");
        assert_eq!(threshold_permille(usage), permille);
    }
    let stated = thresholds(&Overload {
        kv_usage_permille: Some(800),
        waiting_requests: None,
    });
    assert_eq!(stated.token_usage, Some(0.8));
    assert_eq!(thresholds(&Overload::default()), OverloadUpdate::default());
}

#[test]
fn a_threshold_of_none_is_one_on_the_object() {
    let policy = HealthPolicy {
        failure_threshold: 0,
        success_threshold: 0,
        ..HealthPolicy::default()
    };
    let checks = checks(&policy, None);
    assert_eq!((checks.failure_threshold, checks.success_threshold), (1, 1));
}

#[test]
fn every_fact_the_table_carries_reads_back_from_the_objects_field() {
    let facts = WorkerFacts {
        engine: "grpc://engine:9000".to_string(),
        incarnation: 3,
        role: Role::Prefill,
        wire_modes: WireModes::GRPC,
        engine_kind: "generic".to_string(),
        models: vec!["m".to_string(), "n".to_string()],
        dp_rank: 1,
        dp_size: 2,
        labels: BTreeMap::from([("tier".to_string(), "gold".to_string())]),
        kv_block_size: Some(32),
        bootstrap_port: Some(8_998),
        health: HealthPolicy {
            failure_threshold: 4,
            success_threshold: 5,
            check_interval_ms: 7_000,
            timeout_ms: 2_000,
            probes: true,
        },
        ..at("grpc://engine:9000@1")
    };
    let made = object(&WorkerRow {
        status: WorkerStatus::Ready,
        ..row(facts)
    });
    let spec = &made.metadata().spec;
    assert_eq!(made.url(), "grpc://engine:9000@1");
    assert_eq!(spec.dp_base_url.as_deref(), Some("grpc://engine:9000"));
    assert_eq!(made.base_url(), "grpc://engine:9000");
    assert_eq!(made.worker_type(), &WorkerType::Prefill);
    assert_eq!(made.connection_mode(), &ConnectionMode::Grpc);
    assert_eq!(spec.runtime_type, RuntimeType::Generic);
    assert_eq!(ids(&made), ["m", "n"]);
    assert_eq!((made.dp_rank(), made.dp_size()), (Some(1), Some(2)));
    let labels = HashMap::from([("tier".to_string(), "gold".to_string())]);
    assert_eq!(spec.labels, labels);
    assert_eq!(spec.kv_block_size, Some(32));
    assert_eq!(made.bootstrap_port(), Some(8_998));
    let checks = &made.metadata().health_config;
    assert_eq!((checks.failure_threshold, checks.success_threshold), (4, 5));
    assert_eq!((checks.check_interval_secs, checks.timeout_secs), (7, 2));
    assert!(!checks.disable_health_check);
    assert_eq!(made.status(), ObjectStatus::Ready);
    assert_eq!(made.api_key(), None);
    assert!(made.engine_connector().is_none());
}

#[test]
fn a_row_under_its_engines_address_holds_its_width_and_no_rank() {
    let made = object(&row(WorkerFacts {
        engine: URL.to_string(),
        dp_size: 4,
        ..at(URL)
    }));
    assert_eq!(made.metadata().spec.dp_base_url, None);
    assert_eq!((made.dp_rank(), made.dp_size()), (None, Some(4)));
}

#[test]
fn a_row_of_one_rank_dials_its_key_and_holds_no_rank() {
    for (engine, dp_size) in [(URL, 1), ("", 1), (URL, 0)] {
        let made = object(&row(WorkerFacts {
            engine: engine.to_string(),
            dp_size,
            ..at(URL)
        }));
        let spec = &made.metadata().spec;
        assert_eq!(spec.dp_base_url, None, "engine {engine:?}");
        assert_eq!(made.base_url(), URL);
        assert_eq!((made.dp_rank(), made.dp_size()), (None, None));
        assert_eq!((spec.kv_block_size, made.bootstrap_port()), (None, None));
        assert!(spec.labels.is_empty());
    }
}

#[test]
fn an_object_speaks_one_wire_of_its_rows_set() {
    let (http, grpc, local) = (WireModes::HTTP, WireModes::GRPC, WireModes::ZMQ);
    for (modes, wire) in [
        (WireModes::NONE, ConnectionMode::Http),
        (http, ConnectionMode::Http),
        (grpc, ConnectionMode::Grpc),
        (local, ConnectionMode::Zmq),
        (http.union(grpc), ConnectionMode::Grpc),
        (http.union(local), ConnectionMode::Http),
        (grpc.union(local), ConnectionMode::Grpc),
        (http.union(grpc).union(local), ConnectionMode::Grpc),
    ] {
        let made = object(&row(WorkerFacts {
            wire_modes: modes,
            ..at(URL)
        }));
        assert_eq!(made.connection_mode(), &wire, "{modes:?}");
    }
}

#[test]
fn a_rows_role_and_its_status_are_the_objects_own() {
    for (role, kind) in [
        (Role::Single, WorkerType::Regular),
        (Role::Prefill, WorkerType::Prefill),
        (Role::Decode, WorkerType::Decode),
        (Role::Encode, WorkerType::Encode),
    ] {
        let made = object(&row(WorkerFacts { role, ..at(URL) }));
        assert_eq!(made.worker_type(), &kind);
    }
    for (status, first) in [
        (WorkerStatus::Pending, ObjectStatus::Pending),
        (WorkerStatus::Ready, ObjectStatus::Ready),
        (WorkerStatus::NotReady, ObjectStatus::NotReady),
        (WorkerStatus::Failed, ObjectStatus::Failed),
        (WorkerStatus::Draining, ObjectStatus::Draining),
    ] {
        let made = object(&WorkerRow {
            status,
            ..row(at(URL))
        });
        assert_eq!(made.status(), first);
    }
}

#[test]
fn a_policy_in_milliseconds_is_checked_in_whole_seconds_and_never_none() {
    for (milliseconds, seconds) in [(0, 1), (1, 1), (1_000, 1), (1_001, 2), (60_000, 60)] {
        let made = object(&row(WorkerFacts {
            health: HealthPolicy {
                check_interval_ms: milliseconds,
                timeout_ms: milliseconds,
                probes: false,
                ..HealthPolicy::default()
            },
            ..at(URL)
        }));
        let checks = &made.metadata().health_config;
        assert_eq!(
            (checks.check_interval_secs, checks.timeout_secs),
            (seconds, seconds),
            "{milliseconds} ms"
        );
        assert!(checks.disable_health_check);
        assert_eq!(
            checks.drain_settle_secs,
            HealthCheckConfig::default().drain_settle_secs
        );
        assert_eq!(made.status(), ObjectStatus::Pending);
    }
}

#[test]
fn a_row_of_no_model_is_a_wildcard_and_a_runtime_unknown_is_unspecified() {
    let made = object(&row(at(URL)));
    assert!(made.metadata().spec.models.is_wildcard());
    assert_eq!(made.metadata().spec.runtime_type, RuntimeType::Unspecified);
    let made = object(&row(WorkerFacts {
        models: vec!["m".to_string()],
        engine_kind: "no-such-runtime".to_string(),
        ..at(URL)
    }));
    assert_eq!(ids(&made), ["m"]);
    assert_eq!(made.metadata().spec.runtime_type, RuntimeType::Unspecified);
}

#[test]
fn a_rows_card_carries_the_parsers_its_labels_name() {
    let made = object(&row(WorkerFacts {
        models: vec!["m".to_string()],
        labels: BTreeMap::from([
            ("tool_parser".to_string(), "a-tool-parser".to_string()),
            (
                "reasoning_parser".to_string(),
                "a-reasoning-parser".to_string(),
            ),
        ]),
        ..at(URL)
    }));
    assert_eq!(ids(&made), ["m"]);
    let card = made.models().into_iter().next().expect("a card");
    assert_eq!(card.tool_parser.as_deref(), Some("a-tool-parser"));
    assert_eq!(card.reasoning_parser.as_deref(), Some("a-reasoning-parser"));

    let made = object(&row(WorkerFacts {
        models: vec!["m".to_string()],
        ..at(URL)
    }));
    let card = made.models().into_iter().next().expect("a card");
    assert_eq!(card.tool_parser, None);
    assert_eq!(card.reasoning_parser, None);
}

/// A row that states the window by its fact alone states none until a report of the worker does.
#[test]
fn an_object_states_the_running_window_that_its_rows_labels_name() {
    let window = ("max_running_requests".to_string(), "4".to_string());
    let labelled = object(&row(WorkerFacts {
        labels: BTreeMap::from([window]),
        ..at(URL)
    }));
    assert_eq!(labelled.max_running_requests(), Some(4));
    let by_its_fact = object(&row(WorkerFacts {
        max_running: Some(4),
        ..at(URL)
    }));
    assert_eq!(by_its_fact.max_running_requests(), None);
}

/// A rank row states its base before its cards are built, so a card's warning
/// names the row by its own address. No URL door holds a row: a userinfo
/// before a host of digits is masked.
#[cfg(feature = "in-process")]
#[test]
fn a_rows_skipped_context_window_label_is_warned_of_under_the_rows_masked_address() {
    use crate::engine::framework::admission::edges::tests::logged;
    let labelled = |facts: WorkerFacts| {
        row(WorkerFacts {
            models: vec!["m".to_string()],
            labels: BTreeMap::from([
                ("context_length".to_string(), "abc".to_string()),
                ("max_model_len".to_string(), "4096".to_string()),
            ]),
            ..facts
        })
    };
    let rank = labelled(WorkerFacts {
        engine: "grpc://engine:9000".to_string(),
        dp_rank: 1,
        dp_size: 2,
        ..at("grpc://engine:9000@1")
    });
    let text = logged(|| {
        assert_eq!(object(&rank).context_length("m"), Some(4096));
        object(&labelled(at("http://token@2130706433")));
    });
    assert!(!text.contains("token"), "{text}");
    for named in ["grpc://engine:9000@1", "http://***@2130706433"] {
        let line = format!("worker={named} label=context_length");
        assert!(text.contains(&line), "{named}: {text}");
    }
}

/// What a row's cards cost is held to a number, whatever its labels say. A
/// `num_labels` label within the bound makes the label map a registration
/// makes. One that asks for more class labels than the cards of a row hold
/// together, on one card or over two, leaves them with no map, and so does
/// one the conversion cannot read. The object's own labels stay the row's.
#[test]
fn a_rows_cards_hold_a_bounded_count_of_class_labels() {
    let made = |count: &str, models: &[&str]| {
        object(&row(WorkerFacts {
            models: models.iter().map(|model| (*model).to_string()).collect(),
            labels: BTreeMap::from([("num_labels".to_string(), count.to_string())]),
            ..at(URL)
        }))
    };
    for (count, models, held) in [
        ("3", &["m"][..], 3_usize),
        ("4096", &["m"][..], 4_096),
        ("2048", &["m", "n"][..], 2_048),
        ("4097", &["m"][..], 0),
        ("2049", &["m", "n"][..], 0),
        ("many", &["m"][..], 0),
        // The widest count the conversion reads. It is asked last: where no
        // bound stands, the row before it fails this case first.
        ("4294967295", &["m"][..], 0),
    ] {
        let worker = made(count, models);
        let stated = worker.metadata().spec.labels.get("num_labels").cloned();
        assert_eq!(stated.as_deref(), Some(count));
        let cards = worker.models();
        assert_eq!(cards.len(), models.len(), "{count}");
        for card in cards {
            assert_eq!(card.id2label.len(), held, "{count} over {models:?}");
            assert_eq!(usize::try_from(card.num_labels), Ok(held), "{count}");
        }
    }
}

#[test]
fn a_row_with_unreadable_id2label_json_falls_back_to_bounded_num_labels() {
    for (count, models, held) in [
        ("3", &["m"][..], 3_usize),
        ("2048", &["m", "n"][..], 2_048),
        ("2049", &["m", "n"][..], 0),
        ("4097", &["m"][..], 0),
        ("4294967295", &["m"][..], 0),
    ] {
        let worker = object(&row(WorkerFacts {
            models: models.iter().map(|model| (*model).to_string()).collect(),
            labels: BTreeMap::from([
                ("id2label_json".to_string(), "not json".to_string()),
                ("num_labels".to_string(), count.to_string()),
            ]),
            ..at(URL)
        }));
        let spec_labels = &worker.metadata().spec.labels;
        assert_eq!(
            spec_labels.get("id2label_json").map(String::as_str),
            Some("not json")
        );
        assert_eq!(
            spec_labels.get("num_labels").map(String::as_str),
            Some(count)
        );
        let cards = worker.models();
        assert_eq!(cards.len(), models.len(), "{count}");
        for card in cards {
            assert_eq!(card.id2label.len(), held, "{count}");
            assert_eq!(usize::try_from(card.num_labels), Ok(held), "{count}");
        }
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_multi_model_row_warns_once_for_skipped_class_labels() {
    use crate::engine::framework::admission::edges::tests::logged;
    let multi = row(WorkerFacts {
        models: vec!["m".to_string(), "n".to_string(), "p".to_string()],
        labels: BTreeMap::from([
            ("id2label_json".to_string(), "not json".to_string()),
            ("num_labels".to_string(), "3".to_string()),
        ]),
        ..at(URL)
    });
    let text = logged(|| {
        let worker = object(&multi);
        let cards = worker.models();
        assert_eq!(cards.len(), 3);
        for card in cards {
            assert_eq!(card.id2label.len(), 3);
            assert_eq!(card.num_labels, 3);
        }
    });
    assert_eq!(text.matches("label=id2label_json").count(), 1, "{text}");
}

#[cfg(feature = "in-process")]
#[test]
fn a_rows_skipped_class_label_is_warned_of_under_the_rows_masked_address() {
    use crate::engine::framework::admission::edges::tests::logged;
    let labelled = |facts: WorkerFacts| {
        row(WorkerFacts {
            models: vec!["m".to_string()],
            labels: BTreeMap::from([
                ("id2label_json".to_string(), "not json".to_string()),
                ("num_labels".to_string(), "3".to_string()),
            ]),
            ..facts
        })
    };
    let rank = labelled(WorkerFacts {
        engine: "grpc://engine:9000".to_string(),
        dp_rank: 1,
        dp_size: 2,
        ..at("grpc://engine:9000@1")
    });
    let text = logged(|| {
        let worker = object(&rank);
        assert_eq!(worker.models()[0].num_labels, 3);
        object(&labelled(at("http://token@2130706433")));
    });
    assert!(!text.contains("token"), "{text}");
    for named in ["grpc://engine:9000@1", "http://***@2130706433"] {
        let line = format!("worker={named} label=id2label_json value=not json bytes=8");
        assert!(text.contains(&line), "{named}: {text}");
    }
}

#[test]
fn a_pair_rows_connector_label_is_its_objects_connector() {
    let key = "grpc://pair-host:9000";
    for (role, kind, connector) in [
        (Role::Prefill, WorkerType::Prefill, "NixlConnector"),
        (Role::Decode, WorkerType::Decode, "MooncakeConnector"),
    ] {
        let stated = WorkerFacts {
            role,
            wire_modes: WireModes::GRPC,
            bootstrap_port: Some(8998),
            labels: BTreeMap::from([
                ("kv_connector".to_string(), connector.to_string()),
                ("tier".to_string(), "gold".to_string()),
            ]),
            ..at(key)
        };
        let made = object(&row(stated.clone()));
        let spec = &made.metadata().spec;
        assert_eq!(spec.kv_connector.as_deref(), Some(connector));
        assert_eq!(spec.bootstrap_host, "pair-host");
        assert_eq!(spec.bootstrap_port, Some(8998));
        let tier = HashMap::from([("tier".to_string(), "gold".to_string())]);
        assert_eq!(spec.labels, tier, "the connector's label left the labels");

        let registered = <BasicWorkerBuilder>::new(key)
            .worker_type(kind)
            .connection_mode(ConnectionMode::Grpc)
            .kv_connector(connector)
            .bootstrap_port(Some(8998))
            .label("tier", "gold")
            .build();
        let theirs = &registered.metadata().spec;
        assert_eq!(spec.kv_connector, theirs.kv_connector);
        assert_eq!(spec.bootstrap_host, theirs.bootstrap_host);
        assert_eq!(spec.bootstrap_port, theirs.bootstrap_port);
        assert_eq!(spec.labels, theirs.labels);

        let read = crate::worker_host::facts(made.as_ref(), Some(&stated));
        assert_eq!(read.labels, stated.labels);
    }

    for connector in ["NixlConnector", ""] {
        let stated = WorkerFacts {
            role: Role::Prefill,
            wire_modes: WireModes::GRPC,
            labels: [
                ("kv_connector", connector),
                ("kv_role", "kv_producer"),
                ("kv_engine_id", "engine-1"),
                ("pairing_protocol", "ring-a"),
                ("tier", "gold"),
            ]
            .into_iter()
            .map(|(name, value)| (name.to_string(), value.to_string()))
            .collect(),
            ..at(key)
        };
        let made = object(&row(stated.clone()));
        let spec = &made.metadata().spec;
        let named = (!connector.is_empty()).then_some(connector);
        assert_eq!(spec.kv_connector.as_deref(), named);
        assert_eq!(spec.labels.contains_key("kv_connector"), named.is_none());
        assert_eq!(spec.kv_engine_id.as_deref(), Some("engine-1"));
        let left = named.iter().count() + 1;
        assert_eq!(spec.labels.len(), stated.labels.len() - left);
        let read = crate::worker_host::facts(made.as_ref(), Some(&stated));
        assert_eq!(read.labels, stated.labels, "{connector:?}");
    }
}

#[test]
fn a_rows_engine_id_label_is_its_objects_engine_id() {
    let key = "grpc://pair-host:9000";
    let stated = WorkerFacts {
        role: Role::Prefill,
        wire_modes: WireModes::GRPC,
        bootstrap_port: Some(8998),
        labels: [
            ("kv_connector", "MooncakeConnector"),
            ("kv_engine_id", "engine-1"),
            ("tier", "gold"),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_string(), value.to_string()))
        .collect(),
        ..at(key)
    };
    let made = object(&row(stated.clone()));
    let spec = &made.metadata().spec;
    assert_eq!(spec.kv_engine_id.as_deref(), Some("engine-1"));
    assert_eq!(made.kv_engine_id().as_deref(), Some("engine-1"));
    let tier = HashMap::from([("tier".to_string(), "gold".to_string())]);
    assert_eq!(spec.labels, tier, "both labels left the labels");

    let registered = <BasicWorkerBuilder>::new(key)
        .worker_type(WorkerType::Prefill)
        .connection_mode(ConnectionMode::Grpc)
        .kv_connector("MooncakeConnector")
        .kv_engine_id("engine-1")
        .bootstrap_port(Some(8998))
        .label("tier", "gold")
        .build();
    let theirs = &registered.metadata().spec;
    assert_eq!(spec.kv_connector, theirs.kv_connector);
    assert_eq!(spec.kv_engine_id, theirs.kv_engine_id);
    assert_eq!(made.kv_engine_id(), registered.kv_engine_id());
    assert_eq!(spec.labels, theirs.labels);

    let read = crate::worker_host::facts(made.as_ref(), Some(&stated));
    assert_eq!(read.labels, stated.labels);
    assert!(made.refresh_kv_engine_id(Some("engine-2".to_string())));
    let read = crate::worker_host::facts(made.as_ref(), Some(&stated));
    let id = read.labels.get("kv_engine_id").map(String::as_str);
    assert_eq!(id, Some("engine-2"));
    assert_eq!(read.labels.len(), stated.labels.len());

    let empty = WorkerFacts {
        labels: BTreeMap::from([("kv_engine_id".to_string(), String::new())]),
        ..at(key)
    };
    let made = object(&row(empty.clone()));
    assert_eq!(made.metadata().spec.kv_engine_id, None);
    assert_eq!(made.kv_engine_id(), None);
    let read = crate::worker_host::facts(made.as_ref(), Some(&empty));
    assert_eq!(read.labels, empty.labels);
}

#[test]
fn grouped_dp_discovered_window_scales_while_operator_override_stays_unscaled() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        load::capacity::serving_window_sum,
        registry::WorkerRegistry,
        worker::{WorkerSpec, WorkerStatus as ObjectStatus},
    };

    let sum_of = |w: Arc<dyn Worker>| {
        let reg = WorkerRegistry::<crate::worker_host::Members>::new();
        reg.register(w);
        serving_window_sum(&reg, 0)
    };

    // Grouped HTTP DP worker discovered with dp_size=2 and per-replica max_num_seqs=64 -> 128.
    let mut spec = WorkerSpec::new("http://dp-http:8000".to_owned());
    spec.worker_type = WorkerType::Regular;
    spec.connection_mode = ConnectionMode::Http;
    spec.dp_size = Some(2);
    spec.models = vec![ModelCard::new("model-a")].into();
    spec.labels
        .insert("max_num_seqs".to_owned(), "64".to_owned());
    spec.labels.insert("dp_size".to_owned(), "2".to_owned());
    let discovered_worker = <BasicWorkerBuilder>::from_spec(spec)
        .discovered_labels(HashMap::from([
            ("max_num_seqs".to_owned(), "64".to_owned()),
            ("dp_size".to_owned(), "2".to_owned()),
        ]))
        .status(ObjectStatus::Ready)
        .build();
    let facts = crate::worker_host::facts(&discovered_worker, None);
    let mut ready_row = row(facts.clone());
    ready_row.status = WorkerStatus::Ready;
    let rebuilt = object(&ready_row);
    assert_eq!(sum_of(Arc::clone(&rebuilt)), Some(128));
    // Round-trip through `facts` keeps the exact same row facts.
    assert_eq!(crate::worker_host::facts(rebuilt.as_ref(), None), facts);

    // Operator patch overriding max_num_seqs to 50 stays unscaled (50, not 100).
    let mut patched_row = ready_row.clone();
    patched_row
        .facts
        .labels
        .insert("max_num_seqs".to_owned(), "50".to_owned());
    let patched = object(&patched_row);
    assert_eq!(sum_of(patched), Some(50));

    // Operator override at registration time (label 50 != discovered 64) stays unscaled.
    let mut override_spec = WorkerSpec::new("http://dp-override:8000".to_owned());
    override_spec.worker_type = WorkerType::Regular;
    override_spec.connection_mode = ConnectionMode::Http;
    override_spec.dp_size = Some(2);
    override_spec.models = vec![ModelCard::new("model-a")].into();
    override_spec
        .labels
        .insert("max_num_seqs".to_owned(), "50".to_owned());
    override_spec
        .labels
        .insert("dp_size".to_owned(), "2".to_owned());
    let overridden_worker = <BasicWorkerBuilder>::from_spec(override_spec)
        .discovered_labels(HashMap::from([
            ("max_num_seqs".to_owned(), "64".to_owned()),
            ("dp_size".to_owned(), "2".to_owned()),
        ]))
        .status(ObjectStatus::Ready)
        .build();
    let override_facts = crate::worker_host::facts(&overridden_worker, None);
    let mut override_row = row(override_facts);
    override_row.status = WorkerStatus::Ready;
    assert_eq!(sum_of(object(&override_row)), Some(50));
}

#[test]
fn grouped_dp_discovered_window_survives_128_label_and_16kib_row_limits() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        load::capacity::serving_window_sum,
        registry::WorkerRegistry,
        worker::{WorkerSpec, WorkerStatus as ObjectStatus},
    };

    let sum_of = |w: Arc<dyn Worker>| {
        let reg = WorkerRegistry::<crate::worker_host::Members>::new();
        reg.register(w);
        serving_window_sum(&reg, 0)
    };
    let build_grouped = |url: &str, extra: Vec<(String, String)>| {
        let mut spec = WorkerSpec::new(url.to_owned());
        spec.worker_type = WorkerType::Regular;
        spec.connection_mode = ConnectionMode::Http;
        spec.dp_size = Some(2);
        spec.models = vec![ModelCard::new("model-a")].into();
        spec.labels
            .insert("max_running_requests".to_owned(), "64".to_owned());
        spec.labels.insert("dp_size".to_owned(), "2".to_owned());
        for (k, v) in extra {
            spec.labels.insert(k, v);
        }
        <BasicWorkerBuilder>::from_spec(spec)
            .discovered_labels(HashMap::from([
                ("max_running_requests".to_owned(), "64".to_owned()),
                ("dp_size".to_owned(), "2".to_owned()),
            ]))
            .status(ObjectStatus::Ready)
            .build()
    };

    // 128-label limit: dp_size + max_running_requests + 126 other user labels = 128 user labels.
    let url_128 = "http://dp-128:8000";
    let maker_128 = Registrant::provider("discovery", url_128).expect("maker");
    let extra_126: Vec<_> = (0..126)
        .map(|i| (format!("u{i}"), "v".to_owned()))
        .collect();
    let facts_128 = crate::worker_host::facts(&build_grouped(url_128, extra_126.clone()), None);
    assert!(
        facts_128.bounded(&maker_128).is_ok(),
        "128 user labels + provenance must fit: {:?}",
        facts_128.bounded(&maker_128)
    );
    let mut row_128 = row(facts_128);
    row_128.status = WorkerStatus::Ready;
    #[cfg(feature = "controller")]
    {
        use prost::Message as _;

        use crate::service::controller::workers::worker_wire;

        let wire = worker_wire::row(&row_128);
        assert_eq!(wire.labels.len(), WorkerFacts::LABELS);
        assert!(wire.encoded_len() <= WorkerFacts::ROW_BYTES);
    }
    let rebuilt_128 = object(&row_128);
    assert_eq!(
        rebuilt_128.metadata().spec.labels.len(),
        WorkerFacts::LABELS
    );
    assert_eq!(sum_of(rebuilt_128), Some(128));

    let mut extra_127 = extra_126;
    extra_127.push(("u126".to_owned(), "v".to_owned()));
    let facts_129 = crate::worker_host::facts(&build_grouped(url_128, extra_127), None);
    assert_eq!(
        facts_129.bounded(&maker_128).map_err(|e| e.why),
        Err("a row holds at most 128 labels")
    );

    // 16 KiB row limit: user labels + maker fill WorkerFacts::ROW_BYTES exactly.
    let url_16k = "http://dp-16k:8000";
    let maker_16k = Registrant::provider("discovery", url_16k).expect("maker");
    let filler = |last: usize| {
        let mut extra: Vec<_> = (0..4)
            .map(|i| (format!("fill-{i}"), "x".repeat(3_800)))
            .collect();
        extra.push(("fill-last".to_owned(), "x".repeat(last)));
        extra
    };
    let mut base_facts = crate::worker_host::facts(&build_grouped(url_16k, filler(0)), None);
    base_facts.labels.remove(DISCOVERED_WINDOW_LABEL);
    let last = WorkerFacts::ROW_BYTES - base_facts.weight(&maker_16k);
    let facts_16k = crate::worker_host::facts(&build_grouped(url_16k, filler(last)), None);
    assert!(
        facts_16k.bounded(&maker_16k).is_ok(),
        "exact 16 KiB user row + provenance must fit: {:?}",
        facts_16k.bounded(&maker_16k)
    );
    let mut row_16k = row(facts_16k);
    row_16k.status = WorkerStatus::Ready;
    #[cfg(feature = "controller")]
    {
        use prost::Message as _;

        use crate::service::controller::workers::worker_wire;

        let mut with_maker = row_16k.clone();
        with_maker.maker = maker_16k.clone();
        let wire = worker_wire::row(&with_maker);
        assert!(wire.labels.len() <= WorkerFacts::LABELS);
        assert!(wire.encoded_len() <= WorkerFacts::ROW_BYTES);
    }
    assert_eq!(sum_of(object(&row_16k)), Some(128));

    let facts_over = crate::worker_host::facts(&build_grouped(url_16k, filler(last + 1)), None);
    assert_eq!(
        facts_over.bounded(&maker_16k).map_err(|e| e.why),
        Err("a row is at most 16384 bytes on the wire")
    );
}

#[cfg(feature = "in-process")]
#[test]
fn a_rows_wire_number_is_one_for_one_runtime_over_one_transport() {
    let runtimes = [
        RuntimeType::Unspecified,
        RuntimeType::Sglang,
        RuntimeType::Vllm,
        RuntimeType::Trtllm,
        RuntimeType::Mlx,
        RuntimeType::TokenSpeed,
        RuntimeType::Generic,
        RuntimeType::External,
    ];
    let named = runtimes.iter().map(|runtime| runtime.as_str().to_owned());
    let mut kinds: Vec<String> = named.collect();
    kinds.extend(["no-such-runtime".to_owned(), String::new()]);
    let (http, grpc, local) = (WireModes::HTTP, WireModes::GRPC, WireModes::ZMQ);
    let sets = [
        WireModes::NONE,
        http,
        grpc,
        local,
        http.union(grpc),
        http.union(local),
        grpc.union(local),
    ];
    let mut rows = Vec::new();
    for kind in &kinds {
        for modes in sets {
            let made = object(&row(WorkerFacts {
                engine_kind: kind.clone(),
                wire_modes: modes,
                ..at(URL)
            }));
            let stated = (made.metadata().spec.runtime_type, *made.connection_mode());
            let number = wire_number(kind, modes);
            assert!(number >= WIRE_NUMBERS_FROM, "{kind:?} over {modes:?}");
            rows.push((stated, number));
        }
    }
    for (stated, number) in &rows {
        for (other, theirs) in &rows {
            assert_eq!(
                number == theirs,
                stated == other,
                "{stated:?} beside {other:?}"
            );
        }
    }
    let told = |runtime: RuntimeType| {
        [http, grpc, local].map(|wire| wire_number(runtime.as_str(), wire) - WIRE_NUMBERS_FROM)
    };
    assert_eq!(
        runtimes.map(told),
        [
            [0x001, 0x002, 0x003],
            [0x101, 0x102, 0x103],
            [0x201, 0x202, 0x203],
            [0x301, 0x302, 0x303],
            [0x401, 0x402, 0x403],
            [0x501, 0x502, 0x503],
            [0x601, 0x602, 0x603],
            [0x701, 0x702, 0x703],
        ]
    );
}
