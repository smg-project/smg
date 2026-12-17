use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
    time::Instant,
};

use serde::Deserialize;
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    labels::{MM_PROCESSOR_LABEL, SUPPORTS_VISION_LABEL},
    model_card::ModelCard,
    pd::{
        pairing::{layout_labels, PairingMismatch, PdPairingMode},
        prepared_input::{CAPABILITY_LABEL, LAYOUT, VERSION},
    },
    worker::{
        ConnectionMode, ConstrainedDecoding, HealthCheckConfig, OverloadUpdate, RuntimeType,
        WorkerSpec, WorkerType,
    },
};

use super::{encode_offer, facts, pairing_descriptor, stated};
use crate::{
    document::spec::Pairing,
    engine::{
        demands::DemandFacts,
        view::{Role, WireModes, WorkerId},
    },
    store::{
        encoding::{EncodeHandoff, EncodeOffer},
        pairing::{mismatch, Member, PairingDescriptor, LAYOUT_FACTS},
        GatewayId, HealthPolicy, HttpVersion, Overload, Reachability, Registrant, Signals,
        WorkerFacts, WorkerRow, WorkerStatus,
    },
    worker_host::{membership_writer::Over, object},
};

const URL: &str = "http://worker:8000";

fn row(facts: WorkerFacts) -> WorkerRow {
    WorkerRow {
        id: WorkerId(1),
        facts,
        status: WorkerStatus::Ready,
        overloaded: false,
        revision: 1,
        admitted_at: Instant::now(),
        maker: Registrant::Control,
    }
}

#[test]
fn the_table_read_up_and_down_gives_the_object_back() {
    for (role, wire_modes) in [
        (Role::Single, WireModes::HTTP),
        (Role::Prefill, WireModes::GRPC),
        (Role::Decode, WireModes::GRPC),
        (Role::Encode, WireModes::ZMQ),
    ] {
        let facts_of_row = WorkerFacts {
            key: "http://worker:8000@1".to_owned(),
            engine: URL.to_owned(),
            engine_kind: "generic".to_owned(),
            role,
            wire_modes,
            models: vec!["a".to_owned(), "b".to_owned()],
            dp_rank: 1,
            dp_size: 2,
            labels: [("tier".to_owned(), "gold".to_owned())].into(),
            // The object has no separate vision bit. `takes_images` reads the label.
            vision: true,
            bootstrap_port: Some(8_998),
            kv_block_size: Some(32),
            drain_settle_secs: Some(30),
            health: HealthPolicy {
                failure_threshold: 4,
                success_threshold: 5,
                check_interval_ms: 7_000,
                timeout_ms: 2_000,
                probes: false,
            },
            ..WorkerFacts::default()
        };
        let first = object(&row(facts_of_row.clone()));
        let found = facts(first.as_ref(), None);
        assert_eq!(found, facts_of_row);
        let again = object(&row(found));
        let (first, again) = (first.metadata(), again.metadata());
        assert_eq!(
            serde_json::to_value(&again.spec).expect("the spec"),
            serde_json::to_value(&first.spec).expect("the spec")
        );
        assert_eq!(
            serde_json::to_value(&again.health_config).expect("the checks"),
            serde_json::to_value(&first.health_config).expect("the checks")
        );
    }
}

#[test]
fn a_fact_the_object_does_not_carry_is_the_standing_rows() {
    let spec = WorkerSpec {
        priority: 19,
        ..WorkerSpec::new(URL.to_owned())
    };
    let worker = <BasicWorkerBuilder>::from_spec(spec).build();
    let bare = facts(&worker, None);
    let expected = WorkerFacts {
        incarnation: 19,
        zone: Some("east".to_owned()),
        pairing: Some(Arc::new(PairingDescriptor {
            protocol: Some("pd".to_owned()),
            ..Default::default()
        })),
        encode: EncodeOffer {
            handoff: EncodeHandoff::Push,
            producer: true,
            ..EncodeOffer::default()
        },
        max_running: Some(23),
        priority: -4,
        overload: Overload {
            kv_usage_permille: Some(800),
            waiting_requests: Some(12),
        },
        signals: Signals {
            events: true,
            loads: true,
            scrape_interval_ms: 3_000,
        },
        reachable_from: Reachability::Gateway(GatewayId(42)),
        demand_facts: DemandFacts {
            runtime: 7,
            decoding: 2,
            ..DemandFacts::default()
        },
        ..bare.clone()
    };
    let old = WorkerFacts {
        key: "http://old".to_owned(),
        role: Role::Decode,
        labels: [("old".to_owned(), "label".to_owned())].into(),
        demand_facts: DemandFacts {
            references: true,
            host_pipeline: true,
            ..expected.demand_facts
        },
        ..expected.clone()
    };
    let defaults = WorkerFacts::default();
    assert_eq!(
        bare,
        WorkerFacts {
            key: URL.to_owned(),
            engine: URL.to_owned(),
            wire_modes: WireModes::HTTP,
            dp_size: 1,
            vision: true,
            health: bare.health,
            ..defaults
        }
    );
    assert_eq!(facts(&worker, Some(&old)), expected);
}

/// As in the gateway, only a literal `false` on the worker's `supports_vision` disables vision.
#[test]
fn a_found_worker_takes_images_unless_its_label_says_false() {
    let labelled = |says: Option<&str>| {
        let mut spec = WorkerSpec::new(URL.to_owned());
        if let Some(says) = says {
            let label = SUPPORTS_VISION_LABEL.to_owned();
            spec.labels.insert(label, says.to_owned());
        }
        <BasicWorkerBuilder>::from_spec(spec).build()
    };
    let states = [
        (None, true),
        (Some("true"), true),
        (Some("false"), false),
        (Some("False"), true),
        (Some("no"), true),
        (Some(""), true),
    ];
    for (says, takes) in states {
        let worker = labelled(says);
        let object: Arc<dyn Worker> = Arc::new(labelled(says));
        let verbs = [
            None,
            Some(Over::Replaced(&object)),
            Some(Over::Updated(&object)),
        ];
        assert_eq!(facts(&worker, None).vision, takes, "{says:?}, no row");
        for verb in verbs {
            assert_eq!(stated(&worker, None, verb).vision, takes, "{says:?}");
        }
        for bit in [false, true] {
            let standing = WorkerFacts {
                vision: bit,
                ..WorkerFacts::default()
            };
            let over = Some(&standing);
            assert_eq!(facts(&worker, over).vision, takes, "{says:?} over {bit}");
            for verb in verbs {
                let said = stated(&worker, over, verb).vision;
                assert_eq!(said, takes, "{says:?} over {bit}");
            }
        }
    }
}

/// The gateway's recorded media decisions for each runtime, wire and `mm_processor` label.
const MEDIA_SHEET: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/classic/sheets/media_refs.json"
));

/// Choose fixtures by their recorded decisions so cases need no runtime assumptions.
#[derive(Debug, Deserialize)]
pub(crate) struct Recorded {
    runtime: RuntimeType,
    transport: ConnectionMode,
    mm_processor: Option<String>,
    processes_references: bool,
    gateway_pipeline: bool,
}

impl Recorded {
    pub(crate) fn words(&self) -> (bool, bool) {
        (self.processes_references, self.gateway_pipeline)
    }

    /// Apply the recorded `mm_processor` only when both the value and `label` are present.
    pub(crate) fn at(&self, url: &str, label: Option<&str>) -> BasicWorkerBuilder {
        let built = <BasicWorkerBuilder>::new(url)
            .runtime_type(self.runtime)
            .connection_mode(self.transport);
        match label.zip(self.mm_processor.as_deref()) {
            Some((label, says)) => built.label(label, says),
            None => built,
        }
    }
}

fn recorded() -> Vec<Recorded> {
    #[derive(Deserialize)]
    struct Row {
        workers: Vec<Recorded>,
    }
    #[derive(Deserialize)]
    struct Sheet {
        rows: Vec<Row>,
    }
    let sheet: Sheet = serde_json::from_str(MEDIA_SHEET).expect("the sheet of the media rows");
    sheet.rows.into_iter().flat_map(|row| row.workers).collect()
}

/// The first recorded worker that processes references through the gateway pipeline.
pub(crate) fn processing() -> Recorded {
    let mut workers = recorded().into_iter();
    let own = workers.find(|one| one.words() == (true, true));
    own.expect("the sheet records a worker that runs the gateway's pipeline")
}

/// `facts` and `stated` must match the gateway's media flags regardless of the standing row.
/// Without `mm_processor`, both flags are false.
#[test]
fn a_found_worker_states_its_media_by_reference_by_its_own_word() {
    let workers = recorded();
    let words: BTreeSet<_> = workers.iter().map(Recorded::words).collect();
    let each = [(false, false), (true, false), (true, true)];
    assert_eq!(words, BTreeSet::from(each), "the words the sheet records");
    // These workers have no cards. Only replacement by id clears the row's window.
    // All three write paths preserve the row's runtime and decoding numbers in `demand_facts`.
    let blocks = [(false, false), (true, false), (true, true), (false, true)].map(
        |(references, host_pipeline)| DemandFacts {
            runtime: 7,
            references,
            host_pipeline,
            window: 4_096,
            decoding: 2,
            ..DemandFacts::default()
        },
    );
    let none = DemandFacts::default();
    let labels = [Some(MM_PROCESSOR_LABEL), None];
    let built = workers
        .iter()
        .flat_map(|one| labels.map(|label| (one, label)));
    for (one, label) in built {
        let worker = one.at(URL, label).build();
        let object: Arc<dyn Worker> = Arc::new(one.at(URL, label).build());
        let verbs = [
            None,
            Some(Over::Replaced(&object)),
            Some(Over::Updated(&object)),
        ];
        let (references, host_pipeline) = label.map_or((false, false), |_| one.words());
        let own = |block: DemandFacts<()>| DemandFacts {
            references,
            host_pipeline,
            ..block
        };
        assert_eq!(facts(&worker, None).demand_facts, own(none), "{one:?}");
        for verb in verbs {
            let said = stated(&worker, None, verb).demand_facts;
            assert_eq!(said, own(none), "{one:?}");
        }
        for block in blocks {
            let standing = WorkerFacts {
                demand_facts: block,
                ..WorkerFacts::default()
            };
            let over = Some(&standing);
            let said = facts(&worker, over).demand_facts;
            assert_eq!(said, own(block), "{one:?} over {block:?}");
            for verb in verbs {
                let window = match verb {
                    Some(Over::Replaced(_)) => 0,
                    Some(Over::Updated(_)) | None => block.window,
                };
                let said = stated(&worker, over, verb).demand_facts;
                let held = DemandFacts {
                    window,
                    ..own(block)
                };
                assert_eq!(said, held, "{one:?} over {block:?}");
            }
        }
    }
}

/// The holder's pair-class tests share this label with the worker crate's contract reader.
pub(crate) const PREPARED: &str = "sglang_prepared_key";

fn offering(runtime: RuntimeType, labels: &[(&str, &str)]) -> impl Worker {
    let mut spec = WorkerSpec::new(URL.to_owned());
    spec.runtime_type = runtime;
    spec.labels = labels
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect();
    <BasicWorkerBuilder>::from_spec(spec).build()
}

/// The descriptor omits blanks and the worker's prepared-input contract. A contract alone
/// yields no descriptor.
#[test]
fn a_worker_offers_the_pairing_facts_it_derived() {
    let worker = offering(
        RuntimeType::Sglang,
        &[
            ("pairing_protocol", " pd "),
            (PREPARED, " Contract-1 "),
            ("disaggregation_transfer_backend", "NIXL"),
            ("version", "1.2"),
            ("kv_cache_dtype", "fp8"),
            ("block_size", "16"),
            ("attention_backend", "fa3"),
            ("model_dtype", "bf16"),
        ],
    );
    let offered = worker.pd_pairing();
    let stated = pairing_descriptor(&worker).expect("a descriptor");
    assert_eq!(stated.protocol.as_deref(), Some("pd"));
    // The worker trims the contract but preserves its case. It lowercases ASCII in transport names.
    assert_eq!(stated.prepared_input, None);
    assert_eq!(offered.prepared(), Some("Contract-1"));
    assert_eq!(stated.transport.as_deref(), Some("nixl"));
    assert_eq!(stated.version.as_deref(), Some("1.2"));
    assert_eq!(stated.protocol.as_deref(), offered.explicit());
    assert_eq!(stated.transport.as_deref(), offered.transport());
    assert_eq!(stated.version.as_deref(), offered.version());
    let layout: Vec<_> = offered.kv_layout().map(|(_, value)| value).collect();
    // `model_dtype` canonicalizes short aliases (`bf16` -> `bfloat16`).
    assert_eq!(layout, ["fp8", "16", "fa3", "bfloat16"]);
    let slots = stated.kv_layout.iter().map(|value| value.as_deref());
    assert!(slots.eq(layout.into_iter().map(Some)));

    for (runtime, labels, transport) in [
        (
            RuntimeType::Vllm,
            [("kv_connector", "NixlConnector")],
            "nixl",
        ),
        (
            RuntimeType::Sglang,
            [("disaggregation_transfer_backend", "nixl")],
            "nixl",
        ),
        (RuntimeType::TokenSpeed, [("tier", "gold")], "mooncake"),
    ] {
        let worker = offering(runtime, &labels);
        let stated = pairing_descriptor(&worker).expect("a descriptor");
        assert_eq!(stated.transport.as_deref(), Some(transport), "{runtime:?}");
        assert_eq!(stated.transport.as_deref(), worker.pd_pairing().transport());
    }

    // For an unknown connector the worker keeps the padding, but the row trims it.
    let mut spec = WorkerSpec::new(URL.to_owned());
    spec.runtime_type = RuntimeType::Vllm;
    spec.kv_connector = Some(" Custom ".to_owned());
    let padded = <BasicWorkerBuilder>::from_spec(spec).build();
    assert_eq!(padded.pd_pairing().transport(), Some(" custom "));
    let read = pairing_descriptor(&padded).expect("a descriptor");
    assert_eq!(read.transport.as_deref(), Some("custom"));

    let silent = offering(RuntimeType::Sglang, &[("version", " ")]);
    assert_eq!(pairing_descriptor(&silent), None);
    let alone = offering(RuntimeType::Sglang, &[(PREPARED, "Contract-1")]);
    assert_eq!(pairing_descriptor(&alone), None);
    let standing = WorkerFacts {
        pairing: Some(stated),
        ..WorkerFacts::default()
    };
    // Like `facts`, all three writes keep the standing row's pairing descriptor, if any.
    assert_eq!(facts(&worker, None).pairing, None);
    assert_eq!(facts(&silent, Some(&standing)).pairing, standing.pairing);
}

/// Spec values override pairing labels so the rebuilt worker offers the same pairing facts.
/// A blank protocol removes its label. An empty connector leaves its label intact.
#[test]
fn a_specs_pairing_facts_are_laid_among_the_rows_labels() {
    let found = |protocol: Option<&str>, connector: Option<&str>| {
        let mut spec = WorkerSpec::new(URL.to_owned());
        spec.runtime_type = RuntimeType::Vllm;
        spec.pairing_protocol = protocol.map(str::to_owned);
        spec.kv_connector = connector.map(str::to_owned);
        spec.labels = [
            ("pairing_protocol", "green"),
            ("kv_connector", "MooncakeConnector"),
            ("tier", "gold"),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect();
        <BasicWorkerBuilder>::from_spec(spec).build()
    };
    let label = |facts: &WorkerFacts, name: &str| facts.labels.get(name).cloned();
    for (protocol, connector, labelled) in [
        (
            Some(" blue "),
            Some("NixlConnector"),
            [Some("blue"), Some("NixlConnector")],
        ),
        (None, None, [Some("green"), Some("MooncakeConnector")]),
        (Some(" "), Some(""), [None, Some("MooncakeConnector")]),
    ] {
        let worker = found(protocol, connector);
        let stated = facts(&worker, None);
        let laid = ["pairing_protocol", "kv_connector"].map(|name| label(&stated, name));
        assert_eq!(laid, labelled.map(|value| value.map(str::to_owned)));
        assert_eq!(label(&stated, "tier").as_deref(), Some("gold"));
        let built = object(&row(stated));
        assert_eq!(
            pairing_descriptor(built.as_ref()),
            pairing_descriptor(&worker),
            "{protocol:?} {connector:?}"
        );
    }
}

/// `left_to_object` takes the worker's contract, even if absent, and keeps other row fields.
/// Without a row descriptor it uses the worker's entire offer, including a lone contract.
#[cfg(feature = "in-process")]
#[test]
fn a_worker_objects_contract_is_read_over_its_rows_descriptor() {
    use super::left_to_object;

    let nixl = ("disaggregation_transfer_backend", "nixl");
    let labelled = offering(RuntimeType::Sglang, &[nixl, (PREPARED, "V1")]);
    let unlabelled = offering(RuntimeType::Sglang, &[nixl]);
    // Blank and missing labels both mean no contract.
    let blank = offering(RuntimeType::Sglang, &[nixl, (PREPARED, " ")]);
    let alone = offering(RuntimeType::Sglang, &[(PREPARED, "V1")]);
    let silent = offering(RuntimeType::Sglang, &[]);
    // A key prints at most twelve bytes of the contract. Pairing reads it whole.
    let long = offering(RuntimeType::Sglang, &[nixl, (PREPARED, "abcdefghijkl-one")]);

    let offer = |contract: Option<&str>, transport: Option<&str>| PairingDescriptor {
        prepared_input: contract.map(str::to_owned),
        transport: transport.map(str::to_owned),
        ..PairingDescriptor::default()
    };
    let read = left_to_object(None, &labelled).expect("an offer and a contract");
    assert_eq!(*read, offer(Some("V1"), Some("nixl")));
    let read = left_to_object(None, &alone).expect("a contract");
    assert_eq!(*read, offer(Some("V1"), None));
    let read = left_to_object(None, &long).expect("an offer and a contract");
    assert_eq!(*read, offer(Some("abcdefghijkl-one"), Some("nixl")));
    for worker in [&unlabelled, &blank] {
        assert_eq!(left_to_object(None, worker), pairing_descriptor(worker));
        let read = left_to_object(None, worker).expect("an offer");
        assert_eq!(*read, offer(None, Some("nixl")));
    }
    assert_eq!(left_to_object(None, &silent), None);

    // Make every other field differ from the worker's offer to catch unintended overrides.
    let stating = |contract: Option<&str>| PairingDescriptor {
        protocol: Some("blue".to_owned()),
        prepared_input: contract.map(str::to_owned),
        transport: Some("mooncake".to_owned()),
        version: Some("7".to_owned()),
        kv_layout: ["fp8", "16", "fa3", "bf16"].map(|fact| Some(fact.to_owned())),
    };
    for stated in [stating(None), stating(Some("v1")), stating(Some("other"))] {
        let read = left_to_object(Some(&stated), &labelled).expect("the worker's contract");
        assert_eq!(*read, stating(Some("V1")), "{stated:?}");
    }
    let read = left_to_object(Some(&stating(None)), &long).expect("the worker's contract");
    assert_eq!(*read, stating(Some("abcdefghijkl-one")));
    let stated = stating(Some("stated"));
    for worker in [&unlabelled, &blank] {
        let read = left_to_object(Some(&stated), worker).expect("no contract");
        assert_eq!(*read, stating(None));
    }

    // `None` here means the contracts agree, including two absent contracts. No copy is needed.
    assert_eq!(left_to_object(Some(&stating(Some("V1"))), &labelled), None);
    for worker in [&unlabelled, &blank] {
        assert_eq!(left_to_object(Some(&stating(None)), worker), None);
    }
}

/// Layout names and order must agree. The map drops a fact if the store lacks a slot for it.
#[test]
fn the_stores_layout_facts_are_the_workers_own() {
    let slots = LAYOUT_FACTS.iter().map(|&(_, fact)| fact);
    assert!(layout_labels().eq(slots));
}

/// For every pair and mode, the store must name the same mismatch as the workers.
fn rows_pair_as_their_workers<W: Worker>(
    fleet: &[W],
    read: fn(&dyn Worker) -> Option<Arc<PairingDescriptor>>,
) {
    fn member(row: &WorkerFacts) -> Member<'_> {
        Member::new(
            WorkerId(1),
            row.wire_modes,
            &row.engine_kind,
            row.pairing.as_deref(),
        )
    }
    let rows: Vec<_> = fleet
        .iter()
        .map(|worker| WorkerFacts {
            pairing: read(worker),
            ..facts(worker, None)
        })
        .collect();
    let modes = [
        (Pairing::Strict, PdPairingMode::Strict),
        (Pairing::Lenient, PdPairingMode::Lenient),
        (Pairing::Off, PdPairingMode::Off),
    ];
    for (rule, classic) in modes {
        for (prefill, prefill_row) in fleet.iter().zip(&rows) {
            for (decode, decode_row) in fleet.iter().zip(&rows) {
                let by_rows = mismatch(&member(prefill_row), &member(decode_row), rule)
                    .map(|component| component.to_string());
                let by_workers = prefill
                    .pd_pairing()
                    .mismatch(decode.pd_pairing(), classic)
                    .map(PairingMismatch::describe);
                assert_eq!(by_rows, by_workers, "{rule:?}");
            }
        }
    }
}

/// Without a prepared-input contract, the worker's descriptor suffices alongside runtime and wire.
#[test]
fn two_rows_pair_as_their_workers_do() {
    let labelled = |labels: &[(&str, &str)]| offering(RuntimeType::Sglang, labels);
    let fleet = [
        labelled(&[]),
        labelled(&[("pairing_protocol", "a")]),
        labelled(&[("pairing_protocol", "b")]),
        labelled(&[("disaggregation_transfer_backend", "nixl")]),
        labelled(&[("disaggregation_transfer_backend", "mooncake")]),
        labelled(&[("version", "1")]),
        labelled(&[("version", "2")]),
        labelled(&[("kv_cache_dtype", "fp8")]),
        labelled(&[("kv_cache_dtype", "auto")]),
        labelled(&[("page_size", "16")]),
        labelled(&[("block_size", "32")]),
        labelled(&[("attention_backend", "fa3")]),
        labelled(&[("model_dtype", "bf16")]),
        labelled(&[
            ("disaggregation_transfer_backend", "nixl"),
            ("version", "1"),
            ("page_size", "16"),
        ]),
        offering(RuntimeType::Vllm, &[("kv_connector", "NixlConnector")]),
        offering(RuntimeType::Vllm, &[]),
        offering(RuntimeType::TokenSpeed, &[]),
        offering(
            RuntimeType::TokenSpeed,
            &[("disaggregation_transfer_backend", "nixl")],
        ),
        offering(RuntimeType::Unspecified, &[("version", "1")]),
    ];
    rows_pair_as_their_workers(&fleet, pairing_descriptor);
}

#[cfg(feature = "in-process")]
#[test]
fn two_rows_read_with_their_workers_contracts_pair_as_their_workers_do() {
    let labelled = |labels: &[(&str, &str)]| offering(RuntimeType::Sglang, labels);
    let fleet = [
        labelled(&[(PREPARED, "one")]),
        labelled(&[(PREPARED, "two")]),
        labelled(&[(PREPARED, "one"), ("pairing_protocol", "a")]),
        labelled(&[
            (PREPARED, "one"),
            ("disaggregation_transfer_backend", "nixl"),
        ]),
        offering(
            RuntimeType::Vllm,
            &[("kv_connector", "NixlConnector"), (PREPARED, "one")],
        ),
        labelled(&[]),
        labelled(&[("disaggregation_transfer_backend", "nixl")]),
    ];
    rows_pair_as_their_workers(&fleet, |worker| super::left_to_object(None, worker));
}

/// `facts` inherits unset thresholds from the row. Replacement by id clears omitted thresholds.
#[test]
fn an_object_states_the_models_it_serves_now_and_its_own_thresholds() {
    let spec = WorkerSpec {
        models: vec![ModelCard::new("first")].into(),
        overload: OverloadUpdate {
            waiting_requests: Some(7),
            token_usage: None,
        },
        ..WorkerSpec::new(URL.to_owned())
    };
    let worker = <BasicWorkerBuilder>::from_spec(spec).build();
    worker.set_models(vec![ModelCard::new("second")]);
    let standing = WorkerFacts {
        overload: Overload {
            kv_usage_permille: Some(800),
            waiting_requests: Some(12),
        },
        ..WorkerFacts::default()
    };
    let found = facts(&worker, Some(&standing));
    assert_eq!(found.models, ["second"]);
    let stated = Overload {
        kv_usage_permille: Some(800),
        waiting_requests: Some(7),
    };
    assert_eq!(found.overload, stated);
}

#[test]
fn a_threshold_under_half_a_permille_is_held_as_one() {
    let spec = WorkerSpec {
        models: vec![ModelCard::new("model")].into(),
        overload: OverloadUpdate {
            waiting_requests: None,
            token_usage: Some(0.0004),
        },
        ..WorkerSpec::new(URL.to_owned())
    };
    let found = facts(&<BasicWorkerBuilder>::from_spec(spec).build(), None);
    assert_eq!(found.overload.kv_usage_permille, Some(1));
}

#[test]
fn a_wildcard_names_no_model_and_an_unset_width_is_one() {
    let worker = <BasicWorkerBuilder>::from_spec(WorkerSpec::new(URL.to_owned())).build();
    let found = facts(&worker, None);
    assert!(found.models.is_empty());
    assert!(found.engine_kind.is_empty());
    assert_eq!(
        (
            found.dp_rank,
            found.dp_size,
            found.kv_block_size,
            found.bootstrap_port
        ),
        (0, 1, None, None)
    );
    assert_eq!(found.engine, URL);
    assert_eq!(found.drain_settle_secs, None);

    let spec = WorkerSpec {
        dp_rank: Some(usize::from(u16::MAX) + 1),
        dp_size: Some(usize::from(u16::MAX) + 2),
        kv_block_size: Some(usize::MAX),
        ..WorkerSpec::new(URL.to_owned())
    };
    let worker = <BasicWorkerBuilder>::from_spec(spec).build();
    let found = facts(&worker, None);
    assert_eq!((found.dp_rank, found.dp_size), (u16::MAX, u16::MAX));
    assert_eq!(
        found.kv_block_size,
        Some(u32::try_from(usize::MAX).unwrap_or(u32::MAX))
    );
}

/// `facts` preserves the default drain window only when the standing row explicitly sets it.
#[test]
fn a_window_at_the_default_reads_back_as_the_standing_row_states_it() {
    let default = HealthCheckConfig::default().drain_settle_secs;
    let stated = u32::try_from(default).expect("the default window in a row's width");
    let read = |window: u64, standing: Option<u32>| {
        let worker = <BasicWorkerBuilder>::from_spec(WorkerSpec::new(URL.to_owned()))
            .health_config(HealthCheckConfig {
                drain_settle_secs: window,
                ..HealthCheckConfig::default()
            })
            .build();
        let standing = WorkerFacts {
            drain_settle_secs: standing,
            ..WorkerFacts::default()
        };
        facts(&worker, Some(&standing)).drain_settle_secs
    };
    assert_eq!(read(default, Some(stated)), Some(stated));
    assert_eq!(read(default, None), None);
    assert_eq!(read(default, Some(stated + 40)), None);
    assert_eq!(read(default + 40, Some(stated)), Some(stated + 40));
    assert_eq!(read(default + 40, None), Some(stated + 40));
    // Zero means no wait. The row caps the drain window at `u32::MAX` seconds.
    assert_eq!(read(0, None), Some(0));
    assert_eq!(read(u64::from(u32::MAX) + 1, None), Some(u32::MAX));
}

#[test]
fn seconds_are_told_in_milliseconds() {
    let checks = HealthCheckConfig {
        check_interval_secs: 2,
        timeout_secs: 3,
        disable_health_check: true,
        success_threshold: 4,
        failure_threshold: 5,
        ..HealthCheckConfig::default()
    };
    let builder = || <BasicWorkerBuilder>::from_spec(WorkerSpec::new(URL.to_owned()));
    let worker = builder().health_config(checks.clone()).build();
    assert_eq!(
        facts(&worker, None).health,
        HealthPolicy {
            check_interval_ms: 2_000,
            timeout_ms: 3_000,
            success_threshold: 4,
            failure_threshold: 5,
            probes: false,
        }
    );
    let worker = builder()
        .health_config(HealthCheckConfig {
            check_interval_secs: u64::MAX,
            timeout_secs: u64::from(u32::MAX) / 1_000 + 1,
            disable_health_check: false,
            ..checks
        })
        .build();
    let health = facts(&worker, None).health;
    assert_eq!(
        (health.check_interval_ms, health.timeout_ms, health.probes),
        (u32::MAX, u32::MAX, true)
    );
}

/// `None` represents a card with no window, distinct from an absent card.
fn carded(mode: ConnectionMode, windows: &[Option<u32>]) -> impl Worker {
    let cards = windows.iter().zip(0_u32..).map(|(window, at)| {
        let card = ModelCard::new(format!("model-{at}"));
        match window {
            Some(window) => card.with_context_length(*window),
            None => card,
        }
    });
    let spec = WorkerSpec {
        models: cards.collect::<Vec<_>>().into(),
        connection_mode: mode,
        ..WorkerSpec::new(URL.to_owned())
    };
    <BasicWorkerBuilder>::from_spec(spec).build()
}

fn windowed(window: u32) -> DemandFacts<()> {
    DemandFacts {
        window,
        ..DemandFacts::default()
    }
}

/// Only gRPC workers with at least one current card and positive windows on all cards qualify,
/// including prefill workers. Labels cannot supply or override a window.
#[test]
fn a_found_worker_states_the_widest_window_its_cards_state_on_the_grpc_wire() {
    let found = |mode, windows: &[Option<u32>]| facts(&carded(mode, windows), None).demand_facts;
    let grpc = ConnectionMode::Grpc;
    assert_eq!(found(grpc, &[Some(2_048)]), windowed(2_048));
    assert_eq!(found(grpc, &[Some(1)]), windowed(1));
    assert_eq!(found(grpc, &[Some(2_048), Some(4_096)]), windowed(4_096));
    assert_eq!(found(grpc, &[Some(4_096), Some(2_048)]), windowed(4_096));
    assert_eq!(found(grpc, &[Some(1), Some(u32::MAX)]), windowed(u32::MAX));
    let rising = [Some(1_024), Some(2_048), Some(4_096)];
    assert_eq!(found(grpc, &rising), windowed(4_096));
    let falling = [Some(4_096), Some(2_048), Some(1_024)];
    assert_eq!(found(grpc, &falling), windowed(4_096));
    assert_eq!(found(grpc, &[Some(2_048), None]), windowed(0));
    assert_eq!(found(grpc, &[None, Some(2_048)]), windowed(0));
    assert_eq!(found(grpc, &[Some(2_048), Some(0)]), windowed(0));
    assert_eq!(found(grpc, &[Some(0), Some(2_048)]), windowed(0));
    assert_eq!(found(grpc, &[Some(0)]), windowed(0));
    assert_eq!(found(grpc, &[]), windowed(0));
    for other in [ConnectionMode::Http, ConnectionMode::Zmq] {
        assert_eq!(found(other, &[Some(2_048)]), windowed(0), "{other:?}");
    }

    let spec = WorkerSpec {
        models: vec![ModelCard::new("model").with_context_length(2_048)].into(),
        connection_mode: grpc,
        worker_type: WorkerType::Prefill,
        ..WorkerSpec::new(URL.to_owned())
    };
    let prefill = facts(&<BasicWorkerBuilder>::from_spec(spec).build(), None);
    assert_eq!(
        (prefill.role, prefill.demand_facts),
        (Role::Prefill, windowed(2_048))
    );

    let labelled = |window: Option<u32>| {
        let card = match window {
            Some(window) => ModelCard::new("model").with_context_length(window),
            None => ModelCard::new("model"),
        };
        let spec = WorkerSpec {
            models: vec![card].into(),
            connection_mode: grpc,
            labels: [("context_length".to_owned(), "8192".to_owned())].into(),
            ..WorkerSpec::new(URL.to_owned())
        };
        facts(&<BasicWorkerBuilder>::from_spec(spec).build(), None).demand_facts
    };
    assert_eq!(labelled(Some(2_048)), windowed(2_048));
    assert_eq!(labelled(None), windowed(0));

    let late = carded(grpc, &[Some(2_048)]);
    late.set_models(vec![ModelCard::new("later").with_context_length(8_192)]);
    assert_eq!(facts(&late, None).demand_facts, windowed(8_192));
    late.set_models(vec![ModelCard::new("later")]);
    assert_eq!(facts(&late, None).demand_facts, windowed(0));
}

/// Retried adds, upserts and in-place updates inherit the row's window if the worker gives none.
#[test]
fn a_window_is_stated_over_a_standing_rows_and_alone_at_a_replacement_by_id() {
    let row = DemandFacts {
        runtime: 7,
        references: true,
        host_pipeline: true,
        window: 1_024,
        decoding: 3,
        ..DemandFacts::default()
    };
    let standing = WorkerFacts {
        demand_facts: row,
        ..WorkerFacts::default()
    };
    let with = |window| DemandFacts {
        window,
        references: false,
        host_pipeline: false,
        ..row
    };
    let object: Arc<dyn Worker> = Arc::new(carded(ConnectionMode::Grpc, &[]));
    let read = |mode, windows: &[Option<u32>], verb: Option<Over<'_>>| {
        stated(&carded(mode, windows), Some(&standing), verb).demand_facts
    };
    let (grpc, http) = (ConnectionMode::Grpc, ConnectionMode::Http);
    for verb in [None, Some(Over::Updated(&object))] {
        assert_eq!(read(grpc, &[Some(4_096)], verb), with(4_096));
        assert_eq!(read(grpc, &[Some(512)], verb), with(512));
        assert_eq!(read(grpc, &[None], verb), with(1_024));
        assert_eq!(read(grpc, &[Some(0)], verb), with(1_024));
        assert_eq!(read(grpc, &[], verb), with(1_024));
        assert_eq!(read(http, &[Some(4_096)], verb), with(1_024));
    }
    // Replacement by id uses only the worker's window, or zero when absent.
    let replaced = Some(Over::Replaced(&object));
    assert_eq!(read(grpc, &[Some(4_096)], replaced), with(4_096));
    assert_eq!(read(grpc, &[Some(512)], replaced), with(512));
    assert_eq!(read(grpc, &[None], replaced), with(0));
    assert_eq!(read(grpc, &[Some(0)], replaced), with(0));
    assert_eq!(read(grpc, &[], replaced), with(0));
    assert_eq!(read(http, &[Some(4_096)], replaced), with(0));

    let alone =
        |windows: &[Option<u32>], verb| stated(&carded(grpc, windows), None, verb).demand_facts;
    for verb in [None, Some(Over::Updated(&object)), replaced] {
        assert_eq!(alone(&[Some(4_096)], verb), windowed(4_096));
        assert_eq!(alone(&[None], verb), windowed(0));
    }
}

/// To preserve grammar use on rebuild, override the label only for an explicit policy.
#[test]
fn a_specs_constrained_decoding_is_laid_among_the_rows_labels() {
    let found = |policy: Option<ConstrainedDecoding>, label: Option<&str>| {
        let mut spec = WorkerSpec::new(URL.to_owned());
        spec.constrained_decoding = policy;
        spec.labels.insert("tier".to_owned(), "gold".to_owned());
        if let Some(label) = label {
            let name = ConstrainedDecoding::LABEL.to_owned();
            spec.labels.insert(name, label.to_owned());
        }
        <BasicWorkerBuilder>::from_spec(spec).build()
    };
    let (always, requested) = (ConstrainedDecoding::Always, ConstrainedDecoding::Requested);
    for (policy, label, laid, read) in [
        (Some(always), None, Some("always"), always),
        (Some(always), Some("requested"), Some("always"), always),
        (
            Some(requested),
            Some("always"),
            Some("requested"),
            requested,
        ),
        (None, Some("always"), Some("always"), always),
        (None, None, None, requested),
    ] {
        let worker = found(policy, label);
        assert_eq!(ConstrainedDecoding::of(&worker.metadata().spec), read);
        let stated = facts(&worker, None);
        let named = stated.labels.get(ConstrainedDecoding::LABEL);
        assert_eq!(named.map(String::as_str), laid, "{policy:?} {label:?}");
        assert_eq!(stated.labels.get("tier").map(String::as_str), Some("gold"));
        let built = object(&row(stated.clone()));
        let of_row = ConstrainedDecoding::of(&built.metadata().spec);
        assert_eq!(of_row, read, "{policy:?} {label:?}");
        let back = facts(built.as_ref(), Some(&stated));
        assert_eq!(back.labels, stated.labels, "{policy:?} {label:?}");
    }
}

/// In-place updates dial no worker, so they keep the row's HTTP version like `facts` does.
#[test]
fn a_registrations_write_states_the_http_version_and_an_update_keeps_the_rows() {
    let built = |url: &str, mode, http2| {
        let spec = WorkerSpec {
            connection_mode: mode,
            ..WorkerSpec::new(url.to_owned())
        };
        <BasicWorkerBuilder>::from_spec(spec).http2(http2).build()
    };
    let (http, grpc) = (ConnectionMode::Http, ConnectionMode::Grpc);
    let object: Arc<dyn Worker> = Arc::new(built(URL, http, false));
    let standing = WorkerFacts {
        http_version: HttpVersion::Http2,
        ..WorkerFacts::default()
    };
    let cases = [
        // Only clear-text HTTP registrations report a version, including replacements by id.
        (URL, http, true, HttpVersion::Http2),
        (URL, http, false, HttpVersion::Http11),
        (URL, grpc, true, HttpVersion::Unknown),
        ("https://worker:8000", http, true, HttpVersion::Unknown),
    ];
    for (url, mode, http2, answered) in cases {
        let worker = built(url, mode, http2);
        let said = |standing, verb| stated(&worker, standing, verb).http_version;
        for verb in [None, Some(Over::Replaced(&object))] {
            assert_eq!(said(None, verb), answered, "{url} {mode:?} {http2}");
            assert_eq!(said(Some(&standing), verb), answered, "{url} {mode:?}");
        }
        let updated = Some(Over::Updated(&object));
        assert_eq!(said(Some(&standing), updated), HttpVersion::Http2);
        assert_eq!(said(None, updated), HttpVersion::Unknown);
        let read = |standing| facts(&worker, standing).http_version;
        assert_eq!(read(Some(&standing)), HttpVersion::Http2);
        assert_eq!(read(None), HttpVersion::Unknown);
    }
}

/// A prepared-input capability the worker's pair rule accepts for `role`.
fn capability(role: &str) -> String {
    let held = serde_json::json!({
        "version": VERSION,
        "role": role,
        "model_revision": "r1",
        "processor_contract": "p1",
        "layout_contract": LAYOUT,
        "embedding_dtype": "f16",
        "embedding_backend": "b1",
        "topology_contract": "single-host-tp1",
        "tp_size": 1,
    });
    held.to_string()
}

fn ending(runtime: RuntimeType, kind: WorkerType, labels: &[(&str, &str)]) -> impl Worker {
    let mut spec = WorkerSpec::new(URL.to_owned());
    spec.runtime_type = runtime;
    spec.worker_type = kind;
    spec.connection_mode = ConnectionMode::Grpc;
    spec.labels = labels
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect();
    <BasicWorkerBuilder>::from_spec(spec).build()
}

/// For found workers, encoder and prefill offers must match the gateway across write paths.
/// Other roles keep any standing offer. Connector names are trimmed to match the store.
#[test]
fn a_found_encoder_and_a_found_prefill_state_their_own_end_of_the_encode_handoff() {
    use EncodeHandoff::{PreparedInput, Push, Rendezvous};
    use RuntimeType::{Generic, Sglang, TokenSpeed, Vllm};
    use WorkerType::{Decode, Encode, Prefill, Regular};
    type Labels<'a> = &'a [(&'a str, &'a str)];
    let transfers = ("supports_ec_transfer", "true");
    let produces = [
        transfers,
        ("ec_role", "ec_producer"),
        ("ec_connector", " c "),
        (MM_PROCESSOR_LABEL, "inprocess"),
    ];
    let consumes = [transfers, ("ec_role", "ec_consumer"), ("ec_connector", "c")];
    let both = [transfers, ("ec_role", "ec_both"), ("ec_connector", "c")];
    let (encoder, prefill) = (capability("encoder"), capability("prefill"));
    let prepares = [
        (CAPABILITY_LABEL, encoder.as_str()),
        (MM_PROCESSOR_LABEL, "smg"),
    ];
    let takes = [(CAPABILITY_LABEL, prefill.as_str())];
    // A contract requires prepared input and a capability for the worker's side.
    let contract = Some("2:r1;2:p1;3:f16;2:b1;");
    let end = |handoff, roles: (bool, bool), connector: Option<&str>, references| EncodeOffer {
        handoff,
        producer: roles.0,
        consumer: roles.1,
        connector: connector.map(str::to_owned),
        references,
        contract: None,
    };
    let under = |offer: EncodeOffer, contract: Option<&str>| EncodeOffer {
        contract: contract.map(str::to_owned),
        ..offer
    };
    let (maker, taker, each, none) = ((true, false), (false, true), (true, true), (false, false));
    let on_c = Some("c");
    let push = |roles, connector, references| end(Push, roles, connector, references);
    let meet = |roles, connector| end(Rendezvous, roles, connector, false);
    let formless = |roles, connector| end(EncodeHandoff::None, roles, connector, false);
    let prepared = |references| end(PreparedInput, none, None, references);
    let rows: [(RuntimeType, WorkerType, Labels<'_>, EncodeOffer); 12] = [
        (Vllm, Encode, &produces, push(maker, on_c, true)),
        (Vllm, Prefill, &consumes, push(taker, on_c, false)),
        (Vllm, Encode, &both, push(each, on_c, false)),
        (Vllm, Encode, &[], push(none, None, false)),
        (Vllm, Encode, &prepares, push(none, None, true)),
        (TokenSpeed, Encode, &produces, meet(maker, on_c)),
        (TokenSpeed, Prefill, &[], meet(none, None)),
        (Sglang, Encode, &prepares, under(prepared(true), contract)),
        (Sglang, Prefill, &takes, under(prepared(false), contract)),
        (Sglang, Encode, &takes, prepared(false)),
        (Generic, Encode, &produces, formless(maker, on_c)),
        (Generic, Prefill, &[], EncodeOffer::default()),
    ];
    let stood = WorkerFacts {
        encode: under(meet(taker, Some("z")), Some("z")),
        ..WorkerFacts::default()
    };
    for (runtime, kind, labels, states) in rows {
        let worker = ending(runtime, kind, labels);
        let object: Arc<dyn Worker> = Arc::new(ending(runtime, kind, labels));
        let verbs = [
            None,
            Some(Over::Replaced(&object)),
            Some(Over::Updated(&object)),
        ];
        for over in [None, Some(&stood)] {
            let read = facts(&worker, over).encode;
            assert_eq!(read, states, "{runtime:?} {kind:?} under {labels:?}");
            for verb in verbs {
                let said = stated(&worker, over, verb).encode;
                assert_eq!(said, states, "{runtime:?} {kind:?} under {labels:?}");
            }
        }
    }
    for kind in [Decode, Regular] {
        let worker = ending(Vllm, kind, &produces);
        let read = |standing| facts(&worker, standing).encode;
        assert_eq!(read(None), EncodeOffer::default(), "{kind:?}");
        assert_eq!(read(Some(&stood)), stood.encode, "{kind:?}");
    }
}

/// Push and prepared input copy the caller's `references` flag. Other forms leave it false.
#[test]
fn an_end_takes_references_under_a_push_or_a_prepared_input_alone() {
    use RuntimeType::{Generic, Sglang, TokenSpeed, Vllm};
    let labels = HashMap::new();
    let forms = [
        (Vllm, true),
        (Sglang, true),
        (TokenSpeed, false),
        (Generic, false),
    ];
    for (runtime, takes) in forms {
        for kind in [WorkerType::Encode, WorkerType::Prefill] {
            let end = |references| encode_offer(runtime, kind, &labels, references, None);
            assert_eq!(end(true).references, takes, "{runtime:?} {kind:?}");
            assert!(!end(false).references, "{runtime:?} {kind:?}");
        }
    }
}

mod next_engine;
