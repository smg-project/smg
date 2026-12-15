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
            // The object carries no image bit: the reading states its
            // label's word, and no label of this row says `false`.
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
        // The block's two words on media by reference are the worker's
        // own, as its image bit is: this worker advertises no processor,
        // so the words another hand laid on the row do not outlast the
        // reading. The block's runtime and its way to decide a constraint
        // are the row's.
        demand_facts: DemandFacts {
            references: true,
            host_pipeline: true,
            ..expected.demand_facts
        },
        ..expected.clone()
    };
    let defaults = WorkerFacts::default();
    // The image bit is the worker's own word: no label of it says `false`.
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

/// Whether a found worker takes images is its own label's word, as a
/// gateway's own selection reads that label: no images where the label
/// says `false` as written, and images for any other value and for no
/// label. The standing row has no word in it: the reading states the same
/// over no row and over a row of either bit, and so does every door's.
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

/// The sheet of the classic media rows, as it was recorded of a gateway.
/// Each of its workers states its runtime, its wire and the `mm_processor`
/// label it registered, beside what the gateway's own selection read of
/// the three.
const MEDIA_SHEET: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/classic/sheets/media_refs.json"
));

/// One worker of [`MEDIA_SHEET`] as its row records it: its runtime, its
/// wire and its `mm_processor` label, where it registered one, and the two
/// facts the gateway read of them. A case that needs a worker of one of
/// those words takes it here, runtime and all, and names no runtime.
#[derive(Debug, Deserialize)]
pub(crate) struct Recorded {
    runtime: RuntimeType,
    transport: ConnectionMode,
    mm_processor: Option<String>,
    /// Whether it processes media by reference.
    processes_references: bool,
    /// Whether by the gateway's own pipeline.
    gateway_pipeline: bool,
}

impl Recorded {
    /// The two facts its row records: whether it processes media by
    /// reference, and whether by the gateway's own pipeline.
    pub(crate) fn words(&self) -> (bool, bool) {
        (self.processes_references, self.gateway_pipeline)
    }

    /// A builder of the worker at `url`: of its runtime and on its wire,
    /// with the value it registered as its `mm_processor` under the label
    /// `label`. Under no label where `label` is none, and where it
    /// registered none.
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

/// The workers of [`MEDIA_SHEET`], in its order.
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

/// The sheet's first worker that processes media by reference, by the
/// gateway's own pipeline: both of its words are set.
pub(crate) fn processing() -> Recorded {
    let mut workers = recorded().into_iter();
    let own = workers.find(|one| one.words() == (true, true));
    own.expect("the sheet records a worker that runs the gateway's pipeline")
}

/// Whether a found worker processes media by reference, and whether by
/// its registering host's own pipeline, are the worker's own words: the
/// worker crate's rule over its runtime, its wire and its `mm_processor`
/// label, as a gateway's own selection reads them. Each worker of the
/// classic media rows' sheet, built as its row records it, states the two
/// words the gateway read of it, and under no such label it states
/// neither. The standing row has no word in either: the reading states
/// the same over no row and over a row of any block, and so does every
/// door's. The block's runtime and its way to decide a constraint stay
/// the standing row's. So does its window, but at a replacement by id:
/// these workers hold no card, so each states no window of its own.
#[test]
fn a_found_worker_states_its_media_by_reference_by_its_own_word() {
    let workers = recorded();
    let words: BTreeSet<_> = workers.iter().map(Recorded::words).collect();
    let each = [(false, false), (true, false), (true, true)];
    assert_eq!(words, BTreeSet::from(each), "the words the sheet records");
    // The blocks a standing row may state: each word of the two, and the
    // pipeline's bit alone, beside the three other parts.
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
        // The worker's own words, laid on a block.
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

/// The label a worker states its prepared-input contract under, as the
/// worker crate reads it. The cases of a holder's pair classes label their
/// workers by it too.
pub(crate) const PREPARED: &str = "sglang_prepared_key";

/// A worker of `runtime` with `labels`.
fn offering(runtime: RuntimeType, labels: &[(&str, &str)]) -> impl Worker {
    let mut spec = WorkerSpec::new(URL.to_owned());
    spec.runtime_type = runtime;
    spec.labels = labels
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect();
    <BasicWorkerBuilder>::from_spec(spec).build()
}

/// The descriptor is the one the worker derived at its build: each field
/// in its place, a blank value dropped, and the four layout facts in the
/// order the worker's own rule compares them. Each runtime's transport
/// is its worker's. The prepared-input contract the worker states is the
/// one fact not mapped: the worker crate's reader states it, past the
/// blanks around it and in its letter case, and a worker that states
/// nothing else offers no descriptor. The table of every door keeps the
/// standing row's.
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
    // The contract is left to the worker: its reader states it past its
    // blanks and in its letter case, where a transport's name is read in
    // lower case.
    assert_eq!(stated.prepared_input, None);
    assert_eq!(offered.prepared(), Some("Contract-1"));
    assert_eq!(stated.transport.as_deref(), Some("nixl"));
    assert_eq!(stated.version.as_deref(), Some("1.2"));
    assert_eq!(stated.protocol.as_deref(), offered.explicit());
    assert_eq!(stated.transport.as_deref(), offered.transport());
    assert_eq!(stated.version.as_deref(), offered.version());
    let layout: Vec<_> = offered.kv_layout().map(|(_, value)| value).collect();
    assert_eq!(layout, ["fp8", "16", "fa3", "bf16"]);
    let slots = stated.kv_layout.iter().map(|value| value.as_deref());
    assert!(slots.eq(layout.into_iter().map(Some)));

    // Each runtime that names a transport states its worker's.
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

    // The row holds what the rule reads. A worker keeps a connector it
    // does not know as it stands, blanks and all, and the row reads the
    // name past them.
    let mut spec = WorkerSpec::new(URL.to_owned());
    spec.runtime_type = RuntimeType::Vllm;
    spec.kv_connector = Some(" Custom ".to_owned());
    let padded = <BasicWorkerBuilder>::from_spec(spec).build();
    assert_eq!(padded.pd_pairing().transport(), Some(" custom "));
    let read = pairing_descriptor(&padded).expect("a descriptor");
    assert_eq!(read.transport.as_deref(), Some("custom"));

    // A worker that reports nothing offers no descriptor, and neither does
    // one whose one pairing fact is its contract.
    let silent = offering(RuntimeType::Sglang, &[("version", " ")]);
    assert_eq!(pairing_descriptor(&silent), None);
    let alone = offering(RuntimeType::Sglang, &[(PREPARED, "Contract-1")]);
    assert_eq!(pairing_descriptor(&alone), None);
    let standing = WorkerFacts {
        pairing: Some(stated),
        ..WorkerFacts::default()
    };
    // The table states the standing row's descriptor, and none of its own.
    assert_eq!(facts(&worker, None).pairing, None);
    assert_eq!(facts(&silent, Some(&standing)).pairing, standing.pairing);
}

/// The two pairing facts a worker's spec may hold reach the row among
/// its labels, each under the label a worker's pairing facts read it
/// from, the spec's value over a label of the name. So the object built
/// of the row offers a partner what the worker offers. A blank protocol
/// on the spec, which a worker reads as none, takes the label out, and
/// an empty connector leaves the label's.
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

/// What the pair rule reads of a worker object in place of what its row
/// states. A row with no descriptor is read by what the worker offers, with
/// the contract the worker states. A row's descriptor is read with the
/// worker's contract in place of its own, a contract or none, and keeps
/// every other fact it states. Nothing is made where the descriptor stands
/// as it is: it states the contract the worker states, or neither states
/// one. A worker whose label holds a blank contract states none, and a
/// contract is read whole, past the bytes a key prints of it.
#[cfg(feature = "in-process")]
#[test]
fn a_worker_objects_contract_is_read_over_its_rows_descriptor() {
    use super::left_to_object;

    let nixl = ("disaggregation_transfer_backend", "nixl");
    let labelled = offering(RuntimeType::Sglang, &[nixl, (PREPARED, "V1")]);
    let unlabelled = offering(RuntimeType::Sglang, &[nixl]);
    // A blank contract on a label states none, as no label does.
    let blank = offering(RuntimeType::Sglang, &[nixl, (PREPARED, " ")]);
    // A worker whose one pairing fact is its contract, and one of none.
    let alone = offering(RuntimeType::Sglang, &[(PREPARED, "V1")]);
    let silent = offering(RuntimeType::Sglang, &[]);
    // A contract longer than the twelve bytes a key prints of it.
    let long = offering(RuntimeType::Sglang, &[nixl, (PREPARED, "abcdefghijkl-one")]);

    // No descriptor: what the worker offers, which the mapping states
    // with no contract, and the contract the worker states laid in it.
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

    // A descriptor that states every fact a row states, none of them as
    // the workers here report it, and the contract given or none.
    let stating = |contract: Option<&str>| PairingDescriptor {
        protocol: Some("blue".to_owned()),
        prepared_input: contract.map(str::to_owned),
        transport: Some("mooncake".to_owned()),
        version: Some("7".to_owned()),
        kv_layout: ["fp8", "16", "fa3", "bf16"].map(|fact| Some(fact.to_owned())),
    };
    // A descriptor with no contract, or with another: the worker's
    // contract in its letter case, beside every fact the descriptor states.
    for stated in [stating(None), stating(Some("v1")), stating(Some("other"))] {
        let read = left_to_object(Some(&stated), &labelled).expect("the worker's contract");
        assert_eq!(*read, stating(Some("V1")), "{stated:?}");
    }
    // A long contract is read whole there too.
    let read = left_to_object(Some(&stating(None)), &long).expect("the worker's contract");
    assert_eq!(*read, stating(Some("abcdefghijkl-one")));
    // A descriptor with a contract, over a worker that states none: no
    // contract, beside every fact the descriptor states.
    let stated = stating(Some("stated"));
    for worker in [&unlabelled, &blank] {
        let read = left_to_object(Some(&stated), worker).expect("no contract");
        assert_eq!(*read, stating(None));
    }

    // The descriptor stands as it is, and no copy is made of it: it states
    // the worker's contract, or neither states one.
    assert_eq!(left_to_object(Some(&stating(Some("V1"))), &labelled), None);
    for worker in [&unlabelled, &blank] {
        assert_eq!(left_to_object(Some(&stating(None)), worker), None);
    }
}

/// The store's layout facts are the worker crate's, name for name and in
/// its order. The map leaves out a fact the store keeps no slot for, so
/// a fact added there with no slot here fails this case.
#[test]
fn the_stores_layout_facts_are_the_workers_own() {
    let slots = LAYOUT_FACTS.iter().map(|&(_, fact)| fact);
    assert!(layout_labels().eq(slots));
}

/// The store's rule over the rows of each two workers of `fleet` names the
/// mismatch the workers' own rule names, in each mode. Each row states for
/// its descriptor what `read` answers of its worker.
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

/// The store's rule over the rows of two workers names the mismatch the
/// workers' own rule names, in each mode: a row that states its worker's
/// descriptor states every fact the rule reads of a worker that states no
/// prepared-input contract.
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

/// Workers that state prepared-input contracts pair as their own rule
/// pairs them too, in each mode. Each row states what the pair classes
/// read of a worker whose row states no descriptor: the worker's offer,
/// with its contract.
#[cfg(feature = "in-process")]
#[test]
fn two_rows_read_with_their_workers_contracts_pair_as_their_workers_do() {
    let labelled = |labels: &[(&str, &str)]| offering(RuntimeType::Sglang, labels);
    // One contract, another, the first beside a protocol, beside a
    // transport and on another runtime, and two workers that state none.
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

/// A model list set after the object was built, and a threshold of its
/// own registration: the row states both, and keeps the standing
/// threshold the object leaves unset.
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

/// A threshold of the object's own under half a permille is held as
/// one.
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

/// A window at the default is a fact of the row only where the standing
/// row states the default's own number: the object built from that row
/// waits the number, and the number reads back.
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
    // At the default: the row's word where it states that number, else none.
    assert_eq!(read(default, Some(stated)), Some(stated));
    assert_eq!(read(default, None), None);
    assert_eq!(read(default, Some(stated + 40)), None);
    // Away from the default the window is the object's own.
    assert_eq!(read(default + 40, Some(stated)), Some(stated + 40));
    assert_eq!(read(default + 40, None), Some(stated + 40));
    // No wait is a window, and one past a row's width is the widest a row
    // holds.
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

/// A worker on `mode` whose cards state `windows`, a card a window in
/// their order: `None` is a card that states none.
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

/// The demand facts of a row that states `window` and nothing else.
fn windowed(window: u32) -> DemandFacts<()> {
    DemandFacts {
        window,
        ..DemandFacts::default()
    }
}

/// A found worker on the gRPC wire states the widest context window its
/// cards state, where every card states one above zero: of two cards and
/// of three, wherever the walk meets the widest. One card that
/// states none, or zero, leaves the worker held to no window, and so does
/// a worker with no card. A worker on another wire states none. A prefill
/// worker states its window as any other does, and cards set behind a
/// worker's build are the ones read. No label is read: one that names a
/// window moves nothing, beside a card that states one or that states
/// none.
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

/// Over a standing row the context window goes the thresholds' way. A
/// worker that states one states it over the row's, and one that states
/// none leaves the row's: under a write that names no verb, as an upsert
/// and an add are read, and under an update in place. A replacement by id
/// states the worker's alone, none where it states none. The block's
/// runtime and its way to decide a constraint are the row's under every
/// verb. Its two words on media by reference are the worker's own: none
/// here, where no worker bears the label, whatever the row says. With no
/// standing row a worker states its own window or none.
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

/// The policy a worker's spec states for constrained decoding reaches the
/// row among its labels, under the label a worker reads where its spec
/// states none, the spec's value over a label of the name. So the object
/// built of the row is read through a grammar when the worker is, and the
/// reading of that object states the row's labels again. A spec that
/// states none leaves the label as it stands.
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

/// A registration's write states the HTTP version its worker answered, of
/// the worker it built: a write that names no verb, and a replacement by
/// id, whatever the standing row states. That is HTTP/2 where the worker
/// was built on that word, and HTTP/1.1 where it was not, on a clear-text
/// URL it speaks HTTP on. A worker on another wire states none, and
/// neither does one under `https://`. An update in place dialed no worker:
/// it keeps the standing row's version, as the reading every door shares
/// does.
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

/// The prepared-input capability of a worker on the side `role` names, as
/// its label holds it: one the worker crate's pair rule takes.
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

/// A worker of `runtime` and of the type `kind` on the gRPC wire, under
/// `labels`.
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

/// A found encoder's and a found prefill's end of the encode handoff is
/// the worker's own word, as a gateway's own selection reads a worker: the
/// form of its runtime, the role its three labels state on a connector,
/// whether it takes an item's references, and under a prepared input its
/// contract. A row a worker: its runtime, its type and its labels, then
/// the end.
///
/// A connector is stated past the blanks around it, as the store holds
/// one. A contract is stated under a prepared input alone, by a worker
/// whose capability names its own side. The standing row has no word in
/// the end: the reading states the same over no row and over a row of
/// another end, and so does every door's. A worker of another role states
/// no end of its own, and keeps the standing row's.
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
    let contract = Some("2:r1;2:p1;3:f16;2:b1;");
    // An end: its form, its two roles, its connector, its word on
    // references and its contract.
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
    // The roles a worker states: the producer's, the consumer's, both, none.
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

/// The rule over a worker's parts takes the worker's word on references as
/// its caller states it. An end takes an item's references under a push or
/// a prepared input alone: one that meets at a rendezvous takes none, and
/// neither does one of a runtime with no form, whatever that word says.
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
