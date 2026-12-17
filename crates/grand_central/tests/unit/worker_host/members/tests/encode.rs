//! The cases of the encode columns a holder hands beside its lent encoder
//! and prefill lists.

use std::{ptr, sync::Arc, time::Instant};

use openai_protocol::model_card::ModelCard;
use smg_worker::{
    identity::builder::BasicWorkerBuilder,
    registry::Generation,
    worker::{ConnectionMode, RuntimeType, WorkerType},
};

use super::{
    pairs::{no_runtime_in_title_case, pair_side, state, stray_prefill},
    Replica, DECODE, ENCODE, MODEL, PREFILL,
};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        Constraints, Decision, EncodeItems, EncodeLists, EncodePlaced, EncoderFacts, Identity,
        InProcess, PairLists, Phase, Request, RequestFacts, Role, ShedReason, WorkerId,
    },
    store::{EncodeHandoff, EncodeOffer, Registrant, WorkerFacts},
    worker_host::{facts, OpenAdmission},
};

const ENCODE_1: &str = "http://encode-1:8000";
const ENCODE_2: &str = "http://encode-2:8000";
const ENCODE_3: &str = "http://encode-3:8000";
const PREFILL_1: &str = "http://prefill-1:8000";
const PREFILL_2: &str = "http://prefill-2:8000";
const PREFILL_3: &str = "http://prefill-3:8000";

/// What the row of the worker at `url` states: its role, its runtime and
/// its end of the encode handoff. Every worker offers a partner one KV
/// transport, so each prefill pairs with each decode.
fn end(url: &str, role: Role, runtime: &str, encode: EncodeOffer) -> WorkerFacts {
    WorkerFacts {
        engine_kind: runtime.to_string(),
        encode,
        ..pair_side(url, role, "t")
    }
}

/// A push on `connector`, in the role of `role`: an encoder states the
/// producer's role and a prefill the consumer's.
fn push(role: Role, connector: &str) -> EncodeOffer {
    EncodeOffer {
        handoff: EncodeHandoff::Push,
        producer: role == Role::Encode,
        consumer: role == Role::Prefill,
        connector: Some(connector.to_string()),
        references: false,
        contract: None,
    }
}

fn pushing(url: &str, role: Role, connector: &str) -> WorkerFacts {
    end(url, role, "one", push(role, connector))
}

fn rendezvous() -> EncodeOffer {
    EncodeOffer {
        handoff: EncodeHandoff::Rendezvous,
        ..EncodeOffer::default()
    }
}

fn pushes(class: u32) -> EncoderFacts {
    EncoderFacts {
        class,
        handoff: EncodeHandoff::Push,
        references: false,
    }
}

fn meets(class: u32) -> EncoderFacts {
    EncoderFacts {
        class,
        handoff: EncodeHandoff::Rendezvous,
        references: false,
    }
}

/// The holder hands the encode columns by the places of the encoder and
/// prefill lists as lent, under the engine's encode rule. Encoders of one end
/// are one class, numbered where its first encoder is lent; a prefill names
/// the class of its end. A prefill with no row stands among the members but in
/// no list, so it takes no place. The columns are derived once.
#[test]
fn the_encode_columns_are_by_the_lent_lists_places_under_the_stores_rule() {
    let replica = Replica::new();
    let registry = replica.objects.registry();
    assert!(registry.register(stray_prefill()).is_some());
    let takes_references = EncodeOffer {
        references: true,
        ..push(Role::Encode, "a")
    };
    // The roles are written by turns: a place is a worker's among those of its own role.
    let rows = [
        (ENCODE, Role::Encode, "one", push(Role::Encode, "a")),
        (PREFILL, Role::Prefill, "one", rendezvous()),
        (ENCODE_1, Role::Encode, "one", rendezvous()),
        (PREFILL_1, Role::Prefill, "one", push(Role::Prefill, "a")),
        (ENCODE_2, Role::Encode, "one", takes_references),
        (PREFILL_2, Role::Prefill, "another", rendezvous()),
        (ENCODE_3, Role::Encode, "one", EncodeOffer::default()),
        (PREFILL_3, Role::Prefill, "one", EncodeOffer::default()),
    ];
    for (url, role, runtime, offer) in rows {
        state(&replica, end(url, role, runtime, offer));
    }
    let generation = replica.generation();
    assert_eq!(generation.members().len(), 9, "the worker with no row too");
    let columns = replica.objects.encode_columns(&generation);

    // The two encoders that push on one connector are the first class, and
    // the second of them takes an item's references. The encoder that
    // states no form has no end: class `0`.
    let references = EncoderFacts {
        references: true,
        ..pushes(1)
    };
    let unstated = EncoderFacts::default();
    assert_eq!(columns.facts(), [pushes(1), meets(2), references, unstated]);
    // Each prefill names the class of its own end: the rendezvous of its
    // runtime, then the push on its connector. A rendezvous under a runtime
    // no encoder states names none, and neither does a prefill that states
    // no form.
    assert_eq!(columns.prefill_classes(), [2, 1, 0, 0]);
    let lent = |role: Role| replica.objects.lent(&generation, role).workers.len();
    assert_eq!((lent(Role::Encode), lent(Role::Prefill)), (4, 4));

    let again = replica.objects.encode_columns(&generation);
    assert!(ptr::eq(again, columns), "derived once");
    assert_eq!(replica.objects.unstated(), 1, "the lists were cut once");
}

/// The encode rule is handed the worker crate's reading of a row's runtime
/// name, as the pair rule is. On the rendezvous here, spellings or aliases of
/// one runtime state one end; that crate's no-runtime word states none, in any
/// letter case. An unknown non-empty name is the row's own word: one end if
/// written alike, else two.
#[test]
fn an_end_reads_its_rows_runtime_name_as_the_worker_crate_reads_it() {
    use smg_worker::worker::RuntimeType;

    let name = RuntimeType::Generic.as_str();
    let none = RuntimeType::default().as_str();
    let mixed = no_runtime_in_title_case();
    // An encoder's name and a prefill's on a rendezvous, the encoder's
    // class, and whether the prefill names that class.
    let rows = [
        (name.to_uppercase(), name.to_string(), 1, true),
        (name.to_string(), name.to_uppercase(), 1, true),
        ("TensorRT-LLM".to_string(), "trtllm".to_string(), 1, true),
        (none.to_string(), none.to_string(), 0, false),
        (mixed.clone(), mixed, 0, false),
        (none.to_uppercase(), name.to_string(), 0, false),
        ("one".to_string(), "one".to_string(), 1, true),
        ("ONE".to_string(), "one".to_string(), 1, false),
    ];
    for (encoder, prefill, class, hands) in rows {
        let replica = Replica::new();
        state(&replica, end(ENCODE, Role::Encode, &encoder, rendezvous()));
        state(
            &replica,
            end(PREFILL, Role::Prefill, &prefill, rendezvous()),
        );
        let generation = replica.generation();
        let columns = replica.objects.encode_columns(&generation);
        assert_eq!(columns.facts(), [meets(class)], "{encoder} and {prefill}");
        let named = if hands { class } else { 0 };
        assert_eq!(
            columns.prefill_classes(),
            [named],
            "{encoder} and {prefill}"
        );
    }
}

/// Each column holds one entry a worker of its list where the rule holds no
/// class (encoders that state no end, a model with no encoder): the engine
/// reads a column by its list's places and refuses another length.
#[test]
fn the_columns_hold_one_entry_a_worker_where_no_encoder_states_an_end() {
    let replica = Replica::new();
    for url in [PREFILL, PREFILL_1] {
        state(&replica, end(url, Role::Prefill, "one", rendezvous()));
    }
    let none = replica.generation();
    let columns = replica.objects.encode_columns(&none);
    assert_eq!(columns.facts(), []);
    assert_eq!(columns.prefill_classes(), [0, 0]);

    // An encoder of an unknown runtime states no end, whatever its form,
    // and one that states a push with no connector states none either.
    let bare = EncodeOffer {
        connector: None,
        ..push(Role::Encode, "a")
    };
    state(&replica, end(ENCODE, Role::Encode, "", rendezvous()));
    state(&replica, end(ENCODE_1, Role::Encode, "one", bare));
    let unstated = replica.generation();
    let columns = replica.objects.encode_columns(&unstated);
    assert_eq!(columns.facts(), [meets(0), pushes(0)]);
    assert_eq!(columns.prefill_classes(), [0, 0]);
}

/// The rule runs over whatever is lent. With no prefill lent, an encoder
/// keeps the class of the end it states and the prefill column is empty.
#[test]
fn an_encoder_keeps_the_class_of_its_end_where_no_prefill_is_lent() {
    let replica = Replica::new();
    state(&replica, pushing(ENCODE, Role::Encode, "a"));
    state(&replica, end(ENCODE_1, Role::Encode, "one", rendezvous()));
    let generation = replica.generation();
    let columns = replica.objects.encode_columns(&generation);
    assert_eq!(columns.facts(), [pushes(1), meets(2)]);
    assert!(columns.prefill_classes().is_empty());
}

/// A generation asked for its columns after the objects of workers it lends
/// were replaced reads no row for them: each states no end at its place (an
/// encoder of class `0` that states no form, a prefill no encoder hands to).
/// The others are classed as their rows say.
#[test]
fn a_lent_worker_whose_object_was_replaced_states_no_end() {
    let replica = Replica::new();
    let sides = [
        (ENCODE, Role::Encode),
        (ENCODE_1, Role::Encode),
        (PREFILL, Role::Prefill),
        (PREFILL_1, Role::Prefill),
    ];
    let rows = sides.map(|(url, role)| state(&replica, pushing(url, role, "a")));
    let before = replica.generation();
    // The lists are cut ahead of the replacements.
    assert_eq!(replica.lent(&before, Role::Encode).len(), 2);
    for at in [0, 2] {
        let (url, role) = sides[at];
        let sees = WorkerFacts {
            vision: true,
            ..pushing(url, role, "a")
        };
        assert_eq!(state(&replica, sees), rows[at], "the row's id stands");
    }

    let stale = replica.objects.encode_columns(&before);
    assert_eq!(stale.facts(), [EncoderFacts::default(), pushes(1)]);
    assert_eq!(stale.prefill_classes(), [0, 1]);
    let after = replica.generation();
    let fresh = replica.objects.encode_columns(&after);
    assert_eq!(fresh.facts(), [pushes(1), pushes(1)]);
    assert_eq!(fresh.prefill_classes(), [1, 1]);
}

/// A row whose engine kind or encode offer moves gets a new object and the
/// registry publishes another generation: the old generation keeps the
/// columns it derived, the new one's say what the rows state now.
#[test]
fn a_row_whose_encode_end_moves_gets_a_new_object_and_a_new_generation() {
    let replica = Replica::new();
    let encoder = state(&replica, pushing(ENCODE, Role::Encode, "a"));
    let prefill = |connector: &str| pushing(PREFILL, Role::Prefill, connector);
    let row = state(&replica, prefill("a"));
    let object_of = |row: WorkerId| {
        let id = replica.objects.object(row).expect("the row's object");
        replica.objects.registry().get(&id).expect("it stands")
    };
    let (before, stood) = (replica.generation(), object_of(row));
    let handed = replica.objects.encode_columns(&before);
    assert_eq!(handed.facts(), [pushes(1)]);
    assert_eq!(handed.prefill_classes(), [1]);

    // The prefill states its role on another connector, in place: its row
    // keeps its id.
    assert_eq!(state(&replica, prefill("b")), row, "the row's id stands");
    let moved = replica.generation();
    assert!(!Arc::ptr_eq(&before, &moved), "another generation");
    assert!(!Arc::ptr_eq(&stood, &object_of(row)), "another object");
    let again = replica.objects.encode_columns(&before);
    assert!(ptr::eq(again, handed), "one pair of columns a generation");
    let apart = replica.objects.encode_columns(&moved);
    assert_eq!(apart.facts(), [pushes(1)]);
    assert_eq!(apart.prefill_classes(), [0]);

    // The prefill comes back to the connector, and the encoder's engine
    // kind moves in place: the two state one end no longer.
    assert_eq!(state(&replica, prefill("a")), row);
    let together = replica.generation();
    let columns = replica.objects.encode_columns(&together);
    assert_eq!(columns.prefill_classes(), [1]);
    let stood = object_of(encoder);
    let another = end(ENCODE, Role::Encode, "another", push(Role::Encode, "a"));
    assert_eq!(state(&replica, another), encoder, "the row's id stands");
    assert!(!Arc::ptr_eq(&stood, &object_of(encoder)), "another object");
    let after = replica.generation();
    assert!(!Arc::ptr_eq(&together, &after), "another generation");
    let columns = replica.objects.encode_columns(&after);
    assert_eq!(columns.facts(), [pushes(1)]);
    assert_eq!(columns.prefill_classes(), [0]);
}

type Place = (u32, WorkerId);

/// Write the row `facts` state, tell the holder its worker connected, return the row's id.
fn connected(replica: &Replica, facts: WorkerFacts) -> WorkerId {
    let url = facts.key.clone();
    let written = replica
        .objects
        .upsert(&replica.store, facts, Registrant::Control);
    let id = written.expect("the store takes the write").id();
    let row = replica.objects.read_row_under(&url).expect("a row");
    replica
        .objects
        .connect_row(&replica.store, id, row.revision);
    id
}

/// What the stock encode document decides for one item over the holder's
/// three lent lists, pair classes and encode columns: the prefill, its
/// decode and the item's encoders, each by place and row id. `None` where
/// it picks no pair.
fn item_placed(replica: &Replica) -> Option<(Place, Place, Vec<Place>)> {
    item_decided(replica, false).ok()
}

/// What [`item_placed`] answers, for an item whose request forwards an
/// image to its decode where `decode_images` says so. Where the decision
/// picks no pair, the stage that shed the request with no endpoint stands
/// in the pick's stead, and `None` behind any other answer.
fn item_decided(
    replica: &Replica,
    decode_images: bool,
) -> Result<(Place, Place, Vec<Place>), Option<&'static str>> {
    let preset = "least_load";
    let document = PolicySpec::epd_presets(preset, preset, preset).expect("the stock presets");
    let applied = || AppliedSpec::validate(&document).expect("the stock document");
    let (spec, engine) = (applied(), InProcess::new(applied()));
    let generation = replica.generation();
    let lent = |role: Role| replica.objects.lent(&generation, role);
    let columns = replica.objects.encode_columns(&generation);
    let lists = EncodeLists {
        pair: PairLists {
            prefill: lent(Role::Prefill),
            decode: lent(Role::Decode),
            classes: replica.objects.pair_classes(&generation, spec.pairing()),
            admission: &OpenAdmission,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        },
        encoders: lent(Role::Encode),
        encoders_places: None,
        encoders_stalled: &[],
        encoders_held: &[],
        facts: columns.facts(),
        prefill_classes: columns.prefill_classes(),
        prepared_input: columns.prepared_input(),
    };
    let mut request = Request {
        id: b"encode",
        facts: RequestFacts {
            model: MODEL,
            seed: 7,
            phase: Phase::Prefill,
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    };
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        decode_images,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    let decision = lists.decide(&engine, None, now, &mut request, items, &mut placed);

    let shed = match &decision {
        Decision::Shed(shed) if shed.reason == ShedReason::NoEndpoints => Some(shed.emptied_by),
        _ => None,
    };
    let first = decision.pick().and_then(|pick| pick.targets.iter().next());
    let (first, pair) = first
        .and_then(|first| Some((first, first.pair?)))
        .ok_or(shed)?;
    let prefill = (first.position, first.id);
    let decode = (pair.decode_position, pair.decode_id);
    let encoders = placed.encoders().iter();
    let encoders = encoders.map(|at| (at.position, at.id)).collect();
    Ok((prefill, decode, encoders))
}

/// One fleet under the stock encode document: one encoder and one prefill
/// state the same end, so the decision picks that prefill and places the
/// item on that encoder.
#[test]
fn the_lent_lists_and_the_holders_columns_place_an_item_of_one_fleet() {
    let replica = Replica::new();
    let sides = [
        (PREFILL, Role::Prefill, push(Role::Prefill, "a")),
        (PREFILL_1, Role::Prefill, push(Role::Prefill, "b")),
        (DECODE, Role::Decode, EncodeOffer::default()),
        (ENCODE, Role::Encode, EncodeOffer::default()),
        (ENCODE_1, Role::Encode, push(Role::Encode, "b")),
    ];
    let rows = sides.map(|(url, role, offer)| {
        let facts = WorkerFacts {
            max_running: Some(4_096),
            ..end(url, role, "one", offer)
        };
        connected(&replica, facts)
    });
    let placed = item_placed(&replica).expect("a pick of a pair");
    assert_eq!(placed, ((1, rows[1]), (0, rows[2]), vec![(1, rows[4])]));
}

/// One fleet a provider found, under the stock encode document. Each row
/// states what [`facts`] reads of its worker object; no hand states an end.
/// The workers run one runtime, whose handoff is a push. One encoder and one
/// prefill state the two roles of one connector by their labels, as a
/// gateway's own selection reads them: one class, so the item is placed.
#[test]
fn a_found_fleets_workers_state_the_ends_that_place_its_item() {
    let replica = Replica::new();
    // A worker object as a provider builds one of what it found, with its
    // role on a push connector where it states one.
    let found = |url: &str, kind: WorkerType, part: Option<(&str, &str)>| {
        let worker = <BasicWorkerBuilder>::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(kind)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm);
        let Some((role, connector)) = part else {
            return worker.build();
        };
        let worker = worker
            .label("supports_ec_transfer", "true")
            .label("ec_role", role);
        worker.label("ec_connector", connector).build()
    };
    let sides = [
        (PREFILL, WorkerType::Prefill, Some(("ec_consumer", "a"))),
        (PREFILL_1, WorkerType::Prefill, Some(("ec_consumer", "b"))),
        (DECODE, WorkerType::Decode, None),
        (ENCODE, WorkerType::Encode, None),
        (ENCODE_1, WorkerType::Encode, Some(("ec_producer", "b"))),
    ];
    let rows = sides.map(|(url, kind, part)| {
        // A door numbers the row's life, and its host states its room.
        let read = WorkerFacts {
            incarnation: 1,
            max_running: Some(4_096),
            ..facts(&found(url, kind, part), None)
        };
        connected(&replica, read)
    });
    let placed = item_placed(&replica);
    let stated = ((1, rows[1]), (0, rows[2]), vec![(1, rows[4])]);
    assert_eq!(placed, Some(stated), "the found fleet's item");
    let generation = replica.generation();
    let columns = replica.objects.encode_columns(&generation);
    let classes: Vec<u32> = columns.facts().iter().map(|end| end.class).collect();
    assert_eq!(classes, [0, 1], "the encoders' classes");
    assert_eq!(columns.prefill_classes(), [0, 1], "the prefills' classes");
}

/// A decode is lent with its row's word on images on one runtime alone, the
/// one the worker crate's rule holds to that word, as a gateway's own
/// selection reads a decode. A decode of every other runtime that crate
/// names is lent as one that takes images, whatever its row says. A decode
/// whose runtime name that crate reads as none keeps its row's word, and so
/// does a worker of another role under every name.
#[test]
fn a_decode_is_lent_with_its_rows_word_on_images_on_one_runtime_alone() {
    // What a decode is lent as where its row says it takes no image. No
    // wildcard arm: a new runtime does not build until decided here.
    let lent_as = |runtime: RuntimeType| match runtime {
        RuntimeType::Vllm | RuntimeType::Unspecified => false,
        RuntimeType::Sglang
        | RuntimeType::Trtllm
        | RuntimeType::Mlx
        | RuntimeType::TokenSpeed
        | RuntimeType::Generic
        | RuntimeType::External => true,
    };
    let named = [
        RuntimeType::Unspecified,
        RuntimeType::Sglang,
        RuntimeType::Vllm,
        RuntimeType::Trtllm,
        RuntimeType::Mlx,
        RuntimeType::TokenSpeed,
        RuntimeType::Generic,
        RuntimeType::External,
    ];
    let names = named.map(|runtime| (runtime.as_str().to_string(), lent_as(runtime)));
    // Two names the worker crate reads as no runtime.
    let unread = [("one".to_string(), false), (String::new(), false)];
    let sides = [
        (DECODE, Role::Decode),
        (PREFILL, Role::Prefill),
        (ENCODE, Role::Encode),
    ];
    for (name, lent) in names.into_iter().chain(unread) {
        for says in [false, true] {
            let replica = Replica::new();
            for (url, role) in sides {
                let facts = WorkerFacts {
                    vision: says,
                    ..end(url, role, &name, EncodeOffer::default())
                };
                state(&replica, facts);
            }
            let generation = replica.generation();
            let lent_of = |role: Role| replica.lent(&generation, role);
            let decode = [(DECODE, says || lent)];
            assert_eq!(lent_of(Role::Decode), decode, "a decode of {name:?}");
            let prefill = [(PREFILL, says)];
            assert_eq!(lent_of(Role::Prefill), prefill, "a prefill of {name:?}");
            let encoder = [(ENCODE, says)];
            assert_eq!(lent_of(Role::Encode), encoder, "an encoder of {name:?}");
        }
    }
}

/// A decode that says it takes no image, for an item whose request forwards
/// an image to it. Under a runtime a gateway's own encode stage holds to no
/// such word, the pair is picked and the item placed, as that stage does.
/// Under the one runtime held to the word, the request is shed with no
/// endpoint, under the stage of the decode's images.
#[test]
fn an_item_that_forwards_an_image_is_placed_where_its_decodes_runtime_is_held_to_no_word() {
    let decided = |runtime: RuntimeType, encoder: EncodeOffer, prefill: EncodeOffer| {
        let replica = Replica::new();
        let sides = [
            (PREFILL, Role::Prefill, prefill, true),
            (DECODE, Role::Decode, EncodeOffer::default(), false),
            (ENCODE, Role::Encode, encoder, true),
        ];
        let rows = sides.map(|(url, role, offer, vision)| {
            let facts = WorkerFacts {
                max_running: Some(4_096),
                vision,
                ..end(url, role, runtime.as_str(), offer)
            };
            connected(&replica, facts)
        });
        let placed = ((0, rows[0]), (0, rows[1]), vec![(0, rows[2])]);
        (item_decided(&replica, true), placed)
    };
    let (met, placed) = decided(RuntimeType::TokenSpeed, rendezvous(), rendezvous());
    assert_eq!(met, Ok(placed), "a decode held to no word");
    let ends = (push(Role::Encode, "c"), push(Role::Prefill, "c"));
    let (pushed, _) = decided(RuntimeType::Vllm, ends.0, ends.1);
    assert_eq!(pushed, Err(Some("decode-vision")), "a decode held to it");
}

/// `EncodeColumns::prepared_input` is derived once per generation and tracks membership changes.
#[test]
fn encode_columns_prepared_input_tracks_membership_and_is_derived_once() {
    let prepared_offer = EncodeOffer {
        handoff: EncodeHandoff::PreparedInput,
        contract: Some("c1".to_string()),
        ..EncodeOffer::default()
    };
    for count in [4usize, 64] {
        let replica = Replica::new();
        for at in 0..count {
            let url = format!("http://enc-{at}:8000");
            state(&replica, end(&url, Role::Encode, "one", rendezvous()));
        }
        let plain = replica.generation();
        let columns = replica.objects.encode_columns(&plain);
        assert!(!columns.prepared_input(), "count={count}");
        assert!(ptr::eq(replica.objects.encode_columns(&plain), columns));

        state(
            &replica,
            end(
                "http://enc-prep:8000",
                Role::Encode,
                "one",
                prepared_offer.clone(),
            ),
        );
        let with_prepared = replica.generation();
        let columns = replica.objects.encode_columns(&with_prepared);
        assert!(columns.prepared_input(), "count={count}");
        assert!(ptr::eq(
            replica.objects.encode_columns(&with_prepared),
            columns
        ));

        replica.remove("http://enc-prep:8000");
        let after_remove = replica.generation();
        let columns = replica.objects.encode_columns(&after_remove);
        assert!(!columns.prepared_input(), "count={count}");
        assert!(ptr::eq(
            replica.objects.encode_columns(&after_remove),
            columns
        ));
    }
}
