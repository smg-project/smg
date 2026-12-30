use std::{collections::BTreeMap, ptr, sync::Arc, time::Instant};

use openai_protocol::model_card::ModelCard;
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    registry::Generation,
    worker::WorkerType,
};

use super::{Replica, DECODE, MODEL, PREFILL, STRAY};
#[cfg(debug_assertions)]
use crate::store::pairing::{Member, PairClasses};
use crate::{
    document::spec::{AppliedSpec, Pairing, PolicySpec},
    engine::{
        Constraints, Decision, InProcess, PairAdmission, PairLists, Phase, Request, RequestFacts,
        Role, WireModes, WorkerId,
    },
    store::{pairing::PairingDescriptor, Registrant, WorkerFacts, WorkerPatch},
    worker_host::{found::tests::PREPARED, pairing_descriptor, OpenAdmission},
};

const PREFILL_1: &str = "http://prefill-1:8000";
const PREFILL_2: &str = "http://prefill-2:8000";
const DECODE_1: &str = "http://decode-1:8000";
const DECODE_2: &str = "http://decode-2:8000";

pub(super) fn state(replica: &Replica, facts: WorkerFacts) -> WorkerId {
    let written = replica
        .objects
        .upsert(&replica.store, facts, Registrant::Control);
    written.expect("the store takes the write").id()
}

pub(super) fn pair_side(url: &str, role: Role, transport: &str) -> WorkerFacts {
    let descriptor = PairingDescriptor {
        transport: Some(transport.to_string()),
        ..PairingDescriptor::default()
    };
    WorkerFacts {
        key: url.to_string(),
        engine: url.to_string(),
        incarnation: 1,
        role,
        models: vec![MODEL.to_string()],
        dp_size: 1,
        pairing: Some(Arc::new(descriptor)),
        ..WorkerFacts::default()
    }
}

pub(super) fn no_runtime_in_title_case() -> String {
    let none = smg_worker::worker::RuntimeType::default().as_str();
    let (first, rest) = none.split_at(1);
    format!("{}{rest}", first.to_uppercase())
}

pub(super) fn stray_prefill() -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::new(STRAY).model(ModelCard::new(MODEL));
    Arc::new(worker.worker_type(WorkerType::Prefill).build())
}

#[test]
fn a_pairs_classes_are_by_the_lent_lists_places_under_the_stores_rule() {
    let replica = Replica::new();
    let registry = replica.objects.registry();
    assert!(registry.register(stray_prefill()).is_some());
    let sides = [
        (PREFILL, Role::Prefill, "a"),
        (PREFILL_1, Role::Prefill, "b"),
        (PREFILL_2, Role::Prefill, "a"),
        (DECODE, Role::Decode, "b"),
        (DECODE_1, Role::Decode, "c"),
        (DECODE_2, Role::Decode, "a"),
    ];
    for (url, role, transport) in sides {
        state(&replica, pair_side(url, role, transport));
    }
    let generation = replica.generation();
    assert_eq!(generation.members().len(), 7, "the worker with no row too");
    let unstated_before = replica.objects.unstated();
    assert!(unstated_before >= 1);
    let ask = |mode: Pairing| replica.objects.pair_classes(&generation, mode);

    let lenient = ask(Pairing::Lenient);
    assert_eq!(lenient.prefills(), [1, 2, 1]);
    assert_eq!(lenient.decodes(), [1, 0, 2]);
    assert_eq!(lenient.table().validate(), Ok(()));
    assert_eq!(
        (lenient.table().of(&1), lenient.table().of(&2)),
        (&[2][..], &[1][..])
    );
    let partners = |prefill: usize| -> Vec<usize> {
        let pairs = |decode: &usize| lenient.pairs(prefill, *decode);
        (0..3).filter(pairs).collect()
    };
    assert_eq!([partners(0), partners(1), partners(2)], [[2], [0], [2]]);

    let strict = ask(Pairing::Strict);
    assert_eq!(
        (strict.prefills(), strict.decodes()),
        (&[0; 3][..], &[0; 3][..])
    );
    let off = ask(Pairing::Off);
    assert_eq!((off.prefills(), off.decodes()), (&[1; 3][..], &[1; 3][..]));
    let asked = [
        (Pairing::Lenient, lenient),
        (Pairing::Strict, strict),
        (Pairing::Off, off),
    ];
    for (mode, set) in asked {
        assert!(ptr::eq(ask(mode), set), "{mode:?}: derived once");
    }
    assert_eq!(replica.objects.unstated(), unstated_before, "no cut on ask");
}

#[test]
fn a_pairs_classes_read_each_rows_wires_and_engine_kind() {
    let replica = Replica::new();
    let sides = [
        (PREFILL, Role::Prefill, WireModes::HTTP, "one"),
        (PREFILL_1, Role::Prefill, WireModes::GRPC, "one"),
        (PREFILL_2, Role::Prefill, WireModes::GRPC, "another"),
        (DECODE, Role::Decode, WireModes::GRPC, "one"),
    ];
    for (url, role, wire_modes, kind) in sides {
        let facts = WorkerFacts {
            wire_modes,
            engine_kind: kind.to_string(),
            ..pair_side(url, role, "a")
        };
        state(&replica, facts);
    }
    let generation = replica.generation();
    let classes = replica.objects.pair_classes(&generation, Pairing::Lenient);
    assert_eq!(
        (classes.prefills(), classes.decodes()),
        (&[0, 1, 0][..], &[1][..])
    );
}

#[test]
fn two_spellings_of_one_runtime_are_one_name_to_a_pairs_classes() {
    use smg_worker::worker::RuntimeType;

    let name = RuntimeType::Generic.as_str();
    let spelled = [
        (name.to_uppercase(), name.to_string()),
        (name.to_string(), name.to_uppercase()),
        ("TensorRT-LLM".to_string(), "trtllm".to_string()),
    ];
    for (prefill, decode) in spelled {
        let replica = Replica::new();
        let sides = [
            (PREFILL, Role::Prefill, &prefill),
            (DECODE, Role::Decode, &decode),
        ];
        for (url, role, kind) in sides {
            let facts = WorkerFacts {
                wire_modes: WireModes::GRPC,
                engine_kind: kind.clone(),
                ..pair_side(url, role, "a")
            };
            state(&replica, facts);
        }
        let generation = replica.generation();
        for mode in [Pairing::Off, Pairing::Lenient, Pairing::Strict] {
            let classes = replica.objects.pair_classes(&generation, mode);
            assert_eq!(
                (classes.prefills(), classes.decodes()),
                (&[1][..], &[1][..]),
                "{prefill} and {decode} under {mode:?}"
            );
        }
    }
}

#[test]
fn the_word_for_no_runtime_is_no_name_to_a_pairs_classes() {
    use smg_worker::worker::RuntimeType;

    let none = RuntimeType::default().as_str();
    let upper = none.to_uppercase();
    let mixed = no_runtime_in_title_case();
    let ask = |replica: &Replica, mode: Pairing| {
        let generation = replica.generation();
        let classes = replica.objects.pair_classes(&generation, mode);
        (classes.prefills().to_vec(), classes.decodes().to_vec())
    };

    let agreed = |url: &str, role: Role, kind: &str| {
        let descriptor = PairingDescriptor {
            protocol: Some("p".to_string()),
            ..PairingDescriptor::default()
        };
        WorkerFacts {
            wire_modes: WireModes::HTTP,
            engine_kind: kind.to_string(),
            pairing: Some(Arc::new(descriptor)),
            ..pair_side(url, role, "a")
        }
    };
    for word in [none, upper.as_str(), mixed.as_str()] {
        let alike = Replica::new();
        state(&alike, agreed(PREFILL, Role::Prefill, word));
        state(&alike, agreed(DECODE, Role::Decode, word));
        assert_eq!(ask(&alike, Pairing::Strict), (vec![0], vec![0]), "{word}");
        assert_eq!(ask(&alike, Pairing::Lenient), (vec![1], vec![1]), "{word}");
    }
    let apart = Replica::new();
    state(&apart, agreed(PREFILL, Role::Prefill, none));
    state(&apart, agreed(DECODE, Role::Decode, &mixed));
    assert_eq!(ask(&apart, Pairing::Strict), (vec![0], vec![0]));
    assert_eq!(ask(&apart, Pairing::Lenient), (vec![1], vec![1]));

    let sided = |url: &str, role: Role, kind: &str| WorkerFacts {
        wire_modes: WireModes::GRPC,
        engine_kind: kind.to_string(),
        ..pair_side(url, role, "a")
    };
    let named = Replica::new();
    state(&named, sided(PREFILL, Role::Prefill, none));
    let known = RuntimeType::Generic.as_str();
    state(&named, sided(DECODE, Role::Decode, known));
    assert_eq!(ask(&named, Pairing::Lenient), (vec![1], vec![1]));
    assert_eq!(ask(&named, Pairing::Off), (vec![1], vec![1]));
    assert_eq!(ask(&named, Pairing::Strict), (vec![0], vec![0]));
}

#[test]
fn a_name_the_worker_crate_does_not_know_is_compared_as_the_row_wrote_it() {
    let replica = Replica::new();
    let sides = [
        (PREFILL, Role::Prefill, "one"),
        (PREFILL_1, Role::Prefill, "ONE"),
        (DECODE, Role::Decode, "one"),
    ];
    for (url, role, kind) in sides {
        let facts = WorkerFacts {
            wire_modes: WireModes::GRPC,
            engine_kind: kind.to_string(),
            ..pair_side(url, role, "a")
        };
        state(&replica, facts);
    }
    let generation = replica.generation();
    for mode in [Pairing::Off, Pairing::Lenient, Pairing::Strict] {
        let classes = replica.objects.pair_classes(&generation, mode);
        assert_eq!(
            (classes.prefills(), classes.decodes()),
            (&[1, 0][..], &[1][..]),
            "{mode:?}"
        );
    }
}

#[test]
fn a_row_that_states_no_descriptor_pairs_by_its_labels() {
    let replica = Replica::new();
    let labelled = |transport: &str| -> WorkerFacts {
        let label = "disaggregation_transfer_backend".to_string();
        WorkerFacts {
            engine_kind: "sglang".to_string(),
            labels: [(label, transport.to_string())].into(),
            ..WorkerFacts::default()
        }
    };
    let silent = |url: &str, role: Role, transport: &str| WorkerFacts {
        pairing: None,
        ..WorkerFacts {
            engine_kind: labelled(transport).engine_kind,
            labels: labelled(transport).labels,
            ..pair_side(url, role, "stated")
        }
    };
    state(&replica, silent(PREFILL, Role::Prefill, "nixl"));
    state(&replica, silent(PREFILL_1, Role::Prefill, "mooncake"));
    state(&replica, silent(DECODE, Role::Decode, "mooncake"));
    let stated = WorkerFacts {
        engine_kind: labelled("mooncake").engine_kind,
        labels: labelled("mooncake").labels,
        ..pair_side(DECODE_1, Role::Decode, "nixl")
    };
    state(&replica, stated);
    let generation = replica.generation();
    let lenient = replica.objects.pair_classes(&generation, Pairing::Lenient);
    let partners = |prefill: usize| -> Vec<usize> {
        let pairs = |decode: &usize| lenient.pairs(prefill, *decode);
        (0..2).filter(pairs).collect()
    };
    assert_eq!([partners(0), partners(1)], [[1], [0]]);
    let strict = replica.objects.pair_classes(&generation, Pairing::Strict);
    assert!(
        strict.pairs(1, 0),
        "two rows whose labels report one transport"
    );
    assert!(!strict.pairs(0, 0), "two transports that differ");

    state(&replica, silent(PREFILL, Role::Prefill, "mooncake"));
    let relabelled = replica.generation();
    let moved = replica.objects.pair_classes(&relabelled, Pairing::Lenient);
    let now = |prefill: usize| -> Vec<usize> {
        let pairs = |decode: &usize| moved.pairs(prefill, *decode);
        (0..2).filter(pairs).collect()
    };
    assert_eq!(now(0), now(1), "one transport, one partner");
    assert_eq!(now(0).len(), 1);
    assert_eq!([partners(0), partners(1)], [[1], [0]]);
}

const TRANSPORT: &str = "nixl";

fn stating(contract: Option<&str>) -> PairingDescriptor {
    PairingDescriptor {
        prepared_input: contract.map(str::to_string),
        transport: Some(TRANSPORT.to_string()),
        ..PairingDescriptor::default()
    }
}

fn labels_stating(transport: Option<&str>, contract: Option<&str>) -> BTreeMap<String, String> {
    let label = |name: &str, value: &str| (name.to_string(), value.to_string());
    let transport = transport.map(|name| label("disaggregation_transfer_backend", name));
    let contract = contract.map(|contract| label(PREPARED, contract));
    transport.into_iter().chain(contract).collect()
}

fn contract_labels(contract: Option<&str>) -> BTreeMap<String, String> {
    labels_stating(Some(TRANSPORT), contract)
}

fn contract_side(
    url: &str,
    role: Role,
    object: Option<&str>,
    stated: Option<PairingDescriptor>,
) -> WorkerFacts {
    WorkerFacts {
        engine_kind: "sglang".to_string(),
        labels: contract_labels(object),
        pairing: stated.map(Arc::new),
        ..pair_side(url, role, TRANSPORT)
    }
}

fn paired(replica: &Replica) -> [bool; 3] {
    let generation = replica.generation();
    let pair = |mode: Pairing| replica.objects.pair_classes(&generation, mode).pairs(0, 0);
    [Pairing::Off, Pairing::Lenient, Pairing::Strict].map(pair)
}

fn pair_in_each_mode(sides: [WorkerFacts; 2]) -> [bool; 3] {
    let on = |wire_modes: WireModes| {
        let replica = Replica::new();
        for side in &sides {
            let side = WorkerFacts {
                wire_modes,
                ..side.clone()
            };
            state(&replica, side);
        }
        paired(&replica)
    };
    let (http, grpc) = (on(WireModes::HTTP), on(WireModes::GRPC));
    assert_eq!(http, grpc, "one answer on both wires");
    http
}

#[test]
fn a_descriptor_that_states_no_contract_leaves_it_to_the_worker_object() {
    let stated = |url: &str, role: Role, contract: &str| {
        contract_side(url, role, Some(contract), Some(stating(None)))
    };
    let silent =
        |url: &str, role: Role, contract: &str| contract_side(url, role, Some(contract), None);
    let one = [
        stated(PREFILL, Role::Prefill, "v1"),
        silent(DECODE, Role::Decode, "v1"),
    ];
    assert_eq!(pair_in_each_mode(one), [true; 3]);
    let other_side = [
        silent(PREFILL, Role::Prefill, "v1"),
        stated(DECODE, Role::Decode, "v1"),
    ];
    assert_eq!(pair_in_each_mode(other_side), [true; 3]);
    let another = [
        stated(PREFILL, Role::Prefill, "v1"),
        silent(DECODE, Role::Decode, "v2"),
    ];
    assert_eq!(pair_in_each_mode(another), [false; 3]);

    let same_case = [
        stated(PREFILL, Role::Prefill, "V1"),
        silent(DECODE, Role::Decode, "V1"),
    ];
    assert_eq!(pair_in_each_mode(same_case), [true; 3]);
    let another_case = [
        stated(PREFILL, Role::Prefill, "V1"),
        silent(DECODE, Role::Decode, "v1"),
    ];
    assert_eq!(pair_in_each_mode(another_case), [false; 3]);

    // And whole, past the twelve bytes a key prints of it: two contracts
    // that share those bytes are two contracts.
    let long = [
        stated(PREFILL, Role::Prefill, "abcdefghijkl-one"),
        silent(DECODE, Role::Decode, "abcdefghijkl-one"),
    ];
    assert_eq!(pair_in_each_mode(long), [true; 3]);
    let long_apart = [
        stated(PREFILL, Role::Prefill, "abcdefghijkl-one"),
        silent(DECODE, Role::Decode, "abcdefghijkl-two"),
    ];
    assert_eq!(pair_in_each_mode(long_apart), [false; 3]);

    let other_transport = PairingDescriptor {
        transport: Some("mooncake".to_string()),
        ..stating(None)
    };
    let kept = [
        contract_side(PREFILL, Role::Prefill, Some("v1"), Some(other_transport)),
        silent(DECODE, Role::Decode, "v1"),
    ];
    assert_eq!(pair_in_each_mode(kept), [true, false, false]);
}

#[test]
fn two_descriptors_that_state_no_contract_pair_by_their_workers_contracts() {
    let sides = |prefill: Option<&str>, decode: Option<&str>| {
        [
            contract_side(PREFILL, Role::Prefill, prefill, Some(stating(None))),
            contract_side(DECODE, Role::Decode, decode, Some(stating(None))),
        ]
    };
    let two = sides(Some("v1"), Some("v2"));
    assert_eq!(pair_in_each_mode(two), [false; 3]);
    assert_eq!(pair_in_each_mode(sides(Some("v1"), None)), [false; 3]);
    assert_eq!(pair_in_each_mode(sides(None, Some("v1"))), [false; 3]);
    let one = sides(Some("v1"), Some("v1"));
    assert_eq!(pair_in_each_mode(one), [true; 3]);
    assert_eq!(pair_in_each_mode(sides(None, None)), [true; 3]);
}

#[test]
fn the_worker_objects_contract_stands_over_the_descriptors() {
    let stated = || {
        let descriptor = Some(stating(Some("stated")));
        contract_side(PREFILL, Role::Prefill, Some("object"), descriptor)
    };
    let silent = |contract: &str| contract_side(DECODE, Role::Decode, Some(contract), None);
    let the_descriptors = [stated(), silent("stated")];
    assert_eq!(pair_in_each_mode(the_descriptors), [false; 3]);
    let the_objects = [stated(), silent("object")];
    assert_eq!(pair_in_each_mode(the_objects), [true; 3]);
}

#[test]
fn a_patched_label_moves_the_contract_a_stated_descriptor_keeps() {
    for wire_modes in [WireModes::HTTP, WireModes::GRPC] {
        let on_wire = |facts: WorkerFacts| WorkerFacts {
            wire_modes,
            ..facts
        };
        let replica = Replica::new();
        let laid = Some(stating(Some("v1")));
        let prefill = contract_side(PREFILL, Role::Prefill, Some("v1"), laid);
        state(&replica, on_wire(prefill));
        let decode = contract_side(DECODE, Role::Decode, Some("v2"), None);
        state(&replica, on_wire(decode));
        assert_eq!(paired(&replica), [false; 3], "two contracts");

        let relabel = |url: &str, contract: Option<&str>| {
            let row = replica.objects.read_row_under(url).expect("the row");
            let patch = WorkerPatch {
                labels: Some(contract_labels(contract)),
                ..WorkerPatch::default()
            };
            let patched = replica
                .objects
                .patch(&replica.store, row.id, patch, row.revision);
            assert!(patched.is_some(), "the store takes the patch");
            let kept = replica
                .objects
                .read_row_under(PREFILL)
                .expect("the prefill's row");
            let descriptor = kept.facts.pairing.as_deref().expect("its descriptor");
            assert_eq!(descriptor.prepared_input.as_deref(), Some("v1"));
        };
        relabel(PREFILL, Some("v2"));
        assert_eq!(paired(&replica), [true; 3], "one contract, the objects'");
        relabel(PREFILL, None);
        assert_eq!(paired(&replica), [false; 3], "none beside a contract");
        relabel(DECODE, None);
        assert_eq!(paired(&replica), [true; 3], "no contract on either side");
    }
}

#[test]
fn a_descriptors_contract_is_not_read_for_a_worker_object_that_states_none() {
    let stated = || {
        let descriptor = Some(stating(Some("stated")));
        contract_side(PREFILL, Role::Prefill, None, descriptor)
    };
    let silent = |contract: Option<&str>| contract_side(DECODE, Role::Decode, contract, None);
    assert_eq!(pair_in_each_mode([stated(), silent(None)]), [true; 3]);
    assert_eq!(
        pair_in_each_mode([stated(), silent(Some("stated"))]),
        [false; 3]
    );
    assert_eq!(
        pair_in_each_mode([stated(), silent(Some("another"))]),
        [false; 3]
    );

    let on = |url: &str, role: Role, transport: &str, contract: &str| {
        let descriptor = PairingDescriptor {
            transport: Some(transport.to_string()),
            ..stating(Some(contract))
        };
        WorkerFacts {
            labels: labels_stating(Some(transport), None),
            ..contract_side(url, role, None, Some(descriptor))
        }
    };
    let two = [
        on(PREFILL, Role::Prefill, "nixl", "one"),
        on(DECODE, Role::Decode, "mooncake", "two"),
    ];
    assert_eq!(pair_in_each_mode(two), [true, false, false]);
}

#[test]
fn a_worker_laid_with_its_contract_alone_pairs_by_the_transport_it_states_later() {
    for wire_modes in [WireModes::HTTP, WireModes::GRPC] {
        let replica = Replica::new();
        let prefill = WorkerFacts {
            wire_modes,
            labels: labels_stating(None, Some("c")),
            ..contract_side(PREFILL, Role::Prefill, None, None)
        };
        let id = state(&replica, prefill);
        let object = replica.objects.object(id).expect("the row's object");
        let registry = replica.objects.registry();
        let worker = registry.get(&object).expect("the worker object");
        assert_eq!(pairing_descriptor(worker.as_ref()), None);
        let decode = WorkerFacts {
            wire_modes,
            ..contract_side(DECODE, Role::Decode, Some("c"), None)
        };
        state(&replica, decode);
        assert_eq!(paired(&replica), [true, true, false]);

        let steps = [
            ("mooncake", "c", [true, false, false]),
            (TRANSPORT, "c", [true; 3]),
            (TRANSPORT, "d", [false; 3]),
        ];
        for (transport, contract, pairs) in steps {
            let row = replica
                .objects
                .read_row_under(PREFILL)
                .expect("the prefill's row");
            let patch = WorkerPatch {
                labels: Some(labels_stating(Some(transport), Some(contract))),
                ..WorkerPatch::default()
            };
            let patched = replica
                .objects
                .patch(&replica.store, row.id, patch, row.revision);
            assert!(patched.is_some(), "the store takes the patch");
            let kept = replica
                .objects
                .read_row_under(PREFILL)
                .expect("the prefill's row");
            assert_eq!(kept.facts.pairing, None, "no descriptor behind the patch");
            assert_eq!(paired(&replica), pairs, "{transport}, {contract}");
        }
    }
}

#[test]
fn a_blank_contract_on_a_descriptor_states_none_and_takes_the_worker_objects() {
    let blank = || {
        let descriptor = Some(stating(Some("  ")));
        contract_side(PREFILL, Role::Prefill, Some("v1"), descriptor)
    };
    let silent = |contract: &str| contract_side(DECODE, Role::Decode, Some(contract), None);
    assert_eq!(pair_in_each_mode([blank(), silent("v1")]), [true; 3]);
    assert_eq!(pair_in_each_mode([blank(), silent("v2")]), [false; 3]);
}

#[test]
fn a_lent_worker_whose_object_was_replaced_pairs_with_nobody() {
    let replica = Replica::new();
    let sides = [
        (PREFILL, Role::Prefill),
        (PREFILL_1, Role::Prefill),
        (DECODE, Role::Decode),
        (DECODE_1, Role::Decode),
    ];
    let rows = sides.map(|(url, role)| replica.write(url, role, false));
    let before = replica.generation();
    // The lists are cut ahead of the replacements.
    assert_eq!(replica.lent(&before, Role::Decode).len(), 2);
    let replaced = [
        (PREFILL, Role::Prefill, rows[0]),
        (DECODE, Role::Decode, rows[2]),
    ];
    for (url, role, row) in replaced {
        assert_eq!(replica.write(url, role, true), row, "the row's id stands");
    }

    let stale = replica.objects.pair_classes(&before, Pairing::Lenient);
    assert_eq!(
        (stale.prefills(), stale.decodes()),
        (&[0, 1][..], &[0, 1][..])
    );
    let pairs =
        [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(prefill, decode)| stale.pairs(prefill, decode));
    assert_eq!(pairs, [false, false, false, true]);
    let after = replica.generation();
    let fresh = replica.objects.pair_classes(&after, Pairing::Lenient);
    assert_eq!(
        (fresh.prefills(), fresh.decodes()),
        (&[1, 1][..], &[1, 1][..])
    );
}

#[test]
fn a_row_whose_pairing_facts_move_gets_a_new_object_and_a_new_generation() {
    let replica = Replica::new();
    state(&replica, pair_side(PREFILL, Role::Prefill, "a"));
    let decode = state(&replica, pair_side(DECODE, Role::Decode, "a"));
    let object = || {
        let id = replica.objects.object(decode).expect("the row's object");
        replica.objects.registry().get(&id).expect("it stands")
    };
    let (before, stood) = (replica.generation(), object());
    let paired = replica.objects.pair_classes(&before, Pairing::Lenient);
    assert_eq!((paired.prefills(), paired.decodes()), (&[1][..], &[1][..]));

    let moved = state(&replica, pair_side(DECODE, Role::Decode, "b"));
    assert_eq!(moved, decode, "the row's id stands");
    let after = replica.generation();
    assert!(!Arc::ptr_eq(&before, &after), "another generation");
    assert!(!Arc::ptr_eq(&stood, &object()), "another object");

    let again = replica.objects.pair_classes(&before, Pairing::Lenient);
    assert!(ptr::eq(again, paired), "one set a mode");
    let apart = replica.objects.pair_classes(&after, Pairing::Lenient);
    assert_eq!((apart.prefills(), apart.decodes()), (&[0][..], &[0][..]));
}

#[cfg(debug_assertions)]
fn derived_over(prefills: u64, decodes: u64) -> PairClasses {
    let side = |ids: std::ops::Range<u64>| -> Vec<Member<'static>> {
        let member = |id| Member::new(WorkerId(id), WireModes::default(), "", None);
        ids.map(member).collect()
    };
    let (prefills, decodes) = (side(0..prefills), side(prefills..prefills + decodes));
    PairClasses::derive(&prefills, &decodes, Pairing::Lenient)
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a member derived for every place given")]
fn a_place_given_with_no_member_derived_is_refused_in_a_debug_build() {
    let _ = derived_over(1, 1).by_place([true, true], [true]);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a place given for every member derived")]
fn a_member_derived_with_no_place_given_is_refused_in_a_debug_build() {
    let _ = derived_over(1, 2).by_place([true], [false, true]);
}

#[test]
fn the_lent_lists_and_the_holders_classes_pick_the_one_pair_of_one_fleet() {
    let replica = Replica::new();
    let sides = [
        (PREFILL, Role::Prefill, "a"),
        (PREFILL_1, Role::Prefill, "b"),
        (DECODE, Role::Decode, "c"),
        (DECODE_1, Role::Decode, "b"),
    ];
    let rows = sides.map(|(url, role, transport)| {
        let facts = WorkerFacts {
            max_running: Some(4_096),
            ..pair_side(url, role, transport)
        };
        let written = replica
            .objects
            .upsert(&replica.store, facts, Registrant::Control);
        let id = written.expect("the store takes the write").id();
        let row = replica.objects.read_row_under(url).expect("a row");
        replica
            .objects
            .connect_row(&replica.store, id, row.revision);
        id
    });
    let the_pair = Some((rows[1], rows[3]));
    let document = PolicySpec::pair_presets("least_load", "least_load").expect("the stock presets");
    let applied = || AppliedSpec::validate(&document).expect("the stock document");
    let mut request = Request {
        id: b"pair",
        facts: RequestFacts {
            model: MODEL,
            seed: 7,
            phase: Phase::Prefill,
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    };
    let picked = |decision: &Decision| -> Option<(WorkerId, WorkerId)> {
        let first = decision.pick()?.targets.iter().next()?;
        Some((first.id, first.pair?.decode_id))
    };

    let (spec, engine) = (applied(), InProcess::new(applied()));
    let generation = replica.generation();
    let lent = |role: Role| replica.objects.lent(&generation, role);
    let lists = PairLists {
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
    };
    assert!(OpenAdmission.has_capacity(0) && OpenAdmission.has_room(1));
    let now = Instant::now();
    let over_lists = lists.decide(&engine, None, now, &mut request, None);
    assert_eq!(picked(&over_lists), the_pair, "over the lists lent");
}
