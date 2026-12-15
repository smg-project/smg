//! The cases of the pairing rule and of the derivation of the pair classes.
//! Every name is an opaque token: the rule compares names for equality and
//! reads none.

use super::{
    key, mismatch, runtime_specific, wire_mismatch, Member, Mismatch, Numbering, PairClasses,
    PairingDescriptor, LAYOUT_FACTS,
};
use crate::{
    document::spec::Pairing,
    engine::{
        view::{WireModes, WorkerId},
        PartnerClasses,
    },
};

const MODES: [Pairing; 3] = [Pairing::Off, Pairing::Lenient, Pairing::Strict];
const COMPARING: [Pairing; 2] = [Pairing::Lenient, Pairing::Strict];

/// One worker as a case writes it: its runtime (empty when unknown), its
/// wires and what it reports.
#[derive(Clone, Debug, Default)]
struct Worker {
    runtime: &'static str,
    wires: WireModes,
    descriptor: PairingDescriptor,
}

/// A worker of `runtime` on the runtime-specific side that reports nothing.
fn worker(runtime: &'static str) -> Worker {
    Worker {
        runtime,
        wires: WireModes::GRPC,
        ..Worker::default()
    }
}

impl Worker {
    fn wires(mut self, wires: WireModes) -> Self {
        self.wires = wires;
        self
    }

    fn protocol(mut self, protocol: &str) -> Self {
        self.descriptor.protocol = Some(protocol.to_string());
        self
    }

    fn transport(mut self, transport: &str) -> Self {
        self.descriptor.transport = Some(transport.to_string());
        self
    }

    fn version(mut self, version: &str) -> Self {
        self.descriptor.version = Some(version.to_string());
        self
    }

    /// State the prepared-input contract `contract`.
    fn contract(mut self, contract: &str) -> Self {
        self.descriptor.prepared_input = Some(contract.to_string());
        self
    }

    /// Report the layout fact a key spells `short` as `value`.
    fn layout(mut self, short: &str, value: &str) -> Self {
        let at = LAYOUT_FACTS
            .iter()
            .position(|&(fact, _)| fact == short)
            .expect("a layout fact");
        self.descriptor.kv_layout[at] = Some(value.to_string());
        self
    }

    fn member(&self, id: u64) -> Member<'_> {
        Member::new(
            WorkerId(id),
            self.wires,
            self.runtime,
            Some(&self.descriptor),
        )
    }
}

/// What the rule says of `prefill` beside `decode` under `mode`.
fn verdict(prefill: &Worker, decode: &Worker, mode: Pairing) -> Option<Mismatch> {
    mismatch(&prefill.member(1), &decode.member(2), mode)
}

/// What the wire's fact and then the rule say of the two.
fn wire_verdict(prefill: &Worker, decode: &Worker, mode: Pairing) -> Option<Mismatch> {
    wire_mismatch(&prefill.member(1), &decode.member(2), mode)
}

/// The members of a pool, numbered from `first`.
fn pool(workers: &[Worker], first: u64) -> Vec<Member<'_>> {
    workers
        .iter()
        .zip(first..)
        .map(|(worker, id)| worker.member(id))
        .collect()
}

/// The classes of the two pools: the prefills numbered from 1, the decodes
/// from 101.
fn derived(prefills: &[Worker], decodes: &[Worker], mode: Pairing) -> PairClasses {
    PairClasses::derive(&pool(prefills, 1), &pool(decodes, 101), mode)
}

/// Each prefill's class, in the order given.
fn class_of(classes: &PairClasses) -> Vec<u32> {
    classes.prefills().iter().map(|&(_, class)| class).collect()
}

/// Each decode's class, in the order given.
fn decode_class_of(classes: &PairClasses) -> Vec<u32> {
    classes.decodes().iter().map(|&(_, class)| class).collect()
}

/// The table: the decode classes each prefill class lists, from class 1.
fn table_of(classes: &PairClasses) -> Vec<Vec<u32>> {
    let table = classes.table();
    (1..=classes.classes())
        .map(|class| table.of(&class).to_vec())
        .collect()
}

/// The classes as an engine over the two pools reads them, every worker
/// of both among the members derived.
fn by_place(classes: &PairClasses) -> PartnerClasses {
    let every = |side: &[(WorkerId, u32)]| vec![true; side.len()];
    let (prefills, decodes) = (every(classes.prefills()), every(classes.decodes()));
    classes.clone().by_place(prefills, decodes)
}

/// The first partners: the decode classes each prefill class is paired
/// with first, from class 1.
fn first_of(classes: &PairClasses) -> Vec<Vec<u32>> {
    let read = by_place(classes);
    (1..=classes.classes())
        .map(|class| read.first().of(class).to_vec())
        .collect()
}

#[test]
fn off_compares_nothing_of_the_handoff() {
    let prefill = worker("rt-a")
        .protocol("x")
        .transport("tx-a")
        .layout("page", "16")
        .version("1");
    let decode = worker("rt-b")
        .protocol("y")
        .transport("tx-b")
        .layout("page", "32")
        .version("2");
    assert_eq!(verdict(&prefill, &decode, Pairing::Off), None);
    // The same two differ on the first thing a comparing mode reads.
    for mode in COMPARING {
        assert_eq!(verdict(&prefill, &decode, mode), Some(Mismatch::Runtime));
    }
}

#[test]
fn a_prepared_input_contract_pairs_with_its_own_alone_in_every_mode() {
    let stated = |contract: &str| worker("rt-a").transport("tx-a").contract(contract);
    let none = worker("rt-a").transport("tx-a");
    let refused = [
        (stated("c-a"), stated("c-b")),
        (stated("c-a"), none.clone()),
        (none.clone(), stated("c-a")),
    ];
    for mode in MODES {
        assert_eq!(verdict(&stated("c-a"), &stated("c-a"), mode), None);
        assert_eq!(verdict(&none, &none, mode), None);
        for (prefill, decode) in &refused {
            let said = verdict(prefill, decode, mode);
            assert_eq!(said, Some(Mismatch::PreparedInput), "{mode:?}");
        }
    }
}

#[test]
fn a_prepared_input_contract_is_judged_ahead_of_what_a_mode_judges() {
    // Two contracts refuse a pair that equal protocols would settle, and
    // one whose runtimes differ is refused on the contracts first.
    let prefill = worker("rt-a").protocol("x").contract("c-a");
    let decode = worker("rt-b").protocol("x").contract("c-b");
    for mode in MODES {
        let said = verdict(&prefill, &decode, mode);
        assert_eq!(said, Some(Mismatch::PreparedInput), "{mode:?}");
    }
    // Equal contracts settle nothing else: the mode judges the handoff.
    let prefill = worker("rt-a").transport("tx-a").contract("c-a");
    let decode = worker("rt-a").transport("tx-b").contract("c-a");
    for mode in COMPARING {
        assert_eq!(verdict(&prefill, &decode, mode), Some(Mismatch::Transport));
    }
    assert_eq!(verdict(&prefill, &decode, Pairing::Off), None);
}

#[test]
fn the_wire_fact_is_judged_ahead_of_a_prepared_input_contract() {
    let prefill = worker("rt-a").contract("c-a");
    let decode = worker("rt-b").contract("c-b");
    let plain = |worker: &Worker| worker.clone().wires(WireModes::HTTP);
    for mode in MODES {
        let said = wire_verdict(&prefill, &decode, mode);
        assert_eq!(said, Some(Mismatch::Runtime), "{mode:?}");
        // The plain side has no such fact: the contracts are judged first.
        let said = wire_verdict(&plain(&prefill), &plain(&decode), mode);
        assert_eq!(said, Some(Mismatch::PreparedInput), "{mode:?}");
    }
}

#[test]
fn a_blank_contract_states_none_and_pairs_with_none() {
    // The door normalizes what a worker states: a blank contract is none.
    let mut blank = worker("rt-a").contract("  ");
    assert!(!blank.descriptor.is_normalized());
    blank.descriptor.normalize();
    assert_eq!(blank.descriptor.prepared_input, None);
    let none = worker("rt-a");
    for mode in [Pairing::Off, Pairing::Lenient] {
        assert_eq!(verdict(&blank, &none, mode), None);
        assert_eq!(verdict(&none, &blank, mode), None);
    }
    // A contract between blanks is the contract.
    let mut padded = worker("rt-a").contract(" c-a ");
    assert!(!padded.descriptor.is_normalized());
    padded.descriptor.normalize();
    let stated = worker("rt-a").contract("c-a");
    assert_eq!(verdict(&padded, &stated, Pairing::Off), None);
}

#[test]
fn prepared_input_contracts_class_the_workers_apart_in_every_mode() {
    let of = |contract: Option<&str>| {
        let reports = worker("rt-a").transport("tx-a");
        match contract {
            Some(contract) => reports.contract(contract),
            None => reports,
        }
    };
    let prefills = [of(Some("c-a")), of(None), of(Some("c-b")), of(Some("c-a"))];
    let decodes = [
        of(None),
        of(Some("c-a")),
        of(Some("c-b")),
        of(Some("c-a")),
        of(None),
    ];
    for mode in MODES {
        let classes = derived(&prefills, &decodes, mode);
        assert_eq!(class_of(&classes), [1, 2, 3, 1], "{mode:?}");
        assert_eq!(decode_class_of(&classes), [1, 2, 3, 2, 1], "{mode:?}");
        // Each prefill class lists the decodes that state what it states
        // and no other: its own contract, or none.
        assert_eq!(table_of(&classes), [vec![2], vec![1], vec![3]], "{mode:?}");
    }
}

#[test]
fn a_known_difference_in_a_hard_fact_refuses_the_pair_in_both_comparing_modes() {
    let on = || worker("rt-a").transport("tx-a");
    let cases = [
        (worker("rt-a"), worker("rt-b"), Mismatch::Runtime),
        (on(), worker("rt-a").transport("tx-b"), Mismatch::Transport),
        (
            on().layout("dtype", "a"),
            on().layout("dtype", "b"),
            Mismatch::KvLayout("kv_cache_dtype"),
        ),
        (
            on().layout("page", "16"),
            on().layout("page", "32"),
            Mismatch::KvLayout("page_size"),
        ),
        (
            on().layout("attn", "a"),
            on().layout("attn", "b"),
            Mismatch::KvLayout("attention_backend"),
        ),
        (
            on().layout("model", "a"),
            on().layout("model", "b"),
            Mismatch::KvLayout("model_dtype"),
        ),
    ];
    for (prefill, decode, expected) in &cases {
        for mode in COMPARING {
            assert_eq!(
                verdict(prefill, decode, mode),
                Some(*expected),
                "{mode:?}: {prefill:?} beside {decode:?}"
            );
        }
    }
}

#[test]
fn a_fact_one_side_does_not_report_pairs_leniently_and_is_refused_strictly() {
    let known = || worker("rt-a").transport("tx-a").layout("page", "16");
    let cases = [
        (
            Worker {
                runtime: "",
                ..known()
            },
            "runtime",
        ),
        (worker("rt-a").layout("page", "16"), "transport"),
        (worker("rt-a").transport("tx-a"), "page_size"),
        (known().protocol("x"), "pairing_protocol"),
    ];
    for (other, component) in &cases {
        // Either side may be the one that differs in what it reports.
        for (prefill, decode) in [(&known(), other), (other, &known())] {
            assert_eq!(
                verdict(prefill, decode, Pairing::Lenient),
                None,
                "{component}"
            );
            assert_eq!(
                verdict(prefill, decode, Pairing::Strict),
                Some(Mismatch::Unknown(component))
            );
        }
    }
}

#[test]
fn what_neither_side_reports_is_unknown_for_a_runtime_or_a_transport_and_no_fact_for_a_layout() {
    // Neither names a runtime: it exists and is unknown.
    let nameless = worker("").transport("tx-a");
    assert_eq!(verdict(&nameless, &nameless, Pairing::Lenient), None);
    assert_eq!(
        verdict(&nameless, &nameless, Pairing::Strict),
        Some(Mismatch::Unknown("runtime"))
    );
    // Neither names a transport: the same.
    let silent = worker("rt-a");
    assert_eq!(verdict(&silent, &silent, Pairing::Lenient), None);
    assert_eq!(
        verdict(&silent, &silent, Pairing::Strict),
        Some(Mismatch::Unknown("transport"))
    );
    // Neither reports a layout fact: nothing to compare, and strict pairs.
    let bare = worker("rt-a").transport("tx-a");
    assert_eq!(verdict(&bare, &bare, Pairing::Strict), None);
}

#[test]
fn two_set_protocols_are_compared_whole_and_settle_the_pair() {
    let prefill = worker("rt-a")
        .protocol("x")
        .transport("tx-a")
        .layout("page", "16")
        .version("1");
    // The same protocol over facts that differ: the operator's word pairs.
    let same = worker("rt-a")
        .protocol("x")
        .transport("tx-b")
        .layout("page", "32")
        .version("2");
    // Another protocol over facts that agree: the operator's word refuses.
    let other = Worker {
        descriptor: PairingDescriptor {
            protocol: Some("y".to_string()),
            ..prefill.descriptor.clone()
        },
        ..prefill.clone()
    };
    for mode in COMPARING {
        assert_eq!(verdict(&prefill, &same, mode), None, "{mode:?}");
        assert_eq!(
            verdict(&prefill, &other, mode),
            Some(Mismatch::Explicit),
            "{mode:?}"
        );
    }
    // The runtime is read before the protocols.
    let elsewhere = Worker {
        runtime: "rt-b",
        ..same.clone()
    };
    assert_eq!(
        verdict(&prefill, &elsewhere, Pairing::Lenient),
        Some(Mismatch::Runtime)
    );
    // A protocol on one side alone: lenient falls through to the facts.
    let unset = worker("rt-a").transport("tx-b");
    assert_eq!(
        verdict(&prefill, &unset, Pairing::Lenient),
        Some(Mismatch::Transport)
    );
    assert_eq!(
        verdict(
            &prefill,
            &worker("rt-a").transport("tx-a"),
            Pairing::Lenient
        ),
        None
    );
}

#[test]
fn the_version_counts_under_strict_alone_and_only_when_both_sides_report_one() {
    let at = |version: &str| worker("rt-a").transport("tx-a").version(version);
    assert_eq!(verdict(&at("1"), &at("2"), Pairing::Lenient), None);
    assert_eq!(
        verdict(&at("1"), &at("2"), Pairing::Strict),
        Some(Mismatch::Version)
    );
    assert_eq!(verdict(&at("1"), &at("1"), Pairing::Strict), None);
    // A worker that reports none: a version is no fact every worker carries.
    let silent = worker("rt-a").transport("tx-a");
    assert_eq!(verdict(&at("1"), &silent, Pairing::Strict), None);
    assert_eq!(verdict(&silent, &at("1"), Pairing::Strict), None);
    // Every hard fact is read before it.
    assert_eq!(
        verdict(
            &at("1").layout("model", "a"),
            &at("2").layout("model", "b"),
            Pairing::Strict
        ),
        Some(Mismatch::KvLayout("model_dtype"))
    );
}

#[test]
fn a_mismatch_reads_as_the_component_it_names() {
    let read = |mismatch: Mismatch| mismatch.to_string();
    assert_eq!(read(Mismatch::Runtime), "runtime");
    assert_eq!(read(Mismatch::Explicit), "pairing_protocol");
    assert_eq!(read(Mismatch::Transport), "transport");
    assert_eq!(read(Mismatch::Version), "version");
    assert_eq!(read(Mismatch::KvLayout("page_size")), "page_size");
    assert_eq!(read(Mismatch::PreparedInput), "prepared_input");
    assert_eq!(read(Mismatch::Unknown("transport")), "unknown transport");
    assert_eq!(read(Mismatch::Unknown("runtime")), "unknown runtime");
}

#[test]
fn a_key_names_the_group_a_worker_pairs_in() {
    let named = worker("rt-a")
        .transport("tx-a")
        .layout("page", "16")
        .layout("dtype", "f16")
        .version("9");
    // The layout facts in their own order, and no version.
    assert_eq!(key(&named.member(1)), "rt-a/tx-a/dtype=f16,page=16");
    assert_eq!(
        key(&worker("rt-a").transport("tx-a").member(1)),
        "rt-a/tx-a/?"
    );
    assert_eq!(key(&worker("").member(1)), "unspecified/?/?");
    // A row with no descriptor reports nothing.
    let bare = Member::new(WorkerId(1), WireModes::GRPC, "rt-a", None);
    assert_eq!(key(&bare), "rt-a/?/?");
    assert_eq!(mismatch(&bare, &named.member(2), Pairing::Lenient), None);
    // An operator's protocol is the whole name of the group: the key of a
    // worker that states no prepared-input contract.
    assert_eq!(key(&named.protocol("x").member(1)), "x");
}

#[test]
fn a_key_names_a_prepared_input_contract_by_its_first_twelve_bytes() {
    let stated = worker("rt-a")
        .transport("tx-a")
        .contract("abcdefghijkl-one");
    assert_eq!(key(&stated.member(1)), "rt-a/tx-a/?+prepared=abcdefghijkl");
    // Behind an operator's protocol too, and whole where it is shorter.
    let under_protocol = stated.clone().protocol("x");
    assert_eq!(key(&under_protocol.member(1)), "x+prepared=abcdefghijkl");
    let short = worker("rt-a").contract("c-a");
    assert_eq!(key(&short.member(1)), "rt-a/?/?+prepared=c-a");
    // One byte and seven characters of two bytes: the twelfth byte ends no
    // character, and the cut stands at the eleventh.
    let wide = worker("rt-a").contract("a\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}");
    let cut = "rt-a/?/?+prepared=a\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}";
    assert_eq!(key(&wide.member(1)), cut);
    // Two contracts that share twelve bytes print alike and do not pair.
    let other = worker("rt-a")
        .transport("tx-a")
        .contract("abcdefghijkl-two");
    assert_eq!(key(&other.member(2)), key(&stated.member(1)));
    let said = verdict(&stated, &other, Pairing::Off);
    assert_eq!(said, Some(Mismatch::PreparedInput));
}

#[test]
fn a_normalized_descriptor_holds_no_blank_value() {
    let written = PairingDescriptor {
        protocol: Some(String::new()),
        prepared_input: Some(" c ".to_string()),
        transport: Some(" a ".to_string()),
        version: Some(" ".to_string()),
        kv_layout: [
            Some("16".to_string()),
            Some("\t".to_string()),
            None,
            Some(" f ".to_string()),
        ],
    };
    assert!(!written.is_normalized());
    let mut read = written;
    read.normalize();
    assert_eq!(
        read,
        PairingDescriptor {
            protocol: None,
            prepared_input: Some("c".to_string()),
            transport: Some("a".to_string()),
            version: None,
            kv_layout: [Some("16".to_string()), None, None, Some("f".to_string())],
        }
    );
    assert!(read.is_normalized());
    // A descriptor that holds no blank stays as it is.
    let mut again = read.clone();
    again.normalize();
    assert_eq!(again, read);
    assert!(PairingDescriptor::default().is_normalized());
}

/// A worker of a descriptor that names `transport` as it is written, with
/// no door before the rule.
#[cfg(debug_assertions)]
fn as_written(transport: &str) -> PairingDescriptor {
    PairingDescriptor {
        transport: Some(transport.to_string()),
        ..PairingDescriptor::default()
    }
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "a descriptor reaches the rule normalized")]
fn a_blank_value_stops_the_rule_in_a_debug_build() {
    let _member = Member::new(WorkerId(1), WireModes::GRPC, "", Some(&as_written("")));
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "a descriptor reaches the rule normalized")]
fn a_padded_value_stops_the_rule_in_a_debug_build() {
    let _member = Member::new(WorkerId(1), WireModes::GRPC, "", Some(&as_written(" a ")));
}

#[test]
fn only_http_alone_is_the_plain_side_of_the_wire_fact() {
    assert!(!runtime_specific(WireModes::HTTP));
    let (http, grpc, zmq) = (WireModes::HTTP, WireModes::GRPC, WireModes::ZMQ);
    for wires in [
        WireModes::NONE,
        grpc,
        zmq,
        http.union(grpc),
        http.union(zmq),
        grpc.union(zmq),
        http.union(grpc).union(zmq),
    ] {
        assert!(runtime_specific(wires), "{wires:?}");
    }
}

#[test]
fn a_worker_on_http_and_one_wire_more_never_pairs_with_an_http_only_one() {
    let on = |wires: WireModes| worker("rt-a").transport("tx-a").wires(wires);
    let both = WireModes::HTTP.union(WireModes::GRPC);
    let decodes = [on(WireModes::HTTP), on(both), on(WireModes::GRPC)];
    for mode in MODES {
        // The set of two is on the runtime-specific side, whichever role.
        let classes = derived(&[on(both)], &decodes, mode);
        assert_eq!(classes.list(1), [1, 2], "{mode:?}");
        let classes = derived(&[on(WireModes::HTTP)], &decodes, mode);
        assert_eq!(classes.list(1), [0], "{mode:?}");
    }
}

#[test]
fn two_known_runtimes_never_pair_on_the_runtime_specific_side_whatever_the_mode() {
    let (one, other, unknown) = (worker("rt-a"), worker("rt-b"), worker(""));
    for mode in MODES {
        assert_eq!(
            wire_verdict(&one, &other, mode),
            Some(Mismatch::Runtime),
            "{mode:?}"
        );
    }
    // An unknown runtime is not a different one: it pairs as the mode says.
    assert_eq!(wire_verdict(&one, &unknown, Pairing::Off), None);
    assert_eq!(wire_verdict(&unknown, &other, Pairing::Lenient), None);
    assert_eq!(
        wire_verdict(&one, &unknown, Pairing::Strict),
        Some(Mismatch::Unknown("runtime"))
    );
    // The plain side has no such fact: off pairs two runtimes there, and a
    // comparing mode refuses them by its own rule.
    let (one, other) = (one.wires(WireModes::HTTP), other.wires(WireModes::HTTP));
    assert_eq!(wire_verdict(&one, &other, Pairing::Off), None);
    assert_eq!(
        wire_verdict(&one, &other, Pairing::Lenient),
        Some(Mismatch::Runtime)
    );
}

#[test]
fn prefills_of_one_offer_share_a_class_and_a_class_is_numbered_as_its_first_prefill_comes() {
    let (a, b) = (
        worker("rt-a").transport("tx-a"),
        worker("rt-b").transport("tx-a"),
    );
    let prefills = [b.clone(), a.clone(), b.clone(), a.clone()];
    let decodes = [a.clone(), b, a];
    let classes = derived(&prefills, &decodes, Pairing::Lenient);
    assert_eq!(class_of(&classes), [1, 2, 1, 2]);
    assert_eq!(classes.classes(), 2);
    assert_eq!(classes.list(1), [1]);
    assert_eq!(classes.list(2), [0, 2]);
    // The decodes are numbered by themselves, as their first comes: the
    // first prefill class pairs with the second decode class, and the table
    // says so.
    assert_eq!(
        classes.decodes(),
        [(WorkerId(101), 1), (WorkerId(102), 2), (WorkerId(103), 1)]
    );
    assert_eq!(table_of(&classes), [[2], [1]]);
    assert_eq!(
        classes
            .prefills()
            .iter()
            .map(|&(id, _)| id)
            .collect::<Vec<_>>(),
        [WorkerId(1), WorkerId(2), WorkerId(3), WorkerId(4)]
    );
    // One list a prefill would hold six pairs; two lists are held.
    assert_eq!(classes.pairs(), 6);
    // Class 0 and a class past the last hold nobody.
    assert!(classes.list(0).is_empty() && classes.list(3).is_empty());
}

#[test]
fn two_descriptors_with_one_partner_list_are_one_class() {
    // Two versions of a prefill: lenient compares no version, so each lists
    // every decode and the two are one class.
    let at = |version: &str| worker("rt-a").transport("tx-a").version(version);
    let prefills = [at("1"), at("2")];
    let decodes = [at("1"), at("2"), at("1")];
    let lenient = derived(&prefills, &decodes, Pairing::Lenient);
    assert_eq!(class_of(&lenient), [1, 1]);
    assert_eq!(lenient.classes(), 1);
    assert_eq!(lenient.list(1), [0, 1, 2]);
    // The decodes of two versions pair with the same prefills: one class,
    // and the table is one entry.
    assert_eq!(decode_class_of(&lenient), [1, 1, 1]);
    assert_eq!(table_of(&lenient), [[1]]);
    // Strict compares the version: two lists, so two classes a side.
    let strict = derived(&prefills, &decodes, Pairing::Strict);
    assert_eq!(class_of(&strict), [1, 2]);
    assert_eq!(strict.list(1), [0, 2]);
    assert_eq!(strict.list(2), [1]);
    assert_eq!(decode_class_of(&strict), [1, 2, 1]);
    assert_eq!(table_of(&strict), [[1], [2]]);
}

#[test]
fn a_decode_that_names_no_transport_is_one_class_each_transports_class_lists_leniently() {
    let on = |transport: &str| worker("rt-a").transport(transport);
    let prefills = [on("tx-a"), on("tx-b")];
    let decodes = [on("tx-a"), worker("rt-a"), on("tx-b")];
    let lenient = derived(&prefills, &decodes, Pairing::Lenient);
    assert_eq!(class_of(&lenient), [1, 2]);
    assert_eq!(lenient.list(1), [0, 1]);
    assert_eq!(lenient.list(2), [1, 2]);
    assert_eq!(lenient.pairs(), 4);
    // The silent decode is one worker of one class, listed twice.
    assert_eq!(decode_class_of(&lenient), [1, 2, 3]);
    assert_eq!(table_of(&lenient), [[1, 2], [2, 3]]);
    // Strict refuses the silent decode: class 0, and no list names it.
    let strict = derived(&prefills, &decodes, Pairing::Strict);
    assert_eq!(strict.list(1), [0]);
    assert_eq!(strict.list(2), [2]);
    assert_eq!(decode_class_of(&strict), [1, 0, 2]);
    assert_eq!(table_of(&strict), [[1], [2]]);
}

#[test]
fn decodes_that_pair_with_the_same_prefills_share_a_class_whatever_else_tells_them_apart() {
    let on = |transport: &str| worker("rt-a").transport(transport);
    let prefills = [on("tx-a"), on("tx-b")];
    // Two versions of the first transport, the second transport, and two
    // silent decodes of which one reports a layout fact no prefill does.
    let decodes = [
        on("tx-a").version("1"),
        on("tx-a").version("2"),
        on("tx-b"),
        worker("rt-a"),
        worker("rt-a").layout("page", "16"),
    ];
    let classes = derived(&prefills, &decodes, Pairing::Lenient);
    assert_eq!(decode_class_of(&classes), [1, 1, 2, 3, 3]);
    // Seven pairs are held as four entries: the table grows with the
    // classes that differ, never with the workers.
    assert_eq!(classes.pairs(), 7);
    assert_eq!(table_of(&classes), [[1, 3], [2, 3]]);
}

#[test]
fn a_worker_nobody_pairs_with_is_class_zero_and_takes_no_number() {
    let on = |transport: &str| worker("rt-a").transport(transport);
    let prefills = [on("tx-x"), on("tx-a"), on("tx-x"), on("tx-b")];
    let decodes = [on("tx-y"), on("tx-b"), on("tx-a")];
    let classes = derived(&prefills, &decodes, Pairing::Lenient);
    assert_eq!(class_of(&classes), [0, 1, 0, 2]);
    assert_eq!(classes.classes(), 2);
    assert_eq!(classes.list(1), [2]);
    assert_eq!(classes.list(2), [1]);
    assert_eq!(decode_class_of(&classes), [0, 1, 2]);
    assert_eq!(table_of(&classes), [[2], [1]]);
}

#[test]
fn off_is_one_class_on_the_plain_side_and_one_a_known_runtime_on_the_other() {
    // The plain side: off sorts nothing of the handoff, and no worker here
    // states a prepared-input contract. Every prefill lists every decode.
    let plain = |runtime: &'static str, transport: &str| {
        worker(runtime).transport(transport).wires(WireModes::HTTP)
    };
    let prefills = [
        plain("rt-a", "tx-a"),
        plain("rt-b", "tx-b"),
        plain("", "tx-c"),
    ];
    let decodes = [
        plain("rt-b", "tx-a"),
        plain("", "tx-b"),
        plain("rt-a", "tx-c"),
    ];
    let off = derived(&prefills, &decodes, Pairing::Off);
    assert_eq!(class_of(&off), [1, 1, 1]);
    assert_eq!(off.list(1), [0, 1, 2]);
    assert_eq!(decode_class_of(&off), [1, 1, 1]);
    assert_eq!(table_of(&off), [[1]]);
    // No request is built for a runtime there: no pair goes behind, and
    // no first partner is kept.
    assert_eq!(first_of(&off), [[0u32; 0]]);

    // The runtime-specific side: the wire's fact stands under off. A class
    // per known runtime, each with the decodes of unknown runtime, and a
    // prefill of unknown runtime lists every decode.
    let on = |runtime: &'static str, transport: &str| worker(runtime).transport(transport);
    let prefills = [
        on("rt-a", "tx-a"),
        on("rt-b", "tx-b"),
        on("", "tx-c"),
        on("rt-a", "tx-d"),
    ];
    let decodes = [on("rt-b", "tx-a"), on("", "tx-b"), on("rt-a", "tx-c")];
    let off = derived(&prefills, &decodes, Pairing::Off);
    assert_eq!(class_of(&off), [1, 2, 3, 1]);
    assert_eq!(off.list(1), [1, 2]);
    assert_eq!(off.list(2), [0, 1]);
    assert_eq!(off.list(3), [0, 1, 2]);
    assert_eq!(decode_class_of(&off), [1, 2, 3]);
    assert_eq!(table_of(&off), [vec![2, 3], vec![1, 2], vec![1, 2, 3]]);
    // A class of a known runtime pairs first with the decode of that
    // runtime, and the prefill of unknown runtime with none: each of its
    // pairs goes behind.
    assert_eq!(first_of(&off), [vec![3], vec![1], vec![]]);
}

#[test]
fn a_pair_of_one_known_runtime_goes_first_on_the_runtime_specific_side() {
    // A prefill of a known runtime beside a decode of that runtime and two
    // of none: all three pair where the mode refuses no unknown runtime,
    // and the one of its runtime goes first. The three decodes pair with
    // the same prefills, and the first partner stands apart all the same:
    // a class's first partners are whole classes of its list.
    let (known, unknown) = (worker("rt-a"), worker(""));
    let decodes = [unknown.clone(), known.clone(), unknown];
    for mode in [Pairing::Off, Pairing::Lenient] {
        let classes = derived(std::slice::from_ref(&known), &decodes, mode);
        assert_eq!(class_of(&classes), [1], "{mode:?}");
        assert_eq!(decode_class_of(&classes), [1, 2, 1], "{mode:?}");
        assert_eq!(table_of(&classes), [[1, 2]], "{mode:?}");
        assert_eq!(first_of(&classes), [[2]], "{mode:?}");
    }
    // The plain side builds no request for a runtime: the same workers
    // pair alike there and no pair of theirs goes behind, so no first
    // partner is kept.
    let plain = |worker: &Worker| worker.clone().wires(WireModes::HTTP);
    let classes = derived(
        &[plain(&known)],
        &decodes.each_ref().map(plain),
        Pairing::Lenient,
    );
    assert_eq!(decode_class_of(&classes), [1, 1, 1]);
    assert_eq!(table_of(&classes), [[1]]);
    assert_eq!(first_of(&classes), [[0u32; 0]]);
}

#[test]
fn a_prefill_of_a_known_runtime_stands_apart_from_one_of_none_with_the_same_partners() {
    // Both prefills pair with both decodes. The one that names a runtime
    // pairs first with the decode of that runtime and the other with none
    // first: two classes over one list of partners, and two decode classes.
    let both = [worker("rt-a"), worker("")];
    let classes = derived(&both, &both, Pairing::Lenient);
    assert_eq!(class_of(&classes), [1, 2]);
    assert_eq!((classes.list(1), classes.list(2)), (vec![0, 1], vec![0, 1]));
    assert_eq!(decode_class_of(&classes), [1, 2]);
    assert_eq!(table_of(&classes), [[1, 2], [1, 2]]);
    assert_eq!(first_of(&classes), [vec![1], vec![]]);
    // Which workers pair is as it was: four pairs.
    assert_eq!(classes.pairs(), 4);
    // The same four on the plain side are one class a side.
    let plain = both
        .each_ref()
        .map(|worker| worker.clone().wires(WireModes::HTTP));
    let classes = derived(&plain, &plain, Pairing::Lenient);
    assert_eq!(
        (class_of(&classes), decode_class_of(&classes)),
        (vec![1, 1], vec![1, 1])
    );
}

#[test]
fn a_pair_of_the_plain_side_goes_first_beside_one_of_unknown_runtime() {
    // One model's workers on both sides of the wire's fact. On the
    // runtime-specific side a prefill of a known runtime pairs with a
    // decode of none and with one of its own; on the plain side a prefill
    // and a decode of no runtime pair. The pair with the decode of none on
    // the runtime-specific side alone goes behind: the plain pair is a
    // first pair, as the pair on one runtime is.
    let (known, unknown) = (worker("rt-a"), worker(""));
    let plain = worker("").wires(WireModes::HTTP);
    let prefills = [known.clone(), plain.clone()];
    let classes = derived(
        &prefills,
        &[unknown, known.clone(), plain.clone()],
        Pairing::Lenient,
    );
    assert_eq!(class_of(&classes), [1, 2]);
    assert_eq!(decode_class_of(&classes), [1, 2, 3]);
    assert_eq!(table_of(&classes), [vec![1, 2], vec![3]]);
    assert_eq!(first_of(&classes), [vec![2], vec![3]]);
    // Where every worker of the runtime-specific side names the runtime,
    // no pair goes behind: no first partner is kept, plain workers beside
    // them or not.
    let classes = derived(&prefills, &[known.clone(), known, plain], Pairing::Lenient);
    assert_eq!(table_of(&classes), [vec![1], vec![2]]);
    assert!(first_of(&classes).iter().all(Vec::is_empty));
}

#[test]
fn where_every_pair_goes_first_or_none_does_no_first_partner_is_kept() {
    // Strict pairs no worker of unknown runtime, so every pair it makes on
    // the runtime-specific side is of one known runtime. No pair goes ahead
    // of another: the classes are those of the pairs alone, and they state
    // no first partner.
    let on = |runtime: &'static str| worker(runtime).transport("tx-a");
    let prefills = [on("rt-a"), on("rt-b"), on("")];
    let decodes = [on("rt-b"), on(""), on("rt-a"), on("rt-a")];
    let strict = derived(&prefills, &decodes, Pairing::Strict);
    assert_eq!(class_of(&strict), [1, 2, 0]);
    assert_eq!(decode_class_of(&strict), [1, 0, 2, 2]);
    assert_eq!(table_of(&strict), [[2], [1]]);
    let pairs: [&[u32]; 3] = [&[2, 3], &[0], &[]];
    assert_eq!(by_place(&strict), PartnerClasses::number(4, pairs));
    // No worker names a runtime: every pair is made, and none first.
    let nameless = [worker(""), worker("").transport("tx-a")];
    let lenient = derived(&nameless, &nameless, Pairing::Lenient);
    let every: &[u32] = &[0, 1];
    assert_eq!(
        by_place(&lenient),
        PartnerClasses::number(2, [every, every])
    );
}

#[test]
fn a_fleet_that_pairs_nobody_numbers_no_class() {
    let on = |runtime: &'static str, transport: &str| worker(runtime).transport(transport);
    let prefills = [on("rt-a", "tx-b"), on("rt-a", "tx-a"), on("rt-a", "tx-b")];
    let decodes = [on("rt-b", "tx-a"), on("rt-a", "tx-c").layout("page", "16")];
    let classes = derived(&prefills, &decodes, Pairing::Lenient);
    assert_eq!(class_of(&classes), [0, 0, 0]);
    assert_eq!(classes.classes(), 0);
    assert_eq!(classes.pairs(), 0);
}

#[test]
fn the_classes_of_two_fleets_that_pair_nobody_say_nothing_of_why() {
    // One prefill beside one decode, refused once on the transport and once
    // on the runtime: the two derivations are one value.
    let prefill = [worker("rt-a").transport("tx-a")];
    let on_transport = [worker("rt-a").transport("tx-b")];
    let on_runtime = [worker("rt-b").transport("tx-a")];
    let why = |decode: &Worker| wire_verdict(&prefill[0], decode, Pairing::Lenient);
    assert_eq!(why(&on_transport[0]), Some(Mismatch::Transport));
    assert_eq!(why(&on_runtime[0]), Some(Mismatch::Runtime));
    let classes = derived(&prefill, &on_transport, Pairing::Lenient);
    assert_eq!(class_of(&classes), [0]);
    assert_eq!(decode_class_of(&classes), [0]);
    assert_eq!(classes, derived(&prefill, &on_runtime, Pairing::Lenient));
}

/// Whether one side of the wire's fact holds workers of both pools and
/// makes no pair, as the classes say it: every prefill there is class `0`.
fn pairs_nobody(
    side: bool,
    classes: &PairClasses,
    prefills: &[Member<'_>],
    decodes: &[Member<'_>],
) -> bool {
    let on = |member: &Member<'_>| runtime_specific(member.wires) == side;
    let classed = prefills.iter().zip(classes.prefills());
    let mut there = classed.filter(|(prefill, _)| on(prefill)).peekable();
    there.peek().is_some() && decodes.iter().any(on) && there.all(|(_, &(_, class))| class == 0)
}

#[test]
fn a_side_of_the_wire_fact_that_makes_no_pair_stands_beside_one_that_does() {
    let plain = |transport: &str| worker("rt-a").transport(transport).wires(WireModes::HTTP);
    let on = |transport: &str| worker("rt-a").transport(transport);
    let prefills = [plain("tx-a"), on("tx-a"), plain("tx-b")];
    let decodes = [plain("tx-b"), on("tx-a"), on("tx-b")];
    let (prefills, decodes) = (pool(&prefills, 1), pool(&decodes, 101));
    // Each prefill's class, and whether the plain side pairs nobody and
    // whether the other side does.
    let read = |prefills: &[Member<'_>], decodes: &[Member<'_>]| {
        let classes = PairClasses::derive(prefills, decodes, Pairing::Lenient);
        let nobody = |side| pairs_nobody(side, &classes, prefills, decodes);
        (class_of(&classes), nobody(false), nobody(true))
    };
    // The plain side makes no pair; the other side made one.
    assert_eq!(read(&prefills[..2], &decodes), (vec![0, 1], true, false));
    // A side one of whose pools holds nobody is no such side: the plain
    // prefill with no decode on its side at all, then the plain decode with
    // no prefill.
    let other = &decodes[1..];
    assert_eq!(read(&prefills[..2], other), (vec![0, 1], false, false));
    assert_eq!(read(&prefills[1..2], &decodes), (vec![1], false, false));
    // Nor is a side that makes one pair, whoever else of it pairs with
    // nobody: the second plain prefill pairs.
    assert_eq!(read(&prefills, &decodes), (vec![0, 1, 2], false, false));
    // The other side pairs nobody as the plain one does: its one prefill
    // beside a decode of another transport.
    let apart = &decodes[2..];
    assert_eq!(read(&prefills[1..2], apart), (vec![0], false, true));
}

/// A fleet drawn from a few values of every fact, so that offers repeat
/// and differ: the same fleet for the same seed.
fn fleet(seed: u64, workers: usize) -> Vec<Worker> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut draw = |of: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % of) as usize
    };
    (0..workers)
        .map(|_| {
            let mut drawn = worker(["", "rt-a", "rt-b"][draw(3)]);
            if draw(3) == 0 {
                drawn = drawn.wires(WireModes::HTTP);
            }
            if let Some(transport) = [None, Some("tx-a"), Some("tx-b")][draw(3)] {
                drawn = drawn.transport(transport);
            }
            if draw(4) == 0 {
                drawn = drawn.protocol(["x", "y"][draw(2)]);
            }
            if draw(2) == 0 {
                drawn = drawn.layout("page", ["16", "32"][draw(2)]);
            }
            if draw(3) == 0 {
                drawn = drawn.version(["1", "2"][draw(2)]);
            }
            drawn
        })
        .collect()
}

/// Whether the two pair, worker by worker: on one side of the wire's fact
/// and refused by nothing.
fn pairs(prefill: &Member<'_>, decode: &Member<'_>, mode: Pairing) -> bool {
    runtime_specific(prefill.wires) == runtime_specific(decode.wires)
        && wire_mismatch(prefill, decode, mode).is_none()
}

/// Whether a pair of the two goes first, worker by worker: every pair of
/// the plain side, and on the runtime-specific side a prefill that names a
/// runtime beside a decode of it.
fn goes_first(prefill: &Member<'_>, decode: &Member<'_>) -> bool {
    !runtime_specific(prefill.wires)
        || (!prefill.runtime.is_empty() && prefill.runtime == decode.runtime)
}

/// Whether one side of the wire's fact holds workers of both pools and the
/// rule, run worker by worker, makes no pair there.
fn rule_pairs_nobody(
    side: bool,
    prefills: &[Member<'_>],
    decodes: &[Member<'_>],
    mode: Pairing,
) -> bool {
    let on = |member: &&Member<'_>| runtime_specific(member.wires) == side;
    let made = |prefill: &Member<'_>| decodes.iter().any(|decode| pairs(prefill, decode, mode));
    let mut there = prefills.iter().filter(on).peekable();
    there.peek().is_some() && decodes.iter().any(|decode| on(&decode)) && !there.any(made)
}

/// The derivation of the two pools against the rule run worker by worker.
/// Whether the classes keep a first partner.
fn holds_worker_by_worker(prefills: &[Member<'_>], decodes: &[Member<'_>], mode: Pairing) -> bool {
    let classes = PairClasses::derive(prefills, decodes, mode);
    assert_eq!(classes.prefills().len(), prefills.len());
    assert_eq!(classes.decodes().len(), decodes.len());
    // Each prefill's partners, and those of them it is paired with first.
    let partners = |prefill: &Member<'_>, first: bool| -> Vec<u32> {
        let paired = |&at: &u32| {
            let decode = &decodes[at as usize];
            pairs(prefill, decode, mode) && (!first || goes_first(prefill, decode))
        };
        (0..decodes.len() as u32).filter(paired).collect()
    };
    let lists: Vec<[Vec<u32>; 2]> = prefills
        .iter()
        .map(|prefill| [partners(prefill, false), partners(prefill, true)])
        .collect();
    let held = prefills.iter().zip(classes.prefills()).zip(&lists);
    for ((prefill, &(id, class)), [list, _]) in held {
        assert_eq!(id, prefill.id);
        assert_eq!(classes.list(class), *list, "{mode:?}: {prefill:?}");
    }
    for (decode, &(id, _)) in decodes.iter().zip(classes.decodes()) {
        assert_eq!(id, decode.id);
    }
    // The classes, the table and the first partners are those the engine
    // numbers from the same pairs: a class a distinct list of partners and
    // of first partners, numbered as its first worker comes, and no first
    // partner kept where every pair goes first or none does.
    let both = lists.iter().map(|[list, first]| (&list[..], &first[..]));
    let numbered = PartnerClasses::number_first(decodes.len(), both);
    let read = by_place(&classes);
    assert_eq!(read, numbered, "{mode:?}");
    assert_eq!(read.first().within(&read.table()), Ok(()), "{mode:?}");
    // What a decision reads of them: a pair goes first as the rule says
    // worker by worker, where some pair does and some pair does not.
    let made = |which: usize| lists.iter().map(|both| both[which].len()).sum::<usize>();
    let kept = made(1) != 0 && made(1) != made(0);
    for (prefill, [_, first]) in lists.iter().enumerate() {
        for decode in 0..decodes.len() {
            let (place, pair) = (decode as u32, (prefill, decode));
            let goes = kept && first.contains(&place);
            assert_eq!(
                read.pairs_first(prefill, decode),
                goes,
                "{mode:?}: {pair:?}"
            );
        }
    }
    // What a pair decision reads: a prefill pairs with a decode exactly
    // when its class lists the decode's, each list ascending and naming no
    // class twice.
    let table = classes.table();
    // The table is valid by the question a host asks where it builds one,
    // and it numbers densely, as the engine asks of a host: a list names
    // every decode class, so no row's class is above the count of the
    // entries.
    assert_eq!(table.validate(), Ok(()), "{mode:?}");
    let largest = classes.decodes().iter().map(|&(_, class)| class).max();
    assert!(
        largest.unwrap_or(0) as usize <= classes.entries(),
        "{mode:?}"
    );
    for (prefill, &(_, listing)) in prefills.iter().zip(classes.prefills()) {
        let listed = table.of(&listing);
        assert!(
            listed.windows(2).all(|pair| pair[0] < pair[1]),
            "{listed:?}"
        );
        for (decode, &(_, class)) in decodes.iter().zip(classes.decodes()) {
            assert_eq!(
                class != 0 && listed.contains(&class),
                pairs(prefill, decode, mode),
                "{mode:?}: {prefill:?} beside {decode:?}"
            );
        }
    }
    kept
}

#[test]
fn the_classes_hold_exactly_the_pairs_the_rule_makes_worker_by_worker() {
    // Small fleets leave a side with no pair often; large ones repeat every
    // offer.
    let (mut unpaired, mut by_rule, mut kept) = (0, 0, 0);
    for (prefills, decodes) in [(1, 1), (2, 3), (5, 4), (12, 17), (40, 60)] {
        for seed in 0..40 {
            let (prefills, decodes) = (fleet(seed, prefills), fleet(seed + 1_000, decodes));
            let (prefills, decodes) = (pool(&prefills, 1), pool(&decodes, 101));
            for mode in MODES {
                kept += usize::from(holds_worker_by_worker(&prefills, &decodes, mode));
                let classes = PairClasses::derive(&prefills, &decodes, mode);
                for side in [false, true] {
                    let nobody = pairs_nobody(side, &classes, &prefills, &decodes);
                    let ruled = rule_pairs_nobody(side, &prefills, &decodes, mode);
                    assert_eq!(nobody, ruled, "{mode:?}: side {side}");
                    unpaired += usize::from(nobody);
                    by_rule += usize::from(ruled);
                }
            }
        }
    }
    // The fleets drawn do reach a side that pairs nobody, the same sides by
    // the classes as by the rule, and classes that keep a first partner.
    assert_eq!(unpaired, by_rule, "sides that pair nobody");
    assert!(unpaired > 20, "{unpaired} sides drawn pair nobody");
    assert!(kept > 20, "{kept} fleets drawn keep a first partner");
}

#[test]
fn two_things_of_one_hash_take_two_numbers() {
    let mut numbering = Numbering::default();
    let mut known: Vec<&str> = Vec::new();
    let mut numbers = Vec::new();
    for thing in ["a", "b", "a", "c", "b", "c"] {
        // Every thing under one hash: the compare tells them apart.
        let same = |number: u32| known[number as usize] == thing;
        let (number, new) = numbering.number(7, known.len() as u32, same);
        if new {
            known.push(thing);
        }
        numbers.push(number);
    }
    assert_eq!(known, ["a", "b", "c"]);
    assert_eq!(numbers, [0, 1, 0, 2, 1, 2]);
    numbering.clear();
    assert_eq!(numbering.number(7, 0, |_| false), (0, true));
}
