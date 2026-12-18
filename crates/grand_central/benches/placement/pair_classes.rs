//! Compare pair class derivation for one model on one wire, with each worker listed once.
//! The size report counts four bytes per table entry and per list end, versus four bytes
//! per pair for a separate list per prefill.
//!
//! - `bare` models workers before a handshake supplies descriptors. One runtime gives
//!   one class per side in lenient mode and none in strict mode.
//! - `uniform` gives one class per side on one runtime and transport.
//! - `mixed` gives four prefill and six decode classes in lenient mode. Two runtimes
//!   share two transports, and a quarter of decodes omit the transport.
//! - `apart` gives each prefill a distinct transport shared with three decodes.
//!   Lenient and strict pairing yield 128 classes per side and one entry per list.
//! - `overlap` gives 128 two-entry lists in lenient mode. Each names its own decode
//!   class and the shared class of 256 decodes without a transport.
//! - In lenient mode `widest` gives each worker its own class and approaches the
//!   table bound of one entry per class pair. See `widest_decodes`.

use std::{hint::black_box, sync::Arc};

use criterion::{criterion_group, criterion_main, Criterion};
use smg_grand_central::{
    document::Pairing,
    engine::{Role, WireModes},
    store::{
        identity,
        pairing::{Member, PairClasses, PairingDescriptor},
        WorkerFacts,
    },
};

const PREFILLS: usize = 128;
const DECODES: usize = 384;
const MODEL: &str = "m";
const FLEETS: [&str; 6] = ["bare", "uniform", "mixed", "apart", "overlap", "widest"];
const MODES: [(&str, Pairing); 3] = [
    ("off", Pairing::Off),
    ("lenient", Pairing::Lenient),
    ("strict", Pairing::Strict),
];

/// An empty runtime means unknown.
type Offer = (String, Option<PairingDescriptor>);

fn on(transport: String) -> PairingDescriptor {
    let mut descriptor = PairingDescriptor::default();
    descriptor.transport = Some(transport);
    descriptor
}

/// A `widest` atom indexes one of seven KV handoff facts compared in lenient mode
/// and a value of that fact.
type Atom = (usize, usize);

/// Only two prefills name this fact.
const NARROW: usize = 6;
/// How many prefills name each of the six other facts.
const WIDE: usize = 21;
/// A value no prefill names.
const FRESH: usize = WIDE;

fn naming(atoms: &[Atom]) -> Offer {
    let mut runtime = String::new();
    let mut descriptor = PairingDescriptor::default();
    for &(fact, value) in atoms {
        let value = format!("v{value}");
        match fact {
            0 => descriptor.protocol = Some(value),
            1 => runtime = value,
            2 => descriptor.transport = Some(value),
            layout => descriptor.kv_layout[layout - 3] = Some(value),
        }
    }
    (runtime, Some(descriptor))
}

/// Each prefill names one fact with a distinct value for that fact.
fn widest_prefill(index: usize) -> Atom {
    match index.checked_sub(2) {
        None => (NARROW, index),
        Some(rest) => (rest / WIDE, rest % WIDE),
    }
}

/// In lenient mode a decode excludes just the prefills that disagree on a shared fact.
/// Naming zero, one or two facts this way gives each decode a distinct set of partners
/// covering nearly all prefills, hence a class of its own.
fn widest_decodes() -> Vec<Offer> {
    let wide = || (0..NARROW).flat_map(|fact| (0..WIDE).map(move |value| (fact, value)));
    let narrow = [0, 1, FRESH].map(|value| (NARROW, value));
    let mut named: Vec<Vec<Atom>> = vec![Vec::new()];
    named.extend(narrow.map(|atom| vec![atom]));
    named.extend(wide().map(|atom| vec![atom]));
    named.extend((0..NARROW).map(|fact| vec![(fact, FRESH)]));
    for beside in [narrow[0], narrow[1]] {
        named.extend(wide().map(|atom| vec![atom, beside]));
    }
    named.truncate(DECODES);
    named.iter().map(|atoms| naming(atoms)).collect()
}

fn offer(fleet: &str, role: Role, index: usize) -> Offer {
    let own = |index: usize| on(format!("tx-{index}"));
    match (fleet, role) {
        ("mixed", _) => {
            let runtime = ["rt-a", "rt-b"][index % 2].to_string();
            let transport = match (index / 2) % 4 {
                0 | 2 => Some("tx-a"),
                1 => Some("tx-b"),
                _ => (role == Role::Prefill).then_some("tx-b"),
            };
            (
                runtime,
                transport.map(|transport| on(transport.to_string())),
            )
        }
        ("widest", Role::Prefill) => naming(&[widest_prefill(index)]),
        (_, _) => {
            let descriptor = match (fleet, role) {
                ("apart", Role::Prefill) | ("overlap", Role::Prefill) => Some(own(index)),
                ("apart", _) => Some(own(index % PREFILLS)),
                ("overlap", _) => (index < PREFILLS).then(|| own(index)),
                ("bare", _) => None,
                _ => Some(on("tx-a".to_string())),
            };
            ("rt-a".to_string(), descriptor)
        }
    }
}

fn fleet(fleet: &str) -> Vec<WorkerFacts> {
    let worker = |role: Role, index: usize, (runtime, pairing): Offer| {
        let side = if role == Role::Prefill { "p" } else { "d" };
        let key = format!("grpc://{side}{index}:9000");
        WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role,
            wire_modes: WireModes::GRPC,
            engine_kind: runtime,
            models: vec![MODEL.to_string()],
            dp_size: 1,
            pairing: pairing.map(Arc::new),
            ..WorkerFacts::default()
        }
    };
    let prefills =
        (0..PREFILLS).map(|index| worker(Role::Prefill, index, offer(fleet, Role::Prefill, index)));
    let decodes: Vec<Offer> = if fleet == "widest" {
        widest_decodes()
    } else {
        (0..DECODES)
            .map(|index| offer(fleet, Role::Decode, index))
            .collect()
    };
    let decodes = (0..).zip(decodes);
    prefills
        .chain(decodes.map(|(index, offer)| worker(Role::Decode, index, offer)))
        .collect()
}

/// Match the worker holder's ID order for each pool.
fn members(fleet: &[WorkerFacts], role: Role) -> Vec<Member<'_>> {
    let mut members: Vec<Member<'_>> = fleet
        .iter()
        .filter(|facts| facts.role == role)
        .map(|facts| {
            Member::new(
                identity(&facts.key, facts.incarnation),
                facts.wire_modes,
                &facts.engine_kind,
                facts.pairing.as_deref(),
            )
        })
        .collect();
    members.sort_unstable_by_key(|member| member.id);
    members
}

#[expect(clippy::print_stdout, reason = "the sizes are the bench's report")]
fn sizes() {
    for name in FLEETS {
        let fleet = fleet(name);
        let (prefills, decodes) = (
            members(&fleet, Role::Prefill),
            members(&fleet, Role::Decode),
        );
        for (mode_name, mode) in MODES {
            let classes = PairClasses::derive(&prefills, &decodes, mode);
            let entries = classes.entries();
            let decode_classes = classes.decodes().iter().map(|&(_, class)| class).max();
            println!(
                "policy_pairs/sizes/{name}/{mode_name}: prefill_classes={} decode_classes={} \
                 table_bytes={} pair_list_bytes={}",
                classes.classes(),
                decode_classes.unwrap_or(0),
                4 * (classes.classes() as usize + entries),
                4 * classes.pairs(),
            );
        }
    }
}

fn derivation(c: &mut Criterion) {
    sizes();
    let mut group = c.benchmark_group("policy_pairs/derive");
    for name in FLEETS {
        let fleet = fleet(name);
        let (prefills, decodes) = (
            members(&fleet, Role::Prefill),
            members(&fleet, Role::Decode),
        );
        for (mode_name, mode) in MODES {
            group.bench_function(format!("{name}/{mode_name}"), |b| {
                b.iter(|| PairClasses::derive(black_box(&prefills), black_box(&decodes), mode));
            });
        }
    }
    group.finish();
}

criterion_group!(benches, derivation);
criterion_main!(benches);
