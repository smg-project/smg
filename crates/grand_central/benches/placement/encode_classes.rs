//! Measure encode class derivation separately from membership writes. The store
//! derives neither encode nor pair classes, even for fleets with encoders.
//!
//! Each initial fleet uses one runtime and wire. Size `n` counts prefills and decodes
//! per model, excluding encoders.
//!
//! - `none` measures the cost without an encode stage.
//! - `silent` has no class until registration or handshake supplies handoff information.
//! - `meeting` shares one rendezvous class.
//! - `connectors` has one class per connector with an encoder, up to eight.
//! - `apart` has one class per encoder, with prefills taking connectors in turn.
#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer"
)]

#[path = "../common/filled.rs"]
mod filled;

use std::{hint::black_box, time::Instant};

use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion};
use smg_grand_central::{
    engine::{EncodeClasses, EncodeMember, Role, WireModes},
    store::{
        identity, EncodeHandoff, EncodeOffer, MembershipChange, MemoryStore, Position, Registrant,
        WorkerFacts, WorkerRow, WorkerStatus,
    },
};

const SIZES: [usize; 3] = [8, 64, 512];
const MODEL: &str = "m";
const FLEETS: [&str; 5] = ["none", "silent", "meeting", "connectors", "apart"];

/// `stage` is the number of encoders.
fn offer(fleet: &str, role: Role, index: usize, stage: usize) -> EncodeOffer {
    let push = |connector: usize| {
        let mut offer = EncodeOffer::default();
        offer.handoff = EncodeHandoff::Push;
        offer.producer = role == Role::Encode;
        offer.consumer = role == Role::Prefill;
        offer.connector = Some(format!("c{connector}"));
        offer
    };
    match (fleet, role) {
        ("none" | "silent", _) | (_, Role::Decode | Role::Single) => EncodeOffer::default(),
        ("meeting", _) => {
            let mut offer = EncodeOffer::default();
            offer.handoff = EncodeHandoff::Rendezvous;
            offer
        }
        ("connectors", _) => push(index % 8),
        _ => push(index % stage),
    }
}

fn fleet(fleet: &str, n: usize) -> Vec<WorkerFacts> {
    let stage = if fleet == "none" { 0 } else { n / 8 };
    let worker = |role: Role, side: &str, index: usize| {
        let key = format!("grpc://{side}{index}:9000");
        WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role,
            wire_modes: WireModes::GRPC,
            engine_kind: "rt-a".to_string(),
            models: vec![MODEL.to_string()],
            dp_size: 1,
            encode: offer(fleet, role, index, stage),
            ..WorkerFacts::default()
        }
    };
    let prefills = (0..n / 4).map(|index| worker(Role::Prefill, "p", index));
    let decodes = (0..n - n / 4).map(|index| worker(Role::Decode, "d", index));
    let encoders = (0..stage).map(|index| worker(Role::Encode, "e", index));
    prefills.chain(decodes).chain(encoders).collect()
}

fn members(fleet: &[WorkerFacts], role: Role) -> Vec<EncodeMember<'_>> {
    let of_role = fleet.iter().filter(|facts| facts.role == role);
    of_role
        .map(|facts| EncodeMember::of(&facts.engine_kind, &facts.encode))
        .collect()
}

/// With no worker object holder, the bench supplies [`MemoryStore::follow`] with
/// the complete offer a control registration would leave and tracks each write's epoch.
fn row_of(facts: WorkerFacts, revision: u64, admitted_at: Instant) -> WorkerRow {
    WorkerRow {
        id: identity(&facts.key, facts.incarnation),
        facts,
        status: WorkerStatus::Pending,
        overloaded: false,
        revision,
        admitted_at,
        maker: Registrant::Control,
    }
}

fn written_again(store: &MemoryStore, epoch: u64, row: WorkerRow) {
    let refreshed = MembershipChange::Relabelled { id: row.id };
    store.follow(Position::default(), epoch, refreshed, Some(row));
}

/// The store stands at the epoch the bench counted: each write landed.
fn landed(store: &MemoryStore, epoch: u64) {
    assert_eq!(MemoryStore::epoch(store), epoch, "a write did not land");
}

fn store_of(fleet: &[WorkerFacts]) -> MemoryStore {
    let store = MemoryStore::new();
    let now = Instant::now();
    for (epoch, facts) in (1..).zip(fleet) {
        let row = row_of(facts.clone(), 1, now);
        let registered = MembershipChange::Registered { id: row.id };
        store.follow(Position::default(), epoch, registered, Some(row));
    }
    landed(&store, fleet.len() as u64);
    if let Some(first) = fleet.first() {
        let model = first.models.first().map_or(MODEL, String::as_str);
        let pool = fleet
            .iter()
            .filter(|facts| facts.role == first.role && facts.models == first.models);
        let ids: Vec<_> = pool
            .map(|facts| identity(&facts.key, facts.incarnation))
            .collect();
        filled::filled(&ids, model);
    }
    store
}

#[expect(clippy::print_stdout, reason = "the sizes are the bench's report")]
fn sizes() {
    for name in FLEETS {
        for n in SIZES {
            let fleet = fleet(name, n);
            let encoders = members(&fleet, Role::Encode);
            let classes = EncodeClasses::derive(encoders, members(&fleet, Role::Prefill));
            println!(
                "policy_encodes/sizes/{name}/{n}: classes={} bytes={}",
                classes.classes(),
                classes.bytes(),
            );
        }
    }
}

fn derivation(c: &mut Criterion) {
    sizes();
    let mut group = c.benchmark_group("policy_encodes/derive");
    for name in FLEETS {
        for n in SIZES {
            let fleet = fleet(name, n);
            let encoders = members(&fleet, Role::Encode);
            let prefills = members(&fleet, Role::Prefill);
            group.bench_function(BenchmarkId::new(name, n), |b| {
                b.iter(|| {
                    EncodeClasses::derive(
                        black_box(&encoders).iter().copied(),
                        black_box(&prefills).iter().copied(),
                    )
                });
            });
        }
    }
    group.finish();
}

/// A membership write that moves no offer.
fn membership_write(c: &mut Criterion) {
    let mut group = c.benchmark_group("policy_encodes/membership_write");
    for name in FLEETS {
        for n in SIZES {
            let fleet = fleet(name, n);
            let store = store_of(&fleet);
            let refreshed = fleet.first().expect("a prefill").clone();
            let now = Instant::now();
            let (mut epoch, mut revision) = (MemoryStore::epoch(&store), 1);
            group.bench_function(BenchmarkId::new(name, n), |b| {
                b.iter_batched(
                    || {
                        revision += 1;
                        row_of(refreshed.clone(), revision, now)
                    },
                    |row| {
                        epoch += 1;
                        written_again(&store, epoch, black_box(row));
                    },
                    BatchSize::SmallInput,
                );
            });
            landed(&store, epoch);
        }
    }
    group.finish();
}

/// Only the first model's first prefill changes runtime, even in the multi-model case.
fn models_write(c: &mut Criterion) {
    let mut group = c.benchmark_group("policy_encodes/models_write");
    for models in [1, 8] {
        let mut all = Vec::new();
        for model in 0..models {
            for facts in fleet("apart", 64) {
                let key = format!("{}#{model}", facts.key);
                all.push(WorkerFacts {
                    key: key.clone(),
                    engine: key,
                    models: vec![format!("m{model}")],
                    ..facts
                });
            }
        }
        let store = store_of(&all);
        let first = all.first().expect("a prefill").clone();
        let other = WorkerFacts {
            engine_kind: "rt-b".to_string(),
            ..first.clone()
        };
        let mut turn = false;
        let now = Instant::now();
        let (mut epoch, mut revision) = (MemoryStore::epoch(&store), 1);
        group.bench_function(BenchmarkId::new("apart", models), |b| {
            b.iter_batched(
                || {
                    turn = !turn;
                    revision += 1;
                    let facts = if turn { &other } else { &first };
                    row_of(facts.clone(), revision, now)
                },
                |row| {
                    epoch += 1;
                    written_again(&store, epoch, black_box(row));
                },
                BatchSize::SmallInput,
            );
        });
        landed(&store, epoch);
    }
    group.finish();
}

criterion_group!(benches, derivation, membership_write, models_write);
criterion_main!(benches);
