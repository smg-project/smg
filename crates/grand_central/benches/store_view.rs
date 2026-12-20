//! Compare store writes with the cost of building a view in the same binary.
//! The gate also compiles these benchmarks against the base branch's store API.
//!
//! The initial members are ready. With no worker object holder, the benchmarks supply
//! decided membership changes and the next epoch to [`MemoryStore::follow`].
//! This excludes the holder's registration rule from the timing.
#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer"
)]

#[expect(
    dead_code,
    reason = "the shared fleet's engine builder belongs to the decision benches"
)]
mod common;
#[path = "common/filled.rs"]
mod filled;
#[path = "common/placed.rs"]
mod placed;

use std::{
    hint::black_box,
    sync::Arc,
    time::{Duration, Instant},
};

use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};
use placed::page_start_buffer;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{Candidate, Role, WorkerId},
    store::{
        identity, GatewayId, MembershipChange, MemoryStore, Position, Registrant, WorkerFacts,
        WorkerRow, WorkerStatus,
    },
};

const SIZES: [usize; 3] = [8, 64, 512];
const MODEL: &str = "m";

struct Fixture {
    n: usize,
    store: Arc<MemoryStore>,
    ids: Vec<WorkerId>,
    rows: Vec<Candidate>,
}

fn row_of(
    facts: WorkerFacts,
    status: WorkerStatus,
    revision: u64,
    admitted_at: Instant,
) -> WorkerRow {
    WorkerRow {
        id: identity(&facts.key, facts.incarnation),
        facts,
        status,
        overloaded: false,
        revision,
        admitted_at,
        maker: Registrant::Control,
    }
}

fn ready_member(store: &MemoryStore, facts: WorkerFacts) -> WorkerId {
    let row = row_of(facts, WorkerStatus::Pending, 1, Instant::now());
    let id = row.id;
    let epoch = MemoryStore::epoch(store) + 1;
    let registered = MembershipChange::Registered { id };
    store.follow(Position::default(), epoch, registered, Some(row));
    let ready = MembershipChange::StatusChanged {
        id,
        from: WorkerStatus::Pending,
        to: WorkerStatus::Ready,
        overloaded: false,
    };
    store.follow(Position::default(), epoch + 1, ready, None);
    landed(store, epoch + 1);
    id
}

fn landed(store: &MemoryStore, epoch: u64) {
    assert_eq!(MemoryStore::epoch(store), epoch, "a write did not land");
}

fn written_again(store: &MemoryStore, epoch: u64, row: WorkerRow) {
    let refreshed = MembershipChange::Relabelled { id: row.id };
    store.follow(Position::default(), epoch, refreshed, Some(row));
}

fn pool_of(n: usize) -> (Arc<MemoryStore>, Vec<WorkerId>) {
    let store = Arc::new(MemoryStore::new());
    let ids: Vec<WorkerId> = (0..n)
        .map(|index| {
            let key = format!("http://w{index}:8000");
            let facts = WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                models: vec![MODEL.to_string()],
                dp_size: 1,
                max_running: Some(4),
                ..WorkerFacts::default()
            };
            ready_member(&store, facts)
        })
        .collect();
    filled::filled(&ids, MODEL);
    (store, ids)
}

impl Fixture {
    fn new(n: usize, rows: Vec<Candidate>) -> Self {
        let (store, ids) = pool_of(n);
        Self {
            n,
            store,
            ids,
            rows,
        }
    }
}

/// Use the gated `engine/view_build` fleet and build as a baseline without store access.
fn floor(c: &mut Criterion, fixtures: &mut [Fixture]) {
    let mut group = c.benchmark_group("policy_store/floor");
    for fixture in fixtures.iter_mut() {
        let n = fixture.n;
        let fleet = common::fleet(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                common::build_view(black_box(&fleet), &mut fixture.rows);
                black_box(&fixture.rows);
                fixture.rows.len()
            });
        });
    }
    group.finish();
}

struct Turn {
    joined: bool,
    epoch: u64,
}

impl Turn {
    fn of(store: &MemoryStore) -> Self {
        Self {
            joined: false,
            epoch: MemoryStore::epoch(store),
        }
    }
}

/// `joining` must be the row a registration would leave.
fn join_or_leave(store: &MemoryStore, joining: &WorkerRow, turn: &mut Turn) {
    let id = joining.id;
    turn.epoch += 1;
    if turn.joined {
        let left = MembershipChange::Removed { id };
        store.follow(Position::default(), turn.epoch, left, None);
    } else {
        let registered = MembershipChange::Registered { id };
        let row = black_box(joining.clone());
        store.follow(Position::default(), turn.epoch, registered, Some(row));
    }
    turn.joined = !turn.joined;
}

/// In the largest pool, eight other gateways veto the same 64 members (512 vetoes).
/// Time a veto change on one of those members and a separate worker's join or leave.
/// Restore the pool after the run.
fn writes_beside_vetoes(c: &mut Criterion, fixtures: &mut [Fixture]) {
    let Some(fixture) = fixtures.iter_mut().max_by_key(|fixture| fixture.n) else {
        return;
    };
    let (n, store) = (fixture.n, &fixture.store);
    let asking = GatewayId(1);
    let until = Instant::now() + Duration::from_secs(3_600);
    let others = (2..10).map(GatewayId);
    let vetoed = |nth: usize| fixture.ids[nth * n / 64];
    for gateway in others.clone() {
        for nth in 0..64 {
            store.gateway_veto(gateway, vetoed(nth), Some(until));
        }
    }
    let mut group = c.benchmark_group("policy_store");
    let target = vetoed(31);
    let mut set = false;
    group.bench_with_input(BenchmarkId::new("veto_write", n), &n, |b, _| {
        b.iter(|| {
            set = !set;
            store.gateway_veto(asking, black_box(target), set.then_some(until));
        });
    });
    store.gateway_veto(asking, target, None);
    let joining = WorkerFacts {
        key: "http://joining:8000".to_string(),
        engine: "http://joining:8000".to_string(),
        incarnation: 1,
        models: vec![MODEL.to_string()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    let joining = row_of(joining, WorkerStatus::Pending, 1, Instant::now());
    let mut turn = Turn::of(store);
    group.bench_with_input(BenchmarkId::new("member_write", n), &n, |b, _| {
        b.iter(|| join_or_leave(store, &joining, &mut turn));
    });
    group.finish();
    if turn.joined {
        join_or_leave(store, &joining, &mut turn);
    }
    landed(store, turn.epoch);
    for gateway in others {
        for nth in 0..64 {
            store.gateway_veto(gateway, vetoed(nth), None);
        }
    }
    filled::filled(&fixture.ids, MODEL);
}

/// Each of twelve gateways vetoes all 512 members, spread over 64 pools (6,144 vetoes).
/// A worker joins and leaves the first pool. Each leave checks all 6,144 entries for the
/// leaver's vetoes and for expired ones (`Vetoes::without`).
fn member_write_beside_spread_vetoes(c: &mut Criterion) {
    const MEMBERS: usize = 512;
    const POOLS: usize = 64;
    let store = MemoryStore::new();
    let facts = |key: String, pool: usize| WorkerFacts {
        engine: key.clone(),
        key,
        incarnation: 1,
        models: vec![format!("spread-{pool}")],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    let ids: Vec<WorkerId> = (0..MEMBERS)
        .map(|index| {
            let facts = facts(format!("http://s{index}:8000"), index % POOLS);
            ready_member(&store, facts)
        })
        .collect();
    let spread: Vec<WorkerId> = ids.iter().copied().step_by(POOLS).collect();
    filled::filled(&spread, "spread-0");
    let until = Instant::now() + Duration::from_secs(3_600);
    for gateway in (2..14).map(GatewayId) {
        for id in &ids {
            store.gateway_veto(gateway, *id, Some(until));
        }
    }
    let joining = facts("http://joining-spread:8000".to_string(), 0);
    let joining = row_of(joining, WorkerStatus::Pending, 1, Instant::now());
    let mut turn = Turn::of(&store);
    let mut group = c.benchmark_group("policy_store");
    group.bench_with_input(
        BenchmarkId::new("member_write_spread", MEMBERS),
        &MEMBERS,
        |b, _| b.iter(|| join_or_leave(&store, &joining, &mut turn)),
    );
    group.finish();
    landed(&store, turn.epoch);
}

/// A join or leave under a generation that declares engine families, zones and label
/// selectors. The store's membership write reads none of the lists.
fn member_write_under_lists(c: &mut Criterion) {
    member_write_under(c, "policy_store", "member_write_listed", true);
}

/// The same write under label selectors alone, which cannot leave a member outside the lists.
/// The gate skips this case.
fn member_write_under_labels_alone(c: &mut Criterion) {
    member_write_under(c, "policy_store_labels", "member_write", false);
}

/// In both cases the store reads none of the spec's view lists on a join or leave.
fn member_write_under(c: &mut Criterion, group: &str, cell: &str, places: bool) {
    const MEMBERS: usize = 512;
    let store = MemoryStore::new();
    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.generation = 1;
    if places {
        document.view.engines = vec!["alpha".to_string(), "beta".to_string()];
        document.view.zones = (0..4).map(|zone| format!("z{zone}")).collect();
    }
    document.view.labels = (0..8).map(|key| format!("k{key}")).collect();
    let listing = AppliedSpec::validate(&document).expect("the document validates");
    store.apply(listing).expect("applied");
    let facts = |key: String, index: usize| WorkerFacts {
        engine: key.clone(),
        key,
        incarnation: 1,
        models: vec![MODEL.to_string()],
        dp_size: 1,
        max_running: Some(4),
        engine_kind: if index.is_multiple_of(2) {
            "alpha"
        } else {
            "beta"
        }
        .to_string(),
        zone: Some(format!("z{}", index % 5)),
        labels: (0..12)
            .map(|nth| (format!("k{}", (index + nth) % 80), "v".to_string()))
            .collect(),
        ..WorkerFacts::default()
    };
    let ids: Vec<WorkerId> = (0..MEMBERS)
        .map(|index| ready_member(&store, facts(format!("http://l{index}:8000"), index)))
        .collect();
    filled::filled(&ids, MODEL);
    let joining = facts("http://joining-listed:8000".to_string(), MEMBERS);
    let joining = row_of(joining, WorkerStatus::Pending, 1, Instant::now());
    let mut turn = Turn::of(&store);
    let mut group = c.benchmark_group(group);
    group.bench_with_input(BenchmarkId::new(cell, MEMBERS), &MEMBERS, |b, _| {
        b.iter(|| join_or_leave(&store, &joining, &mut turn));
    });
    group.finish();
    landed(&store, turn.epoch);
}

/// Use a separate store per size because the other pools have a single role.
/// Both roles start without a named runtime. The gate compares unchanged (`kept`)
/// and changed (`moved`) prefill offers at 512 workers per role.
fn pair_writes(c: &mut Criterion) {
    for n in SIZES {
        let facts_of = |index: usize| {
            let (role, key) = if index < n {
                (Role::Prefill, format!("http://p{index}:8000"))
            } else {
                (Role::Decode, format!("http://d{}:8000", index - n))
            };
            WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                role,
                models: vec![MODEL.to_string()],
                dp_size: 1,
                max_running: Some(4),
                ..WorkerFacts::default()
            }
        };
        let store = MemoryStore::new();
        let ids: Vec<WorkerId> = (0..2 * n)
            .map(|index| ready_member(&store, facts_of(index)))
            .collect();
        let (prefills, decodes) = ids.split_at(n);
        filled::filled(prefills, MODEL);
        filled::filled(decodes, MODEL);
        let written = facts_of(n / 2);
        let named = WorkerFacts {
            engine_kind: "rt-b".to_string(),
            ..written.clone()
        };
        let now = Instant::now();
        let (mut epoch, mut revision) = (MemoryStore::epoch(&store), 1);
        let mut group = c.benchmark_group("policy_store_pairs");
        group.bench_with_input(BenchmarkId::new("kept", n), &n, |b, _| {
            b.iter_batched(
                || {
                    revision += 1;
                    row_of(written.clone(), WorkerStatus::Ready, revision, now)
                },
                |row| {
                    epoch += 1;
                    written_again(&store, epoch, black_box(row));
                },
                BatchSize::SmallInput,
            );
        });
        // Keep rows in preparation order so the runtime alternates and each write moves the offer.
        let mut name = false;
        group.bench_with_input(BenchmarkId::new("moved", n), &n, |b, _| {
            b.iter_batched(
                || {
                    name = !name;
                    revision += 1;
                    let facts = if name { &named } else { &written };
                    row_of(facts.clone(), WorkerStatus::Ready, revision, now)
                },
                |row| {
                    epoch += 1;
                    written_again(&store, epoch, black_box(row));
                },
                BatchSize::SmallInput,
            );
        });
        group.finish();
        landed(&store, epoch);
    }
}

/// Refresh a single-model worker beside one listing `ids` models. The gate selects the
/// 1,024-model case to catch writes that scan earlier entries for each model in the list.
fn member_write_beside_many_models(c: &mut Criterion) {
    let facts_of = |key: String, models: Vec<String>| WorkerFacts {
        engine: key.clone(),
        key,
        incarnation: 1,
        models,
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    let small = |index: usize| facts_of(format!("http://w{index}:8000"), vec![MODEL.to_string()]);
    let mut group = c.benchmark_group("policy_store_models");
    for ids in [128_usize, 1_024, 4_096] {
        let listed = (0..ids).map(|model| format!("model-{model}")).collect();
        let wide = facts_of("http://wide:8000".to_string(), listed);
        let store = MemoryStore::new();
        let facts = (0..8).map(&small).chain([wide]);
        let members: Vec<WorkerId> = facts.map(|facts| ready_member(&store, facts)).collect();
        let (small_ones, wide_one) = members.split_at(8);
        filled::filled(small_ones, MODEL);
        filled::filled(wide_one, "model-0");
        let written = small(3);
        let now = Instant::now();
        let (mut epoch, mut revision) = (MemoryStore::epoch(&store), 1);
        group.bench_with_input(BenchmarkId::new("member_write", ids), &ids, |b, _| {
            b.iter_batched(
                || {
                    revision += 1;
                    row_of(written.clone(), WorkerStatus::Ready, revision, now)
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

fn store_view(c: &mut Criterion) {
    // Place each size once, before any store. A fifth call for the same size hits the retry
    // limit because the allocator reuses rejected addresses. Under Callgrind the stores exceed
    // the program break limit, so later buffers get separate mappings that miss the page boundary.
    let placed: Vec<Vec<Candidate>> = SIZES.iter().map(|&n| page_start_buffer(n)).collect();
    let mut fixtures: Vec<Fixture> = SIZES
        .iter()
        .zip(placed)
        .map(|(&n, rows)| Fixture::new(n, rows))
        .collect();
    floor(c, &mut fixtures);
    writes_beside_vetoes(c, &mut fixtures);
    member_write_beside_spread_vetoes(c);
    member_write_under_lists(c);
    member_write_under_labels_alone(c);
    pair_writes(c);
    member_write_beside_many_models(c);
}

criterion_group!(benches, store_view);
criterion_main!(benches);
