//! Compare plain and journaled writes in one binary, starting with one pool of ready members.
//! With no worker object holder, the bench supplies decided changes and the next epoch to
//! [`MemoryStore::follow`]. The journaled store leads its term, so the log records these
//! changes as local writes and retains the last 4,096 events.
//!
//! - Neither a status flip nor an in-place refresh of member facts publishes a new world.
//! - The `told` status flip includes notifying a listener for watched events.
//!   No task waits on it, so the timing excludes waking a thread.
//! - Batch reads copy status events with each member's models under the log lock.
//!   A full batch holds the lock longest. At the head the reader takes the lock but copies nothing.
#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer"
)]

#[path = "common/filled.rs"]
mod filled;

use std::{hint::black_box, sync::Arc, time::Instant};

use criterion::{
    criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, BenchmarkId, Criterion,
};
use smg_grand_central::{
    engine::WorkerId,
    service::replication::Log,
    store::{
        identity, MembershipChange, MemoryStore, Position, Registrant, WorkerFacts, WorkerRow,
        WorkerStatus,
    },
};
use tokio::sync::Notify;

const SIZES: [usize; 3] = [8, 64, 512];
const MODEL: &str = "m";
const WATCHED: usize = 4_096;

fn facts(index: usize, priority: i32) -> WorkerFacts {
    let key = format!("http://w{index}:8000");
    WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        models: vec![MODEL.to_string()],
        dp_size: 1,
        max_running: Some(4),
        priority,
        ..WorkerFacts::default()
    }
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

fn moved(store: &MemoryStore, epoch: u64, id: WorkerId, from: WorkerStatus, to: WorkerStatus) {
    let change = MembershipChange::StatusChanged {
        id,
        from,
        to,
        overloaded: false,
    };
    store.follow(Position::default(), epoch, change, None);
}

fn landed(store: &MemoryStore, epoch: u64) {
    assert_eq!(MemoryStore::epoch(store), epoch, "a write did not land");
}

struct Pool {
    store: MemoryStore,
    log: Option<Arc<Log>>,
    ids: Vec<WorkerId>,
}

fn pool_of(n: usize, journaled: bool) -> Pool {
    pool_on(n, journaled.then(|| Log::new(WATCHED)))
}

type PoolOf = fn(usize) -> Pool;

fn pool_on(n: usize, log: Option<Log>) -> Pool {
    let log = log.map(Arc::new);
    let store = match &log {
        Some(log) => MemoryStore::journaled(Arc::clone(log) as _),
        None => MemoryStore::new(),
    };
    store.set_term(1);
    let now = Instant::now();
    let mut epoch = MemoryStore::epoch(&store);
    let ids: Vec<WorkerId> = (0..n)
        .map(|index| {
            let row = row_of(facts(index, 0), WorkerStatus::Pending, 1, now);
            let id = row.id;
            let registered = MembershipChange::Registered { id };
            store.follow(Position::default(), epoch + 1, registered, Some(row));
            epoch += 2;
            moved(
                &store,
                epoch,
                id,
                WorkerStatus::Pending,
                WorkerStatus::Ready,
            );
            id
        })
        .collect();
    landed(&store, epoch);
    filled::filled(&ids, MODEL);
    Pool { store, log, ids }
}

const KINDS: [(&str, bool); 2] = [("plain", false), ("journaled", true)];

fn status_write(c: &mut Criterion) {
    let mut group = c.benchmark_group("policy_store_journal/status_write");
    let pools: [(&str, PoolOf); 3] = [
        ("plain", |n| pool_of(n, false)),
        ("journaled", |n| pool_of(n, true)),
        ("told", |n| pool_on(n, Some(told()))),
    ];
    for (kind, build) in pools {
        for n in SIZES {
            flips(&mut group, kind, n, &build(n));
        }
    }
    group.finish();
}

fn told() -> Log {
    let landed = Notify::new();
    Log::new(WATCHED).on_watched(move || landed.notify_one())
}

fn flips(group: &mut BenchmarkGroup<'_, WallTime>, kind: &str, n: usize, pool: &Pool) {
    let id = pool.ids[n / 2];
    let (mut from, mut to) = (WorkerStatus::Ready, WorkerStatus::NotReady);
    let mut epoch = MemoryStore::epoch(&pool.store);
    group.bench_with_input(BenchmarkId::new(kind, n), &n, |b, _| {
        b.iter(|| {
            epoch += 1;
            moved(&pool.store, epoch, black_box(id), from, to);
            (from, to) = (to, from);
        });
    });
    landed(&pool.store, epoch);
}

fn member_write(c: &mut Criterion) {
    let mut group = c.benchmark_group("policy_store_journal/member_write");
    group.sample_size(30);
    for (kind, journaled) in KINDS {
        for n in SIZES {
            let pool = pool_of(n, journaled);
            let id = pool.ids[n / 2];
            let now = Instant::now();
            let mut turn = 0i32;
            let mut epoch = MemoryStore::epoch(&pool.store);
            let mut revision = 1;
            group.bench_with_input(BenchmarkId::new(kind, n), &n, |b, _| {
                b.iter(|| {
                    turn = turn.wrapping_add(1);
                    epoch += 1;
                    revision += 1;
                    let row = row_of(facts(n / 2, turn), WorkerStatus::Ready, revision, now);
                    let refreshed = MembershipChange::Relabelled { id };
                    let store = &pool.store;
                    store.follow(Position::default(), epoch, refreshed, Some(black_box(row)));
                });
            });
            landed(&pool.store, epoch);
        }
    }
    group.finish();
}

fn read(c: &mut Criterion) {
    let mut group = c.benchmark_group("policy_store_journal/read");
    let pool = pool_of(64, true);
    let log = pool.log.as_ref().expect("the journaled pool's log");
    // All three reads use a full ring with another half ring written to force wraparound.
    let mut epoch = MemoryStore::epoch(&pool.store);
    for turn in 0..WATCHED + WATCHED / 2 {
        let (from, to) = if turn % 2 == 0 {
            (WorkerStatus::Ready, WorkerStatus::NotReady)
        } else {
            (WorkerStatus::NotReady, WorkerStatus::Ready)
        };
        epoch += 1;
        moved(&pool.store, epoch, pool.ids[0], from, to);
    }
    landed(&pool.store, epoch);
    // All positions must match the term set before the first write.
    let mut after = Position::default();
    after.seq = log.head().seq - 2_048;
    after.term = 1;
    for events in [16usize, 256] {
        let mut out = Vec::with_capacity(events);
        // Checked ahead of the timed id: a filtered run skips its routine.
        log.read(after, events, &mut out).expect("retained");
        assert_eq!(out.len(), events);
        group.bench_with_input(BenchmarkId::from_parameter(events), &events, |b, _| {
            b.iter(|| {
                log.read(black_box(after), events, &mut out)
                    .expect("retained");
                black_box(out.len())
            });
        });
    }
    let head = log.head();
    let mut out = Vec::with_capacity(16);
    log.read(head, 16, &mut out).expect("retained");
    assert!(out.is_empty(), "the reader is at the head");
    group.bench_function("watched_at_head", |b| {
        b.iter(|| {
            log.read(black_box(head), 16, &mut out).expect("retained");
            black_box(out.len())
        });
    });
    group.finish();
}

criterion_group!(benches, status_write, member_write, read);
criterion_main!(benches);
