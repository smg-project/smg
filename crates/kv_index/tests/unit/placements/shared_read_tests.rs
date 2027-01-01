//! Shared read-guard fast path, expiry upgrade, and concurrency tests for `live_holders_in`.

#[cfg(not(miri))]
use std::sync::Barrier;
use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Condvar, Mutex,
    },
    thread,
};

use super::*;

const OVERLAP_ROUNDS: usize = if cfg!(miri) { 1 } else { 20 };
#[cfg(not(miri))]
const READERS: usize = 6;
#[cfg(not(miri))]
const WRITERS: usize = 2;
#[cfg(not(miri))]
const READER_MIN_ITERS: usize = 200;
#[cfg(not(miri))]
const WRITE_ITERS: usize = 300;

fn key_of(tokens: &[u32]) -> (usize, u64) {
    (tokens.len(), hash_token_head(NONE, tokens))
}

fn names(holders: &[PlacementHolder]) -> Vec<String> {
    let mut urls: Vec<String> = holders.iter().map(|h| h.worker_url.clone()).collect();
    urls.sort();
    urls
}

fn assert_two_readers_overlap(
    read_one: impl Fn(&mut dyn FnMut(&[PlacementHolder]) -> usize) -> Option<usize> + Sync,
    expected_len: usize,
) {
    let gate = (Mutex::new(0usize), Condvar::new());
    let both_entered = AtomicBool::new(true);
    let results: (Option<usize>, Option<usize>) = thread::scope(|scope| {
        let spawn = || {
            scope.spawn(|| {
                read_one(&mut |holders| {
                    let (lock, cvar) = &gate;
                    let mut arrived = lock.lock().unwrap();
                    *arrived += 1;
                    cvar.notify_all();
                    let (guard, _) = cvar
                        .wait_timeout_while(arrived, Duration::from_secs(5), |n| *n < 2)
                        .unwrap();
                    if *guard < 2 {
                        both_entered.store(false, Ordering::Release);
                    }
                    holders.len()
                })
            })
        };
        let a = spawn();
        let b = spawn();
        (a.join().unwrap(), b.join().unwrap())
    });
    assert!(
        both_entered.load(Ordering::Acquire),
        "second reader did not enter live_holders_in while the first still held its guard"
    );
    assert_eq!(results, (Some(expected_len), Some(expected_len)));
}

#[test]
fn live_holders_in_covers_fast_path_partial_expiry_all_expired_and_empty_key() {
    let map = PlacementMap::new();
    let tokens: Vec<u32> = (0..16).collect();
    let key = key_of(&tokens);
    let start = Instant::now();
    let at = |secs: u64| start + Duration::from_secs(secs);

    // Missing key: returns None without invoking closure.
    let called = AtomicUsize::new(0);
    let missing = live_holders_in(&map, key, start, TTL, |_| {
        called.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(missing, None);
    assert_eq!(called.load(Ordering::Relaxed), 0);

    // Record three holders at distinct timestamps: t=0, t=1, t=10.
    record_in(&map, NONE, &tokens, &[16], "w1", at(0), TTL);
    record_in(&map, NONE, &tokens, &[16], "w2", at(1), TTL);
    record_in(&map, NONE, &tokens, &[16], "w3", at(10), TTL);

    // All-live fast path, including saturating `now < h.last_touch` and exact `age == ttl`.
    assert_eq!(
        live_holders_in(&map, key, at(0), TTL, names),
        Some(vec!["w1".into(), "w2".into(), "w3".into()])
    );
    assert_eq!(
        live_holders_in(&map, key, start + TTL, TTL, names),
        Some(vec!["w1".into(), "w2".into(), "w3".into()])
    );

    // Partial expiry at t = 1 + TTL: w1 (age TTL + 1s) expires, w2 (age == TTL) and w3 (age < TTL) stay.
    let partial_now = at(1) + TTL;
    assert_eq!(
        live_holders_in(&map, key, partial_now, TTL, names),
        Some(vec!["w2".into(), "w3".into()])
    );
    assert_eq!(
        names(&map.get(&key).unwrap()),
        vec!["w2".to_string(), "w3".to_string()]
    );

    // All-expired: upgrades, prunes all holders, returns Some([]) while leaving empty key for sweep.
    let all_expired_now = at(10) + TTL + Duration::from_nanos(1);
    assert_eq!(
        live_holders_in(&map, key, all_expired_now, TTL, names),
        Some(Vec::new())
    );
    assert_eq!(map.len(), 1);
    assert!(map.get(&key).unwrap().is_empty());

    // Already-empty key takes the shared fast path and still returns Some([]).
    assert_eq!(
        live_holders_in(&map, key, all_expired_now, TTL, names),
        Some(Vec::new())
    );
}

#[test]
fn two_readers_enter_live_holders_in_concurrently_on_the_same_hot_key() {
    let store = ModelPlacements::new();
    let tokens: Vec<u32> = (0..16).collect();
    let key = key_of(&tokens);
    let start = Instant::now();
    store.record("m", NONE, &tokens, &[16], "w1", start, TTL);
    store.record("m", NONE, &tokens, &[16], "w2", start, TTL);
    let map = store.get("m").unwrap();

    for round in 0..OVERLAP_ROUNDS {
        let now = match round % 3 {
            0 => start,
            1 => start + Duration::from_secs(1),
            _ => start + TTL,
        };
        assert_two_readers_overlap(|with| live_holders_in(&map, key, now, TTL, with), 2);
    }

    // ModelPlacements::live_holders shares the read guard too.
    assert_two_readers_overlap(
        |with| store.live_holders("m", key, start + Duration::from_secs(5), TTL, with),
        2,
    );

    // Already-empty key also stays on the shared read guard.
    let expired = start + TTL + Duration::from_secs(1);
    assert_eq!(
        live_holders_in(&map, key, expired, TTL, |h| h.len()),
        Some(0)
    );
    assert_two_readers_overlap(|with| live_holders_in(&map, key, expired, TTL, with), 0);
}

// parking_lot_core 0.9.12 futex syscall signature fails Miri when DashMap threads park
#[cfg(not(miri))]
#[test]
fn concurrent_expiry_pruning_removal_and_reinsert_stays_consistent() {
    let store = Arc::new(ModelPlacements::new());
    let tokens: Vec<u32> = (0..16).collect();
    let key = key_of(&tokens);
    let base = Instant::now();
    let short_ttl = Duration::from_secs(10);
    store.record("m", NONE, &tokens, &[16], "w0", base, short_ttl);
    let map = store.get("m").unwrap();

    let barrier = Arc::new(Barrier::new(READERS + WRITERS));
    let stop = Arc::new(AtomicBool::new(false));
    let non_empty = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::with_capacity(READERS + WRITERS);

    for reader_id in 0..READERS {
        let (m, b, s, ne) = (
            Arc::clone(&map),
            Arc::clone(&barrier),
            Arc::clone(&stop),
            Arc::clone(&non_empty),
        );
        let start = base;
        handles.push(thread::spawn(move || {
            b.wait();
            let mut iter = 0usize;
            while !s.load(Ordering::Relaxed) || iter < READER_MIN_ITERS {
                let now = start + Duration::from_secs(((iter + reader_id) % 30) as u64);
                let invocations = AtomicUsize::new(0);
                let res = live_holders_in(&m, key, now, short_ttl, |holders| {
                    invocations.fetch_add(1, Ordering::Relaxed);
                    for h in holders {
                        assert!(
                            now.duration_since(h.last_touch) <= short_ttl,
                            "observed expired holder"
                        );
                    }
                    holders.len()
                });
                assert!(invocations.load(Ordering::Relaxed) <= 1);
                if res.is_none() {
                    assert_eq!(invocations.load(Ordering::Relaxed), 0);
                } else if res.is_some_and(|n| n > 0) {
                    ne.fetch_add(1, Ordering::Relaxed);
                }
                iter += 1;
            }
        }));
    }

    for writer_id in 0..WRITERS {
        let (st, m, b) = (Arc::clone(&store), Arc::clone(&map), Arc::clone(&barrier));
        let toks = tokens.clone();
        let start = base;
        handles.push(thread::spawn(move || {
            b.wait();
            let worker = format!("w{writer_id}");
            for iter in 0..WRITE_ITERS {
                let now = start + Duration::from_secs((iter % 30) as u64);
                match iter % 5 {
                    0..=2 => record_in(&m, NONE, &toks, &[16], &worker, now, short_ttl),
                    3 => {
                        st.sweep(short_ttl, now, |_, _| {});
                    }
                    _ => st.remove_worker(&worker),
                }
            }
            record_in(
                &m,
                NONE,
                &toks,
                &[16],
                &worker,
                start + Duration::from_secs(30),
                short_ttl,
            );
        }));
    }

    for h in handles.drain(READERS..) {
        h.join().unwrap();
    }
    stop.store(true, Ordering::Relaxed);
    for h in handles {
        h.join().unwrap();
    }
    assert!(non_empty.load(Ordering::Relaxed) > 0);
    assert_eq!(
        live_holders_in(&map, key, base + Duration::from_secs(29), short_ttl, names),
        Some(vec!["w0".into(), "w1".into()])
    );
}
