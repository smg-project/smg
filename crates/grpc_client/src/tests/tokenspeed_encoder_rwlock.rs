use std::{
    sync::{mpsc, Barrier, Mutex},
    thread,
    time::Duration,
};

use super::*;

static TEST_ISOLATION: Mutex<()> = Mutex::new(());

fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("build current-thread runtime")
        .block_on(fut)
}

#[test]
fn cached_hit_proceeds_while_another_thread_holds_read_lock() {
    let _iso = TEST_ISOLATION
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let endpoint = "grpc://encoder-rwlock-shared-read:50051";
    let dial = EngineDial::for_key(Some("shared-read-key"));
    let seed = block_on(TokenSpeedEncoderClient::connect_cached_with(
        endpoint, &dial,
    ))
    .expect("seed cached pool");
    drop(seed);

    let mut observed_concurrent_read = false;
    for _ in 0..50 {
        let read_guard = channel_cache().read().expect("read lock");
        let (tx, rx) = mpsc::channel();
        let dial_bg = dial.clone();
        let handle = thread::spawn(move || {
            let res = block_on(TokenSpeedEncoderClient::connect_cached_with(
                endpoint, &dial_bg,
            ));
            let _ = tx.send(res.is_ok());
        });

        if let Ok(ok) = rx.recv_timeout(Duration::from_millis(50)) {
            assert!(ok, "cached hit must succeed");
            observed_concurrent_read = true;
            drop(read_guard);
            handle.join().unwrap();
            break;
        }
        drop(read_guard);
        let ok = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("reader completes after releasing read lock");
        assert!(ok, "cached hit must succeed");
        handle.join().unwrap();
    }
    assert!(
        observed_concurrent_read,
        "cached hit must succeed while another thread holds a read guard"
    );

    TokenSpeedEncoderClient::forget_cached(endpoint);
    assert!(!channel_cache()
        .read()
        .expect("read lock")
        .contains_key(endpoint));
}

#[test]
fn concurrent_cold_miss_burst_shares_single_pool_and_round_robins() {
    let _iso = TEST_ISOLATION
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let endpoint = "grpc://encoder-rwlock-cold-burst:50051";
    TokenSpeedEncoderClient::forget_cached(endpoint);
    let dial = EngineDial::for_key(Some("burst-key"));
    let barrier = Arc::new(Barrier::new(8));

    let clients: Vec<TokenSpeedEncoderClient> = thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let b = Arc::clone(&barrier);
                let d = dial.clone();
                scope.spawn(move || {
                    b.wait();
                    block_on(TokenSpeedEncoderClient::connect_cached_with(endpoint, &d))
                        .expect("burst connect")
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    {
        let cache = channel_cache().read().expect("read lock");
        let pool = cache.get(endpoint).expect("single cached pool");
        assert_eq!(pool.channels.len(), ENCODE_CONNS_PER_ENDPOINT);
        let held_refs: usize = pool
            .channels
            .iter()
            .map(|ch| Arc::strong_count(ch) - 1)
            .sum();
        assert_eq!(
            held_refs,
            clients.len(),
            "all concurrent cold-miss callers must share the one cached pool"
        );
    }
    drop(clients);

    let rr_count = ENCODE_CONNS_PER_ENDPOINT * 4;
    let rr_clients: Vec<_> = (0..rr_count)
        .map(|_| {
            block_on(TokenSpeedEncoderClient::connect_cached_with(
                endpoint, &dial,
            ))
            .expect("round-robin hit")
        })
        .collect();
    {
        let cache = channel_cache().read().expect("read lock");
        let pool = cache.get(endpoint).expect("cached pool");
        let total_refs: usize = pool
            .channels
            .iter()
            .map(|ch| Arc::strong_count(ch) - 1)
            .sum();
        assert_eq!(total_refs, rr_count);
        for (idx, ch) in pool.channels.iter().enumerate() {
            assert!(
                Arc::strong_count(ch) > 1,
                "round-robin slot {idx} received no client across {rr_count} hits"
            );
        }
    }
    drop(rr_clients);
    TokenSpeedEncoderClient::forget_cached(endpoint);
}

#[test]
fn concurrent_eight_thread_hits_key_rotation_and_forget_stay_consistent() {
    let _iso = TEST_ISOLATION
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let endpoints = [
        "grpc://encoder-rwlock-stress-0:50051",
        "grpc://encoder-rwlock-stress-1:50051",
        "grpc://encoder-rwlock-stress-2:50051",
        "grpc://encoder-rwlock-stress-3:50051",
    ];
    for ep in endpoints {
        TokenSpeedEncoderClient::forget_cached(ep);
    }

    let barrier = Arc::new(Barrier::new(8));
    let (done_tx, done_rx) = mpsc::channel();
    let mut handles = Vec::with_capacity(8);

    for reader_id in 0..5usize {
        let b = Arc::clone(&barrier);
        let tx = done_tx.clone();
        handles.push(thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("runtime");
            let dials = [
                EngineDial::for_key(Some("key-a")),
                EngineDial::for_key(Some("key-b")),
                EngineDial::default(),
            ];
            b.wait();
            for iter in 0..300usize {
                let ep = endpoints[(iter + reader_id) % endpoints.len()];
                let dial = &dials[(iter + reader_id) % dials.len()];
                rt.block_on(TokenSpeedEncoderClient::connect_cached_with(ep, dial))
                    .expect("valid reader connect");
            }
            let _ = tx.send(());
        }));
    }

    for rot_id in 0..2usize {
        let b = Arc::clone(&barrier);
        let tx = done_tx.clone();
        handles.push(thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("runtime");
            let bad = EngineDial::for_key(Some("bad-secret-key "));
            let good_a = EngineDial::for_key(Some("key-a"));
            let good_b = EngineDial::for_key(Some("key-b"));
            b.wait();
            for iter in 0..150usize {
                let ep = endpoints[(iter + rot_id) % endpoints.len()];
                let err = rt
                    .block_on(TokenSpeedEncoderClient::connect_cached_with(ep, &bad))
                    .err()
                    .expect("malformed key rejected");
                assert!(!err.to_string().contains("bad-secret-key"));
                let dial = if (iter + rot_id) % 2 == 0 {
                    &good_a
                } else {
                    &good_b
                };
                rt.block_on(TokenSpeedEncoderClient::connect_cached_with(ep, dial))
                    .expect("key rotation connect");
            }
            let _ = tx.send(());
        }));
    }

    {
        let b = Arc::clone(&barrier);
        let tx = done_tx.clone();
        handles.push(thread::spawn(move || {
            b.wait();
            for iter in 0..200usize {
                TokenSpeedEncoderClient::forget_cached(endpoints[iter % endpoints.len()]);
            }
            let _ = tx.send(());
        }));
    }
    drop(done_tx);

    for _ in 0..8 {
        done_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("8-thread RwLock cache stress must not deadlock");
    }
    for h in handles {
        h.join().unwrap();
    }

    for ep in endpoints {
        TokenSpeedEncoderClient::forget_cached(ep);
        assert!(!channel_cache().read().expect("read lock").contains_key(ep));
    }
}
