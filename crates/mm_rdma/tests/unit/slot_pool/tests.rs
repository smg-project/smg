use super::*;

fn test_pool(n_slots: usize, slot_bytes: usize) -> SlotPool {
    let buf = vec![0u8; n_slots * slot_bytes].into_boxed_slice();
    let base = Box::into_raw(buf) as *mut u8 as usize;
    SlotPool::new(base, slot_bytes, n_slots)
}

fn bytes_at(addr: u64, len: usize) -> Vec<u8> {
    #[expect(
        unsafe_code,
        reason = "read bytes back from a NIXL slot address for gen verification"
    )]
    unsafe {
        std::slice::from_raw_parts(addr as *const u8, len).to_vec()
    }
}

#[test]
fn short_ttl_recycles_slot_under_a_live_descriptor() {
    let pool = test_pool(1, 64);
    let t0 = Instant::now();
    let img_a = b"AAAAAAAAAAAAAAAA";
    let (_slot_a, addr_a, _gen_a) = pool.lease_and_write(1, img_a, t0).expect("lease A");

    let freed = pool.reap_stale(t0 + Duration::from_secs(31), Duration::from_secs(30));
    assert_eq!(
        freed, 1,
        "30s TTL reclaims a slot still under a live descriptor"
    );

    let img_b = b"BBBBBBBBBBBBBBBB";
    let (_slot_b, addr_b, _gen_b) = pool
        .lease_and_write(2, img_b, t0 + Duration::from_secs(31))
        .expect("lease B");
    assert_eq!(addr_a, addr_b, "freed slot's address is reused");

    assert_eq!(
        bytes_at(addr_a + GEN_BYTES as u64, img_b.len()),
        img_b,
        "stale READ returns the WRONG image's payload (physical cross-wire remains)"
    );
}

#[test]
fn gen_guard_detects_recycled_slot() {
    let pool = test_pool(1, 64);
    let t0 = Instant::now();
    let img_a = b"AAAAAAAA";
    let (_a, addr_a, gen_a) = pool.lease_and_write(1, img_a, t0).expect("lease A");

    pool.reap_stale(t0 + Duration::from_secs(31), Duration::from_secs(30));
    let img_b = b"BBBBBBBB";
    let (_b, addr_b, gen_b) = pool
        .lease_and_write(2, img_b, t0 + Duration::from_secs(31))
        .expect("lease B");
    assert_eq!(addr_a, addr_b, "slot address is physically reused");
    assert_ne!(gen_a, gen_b, "each lease gets a fresh, larger generation");

    let hdr = u64::from_le_bytes(bytes_at(addr_a, GEN_BYTES).try_into().unwrap());
    let trl = u64::from_le_bytes(
        bytes_at(addr_a + (GEN_BYTES + img_b.len()) as u64, GEN_BYTES)
            .try_into()
            .unwrap(),
    );
    assert_eq!(hdr, gen_b);
    assert_eq!(trl, gen_b);
    assert_ne!(
        hdr, gen_a,
        "stamp != descriptor gen -> worker fails the key"
    );
}

#[test]
fn gen_framing_brackets_the_payload() {
    let pool = test_pool(1, 64);
    let t0 = Instant::now();
    let (_s, addr, gen) = pool.lease_and_write(7, b"PIXELS!!", t0).expect("lease");
    assert_eq!(
        u64::from_le_bytes(bytes_at(addr, GEN_BYTES).try_into().unwrap()),
        gen,
        "header stamp == gen"
    );
    assert_eq!(bytes_at(addr + GEN_BYTES as u64, 8), b"PIXELS!!", "payload");
    assert_eq!(
        u64::from_le_bytes(
            bytes_at(addr + (GEN_BYTES + 8) as u64, GEN_BYTES)
                .try_into()
                .unwrap()
        ),
        gen,
        "trailer stamp == gen"
    );
}

#[test]
fn derived_ttl_keeps_slot_through_worker_hold() {
    let pool = test_pool(1, 64);
    let t0 = Instant::now();
    let hold = Duration::from_secs(180);
    let ttl = hold + Duration::from_secs(30);
    let (_slot_a, addr_a, _gen_a) = pool
        .lease_and_write(1, b"AAAAAAAAAAAAAAAA", t0)
        .expect("lease A");

    let freed = pool.reap_stale(t0 + hold, ttl);
    assert_eq!(
        freed, 0,
        "ttl > worker hold must not reclaim within the hold"
    );

    assert!(
        pool.lease_and_write(2, b"BBBBBBBBBBBBBBBB", t0 + hold)
            .is_none(),
        "leased slot is not handed to a second image"
    );
    assert_eq!(
        bytes_at(addr_a + GEN_BYTES as u64, 16),
        b"AAAAAAAAAAAAAAAA",
        "the slot still holds key 1's pixels (payload at +GEN_BYTES) for its READ"
    );
}

#[test]
fn multi_slot_addresses_recycle_after_reclaim() {
    let pool = test_pool(2, 64);
    let t0 = Instant::now();
    let (_a, addr_a, _ga) = pool.lease_and_write(1, b"A", t0).unwrap();
    let (_b, addr_b, _gb) = pool.lease_and_write(2, b"B", t0).unwrap();
    assert_ne!(addr_a, addr_b, "distinct leases get distinct addresses");

    let freed = pool.reap_stale(t0 + Duration::from_secs(31), Duration::from_secs(30));
    assert_eq!(freed, 2);

    let (_c, addr_c, _gc) = pool
        .lease_and_write(3, b"C", t0 + Duration::from_secs(31))
        .unwrap();
    assert!(
        addr_c == addr_a || addr_c == addr_b,
        "a reclaimed address is reused by the next lease"
    );
}

#[test]
fn oversize_rejected_and_free_returns_slot() {
    let pool = test_pool(1, FRAME_OVERHEAD + 8);
    let t0 = Instant::now();
    assert!(
        pool.lease_and_write(1, &[0u8; 9], t0).is_none(),
        "payload + gen frame larger than a slot is rejected"
    );
    let (_s, _addr, _g) = pool
        .lease_and_write(1, &[1u8; 8], t0)
        .expect("fits exactly");
    assert!(
        pool.lease_and_write(2, &[2u8; 8], t0).is_none(),
        "pool now full"
    );
    pool.free_slot_key(1);
    assert!(
        pool.lease_and_write(2, &[2u8; 8], t0).is_some(),
        "freed slot is reusable"
    );
}

#[test]
fn slot_smaller_than_frame_overhead_rejects_empty_payload() {
    let tiny = test_pool(1, FRAME_OVERHEAD - 1);
    let t0 = Instant::now();
    assert!(
        tiny.lease_and_write(1, b"", t0).is_none(),
        "slot smaller than FRAME_OVERHEAD cannot hold even an empty framed payload"
    );

    let exact = test_pool(1, FRAME_OVERHEAD);
    assert!(
        exact.lease_and_write(1, b"x", t0).is_none(),
        "1-byte payload exceeds FRAME_OVERHEAD-sized slot"
    );
    assert!(
        exact.lease_and_write(1, b"", t0).is_some(),
        "empty payload fits a FRAME_OVERHEAD-sized slot exactly"
    );
}

#[test]
fn duplicate_slot_key_preserves_live_slot_and_recycles_unused_slot() {
    let t0 = Instant::now();

    let single = test_pool(1, 64);
    let (_s0, addr0, gen0) = single.lease_and_write(42, b"ONLY", t0).expect("lease 1");
    assert!(
        single
            .lease_and_write(42, b"DUP", t0 + Duration::from_secs(1))
            .is_none(),
        "duplicate key on full 1-slot pool returns None"
    );
    assert_eq!(bytes_at(addr0 + GEN_BYTES as u64, 4), b"ONLY");
    assert_eq!(
        u64::from_le_bytes(bytes_at(addr0, GEN_BYTES).try_into().unwrap()),
        gen0
    );

    let pool = test_pool(3, 64);
    let (slot_a, addr_a, gen_a) = pool.lease_and_write(42, b"FIRST", t0).expect("lease 1");
    assert!(
        pool.lease_and_write(42, b"SECOND", t0 + Duration::from_secs(1))
            .is_none(),
        "duplicate key must preserve the live lease and return None for inline fallback"
    );

    let (slot_b, addr_b, _gen_b) = pool
        .lease_and_write(43, b"THIRD", t0 + Duration::from_secs(2))
        .expect("second free slot available");
    let (slot_c, addr_c, _gen_c) = pool
        .lease_and_write(44, b"FOURTH", t0 + Duration::from_secs(3))
        .expect("unused slot from duplicate key must return to free pool");
    assert_ne!(slot_a, slot_b);
    assert_ne!(slot_a, slot_c);
    assert_ne!(slot_b, slot_c);
    assert_eq!(slot_b, 2, "unopened slot 2 precedes recycled slot 1 FIFO");
    assert_eq!(slot_c, 1, "unused slot 1 recycled at back of free queue");
    assert!(
        pool.lease_and_write(45, b"FIFTH", t0 + Duration::from_secs(4))
            .is_none(),
        "all three arena slots are now occupied"
    );

    assert_eq!(
        u64::from_le_bytes(bytes_at(addr_a, GEN_BYTES).try_into().unwrap()),
        gen_a,
        "original header generation stays intact until release"
    );
    assert_eq!(
        bytes_at(addr_a + GEN_BYTES as u64, 5),
        b"FIRST",
        "original payload stays intact until release"
    );
    assert_eq!(
        u64::from_le_bytes(
            bytes_at(addr_a + (GEN_BYTES + 5) as u64, GEN_BYTES)
                .try_into()
                .unwrap()
        ),
        gen_a,
        "original trailer generation stays intact until release"
    );
    assert_eq!(bytes_at(addr_b + GEN_BYTES as u64, 5), b"THIRD");
    assert_eq!(bytes_at(addr_c + GEN_BYTES as u64, 6), b"FOURTH");
    assert_eq!(
        pool.occupied.get(&42).expect("key 42 still occupied").at,
        t0,
        "original lease timestamp is preserved"
    );

    pool.free_slot_key(42);
    let (slot_d, addr_d, _gen_d) = pool
        .lease_and_write(45, b"FIFTH", t0 + Duration::from_secs(5))
        .expect("released original slot is reusable");
    assert_eq!(slot_d, slot_a);
    assert_eq!(addr_d, addr_a);

    for key in [43, 44, 45] {
        pool.free_slot_key(key);
    }
    let mut free_slots: Vec<u32> = pool.free.lock().iter().copied().collect();
    free_slots.sort_unstable();
    assert_eq!(free_slots, vec![0, 1, 2]);

    let raced = test_pool(4, 64);
    for round in 0..50 {
        let start = std::sync::Barrier::new(2);
        let (r1, r2) = std::thread::scope(|scope| {
            let t1 = scope.spawn(|| {
                start.wait();
                raced.lease_and_write(99, b"ALPHA", t0)
            });
            start.wait();
            let r2 = raced.lease_and_write(99, b"BETA!", t0);
            (t1.join().expect("t1"), r2)
        });
        let (payload, (_slot, addr, gen)) = match (r1, r2) {
            (Some(desc), None) => (b"ALPHA", desc),
            (None, Some(desc)) => (b"BETA!", desc),
            other => panic!("round {round}: expected exactly one winner, got {other:?}"),
        };
        assert_eq!(
            u64::from_le_bytes(bytes_at(addr, GEN_BYTES).try_into().unwrap()),
            gen
        );
        assert_eq!(bytes_at(addr + GEN_BYTES as u64, 5), payload);
        assert_eq!(
            u64::from_le_bytes(
                bytes_at(addr + (GEN_BYTES + 5) as u64, GEN_BYTES)
                    .try_into()
                    .unwrap()
            ),
            gen
        );
        assert_eq!(raced.occupied.len(), 1);
        assert_eq!(raced.free.lock().len(), 3);
        raced.free_slot_key(99);
        let mut all_free: Vec<u32> = raced.free.lock().iter().copied().collect();
        all_free.sort_unstable();
        assert_eq!(all_free, vec![0, 1, 2, 3]);
    }
}

#[test]
fn reap_stale_respects_exact_ttl_boundary_and_preserves_concurrent_release() {
    let boundary = test_pool(2, 64);
    let t0 = Instant::now();
    let ttl = Duration::from_secs(30);
    boundary.lease_and_write(1, b"OLD", t0).expect("key 1");
    boundary
        .lease_and_write(2, b"NEWER", t0 + Duration::from_nanos(1))
        .expect("key 2");
    assert_eq!(
        boundary.reap_stale(t0 + ttl, ttl),
        1,
        "only the key at elapsed == ttl is reaped; ttl - 1ns stays live"
    );
    assert!(
        boundary.lease_and_write(3, b"REUSE", t0 + ttl).is_some(),
        "reaped slot is reusable"
    );
    assert!(
        boundary.lease_and_write(4, b"FULL", t0 + ttl).is_none(),
        "key 2 still holds its slot"
    );

    let pool = test_pool(32, 64);
    let t_fresh = t0 + ttl + Duration::from_secs(1);

    for round in 0..100 {
        for key in 0..16_i64 {
            pool.lease_and_write(key, b"STALE", t0)
                .expect("seed stale slot");
        }
        let start = std::sync::Barrier::new(2);
        let reaped = std::thread::scope(|scope| {
            let reaper = scope.spawn(|| {
                start.wait();
                pool.reap_stale(t_fresh, ttl)
            });
            start.wait();
            for key in 0..16_i64 {
                pool.free_slot_key(key);
                pool.lease_and_write(key, b"FRESH", t_fresh)
                    .expect("re-lease fresh slot");
            }
            reaper.join().expect("reaper thread")
        });

        assert!(reaped <= 16);
        assert_eq!(
            pool.occupied.len(),
            16,
            "round {round}: reap_stale must not free a freshly re-leased slot"
        );
        assert_eq!(
            pool.free.lock().len(),
            16,
            "round {round}: free + occupied must conserve all 32 arena slots"
        );
        assert_eq!(
            pool.reap_stale(t_fresh, ttl),
            0,
            "round {round}: no re-leased key is stale at t_fresh"
        );
        for key in 0..16_i64 {
            pool.free_slot_key(key);
        }
        let mut free_slots: Vec<u32> = pool.free.lock().iter().copied().collect();
        free_slots.sort_unstable();
        assert_eq!(
            free_slots,
            (0..32_u32).collect::<Vec<_>>(),
            "round {round}: every arena slot index appears exactly once"
        );
    }
}

#[test]
fn reap_if_stale_skips_missing_and_fresh_entries() {
    let pool = test_pool(3, 64);
    let t0 = Instant::now();
    let ttl = Duration::from_secs(30);
    let t_reap = t0 + ttl;

    assert!(
        !pool.reap_if_stale(99, t_reap, ttl),
        "already-freed key is not reaped or counted"
    );
    assert_eq!(pool.free.lock().len(), 3);

    let (_s1, addr_fresh, _) = pool
        .lease_and_write(1, b"FRESH", t0 + Duration::from_nanos(1))
        .expect("fresh");
    let (_s2, _addr_future, _) = pool
        .lease_and_write(2, b"FUTURE", t_reap + Duration::from_secs(1))
        .expect("future");
    let (_s3, _addr_exact, _) = pool.lease_and_write(3, b"EXACT", t0).expect("exact");

    assert!(
        !pool.reap_if_stale(1, t_reap, ttl),
        "key with elapsed == ttl - 1ns stays live"
    );
    assert!(
        !pool.reap_if_stale(2, t_reap, ttl),
        "key newer than reap timestamp stays live"
    );
    assert_eq!(pool.free.lock().len(), 0);
    assert_eq!(bytes_at(addr_fresh + GEN_BYTES as u64, 5), b"FRESH");

    assert!(
        pool.reap_if_stale(3, t_reap, ttl),
        "key at exact elapsed == ttl is reaped"
    );
    assert!(
        !pool.reap_if_stale(3, t_reap, ttl),
        "second reap of the same key does not double-free or recount"
    );
    assert_eq!(pool.free.lock().len(), 1);
    assert!(
        pool.reap_if_stale(1, t_reap + Duration::from_secs(5), ttl),
        "key past ttl is reaped"
    );
    assert_eq!(pool.free.lock().len(), 2);
}
