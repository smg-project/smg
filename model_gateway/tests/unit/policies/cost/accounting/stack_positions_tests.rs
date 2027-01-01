use super::*;

#[test]
fn key_positions_stack_matches_key_positions_reverse_for_0_through_1025() {
    for n in 0..=1025usize {
        let (positions, len) = key_positions_stack(n);
        assert!(len <= MAX_KEY_POSITIONS, "n={n} len={len}");
        let got: Vec<usize> = positions[..len].iter().copied().rev().collect();
        let want: Vec<usize> = key_positions(n)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        assert_eq!(got, want, "reverse key positions mismatch for n={n}");
    }
    let (positions, len) = key_positions_stack(isize::MAX as usize);
    assert_eq!(len, MAX_KEY_POSITIONS);
    assert_eq!(positions[len - 1], isize::MAX as usize - 1);
}

#[test]
fn predicted_overlaps_deepest_match_across_1025_blocks() {
    let acc = OptimisticAccounting::new(Duration::from_secs(60));
    let full: Vec<u64> = (1..=1025).collect();
    acc.record_dispatch("w1", 0, &full[..256]);
    acc.record_dispatch("w2", 0, &full[..512]);
    acc.record_dispatch("w3", 0, &full);

    let mut got: Vec<(String, f64)> = acc
        .predicted_overlaps(&full)
        .into_iter()
        .map(|(url, depth)| (url.to_string(), depth))
        .collect();
    got.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        got,
        vec![
            ("w1".to_string(), 256.0),
            ("w2".to_string(), 512.0),
            ("w3".to_string(), 1025.0),
        ]
    );
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn predicted_overlaps_allocates_zero_bytes_on_miss() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let probe = bytes_allocated_during(|| {
        drop(std::hint::black_box(Vec::<usize>::with_capacity(16)));
    });
    assert!(
        probe >= 16 * size_of::<usize>() as u64,
        "jemalloc thread.allocatedp probe must observe allocations, got {probe}"
    );

    let acc = OptimisticAccounting::new(Duration::from_secs(60));
    let seeded: Vec<u64> = (1..=1025).collect();
    acc.record_dispatch("w1", 0, &seeded);
    let miss: Vec<u64> = (10_001..=11_025).collect();

    let bytes = bytes_allocated_during(|| {
        for _ in 0..16 {
            assert!(std::hint::black_box(acc.predicted_overlaps(&miss)).is_empty());
        }
    });
    assert_eq!(
        bytes, 0,
        "predicted_overlaps miss allocated {bytes} bytes across 16 calls"
    );
}
