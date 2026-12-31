use super::*;

fn reference_cut(sizes: &[u32], workers: usize, away: &[u32]) -> Vec<Range> {
    let mut sorted = sizes.to_vec();
    sorted.sort_unstable();
    let total: u64 = sorted.iter().map(|&s| u64::from(s)).sum();
    let share = total / workers as u64;
    let mut classes_left = sorted.chunk_by(|a, b| a == b).count();
    let mut classes = sorted.chunk_by(|a, b| a == b).filter_map(|class| {
        Some((
            *class.first()?,
            class.iter().map(|&size| u64::from(size)).sum::<u64>(),
        ))
    });
    let mut ranges = Vec::new();
    let mut lower = 0u32;
    for (place, member) in (0..workers).zip(Pool::in_order(away, workers)) {
        if place + 1 == workers {
            ranges.push(Range {
                member,
                lower,
                upper: u32::MAX,
            });
            break;
        }
        let after = workers - place - 1;
        let mut taken = 0u64;
        let mut upper = None;
        for (size, tokens) in classes.by_ref() {
            taken = taken.saturating_add(tokens);
            upper = Some(size);
            classes_left -= 1;
            if taken >= share || classes_left <= after {
                break;
            }
        }
        if let Some(size) = upper {
            ranges.push(Range {
                member,
                lower,
                upper: size,
            });
            lower = size.saturating_add(1);
        }
    }
    ranges
}

#[test]
fn non_finite_and_sub_unit_rel_threshold_fall_back_to_default() {
    for bad in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1.0,
        0.0,
        0.5,
        0.999,
    ] {
        // Default rel_threshold is 1.5: [100, 66, 80] (abs=32 -> diff 34 > 32, 100 > 99) spills;
        // [100, 67, 80] (diff 33 > 32, 100 <= 100.5) stays on the owner.
        let (spill_scorer, spill_pool) = booked(32, bad, &[100, 66, 80]);
        assert_eq!(
            led(&spill_scorer, &spill_pool, 0, SECOND),
            Some(1),
            "bad rel_threshold={bad} must fall back to 1.5 and spill on [100, 66, 80]"
        );

        let (hold_scorer, hold_pool) = booked(32, bad, &[100, 67, 80]);
        assert_eq!(
            led(&hold_scorer, &hold_pool, 0, SECOND),
            Some(0),
            "bad rel_threshold={bad} must fall back to 1.5 and hold on [100, 67, 80]"
        );
    }

    // Boundary 1.0 is accepted (spills at [100, 67, 80], where default 1.5 would hold).
    let (at_one, pool_one) = booked(32, 1.0, &[100, 67, 80]);
    assert_eq!(led(&at_one, &pool_one, 0, SECOND), Some(1));

    // Valid threshold above default is preserved (holds at [100, 66, 80], where 1.5 spills).
    let (high, pool_high) = booked(32, 2.0, &[100, 66, 80]);
    assert_eq!(led(&high, &pool_high, 0, SECOND), Some(0));
}

#[test]
fn single_pass_pool_cut_matches_reference_across_pool_sizes_and_shapes() {
    let mut skewed = Vec::new();
    skewed.extend(std::iter::repeat_n(16u32, 200));
    skewed.extend(std::iter::repeat_n(64u32, 80));
    skewed.extend(std::iter::repeat_n(512u32, 20));
    skewed.extend(std::iter::repeat_n(4096u32, 5));

    let uniform: Vec<u32> = (0..256u32).map(|i| (i * 17) % 128 + 1).collect();
    let large: Vec<u32> = std::iter::repeat_n(u32::MAX / 4, 32)
        .chain(std::iter::repeat_n(u32::MAX, 4))
        .collect();

    let shapes: &[(&str, &[u32])] = &[
        ("single", &[128]),
        ("all_equal", &[512; 64]),
        ("two_classes", &[100, 100, 100, 900, 900]),
        ("uniform", &uniform),
        ("skewed", &skewed),
        ("large", &large),
    ];

    for workers in [1usize, 2, 3, 4, 8, 16, 32, 64] {
        let mut p = Pool::new();
        for i in 0..workers {
            p.members.push(Member {
                id: WorkerId(i as u64),
                load: 0,
                seat: 0,
            });
        }
        // Empty window is a no-op.
        p.cut();
        assert!(p.ranges.is_empty());

        // Exercise consecutive cuts on the same Pool to verify `classes` is cleared each cut.
        for &(label, sizes) in shapes {
            p.window.clear();
            p.total = 0;
            p.cut_for = 0;
            for &tokens in sizes {
                p.window.push_back(Booking {
                    tokens,
                    member: 0,
                    at_micros: SECOND,
                });
                p.total = p.total.saturating_add(u64::from(tokens));
            }
            p.cut();
            let expected = reference_cut(sizes, workers, &p.away);
            assert_eq!(
                p.ranges, expected,
                "ranges mismatch for workers={workers} shape={label}"
            );
            assert_eq!(
                p.open, expected,
                "open ranges mismatch for workers={workers} shape={label}"
            );
            assert_eq!(p.cut_for, p.total / workers as u64);
        }
    }
}
