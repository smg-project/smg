use super::*;

/// Pair masks keep pool positions. If liveness alone rules out a whole side, its veto is lifted.
#[test]
fn a_mask_is_read_by_where_each_row_stood() {
    let engine = engine();
    let open = Constraints::default();
    let (first, second, third) = (masking(&[0]), masking(&[1]), masking(&[2]));
    // A mask on an excluded row must not shift to the first admitted row.
    let mut narrowed = Bed::new();
    narrowed.prefills = (0..3)
        .map(|at| row(at, Role::Prefill, 1, 9 * (at / 2)))
        .collect();
    narrowed.prefill_classes = vec![2, 1, 1];
    narrowed.decodes = (0..3)
        .map(|at| row(at, Role::Decode, 1, 9 * (at / 2)))
        .collect();
    narrowed.decodes[0].vision = false;
    narrowed.decode_images = true;
    let (facts, _) = narrowed.asked();
    let pair = |sides: [&Constraints<'_>; 3]| {
        pair_of(&decide_under(&narrowed, &engine, &facts, narrowed.pools(), sides).0)
    };
    assert_eq!(pair([&open; 3]), (1, 1));
    assert_eq!(pair([&first, &open, &open]), (1, 1));
    assert_eq!(pair([&open, &first, &open]), (1, 1));
    assert_eq!(pair([&second, &open, &open]), (2, 1));
    assert_eq!(pair([&open, &second, &open]), (1, 2));
    assert_eq!(pair([&third, &third, &open]), (1, 1));
    let both = masking(&[0, 1]);
    assert_eq!(pair([&both, &both, &open]), (2, 2));
    let mut offered = Bed::new();
    offered.encoders = (0..3)
        .map(|at| row(at, Role::Encode, 0, 9 * (at % 2)))
        .collect();
    offered.facts = vec![pushing(1), pushing(1), pushing(2)];
    let encoder = |mask: &Constraints<'_>| {
        let sides = [&open, &open, mask];
        let (decision, placed) = decide_under(&offered, &engine, &facts, offered.pools(), sides);
        assert!(decision.pick().is_some(), "a pick, not {decision:?}");
        placed.encoders().first().map(|target| target.position)
    };
    assert_eq!(encoder(&open), Some(0));
    assert_eq!(encoder(&first), Some(1));
    assert_eq!(encoder(&second), Some(0));
    assert_eq!(encoder(&third), Some(0));
    let mut whole = Bed::new();
    whole.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 9)];
    whole.prefill_classes = vec![1, 1];
    whole.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 1, 9)];
    for (sides, pair) in [
        ([&first, &open, &open], (1, 0)),
        ([&open, &first, &open], (0, 1)),
    ] {
        let (decision, _) = decide_under(&whole, &engine, &facts, whole.pools(), sides);
        assert_eq!(pair_of(&decision), pair);
    }
}

/// Only the soft filter reads the mask, so a masked encoder can still be offered.
fn masked_softly() -> Engine {
    let mut engine = engine();
    let encode = engine
        .binding("m", Phase::Prefill)
        .and_then(|binding| match binding.plan {
            Plan::Epd { encode } => Some(usize::from(encode)),
            Plan::Single | Plan::PdPair => None,
        })
        .expect("the epd plan");
    let filters = &mut own(&mut engine.profiles[encode]).filters;
    filters.retain(|filter| filter.name() != "healthy");
    filters.push(Box::new(MaskedSoftly));
    engine.marks[encode] = framework::Marks::of(&engine.profiles[encode], engine.orders[encode]);
    refold(&mut engine);
    engine
}

#[test]
fn a_mask_numbered_anew_is_forgotten_by_the_next_decision() {
    let engine = masked_softly();
    let mut bed = Bed::new();
    bed.encoders = [0, 0, 5, 9]
        .into_iter()
        .zip(0..)
        .map(|(load, at)| row(at, Role::Encode, 0, load))
        .collect();
    bed.facts = vec![pushing(2), pushing(1), pushing(1), pushing(1)];
    let (facts, pool) = bed.asked();
    let encode = EncodePool {
        encoders: &bed.encoders,
        facts: &bed.facts,
        prefill_classes: &bed.prefill_classes,
        affinity: &bed.encode_affinity,
        ..EncodePool::default()
    };
    let items = EncodeItems {
        keys: &bed.keys,
        one: bed.one,
        references: bed.references,
        decode_images: bed.decode_images,
        ring: None,
    };
    let open = Constraints::default();
    let (mut scratch, mut placed) = (Scratch::new(), EncodePlaced::new());
    let mut encoder = |mask: &[u32]| {
        let (cx, pools) = (masking(mask), bed.pools());
        let decision = engine.decide_encode_pair(
            &facts,
            &pool,
            pools,
            encode,
            items,
            &open,
            &open,
            &cx,
            &mut scratch,
            &mut placed,
        );
        assert!(decision.pick().is_some(), "a pick, not {decision:?}");
        placed.encoders().first().map(|target| target.position)
    };
    // A stale mask would leave only the busiest encoder for the second decision.
    assert_eq!(encoder(&[1]), Some(2));
    assert_eq!(encoder(&[2]), Some(1));
    assert_eq!(encoder(&[]), Some(1));
}

#[derive(Debug)]
struct MaskedSoftly;

impl framework::Filter for MaskedSoftly {
    fn name(&self) -> &'static str {
        "masked-softly"
    }

    fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, cx: &Constraints<'_>) -> bool {
        !cx.masks(row.position)
    }

    fn soft(&self) -> bool {
        true
    }
}

#[test]
fn a_mask_is_numbered_with_the_encoders_offered() {
    let engine = masked_softly();
    // Pool row 1 becomes row 0 among the offered encoders. Its mask must move with it.
    let mut bed = Bed::new();
    bed.encoders = (0..3)
        .map(|at| row(at, Role::Encode, 0, 9 * (at / 2)))
        .collect();
    bed.facts = vec![pushing(2), pushing(1), pushing(1)];
    let (facts, _) = bed.asked();
    let (open, masked) = (Constraints::default(), masking(&[1]));
    let sides = [&open, &open, &masked];
    let (decision, placed) = decide_under(&bed, &engine, &facts, bed.pools(), sides);
    assert!(decision.pick().is_some(), "a pick, not {decision:?}");
    assert_eq!(placed.encoders().first().map(|t| t.position), Some(2));
}

/// Offering the whole pool preserves even mask entries outside the pool.
#[test]
fn a_mask_over_every_encoder_offered_is_read_as_it_is_handed() {
    let mut engine = engine();
    let notes = noting(&mut engine);
    let encode = engine
        .binding("m", Phase::Prefill)
        .and_then(|binding| match binding.plan {
            Plan::Epd { encode } => Some(usize::from(encode)),
            Plan::Single | Plan::PdPair => None,
        })
        .expect("the epd plan");
    let filters = &mut own(&mut engine.profiles[encode]).filters;
    filters.retain(|filter| filter.name() != "healthy");
    engine.marks[encode] = framework::Marks::of(&engine.profiles[encode], engine.orders[encode]);
    refold(&mut engine);
    let mut bed = Bed::new();
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 0)];
    bed.facts = vec![pushing(1), pushing(1)];
    let (facts, _) = bed.asked();
    let (open, masked) = (Constraints::default(), masking(&[1, 9]));
    let sides = [&open, &open, &masked];
    let (decision, _) = decide_under(&bed, &engine, &facts, bed.pools(), sides);
    assert!(decision.pick().is_some(), "a pick, not {decision:?}");
    let read = noted_under(&notes, Phase::Encode);
    assert_eq!(read.iter().map(|note| note.at).collect::<Vec<_>>(), [0, 1]);
    assert!(read.iter().all(|note| note.mask == [1, 9]), "{read:?}");
}

/// A mask without a hold excludes no row through this filter.
#[derive(Debug)]
struct HeldOut {
    soft: bool,
}

impl framework::Filter for HeldOut {
    fn name(&self) -> &'static str {
        "held-out"
    }

    fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, cx: &Constraints<'_>) -> bool {
        cx.held.binary_search(&row.position).is_err()
    }

    fn soft(&self) -> bool {
        self.soft
    }
}

#[test]
fn the_held_rows_of_a_mask_are_numbered_with_it() {
    let mut engine = engine();
    let binding = engine.binding("m", Phase::Prefill).expect("the binding");
    let Plan::Epd { encode } = binding.plan else {
        panic!("the epd plan");
    };
    let decode = binding.decode_profile.unwrap_or(binding.profile);
    for (profile, soft) in [(binding.profile, false), (decode, false), (encode, true)] {
        let profile = usize::from(profile);
        let filters = &mut own(&mut engine.profiles[profile]).filters;
        filters.retain(|filter| filter.name() != "healthy");
        filters.push(Box::new(HeldOut { soft }));
        engine.marks[profile] =
            framework::Marks::of(&engine.profiles[profile], engine.orders[profile]);
    }
    refold(&mut engine);
    let open = Constraints::default();
    let (masked, held) = (
        masking(&[1]),
        Constraints {
            stalled: &[1],
            held: &[1],
            ..Constraints::default()
        },
    );
    // The held row has pool index 1 on both sides but comes first among admitted rows.
    let mut narrowed = Bed::new();
    narrowed.prefills = (0..3)
        .map(|at| row(at, Role::Prefill, 1, 9 * (at / 2)))
        .collect();
    narrowed.prefill_classes = vec![2, 1, 1];
    narrowed.decodes = (0..3)
        .map(|at| row(at, Role::Decode, 1, 9 * (at / 2)))
        .collect();
    narrowed.decodes[0].vision = false;
    narrowed.decode_images = true;
    let (facts, _) = narrowed.asked();
    let pair = |sides: [&Constraints<'_>; 3]| {
        pair_of(&decide_under(&narrowed, &engine, &facts, narrowed.pools(), sides).0)
    };
    assert_eq!(pair([&open; 3]), (1, 1));
    assert_eq!(pair([&masked, &masked, &open]), (1, 1));
    assert_eq!(pair([&held, &open, &open]), (2, 1));
    assert_eq!(pair([&open, &held, &open]), (1, 2));
    let mut bed = Bed::new();
    bed.encoders = (0..3)
        .map(|at| row(at, Role::Encode, 0, 9 * (at / 2)))
        .collect();
    bed.facts = vec![pushing(2), pushing(1), pushing(1)];
    let (facts, pool) = bed.asked();
    let encoder = |side: &Constraints<'_>| {
        let sides = [&open, &open, side];
        let (decision, placed) = decide_under(&bed, &engine, &facts, bed.pools(), sides);
        assert!(decision.pick().is_some(), "a pick, not {decision:?}");
        placed.encoders().first().map(|target| target.position)
    };
    assert_eq!(encoder(&masked), Some(1));
    assert_eq!(encoder(&held), Some(2));
    // Reusing scratch must not carry a hold into a decision with just a mask.
    let encode = EncodePool {
        encoders: &bed.encoders,
        facts: &bed.facts,
        prefill_classes: &bed.prefill_classes,
        affinity: &bed.encode_affinity,
        ..EncodePool::default()
    };
    let items = EncodeItems {
        keys: &bed.keys,
        one: bed.one,
        references: bed.references,
        decode_images: bed.decode_images,
        ring: None,
    };
    let (mut scratch, mut placed) = (Scratch::new(), EncodePlaced::new());
    let mut through = |cx: &Constraints<'_>| {
        let decision = engine.decide_encode_pair(
            &facts,
            &pool,
            bed.pools(),
            encode,
            items,
            &open,
            &open,
            cx,
            &mut scratch,
            &mut placed,
        );
        assert!(decision.pick().is_some(), "a pick, not {decision:?}");
        placed.encoders().first().map(|target| target.position)
    };
    assert_eq!(through(&held), Some(2));
    assert_eq!(through(&masked), Some(1));
}

/// The first hold reserves room for every admitted row, even if only one is held.
#[test]
fn the_held_list_is_sized_once_where_a_hold_is_numbered() {
    let mut offered = Admitted::default();
    for at in 0..8 {
        offered.push(&row(at, Role::Encode, 0, 0), at as usize, &[]);
    }
    offered.take_room();
    offered.renumber(&[1, 3], &[]);
    assert_eq!(
        offered.held.capacity(),
        0,
        "a mask with no hold takes no room"
    );
    offered.masked.clear();
    offered.renumber(&[1, 3], &[3]);
    assert_eq!(
        (&offered.masked[..], &offered.held[..]),
        (&[1, 3][..], &[3][..])
    );
    let room = offered.held.capacity();
    assert!(
        room >= offered.rows.len(),
        "the first hold takes a place a row"
    );
    offered.masked.clear();
    let every: Vec<u32> = (0..8).collect();
    offered.renumber(&every, &every);
    assert_eq!(offered.held, every);
    assert_eq!(offered.held.capacity(), room, "a fuller hold grew the list");
}
