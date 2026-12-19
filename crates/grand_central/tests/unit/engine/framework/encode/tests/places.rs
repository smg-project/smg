use super::*;

/// Pass unique pool positions in ascending order so an out-of-range entry cannot hide a valid one.
fn holding(at: &[u32]) -> Constraints<'_> {
    Constraints {
        places: Some(at),
        ..Constraints::default()
    }
}

/// The workers of a pick's first target: the prefill's and the decode's.
fn workers_of(decision: &Decision) -> (WorkerId, WorkerId) {
    let Decision::Pick(Pick { targets, .. }) = decision else {
        panic!("a pick, not {decision:?}");
    };
    let target = targets.first().expect("a target");
    (target.id, target.pair.expect("a pair").decode_id)
}

/// When a host supplies places, each pair side can use only admitted rows at those pool positions.
#[test]
fn a_sides_places_are_read_by_where_each_row_stood() {
    let engine = engine();
    let open = Constraints::default();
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
    let decide = |sides: [&Constraints<'_>; 3]| {
        decide_under(&narrowed, &engine, &facts, narrowed.pools(), sides).0
    };
    let pair = |sides: [&Constraints<'_>; 3]| pair_of(&decide(sides));
    assert_eq!(pair([&open; 3]), (1, 1));
    let last = holding(&[2]);
    assert_eq!(pair([&last, &open, &open]), (2, 1));
    assert_eq!(pair([&open, &last, &open]), (1, 2));
    let ends = holding(&[0, 2]);
    assert_eq!(pair([&ends, &open, &open]), (2, 1));
    assert_eq!(pair([&open, &ends, &open]), (1, 2));
    assert_eq!(pair([&ends, &ends, &open]), (2, 2));
    let admitted = holding(&[1, 2]);
    assert_eq!(pair([&admitted, &admitted, &open]), (1, 1));
    let masked = Constraints {
        stalled: &[1],
        ..holding(&[0, 1, 2])
    };
    assert_eq!(pair([&masked, &masked, &open]), (2, 2));

    // Renumbering the admitted rows and places together must preserve worker IDs.
    let moved = |row: &Candidate, position: u32| Candidate { position, ..*row };
    let mut handed = Bed::new();
    handed.prefills = vec![
        moved(&narrowed.prefills[1], 0),
        moved(&narrowed.prefills[2], 1),
    ];
    handed.prefill_classes = vec![1, 1];
    handed.decodes = vec![
        moved(&narrowed.decodes[1], 0),
        moved(&narrowed.decodes[2], 1),
    ];
    handed.decode_images = true;
    let theirs = holding(&[1]);
    for (ours, theirs) in [
        ([&ends, &open, &open], [&theirs, &open, &open]),
        ([&open, &ends, &open], [&open, &theirs, &open]),
        ([&ends, &ends, &open], [&theirs, &theirs, &open]),
    ] {
        let (answer, _) = decide_under(&handed, &engine, &facts, handed.pools(), theirs);
        assert_eq!(workers_of(&decide(ours)), workers_of(&answer));
    }

    let mut whole = Bed::new();
    whole.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 9)];
    whole.prefill_classes = vec![1, 1];
    whole.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 1, 9)];
    let second = holding(&[1]);
    for (sides, pair) in [
        ([&second, &open, &open], (1, 0)),
        ([&open, &second, &open], (0, 1)),
    ] {
        let (decision, _) = decide_under(&whole, &engine, &facts, whole.pools(), sides);
        assert_eq!(pair_of(&decision), pair);
    }
}

#[test]
fn the_places_a_side_is_held_to_are_forgotten_by_the_next_decision() {
    let engine = engine();
    let mut bed = Bed::new();
    bed.prefills = (0..3)
        .map(|at| row(at, Role::Prefill, 1, 9 * (at / 2)))
        .collect();
    bed.prefill_classes = vec![2, 1, 1];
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
    let mut prefill = |cx: &Constraints<'_>| {
        let decision = engine.decide_encode_pair(
            &facts,
            &pool,
            bed.pools(),
            encode,
            items,
            cx,
            &open,
            &open,
            &mut scratch,
            &mut placed,
        );
        pair_of(&decision).0
    };
    assert_eq!(prefill(&holding(&[2])), 2);
    assert_eq!(prefill(&open), 1);
    assert_eq!(prefill(&masking(&[1])), 2);
    assert_eq!(prefill(&holding(&[1, 2])), 1);
}

/// An encoder outside the allowed places opens no class, even if it alone feeds a prefill.
#[test]
fn an_item_is_placed_on_an_encoder_at_one_of_its_requests_places() {
    let engine = engine();
    let open = Constraints::default();
    let mut bed = Bed::new();
    bed.encoders = (0..3)
        .map(|at| row(at, Role::Encode, 0, 9 * (at % 2)))
        .collect();
    bed.facts = vec![pushing(1), pushing(1), pushing(2)];
    let (facts, _) = bed.asked();
    let encoder = |held: &Constraints<'_>| {
        let sides = [&open, &open, held];
        let (decision, placed) = decide_under(&bed, &engine, &facts, bed.pools(), sides);
        assert!(decision.pick().is_some(), "a pick, not {decision:?}");
        placed.encoders().first().map(|target| target.position)
    };
    assert_eq!(encoder(&open), Some(0));
    assert_eq!(encoder(&holding(&[1])), Some(1));
    assert_eq!(encoder(&holding(&[1, 2])), Some(1));
    assert_eq!(encoder(&holding(&[0, 1, 2])), Some(0));
    assert_eq!(encoder(&holding(&[1, 7])), Some(1));
    // The key sees the mask over offered encoders, without the host's places.
    let masked = Constraints {
        stalled: &[0],
        ..holding(&[1, 2])
    };
    assert_eq!(encoder(&masked), Some(1));

    // Exercise both the class bit set and class numbers beyond it.
    for [idle, busy] in [[1, 2], [u32::MAX - 1, u32::MAX]] {
        let mut classes = Bed::new();
        classes.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 5)];
        classes.prefill_classes = vec![idle, busy];
        classes.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 0)];
        classes.facts = vec![pushing(idle), pushing(busy)];
        let placed = |held: &Constraints<'_>| {
            let sides = [&open, &open, held];
            let (decision, placed) =
                decide_under(&classes, &engine, &facts, classes.pools(), sides);
            let encoders: Vec<u32> = placed.encoders().iter().map(|t| t.position).collect();
            (pair_of(&decision), encoders)
        };
        assert_eq!(placed(&open), ((0, 0), vec![0]));
        assert_eq!(placed(&holding(&[1])), ((1, 0), vec![1]));
        assert_eq!(placed(&holding(&[0, 1])), ((0, 0), vec![0]));
    }

    // Rebuilding open classes from the kept encoders must sort the far classes for lookup.
    let mut far = Bed::new();
    far.prefill_classes = vec![65];
    far.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 0)];
    far.facts = vec![pushing(65), pushing(64)];
    let both = holding(&[0, 1]);
    let sides = [&open, &open, &both];
    let (decision, placed) = decide_under(&far, &engine, &facts, far.pools(), sides);
    let encoders: Vec<u32> = placed.encoders().iter().map(|t| t.position).collect();
    assert_eq!((pair_of(&decision), encoders), ((0, 0), vec![0]));
}

/// `places` applies when the list has a capable row and the places name rows but none are capable.
#[test]
fn a_request_held_off_every_worker_that_takes_it_is_shed_under_the_places_name() {
    let stock = engine();
    let open = Constraints::default();
    let held_off = (ShedReason::NoEndpoints, "places");
    let first = holding(&[0]);
    // If no place names a row, a pair side defers to the pair decision.
    // For encoders this counts as having no open encoder.
    let nobody = [holding(&[]), holding(&[2]), holding(&[7])];
    let first_and_nobody = holding(&[0, 7]);
    let shed = |bed: &Bed, sides: [&Constraints<'_>; 3]| {
        let (facts, _) = bed.asked();
        shed_of(&decide_under(bed, &stock, &facts, bed.pools(), sides).0)
    };
    let alone = |bed: &Bed, [cx, decode_cx]: [&Constraints<'_>; 2]| {
        let (facts, pool) = bed.asked();
        let mut scratch = Scratch::new();
        shed_of(&stock.decide_pair(&facts, &pool, bed.pools(), cx, decode_cx, &mut scratch))
    };

    let mut bed = Bed::new();
    bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 1, 0)];
    bed.decodes[0].vision = false;
    bed.decode_images = true;
    assert_eq!(shed(&bed, [&open, &first, &open]), held_off);
    assert_eq!(shed(&bed, [&open, &first_and_nobody, &open]), held_off);
    for nobody in &nobody {
        let pair = alone(&bed, [&open, nobody]);
        assert_ne!(pair.1, "places");
        assert_eq!(shed(&bed, [&open, nobody, &open]), pair);
    }
    bed.decodes[1].vision = false;
    assert_eq!(shed(&bed, [&open, &first, &open]).1, "decode-vision");
    assert_eq!(shed(&bed, [&open; 3]).1, "decode-vision");

    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![2, 1];
    assert_eq!(shed(&bed, [&first, &open, &open]), held_off);
    assert_eq!(shed(&bed, [&first_and_nobody, &open, &open]), held_off);
    for nobody in &nobody {
        let pair = alone(&bed, [nobody, &open]);
        assert_ne!(pair.1, "places");
        assert_eq!(shed(&bed, [nobody, &open, &open]), pair);
    }
    bed.prefill_classes = vec![2, 2];
    assert_eq!(shed(&bed, [&first, &open, &open]).1, "ec-compatible");
    assert_eq!(shed(&bed, [&open; 3]).1, "ec-compatible");

    let mut bed = Bed::new();
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 0)];
    bed.encoders[0].vision = false;
    bed.facts = vec![pushing(1), pushing(1)];
    assert_eq!(shed(&bed, [&open, &open, &first]), held_off);
    let by_state = (ShedReason::NoEndpoints, "encoders");
    for nobody in &nobody {
        assert_eq!(shed(&bed, [&open, &open, nobody]), by_state);
    }
    bed.encoders[1].vision = false;
    assert_eq!(shed(&bed, [&open, &open, &first]).1, "encode-vision");
    assert_eq!(shed(&bed, [&open; 3]).1, "encode-vision");
    bed.encoders[1].vision = true;
    bed.encoders[0].vision = true;
    bed.facts = vec![pushing(0), pushing(1)];
    assert_eq!(shed(&bed, [&open, &open, &first]), held_off);

    // With no prefill admitted, the places exclude none. The pair supplies the answer.
    let mut bed = Bed::new();
    bed.encoders = vec![
        unready(row(0, Role::Encode, 0, 0)),
        row(1, Role::Encode, 0, 0),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    let unheld = shed(&bed, [&open; 3]);
    assert_ne!(unheld.1, "places");
    assert_eq!(shed(&bed, [&first, &open, &open]), unheld);

    // An unready but compatible encoder here fails by state. If overloaded instead,
    // it alone counts for saturation under shedding or for lifting the veto under steering.
    let mut bed = Bed::new();
    bed.encoders = vec![
        unready(row(0, Role::Encode, 0, 0)),
        row(1, Role::Encode, 0, 0),
    ];
    bed.facts = vec![pushing(1), pushing(1)];
    assert_eq!(shed(&bed, [&open, &open, &first]), by_state);
    bed.encoders[0] = overloaded(row(0, Role::Encode, 0, 0));
    let (facts, _) = bed.asked();
    let (steered, placed) = decide_under(&bed, &stock, &facts, bed.pools(), [&open, &open, &first]);
    assert!(matches!(steered, Decision::Pick(_)), "{steered:?}");
    let rows = placed.encoders().iter().map(|target| target.position);
    assert_eq!(rows.collect::<Vec<_>>(), [0]);
    let saturated = (ShedReason::Saturated, "not-overloaded");
    let mut shedding = engine();
    shedding.shed_when_all_vetoed(0);
    let held = decide_under(&bed, &shedding, &facts, bed.pools(), [&open, &open, &first]);
    assert_eq!(shed_of(&held.0), saturated);
    // The hard filter after the veto rejects the outside encoder. Only the unrestricted
    // request counts that rejection when deciding whether the pool is saturated.
    let mut behind = engine();
    behind.shed_when_all_vetoed(0);
    for profile in behind.profiles.iter_mut().map(own) {
        profile
            .filters
            .push(Box::new(RefusesOne(bed.encoders[1].id)));
    }
    refold(&mut behind);
    let under = |sides: [&Constraints<'_>; 3]| {
        shed_of(&decide_under(&bed, &behind, &facts, bed.pools(), sides).0)
    };
    assert_eq!(under([&open; 3]), by_state);
    assert_eq!(under([&open, &open, &first]), saturated);
}

/// The pass reports fleet-wide pair membership gaps ahead of a `places` shed.
#[test]
fn a_gap_of_the_pairs_membership_stands_ahead_of_the_encoders_places() {
    let stock = engine();
    let open = Constraints::default();
    let first = holding(&[0]);
    let shed = |bed: &Bed, sides: [&Constraints<'_>; 3]| {
        let (facts, _) = bed.asked();
        shed_of(&decide_under(bed, &stock, &facts, bed.pools(), sides).0)
    };
    let held_off = || {
        let mut bed = Bed::new();
        bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 0)];
        bed.encoders[0].vision = false;
        bed.facts = vec![pushing(1), pushing(1)];
        bed
    };
    let mut bed = held_off();
    assert_eq!(shed(&bed, [&open, &open, &first]).1, "places");
    bed.decodes[0].vision = false;
    bed.decode_images = true;
    for sides in [[&open; 3], [&open, &first, &open], [&open, &open, &first]] {
        assert_eq!(shed(&bed, sides).1, "decode-vision");
    }
    let mut bed = held_off();
    bed.prefill_classes = vec![2];
    for sides in [[&open; 3], [&first, &open, &open], [&open, &open, &first]] {
        assert_eq!(shed(&bed, sides).1, "ec-compatible");
    }
    // Places can exclude the only capable encoder even when it is unready.
    let mut bed = held_off();
    bed.encoders[1] = unready(bed.encoders[1]);
    assert_eq!(shed(&bed, [&open; 3]).1, "encoders");
    assert_eq!(shed(&bed, [&open, &open, &first]).1, "places");
    // `partnered` comes from the pair decision, after the pass checks places.
    let mut bed = held_off();
    bed.decodes = vec![row(0, Role::Decode, 2, 0)];
    assert_eq!(shed(&bed, [&open; 3]).1, "partnered");
    assert_eq!(shed(&bed, [&open, &open, &first]).1, "places");
}

#[test]
fn the_encoders_places_are_forgotten_by_the_next_decision() {
    let engine = engine();
    let mut bed = Bed::new();
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 0)];
    bed.facts = vec![pushing(1), pushing(1)];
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
    let mut encoder = |held: &Constraints<'_>| {
        let decision = engine.decide_encode_pair(
            &facts,
            &pool,
            bed.pools(),
            encode,
            items,
            &open,
            &open,
            held,
            &mut scratch,
            &mut placed,
        );
        assert!(decision.pick().is_some(), "a pick, not {decision:?}");
        placed.encoders().first().map(|target| target.position)
    };
    assert_eq!(encoder(&holding(&[1])), Some(1));
    assert_eq!(encoder(&holding(&[0])), Some(0));
    assert_eq!(encoder(&holding(&[1])), Some(1));
}

/// A narrowed side reads places only up to the first position outside the pool.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "the places are ascending, each once")]
fn a_debug_build_refuses_a_narrowed_sides_places_out_of_order() {
    let mut bed = Bed::new();
    bed.prefills = (0..3).map(|at| row(at, Role::Prefill, 1, 0)).collect();
    bed.prefill_classes = vec![2, 1, 1];
    let (facts, _) = bed.asked();
    let open = Constraints::default();
    let sides = [&holding(&[2, 1]), &open, &open];
    let _ = decide_under(&bed, &engine(), &facts, bed.pools(), sides);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "the places are ascending, each once")]
fn a_debug_build_refuses_the_encoders_places_out_of_order() {
    let mut bed = Bed::new();
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 0)];
    bed.facts = vec![pushing(1), pushing(1)];
    let (facts, _) = bed.asked();
    let open = Constraints::default();
    let sides = [&open, &open, &holding(&[1, 0])];
    let _ = decide_under(&bed, &engine(), &facts, bed.pools(), sides);
}

/// Truncating the row count to `u32` would skip row 0 and miss the exclusion.
#[cfg(target_pointer_width = "64")]
#[test]
fn a_list_of_one_row_more_than_a_u32_counts_is_walked_by_its_places() {
    let mut places = Vec::new();
    let whole = 1_usize << 32;
    let admitted = admitted_places(&mut places, whole, Some(&[5]), |at| at == 0);
    assert_eq!(admitted, None, "held off the one row admitted");
}
