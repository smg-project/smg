use super::*;

#[derive(Debug)]
struct EncodersUnderTheirPhase;

impl framework::Filter for EncodersUnderTheirPhase {
    fn name(&self) -> &'static str {
        "encoders-under-their-phase"
    }

    fn keep(&self, facts: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        !matches!(row.role, Role::Encode) || matches!(facts.phase, Phase::Encode)
    }
}

fn decide_into(bed: &Bed, engine: &Engine, placed: &mut EncodePlaced) -> Decision {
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
    let cx = Constraints::default();
    engine.decide_encode_pair(
        &facts,
        &pool,
        bed.pools(),
        encode,
        items,
        &cx,
        &cx,
        &cx,
        &mut Scratch::new(),
        placed,
    )
}

/// A later refusal must discard earlier placements and clear `one` even for a push.
#[test]
fn a_decision_that_is_no_pick_holds_nothing_placed() {
    let mut engine = engine();
    for profile in engine.profiles.iter_mut().map(own) {
        profile.filters.push(Box::new(RefusesTheKey));
    }
    refold(&mut engine);
    let mut bed = Bed::new();
    bed.keys = vec![Identity::hashed(11), Identity::hashed(12)];
    let (decision, placed) = bed.decide_with(&engine);
    let stage = match &decision {
        Decision::Shed(shed) => shed.emptied_by,
        other => panic!("a shed, not {other:?}"),
    };
    assert_eq!(stage, "refuses-the-key");
    assert!(
        placed.encoders().is_empty(),
        "the first item's encoder is held under a shed"
    );
    assert!(!placed.one());
    let mut bed = Bed::new();
    bed.one = Some(Identity::hashed(12));
    let (decision, placed) = bed.decide_with(&engine);
    assert!(decision.pick().is_none(), "a shed, not {decision:?}");
    assert!(!placed.one(), "the one key is reported under a shed");
    assert!(placed.encoders().is_empty());
    let mut bed = Bed::new();
    bed.keys = vec![Identity::hashed(11), Identity::hashed(13)];
    let (decision, placed) = bed.decide_with(&engine);
    assert!(decision.pick().is_some(), "a pick, not {decision:?}");
    assert_eq!(placed.encoders().len(), 2);
}

#[test]
fn the_entry_clears_what_the_decision_before_placed() {
    let engine = engine();
    let mut placed = EncodePlaced::new();
    let mut pushed = Bed::new();
    pushed.one = Some(Identity::hashed(12));
    let first = decide_into(&pushed, &engine, &mut placed);
    assert!(first.pick().is_some(), "a pick, not {first:?}");
    assert_eq!((placed.encoders().len(), placed.one()), (1, true));
    let mut bare = Bed::new();
    bare.keys.clear();
    let second = decide_into(&bare, &engine, &mut placed);
    assert!(second.pick().is_some(), "a pick, not {second:?}");
    assert_eq!(
        (placed.encoders().len(), placed.one()),
        (0, false),
        "the decision before is held"
    );
    let third = decide_into(&pushed, &engine, &mut placed);
    assert!(third.pick().is_some(), "a pick, not {third:?}");
    let fourth = decide_into(&Bed::new(), &engine, &mut placed);
    assert!(fourth.pick().is_some(), "a pick, not {fourth:?}");
    assert_eq!((placed.encoders().len(), placed.one()), (1, false));
}

/// Models a caller that judged no demand.
fn decide_in_room(bed: &Bed, engine: &Engine, placed: &mut EncodePlaced, room: &mut Decision) {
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
    let cx = Constraints::default();
    engine.decide_encode_pair_into(
        &facts,
        &pool,
        bed.pools(),
        encode,
        items,
        &cx,
        &cx,
        &cx,
        None,
        &mut Scratch::new(),
        placed,
        room,
    );
}

/// Reusing the room must give the same decision as the entry that returns a value.
#[test]
fn the_pass_writes_its_callers_room_whole_whatever_it_held() {
    let mut engine = engine();
    for profile in engine.profiles.iter_mut().map(own) {
        profile.filters.push(Box::new(RefusesTheKey));
    }
    refold(&mut engine);
    // Key 12 triggers a shed after the pair has been picked.
    let mut kept = Bed::new();
    kept.keys = vec![Identity::hashed(11), Identity::hashed(13)];
    let mut turned = Bed::new();
    turned.keys = vec![Identity::hashed(11), Identity::hashed(12)];
    let mut bare = Bed::new();
    bare.keys.clear();
    let mut placed = EncodePlaced::new();
    let mut room = undecided();
    for bed in [&kept, &turned, &bare, &turned, &kept] {
        let valued = decide_into(bed, &engine, &mut placed);
        decide_in_room(bed, &engine, &mut placed, &mut room);
        assert_eq!(room, valued, "the room holds a row of another decision");
    }
    assert!(room.pick().is_some(), "a pick, not {room:?}");
    assert_eq!(placed.encoders().len(), 2);
}

#[test]
fn the_encode_side_is_asked_under_the_encode_phase() {
    let mut engine = engine();
    for profile in engine.profiles.iter_mut().map(own) {
        profile.filters.push(Box::new(EncodersUnderTheirPhase));
    }
    refold(&mut engine);
    let (decision, placed) = Bed::new().decide_with(&engine);
    assert!(decision.pick().is_some(), "a pick, not {decision:?}");
    assert_eq!(placed.encoders().len(), 1);
}

/// What [`ReadsHeld`] records: each row's worker id with the value it read.
type HeldReads = Arc<parking_lot::Mutex<Vec<(u64, Option<f64>)>>>;

#[derive(Debug)]
struct ReadsHeld(SignalColumn, HeldReads);

impl framework::Filter for ReadsHeld {
    fn name(&self) -> &'static str {
        "reads-held"
    }

    fn keep(&self, facts: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        self.1.lock().push((row.id.0, self.0.read(facts, row)));
        true
    }
}

/// Pair rows keep host positions. The second encoder keeps its own cells even when
/// offered first. The request's cells belong to no pool.
#[test]
fn each_admitted_row_and_each_encoder_reads_its_own_cells() {
    let read = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let mut engine = engine();
    for profile in engine.profiles.iter_mut().map(own) {
        let held = SignalColumn::new("held", "tokens", 0, None);
        let reads = ReadsHeld(held, Arc::clone(&read));
        profile.filters.push(Box::new(reads));
    }
    refold(&mut engine);
    let cell = |value| SignalCell {
        value,
        sampled_at_micros: 0,
    };
    let mut bed = Bed::new();
    // The idle prefill lacks an open encoder and the idle decode cannot take the image.
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 9)];
    bed.prefill_classes = vec![1, 2];
    bed.decodes = vec![
        Candidate {
            vision: false,
            ..row(0, Role::Decode, 1, 0)
        },
        row(1, Role::Decode, 1, 9),
    ];
    bed.encoders = vec![
        unready(row(0, Role::Encode, 0, 0)),
        row(1, Role::Encode, 0, 3),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    bed.decode_images = true;
    bed.prefill_cells = vec![cell(10.0), cell(11.0)];
    bed.decode_cells = vec![cell(20.0), cell(21.0)];
    bed.encode_cells = vec![cell(30.0), cell(31.0)];
    let request = SignalCells::new(vec![cell(1.0); 8], 1);
    let (facts, pool) = bed.asked();
    let facts = RequestFacts {
        signal_cells: Some(&request),
        ..facts
    };
    let (decision, _) = bed.decide_asked(&engine, &facts, &pool);
    assert!(decision.pick().is_some(), "a pick, not {decision:?}");
    let read = read.lock();
    let own = |id: u64| Some(((id / 1_000) * 10 + id % 1_000) as f64);
    assert!(read.iter().all(|&(id, value)| value == own(id)), "{read:?}");
    for id in [1_001, 2_001, 3_001] {
        assert!(read.iter().any(|&(asked, _)| asked == id), "{id}: {read:?}");
    }
}

/// A subset must preserve the pool's distinction between empty signal cells and absent cells.
#[test]
fn cells_of_no_signal_are_lent_to_the_encoders_offered_as_cells() {
    let mut engine = engine();
    let notes = noting(&mut engine);
    let mut bed = Bed::new();
    // Only the second encoder matches the prefill's class.
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 0)];
    bed.facts = vec![pushing(2), pushing(1)];
    let (facts, pool) = bed.asked();
    let items = EncodeItems {
        keys: &bed.keys,
        one: bed.one,
        references: bed.references,
        decode_images: bed.decode_images,
        ring: None,
    };
    let open = Constraints::default();
    let no_signal = SignalCells::default();
    for handed in [Some(&no_signal), None] {
        notes.lock().clear();
        let encode = EncodePool {
            encoders: &bed.encoders,
            facts: &bed.facts,
            prefill_classes: &bed.prefill_classes,
            affinity: &bed.encode_affinity,
            signal_cells: handed,
            ..EncodePool::default()
        };
        let mut placed = EncodePlaced::new();
        let decision = engine.decide_encode_pair(
            &facts,
            &pool,
            bed.pools(),
            encode,
            items,
            &open,
            &open,
            &open,
            &mut Scratch::new(),
            &mut placed,
        );
        assert!(decision.pick().is_some(), "a pick, not {decision:?}");
        let read = noted_under(&notes, Phase::Encode);
        assert!(!read.is_empty(), "no stage was asked");
        let lent = handed.is_some();
        assert!(read.iter().all(|note| note.cells == lent), "{read:?}");
    }
}

/// With no open encoder the pass returns before the pair checks cell shapes.
/// Only the debug check at entry, before any encode stage, can reject a mismatch here.
#[cfg(debug_assertions)]
fn decided_over_cells(prefill: usize, decode: usize) {
    let cell = SignalCell {
        value: 1.0,
        sampled_at_micros: 0,
    };
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 9)];
    bed.prefill_classes = vec![1, 2];
    bed.decodes = vec![
        Candidate {
            vision: false,
            ..row(0, Role::Decode, 1, 0)
        },
        row(1, Role::Decode, 1, 9),
    ];
    bed.encoders = vec![
        unready(row(0, Role::Encode, 0, 0)),
        unready(row(1, Role::Encode, 0, 3)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    bed.decode_images = true;
    bed.prefill_cells = vec![cell; prefill];
    bed.decode_cells = vec![cell; decode];
    bed.encode_cells = vec![cell; 2];
    let (facts, pool) = bed.asked();
    let _ = bed.decide_asked(&engine(), &facts, &pool);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "the signal cells are those of the rows the decision was given")]
fn a_debug_build_refuses_the_prefills_cells_of_another_shape_at_the_encode_entry() {
    decided_over_cells(1, 2);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "the signal cells are those of the rows the decision was given")]
fn a_debug_build_refuses_the_decodes_cells_of_another_shape_at_the_encode_entry() {
    decided_over_cells(2, 3);
}

/// Release builds skip the shape check. A short column must never expose a prior pass's cells.
#[test]
fn an_admitted_row_outside_the_hosts_cells_takes_cells_of_no_value() {
    let cell = |value| SignalCell {
        value,
        sampled_at_micros: 0,
    };
    let values = |admitted: &Admitted| -> Vec<Option<f64>> {
        (0..admitted.from.len() as u32)
            .map(|at| admitted.cells.row(at).map(|row| row[0].value))
            .collect()
    };
    let mut admitted = Admitted {
        from: vec![1, 2],
        ..Admitted::default()
    };
    admitted.copy_cells(&SignalCells::new(vec![cell(10.0), cell(11.0)], 1));
    let read = values(&admitted);
    assert_eq!(read[0], Some(11.0));
    assert!(read[1].is_some_and(f64::is_nan), "no value, not {read:?}");
    admitted.from = vec![0];
    admitted.copy_cells(&SignalCells::new(vec![cell(20.0), cell(21.0)], 1));
    assert_eq!(values(&admitted), [Some(20.0)]);
    assert!(admitted.cells.fits(1));
}

#[test]
fn a_hosts_count_past_the_cap_asks_the_admitted_copy_for_no_cell() {
    let mut admitted = Admitted {
        from: vec![0, 1, 2],
        ..Admitted::default()
    };
    // Without the cap, even empty input would write one cell per signal per admitted row.
    let past = spec::MAX_SIGNALS + 1;
    admitted.copy_cells(&SignalCells::new(Vec::new(), past));
    assert_eq!(admitted.cells.signals(), 0);
    assert!(admitted.cells.fits(3), "no cell for any admitted row");
}

/// Widths in words of the open and member encoder sets and the registered and vision decode sets.
fn decided_widths(bed: &Bed, table: PairTable<'_>) -> (Decision, [usize; 4]) {
    let (facts, pool) = bed.asked();
    let pools = PairPools {
        table,
        ..bed.pools()
    };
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
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let decision = engine().decide_encode_pair(
        &facts,
        &pool,
        pools,
        encode,
        items,
        &cx,
        &cx,
        &cx,
        &mut scratch,
        &mut EncodePlaced::new(),
    );
    let side = scratch
        .encode
        .as_deref()
        .expect("the entry leaves its side in the scratch");
    let [open, member] = side.encoders.widths();
    let [registered, vision] = side.decode_classes.widths();
    (decision, [open, member, registered, vision])
}

#[test]
fn a_class_number_above_the_fleet_sizes_no_set() {
    let none = PairTable::default();
    let far = |at: u32, below: u32| row(at, Role::Decode, u32::MAX - below, 0);
    // Without a table, even the largest class pairs by number.
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, u32::MAX, 0)];
    bed.decodes = vec![far(0, 0), far(1, 1), far(2, 9)];
    let (decision, words) = decided_widths(&bed, none);
    assert!(decision.pick().is_some(), "{decision:?}");
    assert_eq!(words, [1, 1, 1, 1]);
    bed.decodes = vec![far(0, 1), far(1, 9)];
    let (decision, words) = decided_widths(&bed, none);
    assert!(decision.pick().is_none(), "{decision:?}");
    assert_eq!(words[2..], [1, 1]);
    // The table bounds the decode sets. Classes beyond their bits have no far list.
    let (ends, classes) = ([1], [1]);
    let mut bed = Bed::new();
    bed.decodes = vec![row(0, Role::Decode, 1, 0), far(1, 0)];
    let (decision, words) = decided_widths(&bed, PairTable::new(&ends, &classes));
    assert!(decision.pick().is_some(), "{decision:?}");
    assert_eq!(words[2..], [1, 1]);
    let mut bed = Bed::new();
    bed.facts = vec![pushing(u32::MAX)];
    bed.prefill_classes = vec![u32::MAX];
    let (decision, words) = decided_widths(&bed, none);
    assert!(decision.pick().is_some(), "{decision:?}");
    assert_eq!(words[..2], [1, 1]);
}

#[test]
fn an_encode_class_above_the_rows_handed_is_a_class_still() {
    // Host class numbers may exceed the row count, even across a word boundary.
    let none = PairTable::default();
    for class in [63, 64, 65, 4096] {
        let mut bed = Bed::new();
        bed.facts = vec![pushing(class)];
        bed.prefill_classes = vec![class];
        let (decision, _) = decided_widths(&bed, none);
        assert!(decision.pick().is_some(), "class {class}: {decision:?}");
    }
    // Far classes must work in any row order. A prefill needs an encoder in its own class here.
    let mut bed = Bed::new();
    bed.encoders = (0..3).map(|at| row(at, Role::Encode, 0, 0)).collect();
    bed.facts = [0, 1, 9].map(|below| pushing(u32::MAX - below)).to_vec();
    bed.prefill_classes = vec![u32::MAX];
    let (decision, _) = decided_widths(&bed, none);
    assert!(decision.pick().is_some(), "{decision:?}");
    bed.prefill_classes = vec![u32::MAX - 2];
    let (decision, _) = decided_widths(&bed, none);
    assert!(decision.pick().is_none(), "{decision:?}");
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![7, u32::MAX];
    let (decision, _) = decided_widths(&bed, none);
    let Decision::Pick(Pick { targets, .. }) = decision else {
        panic!("a pick, not {decision:?}");
    };
    assert_eq!(targets.first().map(|target| target.position), Some(1));
}

#[test]
fn a_far_encode_class_is_forgotten_by_the_next_decision() {
    let engine = engine();
    let mut scratch = Scratch::new();
    let mut bed = Bed::new();
    bed.facts = vec![pushing(64)];
    bed.prefill_classes = vec![64];
    let first = bed.decide_in(&engine, &mut scratch);
    assert!(first.pick().is_some(), "{first:?}");
    bed.facts = vec![pushing(65)];
    match bed.decide_in(&engine, &mut scratch) {
        Decision::Shed(shed) => assert_eq!(shed.emptied_by, "ec-compatible"),
        other => panic!("a shed, not {other:?}"),
    }
}

/// The gap depends on registration even when the only encoder in the class is unready.
#[test]
fn a_far_encode_class_with_an_unready_encoder_is_served_still() {
    let mut bed = Bed::new();
    bed.encoders = vec![
        unready(row(0, Role::Encode, 0, 0)),
        row(1, Role::Encode, 0, 0),
    ];
    bed.facts = vec![pushing(64), pushing(65)];
    bed.prefill_classes = vec![64];
    bed.decodes = vec![Candidate {
        vision: false,
        ..row(0, Role::Decode, 1, 0)
    }];
    bed.decode_images = true;
    assert_eq!(bed.stage(), "decode-vision");
}

/// Only classes beyond the bits go in the far lists.
#[test]
fn an_encode_class_equal_to_the_count_of_the_encoders_stands_in_the_bits() {
    let mut bed = Bed::new();
    bed.encoders = (0..64).map(|at| row(at, Role::Encode, 0, 0)).collect();
    bed.facts = (1..=64).map(pushing).collect();
    bed.prefill_classes = vec![64];
    let mut scratch = Scratch::new();
    let decision = bed.decide_in(&engine(), &mut scratch);
    assert!(decision.pick().is_some(), "{decision:?}");
    let side = scratch
        .encode
        .as_deref()
        .expect("the entry leaves its side in the scratch");
    let encoders = &side.encoders;
    let [far_open, far_member] = encoders.far_lens();
    assert_eq!((encoders.widths()[0], far_open, far_member), (2, 0, 0));
    // The second word must also count the class as served when naming the gap.
    bed.decodes = vec![Candidate {
        vision: false,
        ..row(0, Role::Decode, 1, 0)
    }];
    bed.decode_images = true;
    assert_eq!(bed.stage(), "decode-vision");
}

fn index_of(decodes: &[Candidate], table: PairTable<'_>) -> DecodeClasses {
    let mut classes = DecodeClasses::default();
    classes.fill(decodes, decodes.len(), &table);
    classes
}

#[test]
fn a_far_decode_class_is_found_whatever_the_order_of_its_rows() {
    // Without a table, far classes go in separate lists for registration and vision.
    let far = |at: u32, below: u32| row(at, Role::Decode, u32::MAX - below, 0);
    let mut decodes = vec![far(0, 0), far(1, 1), far(2, 5), far(3, 9)];
    decodes[2].vision = false;
    decodes.push(row(4, Role::Decode, 0, 0));
    let classes = index_of(&decodes, PairTable::default());
    for below in [0, 1, 5, 9] {
        let class = u32::MAX - below;
        assert!(classes.holds(class), "{below} below the largest");
        let vision = classes.holds_vision(class);
        assert_eq!(vision, below != 5, "{below} below the largest");
    }
    // Zero means no pairing class.
    for class in [u32::MAX - 2, 0] {
        assert!(!classes.holds(class), "class {class}");
        assert!(!classes.holds_vision(class), "class {class}");
    }
}

#[test]
fn a_tables_decode_classes_stand_in_the_tables_own_width() {
    let listed: Vec<u32> = (1..=70).collect();
    let ends = [70];
    let decodes = [row(0, Role::Decode, 70, 0)];
    let classes = index_of(&decodes, PairTable::new(&ends, &listed));
    assert!(classes.holds(70));
    assert!(classes.holds_vision(70));
    assert_eq!(classes.widths(), [2, 2]);
    let (ends, listed) = ([1], [1]);
    let decodes = [
        row(0, Role::Decode, 1, 0),
        row(1, Role::Decode, u32::MAX, 0),
    ];
    let classes = index_of(&decodes, PairTable::new(&ends, &listed));
    assert!(classes.holds(1));
    assert!(!classes.holds(u32::MAX));
    assert!(!classes.holds_vision(u32::MAX));
}

#[test]
fn a_request_without_items_reads_no_membership() {
    let mut bed = Bed::new();
    bed.keys.clear();
    bed.images = 0;
    let (decision, words) = decided_widths(&bed, PairTable::default());
    assert_eq!(decision, bed.pair(&engine()));
    assert_eq!(words, [0, 0, 0, 0]);
}

/// With items but no decode image requirement, the scan checks for a pair gap (pairs exist
/// but none is served). Only the decode scan leaves an index we can inspect.
#[test]
fn a_request_with_items_and_every_class_open_walks_no_row_of_the_pair() {
    let mut bed = Bed::new();
    // Requiring vision forces the decode scan and verifies the index can detect it.
    for decode_images in [false, true] {
        bed.decode_images = decode_images;
        let mut scratch = Scratch::new();
        let decision = bed.decide_in(&engine(), &mut scratch);
        if !decode_images {
            assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
        }
        let side = scratch.encode.as_deref().expect("the encode side");
        let walked = side.decode_classes.holds(1);
        assert_eq!(walked, decode_images, "decode images {decode_images}");
    }
}
