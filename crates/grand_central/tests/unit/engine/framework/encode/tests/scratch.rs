use super::*;

/// A filter that keeps an encoder under the encode phase alone.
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

/// The bed's decision into a `placed` the caller holds.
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

/// A decision that is no pick holds nothing placed: an item's stage that
/// turns after an earlier item was placed, or after the one key was
/// reported, leaves no encoder and no one key behind.
#[test]
fn a_decision_that_is_no_pick_holds_nothing_placed() {
    let mut engine = engine();
    for profile in engine.profiles.iter_mut().map(own) {
        profile.filters.push(Box::new(RefusesTheKey));
    }
    refold(&mut engine);
    // Two items: the first is placed, the second's stage turns.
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
    // The one key under a class that pushes: reported, then its stage turns.
    let mut bed = Bed::new();
    bed.one = Some(Identity::hashed(12));
    let (decision, placed) = bed.decide_with(&engine);
    assert!(decision.pick().is_none(), "a shed, not {decision:?}");
    assert!(!placed.one(), "the one key is reported under a shed");
    assert!(placed.encoders().is_empty());
    // The same engine places both items of two keys it keeps.
    let mut bed = Bed::new();
    bed.keys = vec![Identity::hashed(11), Identity::hashed(13)];
    let (decision, placed) = bed.decide_with(&engine);
    assert!(decision.pick().is_some(), "a pick, not {decision:?}");
    assert_eq!(placed.encoders().len(), 2);
}

/// The entry clears what the decision before placed: a `placed` the host
/// hands again reads the new decision alone.
#[test]
fn the_entry_clears_what_the_decision_before_placed() {
    let engine = engine();
    let mut placed = EncodePlaced::new();
    let mut pushed = Bed::new();
    pushed.one = Some(Identity::hashed(12));
    let first = decide_into(&pushed, &engine, &mut placed);
    assert!(first.pick().is_some(), "a pick, not {first:?}");
    assert_eq!((placed.encoders().len(), placed.one()), (1, true));
    // A request without items after it reads no encoder and places none.
    let mut bare = Bed::new();
    bare.keys.clear();
    let second = decide_into(&bare, &engine, &mut placed);
    assert!(second.pick().is_some(), "a pick, not {second:?}");
    assert_eq!(
        (placed.encoders().len(), placed.one()),
        (0, false),
        "the decision before is held"
    );
    // And a request of one item after the one key's holds its own alone.
    let third = decide_into(&pushed, &engine, &mut placed);
    assert!(third.pick().is_some(), "a pick, not {third:?}");
    let fourth = decide_into(&Bed::new(), &engine, &mut placed);
    assert!(fourth.pick().is_some(), "a pick, not {fourth:?}");
    assert_eq!((placed.encoders().len(), placed.one()), (1, false));
}

/// The bed's decision into a room and a `placed` the caller holds, as a
/// caller that judged no demand asks it
/// ([`Engine::decide_encode_pair_into`]).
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

/// The pass writes its caller's room whole on every road, whatever the
/// room held. Over a room that holds the decision before, a pick, a shed
/// behind the pair and a pair's own answer each stand as the entry that
/// answers a value answers them.
#[test]
fn the_pass_writes_its_callers_room_whole_whatever_it_held() {
    let mut engine = engine();
    for profile in engine.profiles.iter_mut().map(own) {
        profile.filters.push(Box::new(RefusesTheKey));
    }
    refold(&mut engine);
    // Both items placed; the second item's stage turns the request away
    // behind its pair; no item, which is its pair's alone.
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

/// The encode side's stages are asked under the encode phase: a stage that
/// keeps an encoder under that phase alone leaves the item placed.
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

/// A filter that keeps every row and records what the row reads of a
/// signal: its worker's id with the value.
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

/// Every pool a decision reads has its cells. Here the pass leaves out
/// the first prefill and the first decode, and each side's admitted row
/// is read at its own place in its host's list, with the host's cells.
/// The one open encoder stands second in its pool and first among the
/// encoders offered, which carry their own rows' cells. The request's own
/// cells name no pool. Each row that is asked reads its own value: a
/// prefill 10 and its place, a decode 20 and its place, an encoder 30 and
/// its place.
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
    // The idle prefill's class has no open encoder; the idle decode takes
    // no image and the request asks one of its decode.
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
    // The admitted prefill, the admitted decode and the open encoder.
    for id in [1_001, 2_001, 3_001] {
        assert!(read.iter().any(|&(asked, _)| asked == id), "{id}: {read:?}");
    }
}

/// A pool that hands cells is lent cells, whatever they hold. An encode
/// pool whose cells state no signal hands cells all the same: a key's run
/// over the encoders offered carries cells, as a run over the whole pool
/// would. Beside a pool that hands none the run carries none.
#[test]
fn cells_of_no_signal_are_lent_to_the_encoders_offered_as_cells() {
    let mut engine = engine();
    let notes = noting(&mut engine);
    let mut bed = Bed::new();
    // The first encoder is of another class than the prefill's: the
    // encoders offered are a part of the pool.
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

/// The decision of a bed laid as the case above lays it, but with no
/// encoder open, with `prefill` and `decode` cells handed for two rows a
/// side. The pass answers for its encoders ahead of its pair's decision,
/// so the pair's own assertion of the cells is never reached here.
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

/// A debug build refuses a side's cells of another shape at the entry,
/// before a stage of the encode side is asked. The pair's own assertion
/// stands behind the pass's answers for its encoders, and the bed holds
/// no open encoder: the entry's assertion alone refuses here.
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

/// A release build asserts no shape, so the host's cells may end before an
/// encoder offered. The rows admitted are one list for every pass: a
/// pass's cells are its own rows' alone.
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
    // The next pass admits one row: the cells of the pass before are gone.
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
    // No cells, and a count no document holds: a copy under that count
    // would write as many empty cells for each admitted row.
    let past = spec::MAX_SIGNALS + 1;
    admitted.copy_cells(&SignalCells::new(Vec::new(), past));
    assert_eq!(admitted.cells.signals(), 0);
    assert!(admitted.cells.fits(3), "no cell for any admitted row");
}

/// The decision of `bed` over a fresh scratch under `table`, and the words
/// each of the encode side's four sets of bits holds after it: the open and
/// the member encode classes, the decodes' classes and those that take
/// images.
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
    let (encoders, decodes) = (&side.encoders, &side.decode_classes);
    let sets = [
        &encoders.open,
        &encoders.member,
        &decodes.registered,
        &decodes.vision,
    ];
    (decision, sets.map(|set| set.words.len()))
}

#[test]
fn a_class_number_above_the_fleet_sizes_no_set() {
    let none = PairTable::default();
    let far = |at: u32, below: u32| row(at, Role::Decode, u32::MAX - below, 0);
    // Under no table a class pairs by its number, whatever the number: the
    // largest number finds its pair among others as far, and no set is as
    // wide as any of them.
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, u32::MAX, 0)];
    bed.decodes = vec![far(0, 0), far(1, 1), far(2, 9)];
    let (decision, words) = decided_widths(&bed, none);
    assert!(decision.pick().is_some(), "{decision:?}");
    assert_eq!(words, [1, 1, 1, 1]);
    // A far number no decode names is no partner.
    bed.decodes = vec![far(0, 1), far(1, 9)];
    let (decision, words) = decided_widths(&bed, none);
    assert!(decision.pick().is_none(), "{decision:?}");
    assert_eq!(words[2..], [1, 1]);
    // Under a table a number above the table's count is no class of it, and
    // the sets are the table's width.
    let (ends, classes) = ([1], [1]);
    let mut bed = Bed::new();
    bed.decodes = vec![row(0, Role::Decode, 1, 0), far(1, 0)];
    let (decision, words) = decided_widths(&bed, PairTable::new(&ends, &classes));
    assert!(decision.pick().is_some(), "{decision:?}");
    assert_eq!(words[2..], [1, 1]);
    // An encode class far above the rows handed sizes no set either.
    let mut bed = Bed::new();
    bed.facts = vec![pushing(u32::MAX)];
    bed.prefill_classes = vec![u32::MAX];
    let (decision, words) = decided_widths(&bed, none);
    assert!(decision.pick().is_some(), "{decision:?}");
    assert_eq!(words[..2], [1, 1]);
}

#[test]
fn an_encode_class_above_the_rows_handed_is_a_class_still() {
    // A host states each encoder's class, and the framework does not hold
    // it to the count of the rows handed. A class above that count is a
    // class still, from the first number the sets' bits do not hold on.
    let none = PairTable::default();
    for class in [63, 64, 65, 4096] {
        let mut bed = Bed::new();
        bed.facts = vec![pushing(class)];
        bed.prefill_classes = vec![class];
        let (decision, _) = decided_widths(&bed, none);
        assert!(decision.pick().is_some(), "class {class}: {decision:?}");
    }
    // The numbers above the bits are found whatever the order of their
    // rows, and one no encoder names admits no prefill.
    let mut bed = Bed::new();
    bed.encoders = (0..3).map(|at| row(at, Role::Encode, 0, 0)).collect();
    bed.facts = [0, 1, 9].map(|below| pushing(u32::MAX - below)).to_vec();
    bed.prefill_classes = vec![u32::MAX];
    let (decision, _) = decided_widths(&bed, none);
    assert!(decision.pick().is_some(), "{decision:?}");
    bed.prefill_classes = vec![u32::MAX - 2];
    let (decision, _) = decided_widths(&bed, none);
    assert!(decision.pick().is_none(), "{decision:?}");
    // A prefill of a class no encoder names is left out beside the far
    // class's own, and the pair is picked among what is left.
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![7, u32::MAX];
    let (decision, _) = decided_widths(&bed, none);
    let Decision::Pick(Pick { targets, .. }) = decision else {
        panic!("a pick, not {decision:?}");
    };
    assert_eq!(targets.first().map(|target| target.position), Some(1));
}

/// The classes above the bits are read anew by every decision. An encoder
/// whose class moved between two decisions of one scratch leaves its old
/// class to nobody: no encoder of the prefill's class is registered.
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

/// A gap of the pair is named by the classes with a registered encoder,
/// whatever their numbers. A far class whose one encoder is not ready is
/// served still, so the gap is the decode's.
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

/// A class as high as the count of the encoders stands in the sets' bits:
/// the two lists take the classes above it alone.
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
    assert_eq!(
        (
            encoders.open.words.len(),
            encoders.far_open.len(),
            encoders.far_member.len()
        ),
        (2, 0, 0)
    );
    // The class is a member in the bits' second word, and is read there.
    // Beside a decode that takes no image, a request that asks one of its
    // decode is left the decode's gap: an encoder serves its prefill.
    bed.decodes = vec![Candidate {
        vision: false,
        ..row(0, Role::Decode, 1, 0)
    }];
    bed.decode_images = true;
    assert_eq!(bed.stage(), "decode-vision");
}

/// The index of `decodes`, of a fleet of as many, under `table`.
fn index_of(decodes: &[Candidate], table: PairTable<'_>) -> DecodeClasses {
    let mut classes = DecodeClasses::default();
    classes.fill(decodes, decodes.len(), &table);
    classes
}

#[test]
fn a_far_decode_class_is_found_whatever_the_order_of_its_rows() {
    // Under no table the numbers above the bits stand in two lists, and
    // each is found whatever the order of its rows: four far classes, the
    // largest first, and the third takes no images.
    let far = |at: u32, below: u32| row(at, Role::Decode, u32::MAX - below, 0);
    let mut decodes = vec![far(0, 0), far(1, 1), far(2, 5), far(3, 9)];
    decodes[2].vision = false;
    // A decode of no class stands beside them.
    decodes.push(row(4, Role::Decode, 0, 0));
    let classes = index_of(&decodes, PairTable::default());
    for below in [0, 1, 5, 9] {
        let class = u32::MAX - below;
        assert!(classes.holds(class), "{below} below the largest");
        let vision = classes.holds_vision(class);
        assert_eq!(vision, below != 5, "{below} below the largest");
    }
    // A far number no decode names is no class, and neither is the number
    // of the decode outside any pairing.
    for class in [u32::MAX - 2, 0] {
        assert!(!classes.holds(class), "class {class}");
        assert!(!classes.holds_vision(class), "class {class}");
    }
}

#[test]
fn a_tables_decode_classes_stand_in_the_tables_own_width() {
    // Under a table the sets are the table's width, whatever the count of
    // the decodes: one decode of the last of a table's seventy classes.
    let listed: Vec<u32> = (1..=70).collect();
    let ends = [70];
    let decodes = [row(0, Role::Decode, 70, 0)];
    let classes = index_of(&decodes, PairTable::new(&ends, &listed));
    assert!(classes.holds(70));
    assert!(classes.holds_vision(70));
    let sets = [&classes.registered, &classes.vision];
    assert_eq!(sets.map(|set| set.words.len()), [2, 2]);
    // A number above the table's count is no class of it, and no list
    // keeps it.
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
    // No answer of the membership pass is asked: the sets stay as a fresh
    // scratch holds them, and the pair is the pair entry's.
    let mut bed = Bed::new();
    bed.keys.clear();
    bed.images = 0;
    let (decision, words) = decided_widths(&bed, PairTable::default());
    assert_eq!(decision, bed.pair(&engine()));
    assert_eq!(words, [0, 0, 0, 0]);
}

/// A request with items whose decode is not held to the ones that take
/// images reads the pair's passes for one thing, a pair no encoder serves:
/// with every prefill's class open the pass over the decodes walks no row,
/// and the decision's index of the decodes' classes holds none. The pass
/// over the prefills leaves nothing a test can read.
#[test]
fn a_request_with_items_and_every_class_open_walks_no_row_of_the_pair() {
    let mut bed = Bed::new();
    // The second turn is the control of the witness: a decode held to the
    // ones that take images is walked, and the index holds its class.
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
