use super::*;

#[test]
fn an_item_is_placed_on_an_encoder_of_the_chosen_prefills_class() {
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 5), row(1, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![1, 2];
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        row(1, Role::Encode, 0, 4),
        row(2, Role::Encode, 0, 2),
    ];
    bed.facts = vec![pushing(1), pushing(2), pushing(2)];
    bed.keys = vec![Identity::hashed(11), Identity::hashed(12)];
    assert_eq!(bed.placed(), ((1, 0), vec![2, 2], false));
}

#[test]
fn a_request_without_items_reads_no_encoder_and_places_none() {
    let mut bed = Bed::new();
    bed.keys.clear();
    bed.encoders = vec![unready(row(0, Role::Encode, 0, 0))];
    bed.facts = vec![EncoderFacts::default()];
    bed.prefill_classes = vec![0];
    assert_eq!(bed.placed(), ((0, 0), vec![], false));
}

/// These shapes would decline a request with items, including an empty pool
/// whose prefill class column omits the bed's prefill.
fn shapes() -> [fn(&mut Bed); 4] {
    [
        |bed| {
            bed.encoders.clear();
            bed.facts.clear();
            bed.prefill_classes.clear();
        },
        |bed| bed.facts.clear(),
        |bed| bed.prefill_classes.push(1),
        |bed| bed.encode_affinity = vec![AffinityFacts::default(); 3],
    ]
}

fn a_request_without_items_takes_its_pair(images: u16, decode_images: bool) {
    for (at, shape) in shapes().iter().enumerate() {
        let mut bed = Bed::new();
        bed.keys.clear();
        bed.images = images;
        bed.decode_images = decode_images;
        shape(&mut bed);
        let (decision, placed) = bed.decide();
        assert!(
            matches!(decision, Decision::Pick(_)),
            "shape {at}, {images} images: {decision:?}"
        );
        assert_eq!(decision, bed.pair(&engine()), "shape {at}");
        assert!(placed.encoders().is_empty(), "shape {at}");
    }
}

/// The classic router reads the encoder pool on every request but needs encoders only for items.
#[test]
fn a_request_without_items_is_answered_whatever_the_encode_pools_columns_hold() {
    a_request_without_items_takes_its_pair(1, false);
    a_request_without_items_takes_its_pair(0, false);
}

/// Without items, the classic router still checks the pair's decodes for required vision.
#[test]
fn a_request_without_items_that_asks_images_of_its_decode_reads_no_encode_column() {
    a_request_without_items_takes_its_pair(1, true);
    for (at, shape) in shapes().iter().enumerate() {
        let mut bed = Bed::new();
        bed.keys.clear();
        bed.decode_images = true;
        bed.decodes = vec![Candidate {
            vision: false,
            ..row(0, Role::Decode, 1, 0)
        }];
        shape(&mut bed);
        assert_eq!(bed.stage(), "decode-vision", "shape {at}");
    }
}

#[test]
fn the_one_key_is_placed_under_a_class_that_pushes_and_under_no_other() {
    let mut bed = Bed::new();
    bed.keys = vec![Identity::hashed(11), Identity::hashed(12)];
    bed.one = Some(Identity::hashed(99));
    assert_eq!(bed.placed(), ((0, 0), vec![0], true));
    // `Some(Identity::NONE)` still groups the items for push, with no affinity.
    bed.one = Some(Identity::NONE);
    assert_eq!(bed.placed(), ((0, 0), vec![0], true));
    bed.one = Some(Identity::hashed(99));
    bed.facts = vec![EncoderFacts {
        class: 1,
        ..EncoderFacts::default()
    }];
    assert_eq!(bed.placed(), ((0, 0), vec![0, 0], false));
    bed.facts = vec![pushing(1)];
    bed.one = None;
    assert_eq!(bed.placed(), ((0, 0), vec![0, 0], false));
}

#[test]
fn the_admitted_rows_answer_by_their_place_in_the_hosts_pools() {
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 9)];
    bed.prefill_classes = vec![1, 2];
    bed.prefill_affinity = vec![AffinityFacts::default(); 2];
    bed.decodes = vec![
        Candidate {
            vision: false,
            ..row(0, Role::Decode, 1, 0)
        },
        row(1, Role::Decode, 1, 9),
    ];
    bed.decode_affinity = vec![AffinityFacts::default(); 2];
    bed.encoders = vec![
        unready(row(0, Role::Encode, 0, 0)),
        row(1, Role::Encode, 0, 3),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    bed.encode_affinity = vec![AffinityFacts::default(); 2];
    bed.decode_images = true;
    assert_eq!(bed.placed(), ((1, 1), vec![1], false));
}

/// The decode keeps its pool index. A renumbered encoder must keep its original affinity.
#[test]
fn each_row_a_stage_reads_carries_its_own_affinity() {
    let mut engine = engine();
    let notes = noting(&mut engine);
    let holding = |overlap_blocks| AffinityFacts {
        overlap_blocks,
        ..AffinityFacts::default()
    };
    let mut bed = Bed::new();
    bed.decodes = vec![
        Candidate {
            vision: false,
            ..row(0, Role::Decode, 1, 0)
        },
        row(1, Role::Decode, 1, 0),
    ];
    bed.decode_affinity = vec![holding(3), holding(7)];
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 0)];
    bed.facts = vec![pushing(2), pushing(1)];
    bed.encode_affinity = vec![holding(4), holding(9)];
    bed.decode_images = true;
    let (decision, placed) = bed.decide_with(&engine);
    assert_eq!(pair_of(&decision), (0, 1));
    assert_eq!(placed.encoders().first().map(|t| t.position), Some(1));
    for (phase, at, blocks) in [(Phase::Decode, 1, 7), (Phase::Encode, 0, 9)] {
        let read = noted_under(&notes, phase);
        assert!(!read.is_empty(), "{phase:?}: no stage was asked");
        let own = |note: &Noted| (note.at, note.blocks) == (at, Some(blocks));
        assert!(read.iter().all(own), "{phase:?}: {read:?}");
    }
}

#[test]
fn a_gap_no_retry_closes_is_named_by_membership() {
    let mut bed = Bed::new();
    bed.encoders = vec![unready(row(0, Role::Encode, 0, 0))];
    assert_eq!(bed.stage(), "encoders");
    bed.encoders.clear();
    bed.facts.clear();
    assert_eq!(bed.stage(), "encoders");

    let mut bed = Bed::new();
    bed.encoders = vec![Candidate {
        vision: false,
        ..row(0, Role::Encode, 0, 0)
    }];
    assert_eq!(bed.stage(), "encode-vision");
    bed.images = 0;
    assert_eq!(bed.placed(), ((0, 0), vec![0], false));

    let mut bed = Bed::new();
    bed.facts = vec![pushing(0)];
    assert_eq!(bed.stage(), "ec-compatible");
    let mut bed = Bed::new();
    bed.prefill_classes = vec![0];
    assert_eq!(bed.stage(), "ec-compatible");
    // Class zero means no handoff endpoint, even when both sides report zero.
    bed.facts = vec![pushing(0)];
    assert_eq!(bed.stage(), "ec-compatible");

    let mut bed = Bed::new();
    bed.references = true;
    assert_eq!(bed.stage(), "encode-media");
    bed.facts = vec![EncoderFacts {
        references: true,
        ..pushing(1)
    }];
    assert_eq!(bed.placed(), ((0, 0), vec![0], false));

    let mut bed = Bed::new();
    bed.decodes = vec![Candidate {
        vision: false,
        ..row(0, Role::Decode, 1, 0)
    }];
    bed.decode_images = true;
    assert_eq!(bed.stage(), "decode-vision");
}
