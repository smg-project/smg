use super::*;

#[test]
fn references_with_images_take_a_decode_with_vision_when_a_pair_has_one() {
    let blind = |at: u32, in_flight: u32| Candidate {
        vision: false,
        ..row(at, Role::Decode, 1, in_flight)
    };
    let mut bed = Bed::new();
    bed.references = true;
    bed.facts = vec![EncoderFacts {
        references: true,
        ..pushing(1)
    }];
    bed.decodes = vec![blind(0, 0), row(1, Role::Decode, 1, 9)];
    assert_eq!(bed.placed(), ((0, 1), vec![0], false));
    bed.images = 0;
    assert_eq!(bed.placed(), ((0, 0), vec![0], false));
    bed.images = 1;
    bed.decodes = vec![blind(0, 0), blind(1, 9)];
    assert_eq!(bed.placed(), ((0, 0), vec![0], false));
}

#[test]
fn a_request_without_items_that_asks_images_of_its_decode_takes_a_decode_with_vision() {
    let blind = |at: u32, in_flight: u32| Candidate {
        vision: false,
        ..row(at, Role::Decode, 1, in_flight)
    };
    let mut bed = Bed::new();
    bed.keys.clear();
    bed.decode_images = true;
    bed.decodes = vec![blind(0, 0), row(1, Role::Decode, 1, 9)];
    assert_eq!(bed.placed(), ((0, 1), vec![], false));
    bed.decodes = vec![blind(0, 0), blind(1, 9)];
    assert_eq!(bed.stage(), "decode-vision");
}

#[test]
fn references_with_images_and_no_item_take_a_decode_with_vision() {
    let blind = Candidate {
        vision: false,
        ..row(0, Role::Decode, 1, 0)
    };
    let mut bed = Bed::new();
    bed.keys.clear();
    bed.references = true;
    bed.decodes = vec![blind, row(1, Role::Decode, 1, 9)];
    assert_eq!(bed.placed(), ((0, 1), vec![], false));
    bed.images = 0;
    assert_eq!(bed.placed(), ((0, 0), vec![], false));
}

#[test]
fn a_video_alone_asks_vision_as_an_image_does() {
    let blind = |at: u32, role: Role, in_flight: u32| Candidate {
        vision: false,
        ..row(at, role, u32::from(role == Role::Decode), in_flight)
    };
    let video = || {
        let mut bed = Bed::new();
        bed.images = 0;
        bed.video = 1;
        bed
    };
    let mut bed = video();
    bed.encoders = vec![blind(0, Role::Encode, 0)];
    assert_eq!(bed.stage(), "encode-vision");
    bed.encoders = vec![blind(0, Role::Encode, 0), row(1, Role::Encode, 0, 9)];
    bed.facts = vec![pushing(1), pushing(1)];
    assert_eq!(bed.placed(), ((0, 0), vec![1], false));

    let mut bed = video();
    bed.references = true;
    bed.facts = vec![EncoderFacts {
        references: true,
        ..pushing(1)
    }];
    bed.decodes = vec![blind(0, Role::Decode, 0), row(1, Role::Decode, 1, 9)];
    assert_eq!(bed.placed(), ((0, 1), vec![0], false));
    bed.keys.clear();
    assert_eq!(bed.placed(), ((0, 1), vec![], false));
}

#[test]
fn a_served_pair_without_vision_ahead_leaves_the_question_of_vision_open() {
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 2, 9)];
    bed.prefill_classes = vec![1, 1];
    bed.decodes = vec![
        Candidate {
            vision: false,
            ..row(0, Role::Decode, 1, 0)
        },
        row(1, Role::Decode, 2, 9),
    ];
    bed.decode_images = true;
    assert_eq!(bed.placed(), ((1, 1), vec![0], false));
    bed.decode_images = false;
    bed.references = true;
    bed.facts = vec![EncoderFacts {
        references: true,
        ..pushing(1)
    }];
    assert_eq!(bed.placed(), ((1, 1), vec![0], false));
}

#[test]
fn optional_vision_checks_only_reachable_compatible_pairs_while_decode_images_stays_mandatory() {
    let stock = engine();
    let open = Constraints::default();
    let first = Constraints {
        places: Some(&[0]),
        ..Constraints::default()
    };
    let mut bed = Bed::new();
    bed.references = true;
    bed.facts = vec![EncoderFacts {
        references: true,
        ..pushing(1)
    }];
    bed.decodes = vec![
        Candidate {
            vision: false,
            ..row(0, Role::Decode, 1, 0)
        },
        row(1, Role::Decode, 1, 9),
    ];
    let (facts, _) = bed.asked();
    let (decision, placed) =
        decide_under(&bed, &stock, &facts, bed.pools(), [&open, &first, &open]);
    assert_eq!(pair_of(&decision), (0, 0));
    assert_eq!(placed.encoders().len(), 1);

    bed.decode_images = true;
    let (facts, _) = bed.asked();
    let (decision, _) = decide_under(&bed, &stock, &facts, bed.pools(), [&open, &first, &open]);
    assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, "places"));

    let mut incompatible_prefill = Bed::new();
    incompatible_prefill.references = true;
    incompatible_prefill.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 2, 0)];
    incompatible_prefill.prefill_classes = vec![1, 1];
    incompatible_prefill.facts = vec![EncoderFacts {
        references: true,
        ..pushing(1)
    }];
    incompatible_prefill.decodes = vec![
        Candidate {
            vision: false,
            ..row(0, Role::Decode, 1, 0)
        },
        row(1, Role::Decode, 2, 0),
    ];
    let (facts, _) = incompatible_prefill.asked();
    let (decision, _) = decide_under(
        &incompatible_prefill,
        &stock,
        &facts,
        incompatible_prefill.pools(),
        [&first, &open, &open],
    );
    assert_eq!(pair_of(&decision), (0, 0));

    let mut unreachable_encoder = Bed::new();
    unreachable_encoder.references = true;
    unreachable_encoder.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 2, 0)];
    unreachable_encoder.prefill_classes = vec![1, 2];
    unreachable_encoder.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 0)];
    unreachable_encoder.facts = vec![
        EncoderFacts {
            references: true,
            ..pushing(1)
        },
        EncoderFacts {
            references: true,
            ..pushing(2)
        },
    ];
    unreachable_encoder.decodes = vec![
        Candidate {
            vision: false,
            ..row(0, Role::Decode, 1, 0)
        },
        row(1, Role::Decode, 2, 0),
    ];
    let (facts, _) = unreachable_encoder.asked();
    let (decision, placed) = decide_under(
        &unreachable_encoder,
        &stock,
        &facts,
        unreachable_encoder.pools(),
        [&open, &open, &first],
    );
    assert_eq!(pair_of(&decision), (0, 0));
    assert_eq!(
        placed
            .encoders()
            .iter()
            .map(|t| t.position)
            .collect::<Vec<_>>(),
        [0]
    );
}
