use super::*;

/// As in the classic router, wire compatibility is part of encoder selection.
/// A host that specifies no wire leaves all wires eligible.
#[test]
fn an_encoder_dialed_on_no_wire_the_request_states_is_left_out() {
    let mut bed = Bed::new();
    bed.encoders = vec![
        dialed_on(WireModes::GRPC, 0, 0),
        dialed_on(WireModes::HTTP, 1, 4),
    ];
    bed.facts = vec![pushing(1), pushing(1)];
    assert_eq!(bed.placed(), ((0, 0), vec![0], false));
    bed.wires = WireModes::HTTP;
    assert_eq!(bed.placed(), ((0, 0), vec![1], false));
    bed.wires = WireModes::HTTP.union(WireModes::GRPC);
    assert_eq!(bed.placed(), ((0, 0), vec![0], false));
    // A matching wire cannot compensate for an unready encoder.
    bed.wires = WireModes::HTTP;
    bed.encoders[1] = unready(bed.encoders[1]);
    assert_eq!(bed.stage(), "encoders");
}

/// The classic router checks one wire per worker. Here any shared wire passes the wire check.
#[test]
fn an_encoder_dialed_on_two_wires_takes_a_request_held_to_one_of_them() {
    let mut bed = Bed::new();
    bed.encoders = vec![
        dialed_on(WireModes::HTTP.union(WireModes::GRPC), 0, 0),
        dialed_on(WireModes::GRPC, 1, 4),
    ];
    bed.facts = vec![pushing(1), pushing(1)];
    bed.wires = WireModes::GRPC;
    assert_eq!(bed.placed(), ((0, 0), vec![0], false));
    bed.wires = WireModes::HTTP;
    assert_eq!(bed.placed(), ((0, 0), vec![0], false));
}

/// When encoding is needed and encoders are registered, the classic router also
/// requires a compatible encoder for the prefill.
#[test]
fn a_prefill_whose_encoders_are_on_other_wires_is_not_the_pairs() {
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 5)];
    bed.prefill_classes = vec![1, 2];
    bed.encoders = vec![
        dialed_on(WireModes::GRPC, 0, 0),
        dialed_on(WireModes::HTTP, 1, 0),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    assert_eq!(bed.placed(), ((0, 0), vec![0], false));
    bed.wires = WireModes::HTTP;
    assert_eq!(bed.placed(), ((1, 0), vec![1], false));
}

/// As in the classic router, a vision gap requires an encoder that passes every other
/// capability check, including wire. The push role check ignores wire and precedes `encode-media`.
#[test]
fn a_gap_is_named_by_the_encoders_on_the_requests_wires() {
    let processes = |references: bool| EncoderFacts {
        class: 1,
        handoff: EncodeHandoff::Rendezvous,
        references,
    };
    let mut bed = Bed::new();
    bed.encoders = vec![
        dialed_on(WireModes::HTTP, 0, 0),
        dialed_on(WireModes::GRPC, 1, 0),
    ];
    bed.facts = vec![processes(false), processes(true)];
    bed.references = true;
    assert_eq!(bed.placed(), ((0, 0), vec![1], false));
    bed.wires = WireModes::HTTP;
    assert_eq!(bed.stage(), "encode-media");
    bed.facts[1] = EncoderFacts {
        references: true,
        ..pushing(1)
    };
    assert_eq!(bed.stage(), "ec-compatible");
}

/// Runtime is part of the wire check, so the push role check ignores it too.
#[test]
fn an_encoder_is_held_to_the_encode_sides_demand_by_what_it_states() {
    let on = |runtime: u32| DemandFacts {
        runtime,
        ..DemandFacts::default()
    };
    let mut bed = Bed::new();
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 4)];
    bed.facts = vec![pushing(1), pushing(1)];
    bed.demands = Demands {
        runtime: 7,
        ..Demands::default()
    };
    // Neither an empty column nor an unstated runtime satisfies a runtime demand.
    assert_eq!(bed.stage(), "ec-compatible");
    bed.stated = vec![on(8), DemandFacts::default()];
    assert_eq!(bed.stage(), "ec-compatible");
    // With items and a demand for runtime or references, a nonempty column must fit the pool.
    bed.stated = vec![on(7)];
    assert_eq!(bed.stage(), "encode-column");
    bed.stated = vec![on(7); 3];
    assert_eq!(bed.stage(), "encode-column");
    bed.stated = vec![on(8), on(7)];
    assert_eq!(bed.placed(), ((0, 0), vec![1], false));
    // A window and a way of deciding a constraint ask nothing of it.
    bed.demands = Demands {
        input_window: 9,
        output_window: 9,
        decoding: 3,
        ..bed.demands
    };
    assert_eq!(bed.placed(), ((0, 0), vec![1], false));
    // Vision alone uses the pixel check even without an image and reads no demand entry.
    bed.stated = vec![on(8)];
    bed.images = 0;
    bed.demands = Demands {
        vision: true,
        ..Demands::default()
    };
    bed.encoders[0].vision = false;
    assert_eq!(bed.placed(), ((0, 0), vec![1], false));
    bed.encoders[1].vision = false;
    assert_eq!(bed.stage(), "encode-vision");
}
