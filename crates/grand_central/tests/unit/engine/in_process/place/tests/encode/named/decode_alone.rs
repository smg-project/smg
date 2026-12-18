//! Under a ring on the decode's side alone a decision counts the decode's
//! number itself, among the decodes its encode pass admits.

use super::*;

/// Under a binding whose decode side alone is the hash ring, an encode
/// request that carries an item and names a worker goes to the decode at
/// its number, behind the prefill its profile picks: each decision of its
/// call counts the number among the decodes it can be sent to, as a
/// pair's decision does. The prefill takes its turns. A number past the
/// decodes and a text that is no number miss, under `target-worker` for
/// the decode's side. The header is read once. A request that names no
/// worker is placed as any encode request. Three lists with no item are
/// placed by the pair's own rule: on the decode at the number, under each
/// of the prefill's turns. They are so whether the request states no items
/// or an empty list of them. An empty list whose decode is held to the
/// workers that take images is an encode request's. No decode of this bed
/// takes images: one that says so of its decode is shed under
/// `decode-vision`, whatever its number, and one whose items are
/// references beside an image holds its decode to nobody, and goes to the
/// decode at its number.
///
/// The classic router holds the decode alone there too, behind the
/// prefill its policy picked (`P:3458-3460`, `P:3490`; `CH:187-193`).
#[test]
fn an_encode_request_named_on_its_decode_side_alone_goes_to_the_decode_it_names() {
    let engine = stock("round_robin", "consistent_hashing");
    assert!(engine.spec().names_target());
    let three = Three::of([3, 3, 2], |_, _| false);
    let lists = || three.lists((&[PLAIN; 2], &[1; 3]));
    let mut turns = BTreeSet::new();
    for (number, decode) in [("0", 0), ("1", 1), ("2", 2)] {
        let carried = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
        let headers = Counted::of(&carried);
        let answer = placed(engine, &three, &carrying(lists(), &headers), 1);
        let (prefill, reached) = answer.expect("a placement");
        assert_eq!(reached, decode, "names {number}");
        assert_eq!(headers.reads.get(), 1, "names {number}: one read");
        turns.insert(prefill);
    }
    assert_eq!(turns.len(), 3, "the prefill takes its turns");
    for number in ["7", "one"] {
        let carried = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
        let headers = Counted::of(&carried);
        let answer = placed(engine, &three, &carrying(lists(), &headers), 1);
        assert_eq!(answer, Err(missed_on(PairSide::Decode)), "names {number}");
        assert_eq!(headers.reads.get(), 1, "names {number}: one read");
    }
    let unnamed = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "")];
    let answer = placed(engine, &three, &carrying(lists(), &unnamed), 1);
    assert!(answer.is_ok(), "an empty text names no worker");

    let headers = [(TARGET, "1")];
    for encode in [None, Some(EncodeItems::default())] {
        let no_item = PlaceRequest {
            headers: &headers,
            encode,
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists()))
        };
        let mut prefills = BTreeSet::new();
        for _ in 0..6 {
            let (prefill, decode) = placed(engine, &three, &no_item, 0).expect("a placement");
            assert_eq!(decode, 1, "the named decode");
            prefills.insert(prefill);
        }
        assert_eq!(prefills.len(), 3, "the prefill takes its turns");
    }
    let to_images = EncodeItems {
        decode_images: true,
        ..EncodeItems::default()
    };
    let held_to_images = PlaceRequest {
        headers: &headers,
        ..asking(lists(), to_images)
    };
    let answer = placed(engine, &three, &held_to_images, 0);
    let unseen = matches!(
        answer,
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "decode-vision",
            side: None,
            ..
        })
    );
    assert!(unseen, "no decode takes images: {answer:?}");
    let references = EncodeItems {
        references: true,
        ..EncodeItems::default()
    };
    let beside_an_image = PlaceRequest {
        headers: &headers,
        media: MediaCounts {
            images: 1,
            ..MediaCounts::NONE
        },
        ..asking(lists(), references)
    };
    let (_, decode) = placed(engine, &three, &beside_an_image, 0).expect("a placement");
    assert_eq!(decode, 1, "beside an image: held to no decode");
}

/// The number of a request named on its decode side alone counts the
/// decodes its encode pass admits: a request that holds its decode to the
/// workers that take images passes over a decode that takes none, by its
/// own word and by the preference of references beside an image, and one
/// that holds its decode to nothing counts every decode. The preference
/// holds the decode to nobody where no decode takes images. Under no rule:
/// the call's own count on a ring of both sides needs the route's rule
/// there ([`a_decode_that_takes_no_images_takes_a_number_under_no_rule`]).
///
/// The gateway's own selection hands its decode's policy the open
/// partners its filter takes, and that filter takes no decode without
/// vision where the request prefers one (`WS:2650-2654`, `WS:2669-2674`;
/// `P:3458-3460`, `P:3490`).
///
/// Three beds: no decode takes images, the first decode takes none, and
/// every worker takes them. The encoders process references.
#[test]
fn a_named_decode_is_counted_among_the_decodes_the_encode_pass_admits() {
    const REFERS: EncoderFacts = EncoderFacts {
        references: true,
        ..PLAIN
    };
    let engine = stock("round_robin", "consistent_hashing");
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let held = EncodeItems {
        decode_images: true,
        ..item
    };
    let refers = EncodeItems {
        references: true,
        ..item
    };
    let miss = Err(missed_on(PairSide::Decode));
    // The decode each number reaches, by the bed and by what the request
    // holds its decode to: the numbers `0`, `1` and `2`.
    type Row = (&'static str, EncodeItems<'static>, bool, [Option<usize>; 3]);
    // Whether the worker at a place of a list takes images.
    type Sees = fn(usize, usize) -> bool;
    let beds: [(Sees, [Row; 3]); 3] = [
        (
            |list, _| list != 1,
            [
                (
                    "no decode sees, an item",
                    item,
                    false,
                    [Some(0), Some(1), Some(2)],
                ),
                ("no decode sees, held", held, false, [None; 3]),
                (
                    "no decode sees, references",
                    refers,
                    true,
                    [Some(0), Some(1), Some(2)],
                ),
            ],
        ),
        (
            |list, place| (list, place) != (1, 0),
            [
                (
                    "the first sees none, an item",
                    item,
                    false,
                    [Some(0), Some(1), Some(2)],
                ),
                (
                    "the first sees none, held",
                    held,
                    false,
                    [Some(1), Some(2), None],
                ),
                (
                    "the first sees none, references",
                    refers,
                    true,
                    [Some(1), Some(2), None],
                ),
            ],
        ),
        (
            |_, _| true,
            [
                (
                    "every worker sees, an item",
                    item,
                    false,
                    [Some(0), Some(1), Some(2)],
                ),
                (
                    "every worker sees, held",
                    held,
                    false,
                    [Some(0), Some(1), Some(2)],
                ),
                (
                    "every worker sees, references",
                    refers,
                    true,
                    [Some(0), Some(1), Some(2)],
                ),
            ],
        ),
    ];
    for (sees, rows) in beds {
        let three = Three::of([3, 3, 2], sees);
        for (what, items, beside, reached) in rows {
            for (number, decode) in ["0", "1", "2"].into_iter().zip(reached) {
                let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
                // An image beside the references, where the row says so.
                let media = if beside {
                    MediaCounts {
                        images: 1,
                        ..MediaCounts::NONE
                    }
                } else {
                    MediaCounts::NONE
                };
                let request = PlaceRequest {
                    headers: &headers,
                    media,
                    ..asking(three.lists((&[REFERS; 2], &[1; 3])), items)
                };
                let answer = placed(engine, &three, &request, 1);
                match decode {
                    Some(decode) => {
                        let (_, reached) = answer.expect("a placement");
                        assert_eq!(reached, decode, "{what}: names {number}");
                    }
                    // No decode takes images under a request's own hold:
                    // the request's gap, ahead of any number.
                    None if what == "no decode sees, held" => {
                        let unseen = matches!(
                            answer,
                            Err(Unplaced::Shed {
                                emptied_by: "decode-vision",
                                side: None,
                                ..
                            })
                        );
                        assert!(unseen, "{what}: names {number}: {answer:?}");
                    }
                    None => assert_eq!(answer, miss, "{what}: names {number}"),
                }
            }
        }
    }
}

/// The prefill of a request named on its decode side alone is its
/// profile's pick among the prefills the encode pass admits, and the
/// number counts that prefill's partners. The second of three prefills is
/// of an encode class with no encoder: the turn goes over the other two,
/// and each number reaches its decode behind either.
#[test]
fn a_named_decode_is_counted_behind_a_prefill_the_encode_pass_admits() {
    let engine = stock("round_robin", "consistent_hashing");
    let three = Three::of([3, 3, 2], |_, _| true);
    let lists = || three.lists((&[PLAIN; 2], &[1, 2, 1]));
    let mut turns = BTreeSet::new();
    for number in ["0", "1", "2", "0", "1", "2"] {
        let (prefill, decode) = named(engine, &three, lists(), number).expect("a placement");
        assert_eq!(decode.to_string(), number, "the decode at the number");
        turns.insert(prefill);
    }
    assert_eq!(
        turns,
        BTreeSet::from([0, 2]),
        "no encoder serves the second"
    );
    let past = named(engine, &three, lists(), "3");
    assert_eq!(past, Err(missed_on(PairSide::Decode)), "three decodes");
}

/// The number of a request named on its decode side alone passes over a
/// decode its host masks and a decode its rule refuses, as a pair's does:
/// the call lends the places of the decodes that can be sent to and that
/// the rule takes. The first of three decodes is masked, then refused.
#[test]
fn a_named_decode_passes_over_a_decode_that_is_masked_or_refused() {
    let engine = stock("round_robin", "consistent_hashing");
    let three = Three::of([3, 3, 2], |_, _| true);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let rule = |worker: &dyn Worker| worker_id(worker) != three.id(1, 0);
    let at = |number: &str, masked: &'static [u32], admits: Option<WorkerRule<'_>>| {
        let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
        let lists = three.lists((&[PLAIN; 2], &[1; 3]));
        let lists = EncodeLists {
            pair: PairLists {
                decode_stalled: masked,
                ..lists.pair
            },
            ..lists
        };
        let request = PlaceRequest {
            headers: &headers,
            admits,
            ..asking(lists, item)
        };
        placed(engine, &three, &request, 1).map(|(_, decode)| decode)
    };
    let miss = Err(missed_on(PairSide::Decode));
    assert_eq!(at("0", &[0], None), Ok(1), "past the masked decode");
    assert_eq!(at("1", &[0], None), Ok(2));
    assert_eq!(at("2", &[0], None), miss, "two decodes are open");
    assert_eq!(at("0", &[], Some(&rule)), Ok(1), "past the refused decode");
    assert_eq!(at("1", &[], Some(&rule)), Ok(2));
    assert_eq!(at("2", &[], Some(&rule)), miss, "the rule takes two");
}

/// A number that reaches none of the decodes the encode pass admits is
/// the target's miss on the decode's side, as a number past the list is.
/// The one decode that takes images is masked by its host, and then over
/// its thresholds, and the other two take none: a request that holds its
/// decode to images, by its own
/// word or by the preference of references beside an image, is lent no
/// decode its pass admits, whatever its number. The pass refuses the lent
/// places under the places' name, which says a host's own places: the
/// request reads `target-worker`, for the decode's side.
#[test]
fn a_named_decode_no_admitted_decode_stands_for_is_missed_on_its_side() {
    const REFERS: EncoderFacts = EncoderFacts {
        references: true,
        ..PLAIN
    };
    let engine = stock("round_robin", "consistent_hashing");
    let three = Three::of([3, 3, 2], |list, place| list != 1 || place == 0);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let asks = [
        (
            "references beside an image",
            EncodeItems {
                references: true,
                ..item
            },
            1,
        ),
        (
            "its decode held to images",
            EncodeItems {
                decode_images: true,
                ..item
            },
            0,
        ),
    ];
    // Masked by its host first, and then over its thresholds under no mask.
    for stalled in [&[0_u32][..], &[]] {
        if stalled.is_empty() {
            three.workers[1][0].set_overloaded(true);
        }
        for (what, items, images) in asks {
            for number in ["0", "1", "2"] {
                let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
                let lists = three.lists((&[REFERS; 2], &[1; 3]));
                let lent = EncodeLists {
                    pair: PairLists {
                        decode_stalled: stalled,
                        ..lists.pair
                    },
                    ..lists
                };
                let request = PlaceRequest {
                    headers: &headers,
                    media: MediaCounts {
                        images,
                        ..MediaCounts::NONE
                    },
                    ..asking(lent, items)
                };
                let answer = placed(engine, &three, &request, 1);
                let miss = Err(missed_on(PairSide::Decode));
                assert_eq!(answer, miss, "{what}: names {number}, {stalled:?}");
            }
        }
    }
}

/// Where no prefill opens the pair the number of a request named on its
/// decode side alone is not read: the request is placed as one that names
/// no worker, with its item's encoder, as a pair is. Both prefills are
/// over their thresholds under a profile that weighs no load: a number
/// past the decodes and a text that is no number are placed all the same.
/// While a prefill opens the pair, the number past the decodes misses.
#[test]
fn where_no_prefill_opens_the_pair_an_encode_requests_decode_number_is_not_read() {
    let engine = stock("round_robin", "consistent_hashing");
    let three = Three::of([2, 3, 2], |_, _| true);
    let lists = || three.lists((&[PLAIN; 2], &[1; 2]));
    let past = named(engine, &three, lists(), "7");
    assert_eq!(past, Err(missed_on(PairSide::Decode)), "a prefill opens");
    for prefill in three.workers[0].iter() {
        prefill.set_overloaded(true);
    }
    for number in ["0", "7", "one"] {
        let answer = named(engine, &three, lists(), number);
        assert!(answer.is_ok(), "names {number}: {answer:?}");
    }
}

/// A named decode that the route's rule takes when it is counted and
/// refuses as a pick stays the request's one decode: each ask of the call
/// names it again, and no pair its asks named can be sent to. The request
/// misses its worker, under `target-worker`. An encode request's walk
/// writes no side, so the miss names none, where a pair's own call names
/// the decode's side.
#[test]
fn a_named_decode_its_rule_refuses_as_a_pick_misses_the_target() {
    let engine = stock("round_robin", "consistent_hashing");
    let three = Three::of([3, 3, 2], |_, _| true);
    let decode = three.id(1, 1);
    let of_named = Cell::new(0_u32);
    // The rule takes the named decode at the count, and refuses it where
    // a decision would send to it.
    let rule = |worker: &dyn Worker| {
        if worker_id(worker) != decode {
            return true;
        }
        of_named.set(of_named.get() + 1);
        of_named.get() == 1
    };
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "1")];
    let request = PlaceRequest {
        admits: Some(&rule),
        ..carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers)
    };
    assert_eq!(placed(engine, &three, &request, 1), Err(MISSED));
    assert!(of_named.get() > 1, "asked again as a pick");
}

/// An ask given up for an encoder alone is no miss of the decode a request
/// names. The encoders hold more requests from the first to the fourth,
/// and the first two cannot be sent to: the call's third decision places
/// the item on the third, with the decode at the number. Where the third
/// cannot be sent to either, the request has no worker behind its three
/// asks, though a fourth encoder is ready. It says so as a request that
/// names no worker does: its pair could be sent to at each ask, so the
/// target is not missed.
#[test]
fn a_named_decodes_item_is_placed_past_an_encoder_that_cannot_be_sent_to() {
    let presets = ["power_of_two", "round_robin", "consistent_hashing"];
    let engine = stock_of(presets, keeps_its_encoders);
    let three = Three::of([3, 3, 4], |_, _| false);
    for (held, encoder) in three.workers[2].iter().enumerate() {
        for _ in 0..held {
            encoder.increment_load();
        }
    }
    trip(&three.workers[2][0]);
    trip(&three.workers[2][1]);
    // The decode and the encoders of a request that names `number`.
    let asked = |number: &str| {
        let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
        let request = carrying(three.lists((&[PLAIN; 4], &[1; 3])), &headers);
        let placement = engine.place(&request);
        placement.map(|placement| {
            let (_, decode, encoders) = three.places(&placement);
            (decode, encoders)
        })
    };
    for place in 0..3 {
        let third = Ok((place, vec![2]));
        assert_eq!(asked(&place.to_string()), third, "the third encoder");
    }
    trip(&three.workers[2][2]);
    let no_worker = Err(Unplaced::NoWorkers);
    assert_eq!(asked("1"), no_worker, "its encoders, not its pair");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// The encode pass's refusal of the prefills' places is no miss of the
/// decode a request names: it stands as it is, under the places' name and
/// on no side, as for a request that names no worker. The host states the
/// place of the second of three prefills, whose encode class no encoder
/// serves: that prefill opens the pair, the header is read, and the pass
/// admits no prefill among the stated places. Its refusal of the decodes'
/// places bears the same name, and the decision's own word tells the two
/// ([`a_named_decode_no_admitted_decode_stands_for_is_missed_on_its_side`]).
#[test]
fn a_refusal_of_the_prefills_places_stands_for_a_request_named_on_its_decode_alone() {
    let engine = stock("round_robin", "consistent_hashing");
    let three = Three::of([3, 3, 2], |_, _| true);
    let lists = || {
        let lists = three.lists((&[PLAIN; 2], &[1, 2, 1]));
        EncodeLists {
            pair: PairLists {
                prefill_places: Some(&[1]),
                ..lists.pair
            },
            ..lists
        }
    };
    let key = (MANUAL_SESSION_HEADER, "talk-1");
    let unnamed = placed(engine, &three, &carrying(lists(), &[key]), 1);
    let held_off = matches!(
        unnamed,
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "places",
            side: None,
            ..
        })
    );
    assert!(held_off, "a request that names no worker: {unnamed:?}");
    for number in ["0", "1", "2", "7"] {
        let carried = [key, (TARGET, number)];
        let headers = Counted::of(&carried);
        let answer = placed(engine, &three, &carrying(lists(), &headers), 1);
        assert_eq!(answer, unnamed, "names {number}");
        assert_eq!(headers.reads.get(), 1, "names {number}: the header is read");
    }
}

/// A shed of the prefill side stands as it is for a request named on its
/// decode side alone, as it does for a pair: the number names no prefill.
/// The first and the third of three prefills are over their thresholds
/// under a binding that sheds such a pool, and no encoder serves the
/// second, which opens the pair. The pass admits the two others, and the
/// pair's decision sheds the request as saturated over them. A request
/// that names no worker reads the same shed, whatever the header's text.
#[test]
fn a_shed_of_the_prefill_side_stands_for_a_request_named_on_its_decode_alone() {
    let presets = ["power_of_two", "round_robin", "consistent_hashing"];
    let engine = stock_of(presets, |document| {
        for binding in &mut document.bindings {
            binding.overload = Some(OverloadSpec {
                shed_when_all_vetoed: true,
                ..OverloadSpec::default()
            });
        }
    });
    let three = Three::of([3, 3, 2], |_, _| true);
    for place in [0, 2] {
        three.workers[0][place].set_overloaded(true);
    }
    let lists = || three.lists((&[PLAIN; 2], &[1, 2, 1]));
    let key = (MANUAL_SESSION_HEADER, "talk-1");
    let unnamed = placed(engine, &three, &carrying(lists(), &[key]), 1);
    let saturated = matches!(
        unnamed,
        Err(Unplaced::Shed {
            reason: ShedReason::Saturated,
            side: Some(PairSide::Prefill),
            ..
        })
    );
    assert!(saturated, "a request that names no worker: {unnamed:?}");
    for number in ["0", "1", "2", "7", "one"] {
        let carried = [key, (TARGET, number)];
        let headers = Counted::of(&carried);
        let answer = placed(engine, &three, &carrying(lists(), &headers), 1);
        assert_eq!(answer, unnamed, "names {number}");
        assert_eq!(headers.reads.get(), 1, "names {number}: the header is read");
    }
}

/// A labelled encode request whose decode's side alone reads the name
/// counts its decodes as a labelled pair named so does
/// (`a_labelled_pair_whose_decode_alone_is_named_counts_the_decodes_its_labels_leave_out`):
/// the number counts the decodes the labels leave out too. A number that
/// reaches a decode that carries them is placed there, behind a prefill
/// and with an encoder that carry them. One that reaches a decode they
/// leave out is shed under the target's name, for the decodes, and so is
/// a number past the count and a name that is no number. A request that
/// names no worker goes to workers that carry the labels on each of its
/// three lists.
#[test]
fn a_labelled_encode_request_named_on_its_decode_side_alone_counts_the_decodes_its_labels_leave_out(
) {
    let engine = gold_of("round_robin", "consistent_hashing");
    // Prefills 0 and 1 carry the label, decodes 1 and 2, and encoder 1.
    let three = gold_lists([&[true, true, false], &[false, true, true], &[false, true]]);
    let at = |number: &str| named(engine, &three, three.lists((&[PLAIN; 2], &[1; 3])), number);
    for (number, reached) in [("1", 1), ("2", 2)] {
        for _ in 0..4 {
            let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, number)];
            let request = carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers);
            let placement = engine.place(&request).expect("a placement");
            let (prefill, decode, encoders) = three.places(&placement);
            assert!(prefill < 2, "names {number}: prefill {prefill}");
            assert_eq!(decode, reached, "names {number}");
            assert_eq!(
                encoders,
                [1],
                "names {number}: the encoder that carries the label"
            );
        }
    }
    for number in ["0", "3", "7", "one"] {
        assert_eq!(at(number), Err(missed_on(PairSide::Decode)), "{number}");
    }
    for key in ["talk-1", "talk-2", "talk-3", "talk-4"] {
        let headers = [(MANUAL_SESSION_HEADER, key)];
        let request = carrying(three.lists((&[PLAIN; 2], &[1; 3])), &headers);
        let placement = engine.place(&request).expect("a placement");
        let (prefill, decode, encoders) = three.places(&placement);
        assert!(prefill < 2 && decode > 0, "{key}: ({prefill}, {decode})");
        assert_eq!(encoders, [1], "{key}: the encoder that carries the label");
    }
}
