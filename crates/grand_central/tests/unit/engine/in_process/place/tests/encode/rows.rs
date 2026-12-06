//! The rows of a pair's request under a document that sheds a list wholly
//! over its thresholds ([`ROWS`]), held for an encode request. One encoder
//! stands open and serves every prefill.
//!
//! A request that carries no item and holds its decode to no images is its
//! pair's alone: the encode side lays no pass for it, and it answers each
//! row as the pair does, by the pair's own routine ([`again`]).
//!
//! A request that carries an item has the pass laid. The pass hands its
//! pair's decision both lists whole, and the workers it admits are each
//! side's places: the prefills an open encoder serves, and the decodes
//! that take images where the decode must. That decision asks its one
//! question of a shed, and the call asks the rule as it does for a pair.
//! So such a request answers each row as the pair does too.
//!
//! The gateway's own selection for such a request makes its pair by its
//! pair selection, under one filter of its own, which takes the workers
//! an available encoder is fit for and asks no route's rule
//! (`placed_encode_prefill_decode_workers` in
//! `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`).
//! With the one encoder here serving every prefill that filter takes every
//! worker. So no state of that selection stands behind a row whose rule
//! refuses a worker: such a row is held for a host's own rule. What the
//! cases of a worker the pass leaves out say of that selection was read
//! from those lines and not run.
//!
//! [`again`]: super::super::super::pair::again
//! [`ROWS`]: super::super::pair::rows::ROWS

use smg_worker::runtime::StallReason;

use super::{
    super::pair::rows::{
        asked_inside, failing, holds, masked, partners, stated, Answer, Kind, Row, ADMITS, HEALTHY,
        PARTNERED, ROWS, SATURATED,
    },
    *,
};

/// One item, under a key its host holds as a fingerprint.
const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

/// The encode document of the `power_of_two` preset on each of the three
/// sides, under bindings that shed a list wholly over its thresholds.
fn shedding() -> &'static InProcess {
    let mut document = fewest(DecodePick::default());
    for binding in &mut document.bindings {
        binding.overload = Some(OverloadSpec {
            shed_when_all_vetoed: true,
            ..OverloadSpec::default()
        });
    }
    hearing(document).0
}

/// What a case states of an encode request beside a row's two lists.
#[derive(Clone, Copy)]
struct Beside<'a> {
    /// The encode class each prefill hands to: the one encoder is of class
    /// `1`.
    encode_classes: &'a [u32],
    /// Where the request's decode must take images, the workers that do,
    /// by their list and their place in it. `None`: no such demand.
    sees: Option<fn(usize, usize) -> bool>,
}

/// The shed `engine` answers an encode request of one item over a row's
/// two lists and one open encoder, and the times its rule was asked.
fn asked_of(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
    beside: Beside<'_>,
) -> (Answer, usize) {
    asked_among(engine, prefills, decodes, ruled, beside, (&[PLAIN], None))
}

/// [`asked_of`] over the encoders a case states (`encoders`): what each
/// says of itself, and the places of them the request's host states.
fn asked_among(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
    beside: Beside<'_>,
    encoders: (&[EncoderFacts], Option<&[u32]>),
) -> (Answer, usize) {
    shed_said(answered_among(
        engine, prefills, decodes, ruled, beside, encoders,
    ))
}

/// The shed of what a call answered, beside the times its rule was asked.
fn shed_said(answered: (Placed, usize)) -> (Answer, usize) {
    match answered {
        (
            Err(Unplaced::Shed {
                reason, emptied_by, ..
            }),
            asked,
        ) => ((reason, emptied_by), asked),
        other => panic!("a shed, and not {other:?}"),
    }
}

/// What a call answers an encode request: the places of the workers it is
/// placed on, of the prefills, of the decodes and of the encoders, or the
/// call's whole refusal.
type Placed = Result<(usize, usize, Vec<usize>), Unplaced>;

/// What `engine` answers an encode request of one item over a row's two
/// lists and the encoders a case states, and the times its rule was asked.
fn answered_among(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
    beside: Beside<'_>,
    encoders: (&[EncoderFacts], Option<&[u32]>),
) -> (Placed, usize) {
    answered_with(engine, (prefills, decodes), ruled, beside, encoders, &KEYS)
}

/// [`answered_among`] for a request that carries the items of `keys`: the
/// one item, or none.
fn answered_with(
    engine: &'static InProcess,
    lists: (&str, &str),
    ruled: bool,
    beside: Beside<'_>,
    encoders: (&[EncoderFacts], Option<&[u32]>),
    keys: &[Identity<'static>],
) -> (Placed, usize) {
    let items = EncodeItems {
        keys,
        decode_images: beside.sees.is_some(),
        ..EncodeItems::default()
    };
    let stating = (items, MediaCounts::NONE);
    answered_stating(engine, lists, ruled, beside, encoders, stating)
}

/// [`answered_with`] for a request that states `items` beside the media
/// it holds.
fn answered_stating(
    engine: &'static InProcess,
    (prefills, decodes): (&str, &str),
    ruled: bool,
    beside: Beside<'_>,
    encoders: (&[EncoderFacts], Option<&[u32]>),
    (items, media): (EncodeItems<'_>, MediaCounts),
) -> (Placed, usize) {
    let (prefills, decodes) = (stated(prefills), stated(decodes));
    let counts = [prefills.len(), decodes.len(), encoders.0.len()];
    let mut three = Three::of(counts, beside.sees.unwrap_or(|_, _| false));
    three.partners = partners(&prefills, &decodes);
    let mut taken = Vec::new();
    for (list, workers) in [&prefills, &decodes].into_iter().enumerate() {
        for (at, worker) in workers.iter().enumerate() {
            worker.set(three.workers[list][at].as_ref());
            if worker.taken {
                taken.push(three.id(list, at));
            }
        }
    }
    let asked = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        taken.contains(&worker_id(worker))
    };
    let (prefill_stalled, decode_stalled) = (masked(&prefills), masked(&decodes));
    let (prefill_held, decode_held) = (holds(&prefills), holds(&decodes));
    let mut lists = three.lists((encoders.0, beside.encode_classes));
    lists.encoders_places = encoders.1;
    lists.pair.prefill_stalled = &prefill_stalled;
    lists.pair.prefill_held = &prefill_held;
    lists.pair.decode_stalled = &decode_stalled;
    lists.pair.decode_held = &decode_held;
    let request = PlaceRequest {
        admits: if ruled { Some(&admits) } else { None },
        media,
        ..asking(lists, items)
    };
    let placed = engine.place(&request);
    let answer = placed.map(|placement| three.places(&placement));
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    (answer, asked.get())
}

/// Every prefill of `prefills` hands to the one encoder, and the request's
/// decode takes whatever worker.
fn served(prefills: &str) -> Vec<u32> {
    vec![1; stated(prefills).len()]
}

/// The shed `engine` answers an encode request over a row's two lists and
/// the one open encoder, and the times its rule was asked: a request that
/// carries the items of `keys`, the one item or none.
fn asked_in(
    engine: &'static InProcess,
    row: &Row,
    ruled: bool,
    keys: &[Identity<'static>],
) -> (Answer, usize) {
    let beside = Beside {
        encode_classes: &served(row.prefills),
        sees: None,
    };
    let lists = (row.prefills, row.decodes);
    shed_said(answered_with(
        engine,
        lists,
        ruled,
        beside,
        (&[PLAIN], None),
        keys,
    ))
}

/// Holds every row of `kind` for an encode request that carries no item,
/// which is its pair's alone: one engine answers them all, each over lists
/// of its own.
fn held(kind: Kind) {
    let engine = shedding();
    let failed = failing(kind, |row, ruled| asked_in(engine, row, ruled, &[]));
    assert!(failed.is_empty(), "{failed:#?}");
}

/// An encode request that carries an item answers each row as its pair
/// does: the shed, and the times its rule is asked. Its pass is laid, and
/// with the one encoder serving every prefill the pass admits every
/// worker of the two lists. So its pair's decision judges the lists a
/// pair's does, and the call asks the rule as it does for a pair.
#[test]
fn an_encode_request_with_an_item_answers_each_row_as_its_pair_does() {
    let engine = shedding();
    let failed = ROWS.iter().filter_map(|row| {
        let said = (row.answer, row.asked);
        let answered = asked_in(engine, row, row.kind != Kind::Unruled, &KEYS);
        (answered != said).then(|| format!("{}: {answered:?}, and not {said:?}", row.name))
    });
    let failed: Vec<String> = failed.collect();
    assert!(failed.is_empty(), "{failed:#?}");
}

/// A rule that takes prefills none of which pairs with a decode, and a
/// decode, behind a first decision that shed the request over its
/// prefills. The first prefill is over its thresholds, pairs with the
/// decode, and is refused by the rule. The second is not ready, pairs
/// with nobody, and is the one prefill the rule takes.
///
/// Such a rule is answered as one that takes no prefill: the first
/// decision's shed stands, and the decodes are not asked. So it is for a
/// request with no item, which is its pair's, and for one the pass is
/// laid for: by an item, or by a decode held to the ones that take
/// images, which its demand does and references beside an image do.
/// Where the rule's one prefill is over its thresholds and the rule
/// takes no decode, the first shed stands too, for the prefills' side.
///
/// The gateway's own selection holds no prefill that pairs with no decode
/// (`PdPairIndex::build` in
/// `model_gateway/src/routers/common/pair_index.rs`). Under a filter that
/// takes the same workers it would judge its prefill list whole, the
/// first prefill alone, and answer its overload shed (`admitted_pool` and
/// `pair_pass` in `model_gateway/src/routers/common/placement.rs`). So
/// the answer is of that selection's kind here, for each of these
/// requests. That is read from those lines and not run.
#[test]
fn a_rule_whose_prefills_pair_with_nobody_takes_no_prefill_of_an_encode_request() {
    let engine = shedding();
    let lists = ("v- u+x", "o+");
    let asked = |keys: &[Identity<'static>], sees: Option<fn(usize, usize) -> bool>| {
        let beside = Beside {
            encode_classes: &served(lists.0),
            sees,
        };
        shed_said(answered_with(
            engine,
            lists,
            true,
            beside,
            (&[PLAIN], None),
            keys,
        ))
    };
    assert_eq!(asked(&[], None), (SATURATED, 2));
    assert_eq!(asked(&KEYS, None), (SATURATED, 2));
    assert_eq!(asked(&[], Some(|_, _| true)), (SATURATED, 2));
    // References beside an image lay the pass too, with no item and no
    // demand of the decode.
    let classes = served(lists.0);
    let beside = Beside {
        encode_classes: &classes,
        sees: None,
    };
    let by_references = (
        EncodeItems {
            references: true,
            ..EncodeItems::default()
        },
        MediaCounts {
            images: 1,
            ..MediaCounts::NONE
        },
    );
    let answered = answered_stating(engine, lists, true, beside, (&[PLAIN], None), by_references);
    assert_eq!(shed_said(answered), (SATURATED, 2));
    // Where the rule's one prefill is over its thresholds and the rule
    // takes no decode, the first shed stands, for the prefills' side.
    let stood = answered_with(
        engine,
        ("v- v+x", "o-"),
        true,
        beside,
        (&[PLAIN], None),
        &KEYS,
    );
    assert!(
        matches!(
            stood.0,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                side: Some(PairSide::Prefill),
                ..
            })
        ),
        "{stood:?}"
    );
}

/// The first decision of an encode request with no item that sheds it as
/// saturated over a list of its pair stands where the rule takes no worker
/// of a list, in the pair's two cases: the rule takes no prefill and the
/// shed was made over the prefills, or the rule takes a prefill and no
/// decode and its prefills let the shed stand.
///
/// The gateway's own selection answers its overload shed in each of these
/// rows, as for a pair: it judges the prefill list whole where the rule
/// takes none of it, the rule's prefills where none of them can take the
/// request, and else the decode list
/// (`model_gateway/src/routers/common/placement.rs:2866-2884`,
/// `:2909-2936`, `admitted_pool` at `:1831-1852`, `failure_from` at
/// `:1710-1722`, on main `56773d28d`).
#[test]
fn an_encode_requests_saturated_shed_stands_where_the_rule_takes_no_worker_of_a_list() {
    held(Kind::Stands);
}

/// A rule that takes no worker of a list of an encode request's pair is
/// told by name where no shed of the first decision is the answer, as for
/// a pair: a request with no item.
#[test]
fn an_encode_requests_rule_that_takes_no_worker_of_a_list_is_told_where_no_shed_stands() {
    held(Kind::Told);
}

/// A rule that takes a worker of each list of an encode request's pair is
/// answered by the call's next decision, made among them: a request with
/// no item.
#[test]
fn an_encode_requests_rule_that_takes_a_worker_of_each_list_is_answered_by_the_next_decision() {
    held(Kind::Among);
}

/// The first decision of an encode request with no item that sheds it
/// with no endpoint stands where the rule takes no worker of a list of
/// its pair, as a pair's does.
#[test]
fn an_encode_requests_shed_with_no_endpoint_stands_where_the_rule_takes_no_worker_of_a_list() {
    held(Kind::Keeps);
}

/// An encode request with no item is its pair's. Its rule that takes only
/// prefills over their thresholds and no decode is judged by one decision
/// more, as a pair's is: held to the rule's prefills with no decode lent,
/// it sheds the request as saturated over them, and that shed is the
/// answer, for the prefill side.
#[test]
fn a_rule_of_prefills_over_their_thresholds_alone_is_judged_for_a_request_with_no_item() {
    held(Kind::Judged);
    let engine = shedding();
    for row in ROWS.iter().filter(|row| row.kind == Kind::Judged) {
        let beside = Beside {
            encode_classes: &served(row.prefills),
            sees: None,
        };
        let lists = (row.prefills, row.decodes);
        let lone = (&[PLAIN][..], None);
        let (placed, _) = answered_with(engine, lists, true, beside, lone, &[]);
        assert_eq!(sided(&placed).1, Some(PairSide::Prefill), "{}", row.name);
    }
}

/// A request the encode pass is laid for is asked that decision too, as
/// its pair is. The first prefill is open and the second over its
/// thresholds; the rule takes the second alone, and no decode. One
/// decision more, held to the rule's prefill, sheds the request as
/// saturated over it: with no item, with an item where the encoder
/// serves every prefill, and with an item where a third prefill hands to
/// no encoder.
#[test]
fn a_rule_of_prefills_over_their_thresholds_alone_is_judged_for_a_request_with_an_item() {
    let engine = shedding();
    let asked = |prefills: &str, encode_classes: &[u32], keys: &[Identity<'static>]| {
        let beside = Beside {
            encode_classes,
            sees: None,
        };
        let (lists, lone) = ((prefills, "o-"), (&[PLAIN][..], None));
        shed_said(answered_with(engine, lists, true, beside, lone, keys)).0
    };
    assert_eq!(asked("o- v+", &[1, 1], &[]), SATURATED);
    assert_eq!(asked("o- v+", &[1, 1], &KEYS), SATURATED);
    assert_eq!(asked("o- v+ o-", &[1, 1, 2], &KEYS), SATURATED);
}

/// The rule of an encode request is asked behind a first decision that
/// sheds it with no endpoint, as a pair's is, and the call's next
/// decision is made among the rule's workers. The one partner is under a
/// liveness doubt beside an idle decode that pairs with no prefill, and
/// the rule takes the prefill and the partner: among those alone the
/// pair's default crosses the doubt, and the request is placed on the
/// two. Under no rule the first decision's shed is the answer.
///
/// So it is with no item and with one. A request with an item is placed
/// on the one encoder too.
#[test]
fn an_encode_requests_rule_asked_behind_a_shed_with_no_endpoint_pairs_across_a_doubt() {
    let engine = shedding();
    let beside = Beside {
        encode_classes: &[1],
        sees: None,
    };
    let (lists, one) = (("o+", "s+ o-x"), (&[PLAIN][..], None));
    let placed = answered_with(engine, lists, true, beside, one, &[]);
    assert_eq!(placed, (Ok((0, 0, vec![])), 5));
    let unruled = shed_said(answered_with(engine, lists, false, beside, one, &[]));
    assert_eq!(unruled, (HEALTHY, 0));
    let with_an_item = answered_with(engine, lists, true, beside, one, &KEYS);
    assert_eq!(with_an_item, (Ok((0, 0, vec![0])), 5));
    let unruled = asked_of(engine, "o+", "s+ o-x", false, beside);
    assert_eq!(unruled, (HEALTHY, 0));
}

/// An encode request with no item that states no rule keeps its first
/// decision's shed.
#[test]
fn an_encode_request_with_no_rule_keeps_the_shed_of_its_first_decision() {
    held(Kind::Unruled);
}

/// A prefill no encoder serves is outside the list a shed is made over.
/// The first prefill is over its thresholds. The second is under them and
/// hands to no encoder, so the pass leaves it out of the request's
/// places, and the pair's decision sheds over the first alone and says
/// the prefill list: under no rule that shed is the answer. The rule
/// takes no prefill: the shed was made over the prefills, and it stands,
/// as a pair's does. So it does with both prefills served and over their
/// thresholds.
///
/// The gateway's own selection hands its pair selection one filter for
/// such a request, which refuses a prefill no available encoder pairs
/// with, and no rule of a route beside it
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2651-2654`,
/// `:2663`, on main `56773d28d`). Under that filter alone it judges the
/// first prefill, which the filter takes, and answers its overload shed,
/// as the decision here does under no rule. A filter that takes neither
/// prefill, as that filter beside this rule takes neither, has the prefill
/// list judged whole
/// (`model_gateway/src/routers/common/placement.rs:1831-1852`): the second
/// prefill is under its thresholds, and the answer is that there is no
/// worker. Under the rule the call keeps the shed made over the first
/// prefill, where such a filter would answer that there is no worker.
#[test]
fn a_shed_is_made_over_the_prefills_an_encoder_serves() {
    let engine = shedding();
    let beside = |encode_classes| Beside {
        encode_classes,
        sees: None,
    };
    let part = beside(&[1, 2]);
    assert_eq!(asked_of(engine, "v+ o+", "o+", false, part), (SATURATED, 0));
    assert_eq!(asked_of(engine, "v- o-", "o+", true, part), (SATURATED, 2));
    let whole = beside(&[1, 1]);
    assert_eq!(asked_of(engine, "v- v-", "o+", true, whole), (SATURATED, 2));
}

/// So it is for the decodes. The request's decode must take images. The
/// first decode takes them and is over its thresholds, and the second
/// takes none and is under them, so the pass leaves it out of the
/// request's places, and the pair's decision sheds over the first alone
/// and says the decode list: under no rule that shed is the answer. The
/// rule takes the prefill and no decode: the shed stands, as a pair's
/// does. So it does with both decodes taking images and over their
/// thresholds.
///
/// The gateway's own selection hands its pair selection one filter for
/// such a request, which takes a decode that takes images where the
/// request's decode must, and no rule of a route beside it
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2651-2654`,
/// `:2663`, on main `56773d28d`). Under that filter alone it judges the first
/// decode, which the filter takes, and answers its overload shed
/// (`model_gateway/src/routers/common/placement.rs:2909-2936`,
/// `:1831-1852`). A filter that takes no decode has the decode list judged
/// whole: the second decode is under its thresholds, and the answer is
/// that there is no worker. Under the rule the call keeps the shed made
/// over the first decode, where such a filter would answer that there is
/// no worker.
#[test]
fn a_shed_is_made_over_the_decodes_that_take_the_images() {
    let engine = shedding();
    let beside = |sees: fn(usize, usize) -> bool| Beside {
        encode_classes: &[1],
        sees: Some(sees),
    };
    let part = beside(|list, place| (list, place) == (1, 0));
    assert_eq!(asked_of(engine, "o+", "v+ o+", false, part), (SATURATED, 0));
    assert_eq!(asked_of(engine, "o+", "v- o-", true, part), (SATURATED, 3));
    let whole = beside(|list, _| list == 1);
    assert_eq!(asked_of(engine, "o+", "v- v-", true, whole), (SATURATED, 3));
}

/// The decision's word of the decodes stands beside a prefill no encoder
/// serves. The second prefill hands to no encoder, so the pass leaves it
/// out of the request's places. The first stands there, beside the one
/// decode, which is over its thresholds: the decision sheds over the
/// decodes, and says so. The rule takes the second prefill and no decode,
/// and the shed stands, as a pair's does behind such a rule. Where the
/// rule takes no prefill either, the request is shed under the rule's
/// name, as a pair's is behind a shed made over the decodes. With both
/// prefills served the shed stands the same way.
///
/// The gateway's own selection would hold such a request to the first
/// prefill by its filter, and a filter that takes no prefill, as that
/// filter beside this rule takes none, has the prefill list judged whole
/// (`model_gateway/src/routers/common/placement.rs:2866-2884`,
/// `:1831-1852`, on main `56773d28d`): both prefills are under their
/// thresholds, and the answer is that there is no worker. That is read
/// from its lines and not run. Under the rule that takes the second
/// prefill the call keeps the shed made over the decodes.
#[test]
fn a_shed_over_the_decodes_stands_beside_a_prefill_no_encoder_serves() {
    let engine = shedding();
    let beside = |encode_classes| Beside {
        encode_classes,
        sees: None,
    };
    let part = beside(&[1, 2]);
    assert_eq!(asked_of(engine, "o- o+", "v-", true, part), (SATURATED, 3));
    assert_eq!(asked_of(engine, "o- o-", "v-", true, part), (ADMITS, 2));
    let whole = beside(&[1, 1]);
    assert_eq!(asked_of(engine, "o- o+", "v-", true, whole), (SATURATED, 3));
}

/// Places of the encoders alone ([`EncodeLists::encoders_places`]) hold an
/// encode request's pair to the prefills the encoders at them serve. Two
/// encoders of one class, and the request held to the first. The one
/// prefill is over its thresholds and the rule takes no prefill: the
/// pair's decision sheds over the prefills, and its shed stands.
///
/// Where the encoders at the places leave a prefill out, the pass leaves
/// it out of the request's places for the prefills. The second prefill
/// hands to the second encoder alone, which stands outside the places,
/// and both prefills are over their thresholds: the decision sheds over
/// the first, and the shed stands. With no places stated both prefills
/// are served, and the shed stands the same way.
///
/// The gateway's own selection states no places, and asks no route's
/// rule of such a request
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2651-2663`,
/// on main `56773d28d`): the state is a host's own.
#[test]
fn places_of_the_encoders_hold_the_pair_to_the_prefills_they_serve() {
    let engine = shedding();
    let first: &[u32] = &[0];
    // The second encoder is of the class `second`, and the request is held
    // to the first encoder where `held`.
    let asked = |prefills: &str, hands: &[u32], second: u32, held: bool| {
        let encoders = [
            PLAIN,
            EncoderFacts {
                class: second,
                ..PLAIN
            },
        ];
        let beside = Beside {
            encode_classes: hands,
            sees: None,
        };
        let among = (&encoders[..], held.then_some(first));
        asked_among(engine, prefills, "o+", true, beside, among)
    };
    assert_eq!(asked("v-", &[1], 1, true), (SATURATED, 1));
    assert_eq!(asked("v- v-", &[1, 2], 2, true), (SATURATED, 2));
    assert_eq!(asked("v- v-", &[1, 2], 2, false), (SATURATED, 2));
}

/// So it is the other way round. The request's decode must take images
/// and the second decode takes none, so the pass leaves it out of the
/// request's places. The first stands there, beside the one prefill,
/// which is over its thresholds: the decision sheds over the prefills,
/// and says so. The rule takes no prefill, and the shed stands, as a
/// pair's does. So it does with both decodes taking images.
#[test]
fn a_shed_over_the_prefills_stands_beside_a_decode_that_takes_no_images() {
    let engine = shedding();
    let beside = |sees: fn(usize, usize) -> bool| Beside {
        encode_classes: &[1],
        sees: Some(sees),
    };
    let part = beside(|list, place| (list, place) == (1, 0));
    assert_eq!(asked_of(engine, "v-", "o+ o+", true, part), (SATURATED, 1));
    let whole = beside(|list, _| list == 1);
    assert_eq!(asked_of(engine, "v-", "o+ o+", true, whole), (SATURATED, 1));
}

/// An encode request's decision made from inside another of its thread
/// keeps its word of a shed for its call, as a pair's does
/// ([`asked_inside`]): its prefills are over their thresholds under
/// bindings that shed, its rule takes none of them, and it keeps its
/// decision's shed though the thread's buffers were lent when it was made.
#[test]
fn an_encode_decision_inside_another_keeps_its_word_of_a_shed() {
    let engine = shedding();
    let beside = Beside {
        encode_classes: &[1, 1],
        sees: None,
    };
    for (lent, answered) in asked_inside(|| asked_of(engine, "v- v-", "o+", true, beside)) {
        assert_eq!(answered, (SATURATED, 2), "inside a decision: {lent}");
    }
    // The decodes' word is kept the same way.
    let one = Beside {
        encode_classes: &[1],
        sees: None,
    };
    for (lent, answered) in asked_inside(|| asked_of(engine, "o+", "v-", true, one)) {
        assert_eq!(answered, (SATURATED, 2), "the decodes; inside: {lent}");
    }
}

/// A prefill that stands and whose one partner takes no images sheds an
/// encode request for the decode side. The request's item needs a decode
/// that takes images, and one of the two decodes takes none: the pass
/// leaves it out of the request's places. The first prefill pairs with
/// that decode alone. The second pairs with the decode that takes images
/// and is over its thresholds.
///
/// The request is shed with no endpoint under `partnered`. The first
/// prefill stands and pairs with a decode of the pool, so the question
/// judges the decodes at the request's places: the one there is under its
/// thresholds, and the request is not saturated. That decode is no
/// partner of the prefill that stands, so the pass over that prefill's
/// partners keeps nobody.
///
/// The shed names the decode side: a prefill that pairs with a decode of
/// the pool stands.
///
/// The gateway's own selection pairs by its pool's index
/// (`PdPairIndex::build` in
/// `model_gateway/src/routers/common/pair_index.rs`). It takes the
/// decodes that take the images in its filter
/// (`placed_encode_prefill_decode_workers` in
/// `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`).
/// The first prefill is eligible there with no decode open for it, and
/// that selection answers that it has no worker, for the decode's role:
/// by a run of it over this state, which this crate holds no case of. The
/// answer here is of that kind, and for that role.
#[test]
fn a_prefill_whose_partner_takes_no_images_sheds_an_encode_request_for_the_decode_side() {
    let engine = shedding();
    // The second decode alone takes images.
    let mut three = Three::of([2, 2, 1], |list, place| (list, place) == (1, 1));
    // Two pairs apart: each prefill pairs with the decode at its place.
    three.partners = PartnerClasses::number(2, [&[0][..], &[1][..]]);
    three.workers[0][1].set_overloaded(true);
    let items = EncodeItems {
        keys: &KEYS,
        decode_images: true,
        ..EncodeItems::default()
    };
    let lists = three.lists((&[PLAIN], &[1, 1]));
    let placed = engine.place(&asking(lists, items));
    let placed = placed.map(|placement| three.places(&placement));
    assert!(
        matches!(
            placed,
            Err(Unplaced::Shed {
                reason: ShedReason::NoEndpoints,
                emptied_by: "partnered",
                side: Some(PairSide::Decode),
                ..
            })
        ),
        "{placed:?}"
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// An image need is not placed across a liveness doubt beside a prefill
/// that stands. The request carries no item, and its decode must take
/// images. One of the two decodes takes none: the pass leaves it out of
/// the request's places. The first prefill stands and pairs with that
/// decode alone. The second pairs with the decode that takes images, and
/// is under a liveness doubt.
///
/// The pair's default judges the prefills that have a decode to pair
/// with anywhere in the decode pool, in or outside the request's places:
/// the first prefill is one of them. It stands, and the decode at the
/// request's places stands, so the pool is not vetoed on every worker.
/// The default pairs nobody, and the request has no endpoint under
/// `partnered`, for the decode side. A default handed the decodes that
/// take images alone would not judge the first prefill: it would lift
/// the liveness veto and pair the second prefill with its decode.
///
/// The gateway's own selection answers that no decode is available
/// there, by a run of it over this state, which this crate holds no case
/// of. An open prefill stands, no open prefill has an open partner, and
/// its default answers nothing for a pool that is not vetoed on every
/// worker (`pair_pass` and `relaxed_pair` in
/// `model_gateway/src/routers/common/placement.rs`).
#[test]
fn an_image_need_is_not_placed_across_a_doubt_beside_a_prefill_that_stands() {
    let engine = shedding();
    // The second decode alone takes images.
    let mut three = Three::of([2, 2, 1], |list, place| (list, place) == (1, 1));
    // Two pairs apart: each prefill pairs with the decode at its place.
    three.partners = PartnerClasses::number(2, [&[0][..], &[1][..]]);
    three.workers[0][1].set_stall(Some(StallReason::Wedged));
    let items = EncodeItems {
        decode_images: true,
        ..EncodeItems::default()
    };
    let lists = three.lists((&[PLAIN], &[1, 1]));
    let placed = engine.place(&asking(lists, items));
    let placed = placed.map(|placement| three.places(&placement));
    assert_eq!(sided(&placed), (PARTNERED, Some(PairSide::Decode)));
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// An encode request that states a hard demand is answered as its pair
/// is: as it was before a pair's decision asked its one question. The
/// demand hands the pair's decision a part of each list, the workers that
/// meet it. Every worker of the two states meets the demand, the one
/// encoder too, so the same lists answer by the question where the
/// request states no demand and carries no item.
///
/// The decision asks no question. The prefill's one partner is not ready
/// beside a decode over its thresholds that pairs with nobody. By the
/// question every ready decode is over its thresholds, and the shed is
/// saturated. Behind the demand the health stage names it.
///
/// A pass the overload veto ended keeps its word. The partner is over its
/// thresholds beside a decode with room that pairs with nobody and stands
/// under a liveness doubt. By the question the request has no endpoint,
/// under the health stage. Behind the demand the shed stays saturated.
///
/// A request that carries an item under no demand is answered by the
/// question, as its pair is: its pass is laid, and its pair's decision is
/// handed both lists whole.
#[test]
fn an_encode_request_that_states_a_hard_demand_is_answered_as_before_the_question() {
    let engine = shedding();
    let wire = Demands {
        runtime: 2,
        ..Demands::default()
    };
    let shed = |decodes: &str, demands: Demands, keys: &[Identity<'static>]| -> Answer {
        let (prefills, decodes) = (stated("o+"), stated(decodes));
        let mut three = Three::of([prefills.len(), decodes.len(), 1], |_, _| false);
        // Every worker of the three lists states the demand's runtime.
        three.published = [0, 1, 2].map(|list| {
            PublishedList::with_facts(Arc::clone(&three.workers[list]), |_| {
                let mut facts = FixedFacts::default();
                facts.demands.runtime = 2;
                facts
            })
        });
        three.partners = partners(&prefills, &decodes);
        for (at, worker) in decodes.iter().enumerate() {
            worker.set(three.workers[1][at].as_ref());
        }
        let items = EncodeItems {
            keys,
            ..EncodeItems::default()
        };
        let request = PlaceRequest {
            demands,
            ..asking(three.lists((&[PLAIN], &[1])), items)
        };
        let placed = engine.place(&request);
        match placed.map(|placement| three.places(&placement)) {
            Err(Unplaced::Shed {
                reason, emptied_by, ..
            }) => (reason, emptied_by),
            other => panic!("a shed, and not {other:?}"),
        }
    };
    let (none, one): (&[Identity<'static>], &[Identity<'static>]) = (&[], &KEYS);
    for keys in [none, one] {
        // No demand: answered by the question, with an item and with none.
        assert_eq!(shed("u+ v+x", Demands::default(), keys), SATURATED);
        assert_eq!(shed("v+ s+x", Demands::default(), keys), HEALTHY);
        // Behind the demand: as before the question.
        assert_eq!(shed("u+ v+x", wire, keys), HEALTHY);
        assert_eq!(shed("v+ s+x", wire, keys), SATURATED);
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// The side of a call's shed, beside its reason and the stage it names.
fn sided(placed: &Placed) -> (Answer, Option<PairSide>) {
    match placed {
        Err(Unplaced::Shed {
            reason,
            emptied_by,
            side,
            ..
        }) => ((*reason, *emptied_by), *side),
        other => panic!("a shed, and not {other:?}"),
    }
}

/// A request with an item is asked the question beside a decode that
/// pairs with nobody, as one with no item is. The prefill's one partner
/// is over its thresholds beside an idle decode that pairs with no
/// prefill. The idle decode keeps the decode list from being wholly over
/// its thresholds, and the request has no endpoint.
///
/// The other way round, the one partner is not ready beside a decode over
/// its thresholds that pairs with no prefill. Every ready decode is over
/// its thresholds, and the request is shed as saturated.
///
/// The gateway's own selection answers an item's request so where the
/// decode apart is of the encoder's runtime: its filter for such a
/// request takes that decode (`placed_encode_prefill_decode_workers` in
/// `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`),
/// and it judges the decodes its filter takes (`admitted_pool` in
/// `model_gateway/src/routers/common/placement.rs`). In a fleet of two
/// runtimes, where the decode apart is of a runtime no available encoder
/// is of, the filter leaves that decode out, and that selection judges
/// the one partner. The lists the engine is handed say one state for the
/// two. That is read from those lines and not run.
#[test]
fn an_items_shed_is_judged_by_the_question_beside_a_decode_that_pairs_with_nobody() {
    let engine = shedding();
    let beside = Beside {
        encode_classes: &[1],
        sees: None,
    };
    let one = (&[PLAIN][..], None);
    let alone = |lists| shed_said(answered_with(engine, lists, false, beside, one, &[]));
    assert_eq!(asked_of(engine, "o+", "v+ o+x", false, beside).0, PARTNERED);
    assert_eq!(alone(("o+", "v+ o+x")).0, PARTNERED);
    assert_eq!(asked_of(engine, "o+", "u+ v+x", false, beside).0, SATURATED);
    assert_eq!(alone(("o+", "u+ v+x")).0, SATURATED);
}

/// A request with an item has no endpoint where the one prefill an open
/// encoder serves pairs with no decode. Both prefills are over their
/// thresholds. The first hands to the open encoder and pairs with no
/// decode. The second pairs with the one decode and hands to an encoder
/// that is registered and cannot be sent to: the pass leaves it out of
/// the request's places. No prefill at those places pairs with a decode,
/// so the question judges a list that holds nobody, and the request is
/// shed with no endpoint under `partnered`, for the prefill side.
///
/// The gateway's own selection answers its overload shed there, for the
/// prefill's role. Its filter for such a request takes no prefill of its
/// pool. The pool does not hold the first, which pairs with no decode
/// (`PdPairIndex::build` in
/// `model_gateway/src/routers/common/pair_index.rs`), and no available
/// encoder is fit for the second (`placed_encode_prefill_decode_workers`
/// in `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`).
/// It then judges its prefill list whole (`admitted_pool` in
/// `model_gateway/src/routers/common/placement.rs`): the second prefill,
/// over its thresholds. That is read from those lines and not run. So
/// the shed here names that selection's role, and its reason is not that
/// selection's: the question judges the prefills at the request's
/// places, and not the list whole where none of them pairs.
///
/// With both encoders open the pass admits both prefills, and the
/// request is shed as saturated, for the prefill side.
#[test]
fn an_item_has_no_endpoint_where_the_prefill_its_encoder_serves_pairs_with_nobody() {
    let engine = shedding();
    // Whether the second encoder can be sent to.
    let shed = |second_open: bool| {
        let mut three = Three::of([2, 1, 2], |_, _| false);
        // The second prefill alone pairs with the decode.
        three.partners = PartnerClasses::number(1, [&[][..], &[0][..]]);
        three.workers[0][0].set_overloaded(true);
        three.workers[0][1].set_overloaded(true);
        if !second_open {
            three.workers[2][1].set_status(WorkerStatus::NotReady);
        }
        let encoders = [PLAIN, EncoderFacts { class: 2, ..PLAIN }];
        let items = EncodeItems {
            keys: &KEYS,
            ..EncodeItems::default()
        };
        let placed = engine.place(&asking(three.lists((&encoders, &[1, 2])), items));
        sided(&placed.map(|placement| three.places(&placement)))
    };
    assert_eq!(shed(false), (PARTNERED, Some(PairSide::Prefill)));
    assert_eq!(shed(true), (SATURATED, Some(PairSide::Prefill)));
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// The rule of a request the encode pass is laid for is asked behind a
/// shed with no endpoint, beside a decode the pass leaves out as
/// elsewhere. The request's decode must take images, and the third decode
/// takes none: the pass leaves it out of the request's places. The
/// prefill's one partner is under a liveness doubt, beside an idle decode
/// that pairs with no prefill. Under no rule the request has no endpoint,
/// under the health stage and for the decode side. The rule takes the
/// prefill and the partner: the call's next decision, made among the
/// two, crosses the doubt and places the request. So it is with an item
/// and with none: the image need alone lays the pass.
///
/// The gateway's own selection asks no route's rule of such a request:
/// its own filter stands in the rule's place
/// (`placed_encode_prefill_decode_workers` in
/// `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`).
/// That filter takes the idle decode, so the decodes it judges are not
/// all under a veto, and its default crosses no doubt (`relaxed_pair` in
/// `model_gateway/src/routers/common/placement.rs`). It answers that it
/// has no worker, for the decode's role. That is read from those lines
/// and not run.
#[test]
fn an_encode_requests_rule_is_asked_behind_a_shed_with_no_endpoint_beside_a_decode_left_out() {
    let engine = shedding();
    let beside = Beside {
        encode_classes: &[1],
        sees: Some(|list, place| list == 1 && place < 2),
    };
    let (lists, one) = (("o+", "s+ o-x o-x"), (&[PLAIN][..], None));
    for keys in [&KEYS[..], &[]] {
        let items = keys.len();
        let (shed, asked) = answered_with(engine, lists, false, beside, one, keys);
        let unruled = (sided(&shed), asked);
        let no_endpoint = ((HEALTHY, Some(PairSide::Decode)), 0);
        assert_eq!(unruled, no_endpoint, "{items} item(s)");
        // The one encoder takes the item.
        let encoders = vec![0; items];
        let placed = answered_with(engine, lists, true, beside, one, keys);
        assert_eq!(placed, (Ok((0, 0, encoders)), 6), "{items} item(s)");
    }
}
