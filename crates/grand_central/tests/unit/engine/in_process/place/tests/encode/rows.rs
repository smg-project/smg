use smg_worker::runtime::StallReason;

use super::{
    super::pair::rows::{
        asked_inside, failing, holds, masked, partners, stated, Answer, Kind, Row, ADMITS, HEALTHY,
        PARTNERED, ROWS, SATURATED,
    },
    *,
};

const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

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

#[derive(Clone, Copy)]
struct Beside<'a> {
    encode_classes: &'a [u32],
    /// `None` means the request's decode has no demand to take images.
    sees: Option<fn(usize, usize) -> bool>,
}

fn asked_of(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
    beside: Beside<'_>,
) -> (Answer, usize) {
    asked_among(engine, prefills, decodes, ruled, beside, (&[PLAIN], None))
}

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

type Placed = Result<(usize, usize, Vec<usize>), Unplaced>;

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

fn served(prefills: &str) -> Vec<u32> {
    vec![1; stated(prefills).len()]
}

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

fn held(kind: Kind) {
    let engine = shedding();
    let failed = failing(kind, |row, ruled| asked_in(engine, row, ruled, &[]));
    assert!(failed.is_empty(), "{failed:#?}");
}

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

#[test]
fn an_encode_requests_saturated_shed_stands_where_the_rule_takes_no_worker_of_a_list() {
    held(Kind::Stands);
}

#[test]
fn an_encode_requests_rule_that_takes_no_worker_of_a_list_is_told_where_no_shed_stands() {
    held(Kind::Told);
}

#[test]
fn an_encode_requests_rule_that_takes_a_worker_of_each_list_is_answered_by_the_next_decision() {
    held(Kind::Among);
}

#[test]
fn an_encode_requests_shed_with_no_endpoint_stands_where_the_rule_takes_no_worker_of_a_list() {
    held(Kind::Keeps);
}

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

#[test]
fn an_encode_request_with_no_rule_keeps_the_shed_of_its_first_decision() {
    held(Kind::Unruled);
}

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

#[test]
fn places_of_the_encoders_hold_the_pair_to_the_prefills_they_serve() {
    let engine = shedding();
    let first: &[u32] = &[0];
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
    let one = Beside {
        encode_classes: &[1],
        sees: None,
    };
    for (lent, answered) in asked_inside(|| asked_of(engine, "o+", "v-", true, one)) {
        assert_eq!(answered, (SATURATED, 2), "the decodes; inside: {lent}");
    }
}

#[test]
fn a_prefill_whose_partner_takes_no_images_sheds_an_encode_request_for_the_decode_side() {
    let engine = shedding();
    let mut three = Three::of([2, 2, 1], |list, place| (list, place) == (1, 1));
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

#[test]
fn an_image_need_is_not_placed_across_a_doubt_beside_a_prefill_that_stands() {
    let engine = shedding();
    let mut three = Three::of([2, 2, 1], |list, place| (list, place) == (1, 1));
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
        assert_eq!(shed("u+ v+x", Demands::default(), keys), SATURATED);
        assert_eq!(shed("v+ s+x", Demands::default(), keys), HEALTHY);
        assert_eq!(shed("u+ v+x", wire, keys), HEALTHY);
        assert_eq!(shed("v+ s+x", wire, keys), SATURATED);
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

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

#[test]
fn an_item_has_no_endpoint_where_the_prefill_its_encoder_serves_pairs_with_nobody() {
    let engine = shedding();
    let shed = |second_open: bool| {
        let mut three = Three::of([2, 1, 2], |_, _| false);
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
        let encoders = vec![0; items];
        let placed = answered_with(engine, lists, true, beside, one, keys);
        assert_eq!(placed, (Ok((0, 0, encoders)), 6), "{items} item(s)");
    }
}
