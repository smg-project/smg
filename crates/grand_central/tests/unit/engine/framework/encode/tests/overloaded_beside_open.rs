use super::*;

const OVER: LiftedVeto = LiftedVeto::Overload;
const DOUBTED: LiftedVeto = LiftedVeto::Liveness;

/// Each way but overload that health keeps a row out.
const SPOILS: [fn(&mut Health); 4] = [
    |health| health.stalled = true,
    |health| health.healthy = false,
    |health| health.draining = true,
    |health| health.breaker_open = true,
];

/// Two encode classes, each with an encoder, a prefill and a decode of its own. Encoder 0 is open
/// and encoder 1 is over its thresholds.
fn two_classes() -> Bed {
    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 2, 0)];
    bed.prefill_classes = vec![1, 2];
    bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 2, 0)];
    bed
}

fn stalled(row: Candidate) -> Candidate {
    let mut row = row;
    row.health.stalled = true;
    row
}

type Taken = ((u32, u32), Vec<u32>, LiftedVeto, bool);

fn taken_of((decision, placed): (Decision, EncodePlaced)) -> Taken {
    let encoders = placed.encoders().iter().map(|target| target.position);
    (
        pair_of(&decision),
        encoders.collect(),
        decision.trace().lifted,
        placed.overload_lifted(),
    )
}

fn taken(bed: &Bed) -> Taken {
    taken_of(bed.decide())
}

fn with_capacity() -> Engine {
    let mut spec = document();
    let prefill = spec.profiles.get_mut("prefill").expect("the prefill side");
    prefill.filter.push("has-capacity".into());
    spec.validate().expect("the form validates")
}

#[test]
fn an_overloaded_encoder_places_where_no_open_one_serves_a_usable_pair() {
    let second = ((1, 1), vec![1], OVER, true);
    let mut sheds = engine();
    sheds.shed_when_all_vetoed(0);
    for side in [Role::Prefill, Role::Decode] {
        for (at, spoil) in SPOILS.into_iter().enumerate() {
            let mut bed = two_classes();
            let rows = match side {
                Role::Prefill => &mut bed.prefills,
                _ => &mut bed.decodes,
            };
            spoil(&mut rows[0].health);
            assert_eq!(taken(&bed), second, "{side:?}, spoil {at}");
            let (_, placed) = bed.decide_with(&sheds);
            let over = |target: &Target| target.position == 1;
            assert!(!placed.encoders().iter().any(over), "{side:?}, spoil {at}");
        }
    }

    let mut bed = two_classes();
    bed.prefills.remove(0);
    bed.prefills[0].position = 0;
    bed.prefill_classes = vec![2];
    assert_eq!(taken(&bed), ((0, 1), vec![1], OVER, true), "no prefill");
}

#[test]
fn an_open_encoder_with_a_usable_pair_keeps_the_items() {
    let mut bed = two_classes();
    assert_eq!(taken(&bed), ((0, 0), vec![0], LiftedVeto::None, false));
    bed.prefills[0].in_flight = 9;
    assert_eq!(taken(&bed), ((0, 0), vec![0], LiftedVeto::None, false));
    bed.prefills[0] = overloaded(bed.prefills[0]);
    assert_eq!(taken(&bed), ((0, 0), vec![0], OVER, false));

    // The first prefill has no usable partner, a later one of its class has.
    let mut bed = two_classes();
    bed.decodes[0] = stalled(bed.decodes[0]);
    bed.prefills.push(row(2, Role::Prefill, 3, 0));
    bed.prefill_classes.push(1);
    bed.decodes.push(row(2, Role::Decode, 3, 0));
    assert_eq!(taken(&bed), ((2, 2), vec![0], LiftedVeto::None, false));

    let mut bed = two_classes();
    bed.decodes[0] = overloaded(bed.decodes[0]);
    let partnered = (ShedReason::NoEndpoints, "partnered");
    assert_eq!(shed_of(&bed.decide().0), partnered);

    let mut bed = two_classes();
    bed.prefills[0].has_capacity = false;
    let full = (ShedReason::NoEndpoints, "has-capacity");
    assert_eq!(shed_of(&bed.decide_with(&with_capacity()).0), full);
    bed.prefills[0] = overloaded(bed.prefills[0]);
    assert_eq!(shed_of(&bed.decide_with(&with_capacity()).0), full);
}

#[test]
fn a_full_prefill_is_waited_for_only_where_it_is_usable() {
    let engine = with_capacity();
    let mut bed = two_classes();
    bed.prefills[0] = stalled(bed.prefills[0]);
    bed.prefills[0].has_capacity = false;
    let second = ((1, 1), vec![1], OVER, true);
    assert_eq!(taken_of(bed.decide_with(&engine)), second);
    bed.prefills[0].has_capacity = true;
    bed.prefills[1].has_capacity = false;
    let full = (ShedReason::NoEndpoints, "has-capacity");
    assert_eq!(shed_of(&bed.decide_with(&engine).0), full);
}

#[test]
fn stalled_pairs_of_both_classes_go_by_load_and_an_open_class_keeps_its_open_encoders() {
    let mut bed = two_classes();
    bed.prefills = bed.prefills.into_iter().map(stalled).collect();
    bed.encoders[0].in_flight = 9;
    bed.encoders.push(overloaded(row(2, Role::Encode, 0, 0)));
    bed.facts.push(pushing(1));
    bed.prefills[1].in_flight = 5;
    assert_eq!(taken(&bed), ((0, 0), vec![0], DOUBTED, false));
    bed.prefills[0].in_flight = 6;
    assert_eq!(taken(&bed), ((1, 1), vec![1], DOUBTED, true));
}

#[test]
fn a_healthy_prefill_and_decode_that_do_not_pair_leave_a_stalled_pair_to_take() {
    let mut bed = two_classes();
    bed.prefills[0] = stalled(bed.prefills[0]);
    bed.decodes[1] = stalled(bed.decodes[1]);
    bed.prefills[1].in_flight = 1;
    assert_eq!(taken(&bed), ((0, 0), vec![0], DOUBTED, false));
    bed.prefills[0].in_flight = 2;
    assert_eq!(taken(&bed), ((1, 1), vec![1], DOUBTED, true));
}

#[test]
fn a_widening_that_adds_no_prefill_leaves_the_answer_as_it_was() {
    let open = Constraints::default();
    let first = Constraints {
        places: Some(&[0]),
        ..Constraints::default()
    };
    let answers = |bed: &mut Bed, cx: &Constraints<'_>| {
        let spoils: [fn(&mut Health); 3] = [
            |health| health.overloaded = true,
            |health| health.healthy = false,
            |health| {
                *health = Health {
                    healthy: true,
                    ..Health::default()
                }
            },
        ];
        spoils.map(|spoil| {
            spoil(&mut bed.encoders[1].health);
            let facts = bed.asked().0;
            let sides = [cx, &open, &open];
            let (decision, _) = decide_under(bed, &engine(), &facts, bed.pools(), sides);
            decision.pick().is_none().then(|| shed_of(&decision))
        })
    };
    // The first prefill's one decode is stalled, and the healthy decode does not pair with it.
    let mut bed = two_classes();
    bed.decodes[0] = stalled(bed.decodes[0]);
    let [over, out, up] = answers(&mut bed, &first);
    assert!(
        over.is_some() && over == out && over == up,
        "held to it: {over:?}, {out:?}, {up:?}"
    );
    bed.prefills.truncate(1);
    bed.prefill_classes.truncate(1);
    let [over, out, _] = answers(&mut bed, &open);
    assert!(
        over.is_some() && over == out,
        "no other prefill: {over:?}, {out:?}"
    );
}

/// A limit the encode profile states itself keeps an encoder out as its worker's overload does.
#[test]
fn an_encoder_past_its_profiles_own_limit_places_as_an_overloaded_one() {
    let mut spec = document();
    let encode = spec.profiles.get_mut("encode").expect("the encode side");
    let limit = serde_json::json!({ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] });
    let filter = serde_json::json!(["healthy", { "has-capacity": { "limits": [limit] } }]);
    encode.filter = serde_json::from_value(filter).expect("the filters");
    let engine = spec.validate().expect("the form validates");
    let mut bed = two_classes();
    bed.encoders[1].health.overloaded = false;
    bed.encoders[1].in_flight = 2;
    let first = ((0, 0), vec![0], LiftedVeto::None, false);
    assert_eq!(taken_of(bed.decide_with(&engine)), first);
    bed.decodes[0] = stalled(bed.decodes[0]);
    let second = ((1, 1), vec![1], OVER, true);
    assert_eq!(taken_of(bed.decide_with(&engine)), second);
    bed.encoders[0].in_flight = 2;
    assert_eq!(taken_of(bed.decide_with(&engine)), second, "both past it");
    bed.encoders[0].in_flight = 0;
    bed.encoders[1].health.healthy = false;
    assert!(bed.decide_with(&engine).0.pick().is_none(), "and not ready");
}

const FLEETS: usize = 4096;

/// Each fleet of three pairs, the first behind the open encoder and two behind the other one, with
/// every worker healthy, overloaded, stalled or not ready.
fn fleet_of(fleet: usize) -> Bed {
    let states: [fn(&mut Health); 4] = [
        |_| {},
        |health| health.overloaded = true,
        |health| health.stalled = true,
        |health| health.healthy = false,
    ];
    let mut bed = two_classes();
    bed.prefills.push(row(2, Role::Prefill, 3, 0));
    bed.prefill_classes.push(2);
    bed.decodes.push(row(2, Role::Decode, 3, 0));
    let mut left = fleet;
    for row in bed.prefills.iter_mut().chain(&mut bed.decodes) {
        states[left % states.len()](&mut row.health);
        left /= states.len();
    }
    bed
}

#[test]
fn what_places_with_the_second_class_out_places_with_it_overloaded() {
    let answer = |bed: &Bed, engine: &Engine| {
        let (decision, _) = bed.decide_with(engine);
        let placed = decision.pick().is_some();
        placed
            .then(|| pair_of(&decision))
            .ok_or_else(|| shed_of(&decision))
    };
    let mut refuses = engine();
    for profile in refuses.profiles.iter_mut().map(own) {
        let refused = RefusesOne(two_classes().decodes[1].id);
        profile.filters.push(Box::new(refused));
    }
    refold(&mut refuses);
    for engine in [engine(), refuses] {
        for fleet in 0..FLEETS {
            let mut bed = fleet_of(fleet);
            let usable = |row: &Candidate| row.health.healthy && !row.health.stalled;
            let first = usable(&bed.prefills[0]) && usable(&bed.decodes[0]);
            let over = answer(&bed, &engine);
            bed.encoders[1].health.healthy = false;
            let out = answer(&bed, &engine);
            if first {
                assert_eq!(
                    over, out,
                    "fleet {fleet}: the open encoder's pair is usable"
                );
            }
            assert!(
                over.is_ok() || out.is_err(),
                "fleet {fleet}: {out:?} to {over:?}"
            );
        }
    }
}

/// Refuses a worker under its thresholds once the veto is lifted.
#[derive(Debug)]
struct OverUnderTheLift;

impl framework::Filter for OverUnderTheLift {
    fn name(&self) -> &'static str {
        "over-under-the-lift"
    }

    fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, cx: &Constraints<'_>) -> bool {
        !cx.overload_lifted || row.health.overloaded
    }
}

#[test]
fn an_item_of_a_class_that_was_open_runs_under_the_stated_veto() {
    let mut engine = engine();
    let encode = usize::from(sheds_and_declines::encode_profile(&engine).expect("the plan"));
    let filters = &mut own(&mut engine.profiles[encode]).filters;
    filters.push(Box::new(OverUnderTheLift));
    refold(&mut engine);
    let mut bed = two_classes();
    bed.prefills = bed.prefills.into_iter().map(stalled).collect();
    bed.prefills[1].in_flight = 1;
    let first = ((0, 0), vec![0], DOUBTED, false);
    assert_eq!(taken_of(bed.decide_with(&engine)), first);
    bed.prefills[0].in_flight = 2;
    let second = ((1, 1), vec![1], DOUBTED, true);
    assert_eq!(taken_of(bed.decide_with(&engine)), second);
}

#[test]
fn overload_alone_must_keep_the_encoder_out() {
    let stays = ((0, 0), vec![0], DOUBTED, false);
    let mut bare = document();
    let encode = bare.profiles.get_mut("encode").expect("the encode side");
    encode.filter = vec!["not-overloaded".into()];
    let bare = bare.validate().expect("the form validates");
    let mut bed = two_classes();
    bed.prefills[0] = stalled(bed.prefills[0]);
    assert_eq!(
        taken_of(bed.decide_with(&bare)),
        ((1, 1), vec![1], OVER, true)
    );
    for (at, spoil) in SPOILS.into_iter().enumerate() {
        let mut bed = two_classes();
        bed.prefills[0] = stalled(bed.prefills[0]);
        spoil(&mut bed.encoders[1].health);
        assert_eq!(taken(&bed), stays, "spoil {at}");
        assert_eq!(taken_of(bed.decide_with(&bare)), stays, "spoil {at}, bare");
    }

    let facts = bed.asked().0;
    let open = Constraints::default();
    let masked = masking(&[1]);
    let sides = [&open, &open, &masked];
    let held = decide_under(&bed, &engine(), &facts, bed.pools(), sides);
    assert_eq!(taken_of(held), stays);

    let mut refuses = engine();
    for profile in refuses.profiles.iter_mut().map(own) {
        let refused = RefusesOne(bed.encoders[1].id);
        profile.filters.push(Box::new(refused));
    }
    refold(&mut refuses);
    assert_eq!(taken_of(bed.decide_with(&refuses)), stays);
}

#[test]
fn the_places_of_each_side_bound_the_pair_and_the_encoders_asked_for() {
    let bed = two_classes();
    let facts = bed.asked().0;
    let open = Constraints::default();
    let at = |places: &'static [u32]| Constraints {
        places: Some(places),
        ..Constraints::default()
    };
    let (first, second) = (at(&[0]), at(&[1]));
    let decide = |bed: &Bed, sides| {
        let pools = bed.pools();
        taken_of(decide_under(bed, &engine(), &facts, pools, sides))
    };
    let placed = ((1, 1), vec![1], OVER, true);
    assert_eq!(decide(&bed, [&second, &open, &open]), placed);
    assert_eq!(decide(&bed, [&open, &second, &open]), placed);

    let mut bed = two_classes();
    bed.prefills[0] = stalled(bed.prefills[0]);
    let stays = ((0, 0), vec![0], DOUBTED, false);
    assert_eq!(decide(&bed, [&open, &open, &first]), stays);
}

#[test]
fn a_decode_held_to_images_makes_the_pair_usable_only_with_vision() {
    let mut bed = two_classes();
    bed.decode_images = true;
    assert_eq!(taken(&bed), ((0, 0), vec![0], LiftedVeto::None, false));
    bed.decodes[0].vision = false;
    assert_eq!(taken(&bed), ((1, 1), vec![1], OVER, true));
}

/// Prepared items spread over the idle encoders of the class, and one here is refused.
#[test]
fn an_encoder_noted_beside_another_is_asked_past_its_veto_before_it_is_offered() {
    let mut bed = two_classes();
    bed.prefills[0] = stalled(bed.prefills[0]);
    bed.encoders[1].in_flight = 7;
    bed.encoders.push(overloaded(row(2, Role::Encode, 0, 0)));
    bed.facts = vec![prepared(1), prepared(2), prepared(2)];
    bed.keys = (11..13).map(Identity::hashed).collect();
    assert_eq!(taken(&bed), ((1, 1), vec![2], OVER, true));
    let mut refuses = engine();
    for profile in refuses.profiles.iter_mut().map(own) {
        let refused = RefusesOne(bed.encoders[2].id);
        profile.filters.push(Box::new(refused));
    }
    refold(&mut refuses);
    let first = ((1, 1), vec![1], OVER, true);
    assert_eq!(taken_of(bed.decide_with(&refuses)), first);
}

#[test]
fn every_item_goes_to_the_class_the_pair_took() {
    let mut bed = two_classes();
    bed.prefills[0] = stalled(bed.prefills[0]);
    bed.encoders[1].in_flight = 7;
    bed.encoders.push(overloaded(row(2, Role::Encode, 0, 1)));
    bed.facts.push(pushing(2));
    bed.keys = (11..14).map(Identity::hashed).collect();
    assert_eq!(taken(&bed), ((1, 1), vec![2, 2, 2], OVER, true));
}

/// The places the pass's walks came to in each list. A usable decode is told twice.
fn walks(bed: &Bed, sides: [&Constraints<'_>; 3]) -> [Vec<u32>; 3] {
    let facts = bed.asked().0;
    WALKED.take();
    decide_under(bed, &engine(), &facts, bed.pools(), sides);
    let walked = WALKED.take();
    ["encoder", "decode", "prefill"].map(|list| {
        let of_list = walked.iter().filter(|&&(of, _)| of == list);
        of_list.map(|&(_, at)| at).collect()
    })
}

/// Every state of a small fleet, with an overloaded encoder in a class that has none open. A second
/// walk of a list would go back to its start.
#[test]
fn a_pass_that_may_widen_walks_each_list_once() {
    let open = Constraints::default();
    let at = Constraints {
        places: Some(&[0, 2]),
        ..Constraints::default()
    };
    let up = |row: &Candidate| row.health.healthy && !row.health.stalled;
    for fleet in 0..FLEETS {
        let bed = fleet_of(fleet);
        for sides in [[&open; 3], [&at, &at, &open]] {
            let [encoders, mut decodes, prefills] = walks(&bed, sides);
            assert_eq!(encoders, [0, 1], "fleet {fleet}");
            assert!(decodes.is_sorted(), "fleet {fleet}: {decodes:?}");
            decodes.dedup();
            assert_eq!(decodes, [0, 1, 2], "fleet {fleet}");
            // The first prefill ends its walk where it and its decode are usable.
            let usable = up(&bed.prefills[0]) && up(&bed.decodes[0]);
            let walked = if usable { vec![0] } else { vec![0, 1, 2] };
            assert_eq!(prefills, walked, "fleet {fleet}");
        }
    }
}

#[test]
fn a_pass_with_no_encoder_to_open_reads_no_more_of_its_fleet() {
    type Spoil = (&'static str, fn(&mut Bed), usize);
    let open = Constraints::default();
    let held = Constraints {
        places: Some(&[0]),
        ..Constraints::default()
    };
    let to_the_open = [&open, &open, &held];
    let mains = [vec![0, 1], vec![0, 1], vec![0]];
    assert_eq!(
        walks(&two_classes(), to_the_open),
        mains,
        "held to the open encoder"
    );

    let spoils: [Spoil; 5] = [
        // Every prefill's class is open, so the pass reads neither of the pair's lists for it.
        ("open", |bed| bed.encoders[1].health.overloaded = false, 0),
        ("not ready", |bed| bed.encoders[1].health.healthy = false, 1),
        ("no vision", |bed| bed.encoders[1].vision = false, 1),
        ("of the open class", |bed| bed.facts[1] = pushing(1), 1),
        (
            "no encoder of its end",
            |bed| {
                bed.encoders.truncate(1);
                bed.facts.truncate(1);
                bed.prefill_classes[1] = 0;
            },
            1,
        ),
    ];
    for (why, spoil, read) in spoils {
        let mut bed = two_classes();
        bed.prefills[0] = stalled(bed.prefills[0]);
        spoil(&mut bed);
        let [encoders, decodes, prefills] = walks(&bed, [&open; 3]);
        assert_eq!(encoders.len(), bed.encoders.len(), "{why}");
        assert_eq!((decodes.len(), prefills.len()), (2 * read, read), "{why}");
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_side_shadow_reads_what_the_widened_pass_read() {
    let read = |bed: &Bed| {
        let mut scratch = Scratch::new();
        let decision = bed.decide_in(&engine(), &mut scratch);
        assert_eq!(pair_of(&decision), (1, 1));
        let cx = Constraints::default();
        scratch.beside_encode_pair(bed.pools(), (&cx, &cx), |pools, (cx, decode_cx), _| {
            let places = cx.places.map(<[u32]>::to_vec);
            let ahead = pools.widened.map(<[u32]>::to_vec);
            (places, decode_cx.places.is_some(), ahead)
        })
    };
    let mut bed = two_classes();
    bed.prefills[0] = stalled(bed.prefills[0]);
    assert_eq!(
        read(&bed),
        Some((None, false, Some(vec![0]))),
        "every class is open"
    );
    bed.prefills.push(row(2, Role::Prefill, 2, 0));
    bed.prefill_classes.push(0);
    assert_eq!(read(&bed), Some((Some(vec![0, 1]), false, Some(vec![0]))));
    bed.prefills[1] = overloaded(bed.prefills[1]);
    bed.encoders.swap(0, 1);
    bed.encoders[0].position = 0;
    bed.encoders[1].position = 1;
    assert_eq!(
        read(&bed),
        Some((Some(vec![1]), false, None)),
        "not widened"
    );
}

#[derive(Debug)]
struct CountsRows(Arc<AtomicU32>);

impl framework::Filter for CountsRows {
    fn name(&self) -> &'static str {
        "counts-rows"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        self.0.fetch_add(1, Ordering::Relaxed);
        true
    }
}

#[test]
fn an_encoder_is_asked_past_its_veto_only_in_a_class_with_none_open() {
    let asked = Arc::new(AtomicU32::new(0));
    let counting = |refused: Option<WorkerId>| {
        let mut engine = engine();
        let encode = usize::from(sheds_and_declines::encode_profile(&engine).expect("the plan"));
        let filters = &mut own(&mut engine.profiles[encode]).filters;
        filters.insert(0, Box::new(CountsRows(Arc::clone(&asked))));
        if let Some(refused) = refused {
            filters.push(Box::new(RefusesOne(refused)));
        }
        refold(&mut engine);
        engine
    };
    let rows = |bed: &Bed, engine: &Engine| {
        asked.store(0, Ordering::Relaxed);
        assert!(bed.decide_with(engine).0.pick().is_some());
        asked.load(Ordering::Relaxed)
    };
    let engine = counting(None);
    let mut bed = two_classes();
    let noted = "two rows read, one of them past its veto too, one offered";
    assert_eq!(rows(&bed, &engine), 4, "{noted}");
    bed.encoders.push(overloaded(row(2, Role::Encode, 0, 0)));
    bed.facts.push(pushing(2));
    assert_eq!(rows(&bed, &engine), 5, "one answer notes the whole class");
    bed.prefills[0] = stalled(bed.prefills[0]);
    let widened = "both of the class past their veto as they are offered";
    assert_eq!(rows(&bed, &engine), 8, "{widened}");
    bed.encoders.truncate(2);
    bed.facts.truncate(2);
    bed.facts[1] = pushing(1);
    assert_eq!(rows(&bed, &engine), 3, "behind an open one of its class");
    bed.facts[1] = pushing(2);
    bed.encoders[1] = row(1, Role::Encode, 0, 0);
    assert_eq!(rows(&bed, &engine), 3, "every class is open");
    bed.encoders[1].health.healthy = false;
    assert_eq!(rows(&bed, &engine), 3, "closed by its health");
    bed.encoders[1].health.healthy = true;
    let refusing = counting(Some(bed.encoders[1].id));
    assert_eq!(rows(&bed, &refusing), 3, "closed by another filter");

    // A caller that lifted the veto itself has had the overloaded encoder asked past it.
    let mut bed = two_classes();
    bed.prefills[0] = stalled(bed.prefills[0]);
    let (facts, open) = (bed.asked().0, Constraints::default());
    let lifted = Constraints {
        overload_lifted: true,
        ..Constraints::default()
    };
    asked.store(0, Ordering::Relaxed);
    let sides = [&open, &open, &lifted];
    decide_under(&bed, &refusing, &facts, bed.pools(), sides);
    assert_eq!(asked.load(Ordering::Relaxed), 3, "lifted by the caller");

    // The veto is lifted already where it left no encoder open.
    let mut bed = two_classes();
    bed.encoders[0] = overloaded(bed.encoders[0]);
    let engine = counting(Some(bed.encoders[1].id));
    let usable = rows(&bed, &engine);
    bed.prefills[0] = stalled(bed.prefills[0]);
    assert_eq!(rows(&bed, &engine), usable);
}
