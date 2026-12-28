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

/// Each fleet of three pairs, the first behind the open encoder and two behind the other one, with
/// every worker healthy, overloaded, stalled or not ready.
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
    let states: [fn(&mut Health); 4] = [
        |_| {},
        |health| health.overloaded = true,
        |health| health.stalled = true,
        |health| health.healthy = false,
    ];
    for engine in [engine(), refuses] {
        for fleet in 0..states.len().pow(6) {
            let mut bed = two_classes();
            bed.prefills.push(row(2, Role::Prefill, 3, 0));
            bed.prefill_classes.push(2);
            bed.decodes.push(row(2, Role::Decode, 3, 0));
            let mut left = fleet;
            for row in bed.prefills.iter_mut().chain(&mut bed.decodes) {
                states[left % states.len()](&mut row.health);
                left /= states.len();
            }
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

#[test]
fn the_fleets_pairs_are_read_once_and_only_where_an_encoder_can_open() {
    type Spoil = (&'static str, fn(&mut Bed));
    let reads = |bed: &Bed, encode_cx: &Constraints<'_>| {
        let (facts, open) = (bed.asked().0, Constraints::default());
        USABLE_PAIR_READS.set(0);
        decide_under(
            bed,
            &engine(),
            &facts,
            bed.pools(),
            [&open, &open, encode_cx],
        );
        USABLE_PAIR_READS.get()
    };
    let open = Constraints::default();
    let held = Constraints {
        places: Some(&[0]),
        ..Constraints::default()
    };
    assert_eq!(reads(&two_classes(), &open), 2, "a prefill and its decode");
    let mut bed = two_classes();
    bed.decodes[0] = stalled(bed.decodes[0]);
    assert_eq!(reads(&bed, &open), 3, "each decode once");
    bed.prefills.push(row(2, Role::Prefill, 2, 0));
    bed.prefill_classes.push(1);
    assert_eq!(reads(&bed, &open), 4, "each decode once for two prefills");
    assert_eq!(reads(&two_classes(), &held), 0, "held to the open encoder");

    let spoils: [Spoil; 5] = [
        ("open", |bed| bed.encoders[1].health.overloaded = false),
        ("not ready", |bed| bed.encoders[1].health.healthy = false),
        ("no vision", |bed| bed.encoders[1].vision = false),
        ("of the open class", |bed| bed.facts[1] = pushing(1)),
        ("no encoder of its end", |bed| {
            bed.encoders.truncate(1);
            bed.facts.truncate(1);
            bed.prefill_classes[1] = 0;
        }),
    ];
    for (why, spoil) in spoils {
        let mut bed = two_classes();
        bed.prefills[0] = stalled(bed.prefills[0]);
        spoil(&mut bed);
        assert_eq!(reads(&bed, &open), 0, "{why}");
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
            (places, decode_cx.places.is_some(), pools.widened)
        })
    };
    let mut bed = two_classes();
    bed.prefills[0] = stalled(bed.prefills[0]);
    assert_eq!(read(&bed), Some((None, false, true)), "every class is open");
    bed.prefills.push(row(2, Role::Prefill, 2, 0));
    bed.prefill_classes.push(0);
    assert_eq!(read(&bed), Some((Some(vec![0, 1]), false, true)));
    bed.prefills[1] = overloaded(bed.prefills[1]);
    bed.encoders.swap(0, 1);
    bed.encoders[0].position = 0;
    bed.encoders[1].position = 1;
    assert_eq!(
        read(&bed),
        Some((Some(vec![1]), false, false)),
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
fn an_encoder_is_asked_again_only_where_no_open_one_serves_a_usable_pair() {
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
    assert_eq!(rows(&bed, &engine), 3, "two rows read, one offered");
    bed.prefills[0] = stalled(bed.prefills[0]);
    assert_eq!(rows(&bed, &engine), 4, "the overloaded row again");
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
