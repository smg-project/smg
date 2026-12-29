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
    bed.decodes = vec![
        row(0, Role::Decode, 3, 0),
        row(1, Role::Decode, 2, 0),
        row(2, Role::Decode, 1, 0),
    ];
    let decide = |bed: &Bed| shed_of(&bed.decide_with(&with_capacity()).0);
    assert_eq!(decide(&bed), full, "the decodes' classes descend");

    // Profiles that keep no health take a stalled worker past no veto: that answer stands.
    let mut bare = document();
    for profile in bare.profiles.values_mut() {
        profile.filter = vec!["not-overloaded".into()];
    }
    let bare = bare.validate().expect("the form validates");
    let mut bed = two_classes();
    bed.prefills[0] = stalled(bed.prefills[0]);
    let first = ((0, 0), vec![0], LiftedVeto::None, false);
    assert_eq!(taken_of(bed.decide_with(&bare)), first);
}

/// The second run turns the request away over the encoders it was held to. A host that read that
/// word would take the first refusal for one of the encoders'.
#[test]
fn a_refusal_that_stands_keeps_its_own_word_of_the_list() {
    let mut bed = two_classes();
    bed.decodes[0] = stalled(bed.decodes[0]);
    bed.encoders[1].vision = false;
    let mut scratch = Scratch::new();
    let refused = shed_of(&bed.decide_in(&engine(), &mut scratch));
    assert_eq!(scratch.shed_over(), None);
    bed.encoders[1].health.healthy = false;
    assert_eq!(shed_of(&bed.decide_in(&engine(), &mut scratch)), refused);
}

#[test]
fn a_full_prefill_is_waited_for_only_where_no_other_pair_places() {
    let engine = with_capacity();
    let mut bed = two_classes();
    bed.prefills[0] = stalled(bed.prefills[0]);
    bed.prefills[0].has_capacity = false;
    let second = ((1, 1), vec![1], OVER, true);
    assert_eq!(taken_of(bed.decide_with(&engine)), second);
    bed.prefills[1].has_capacity = false;
    let full = (ShedReason::NoEndpoints, "has-capacity");
    assert_eq!(shed_of(&bed.decide_with(&engine).0), full);
    bed.prefills[0].has_capacity = true;
    let first = ((0, 0), vec![0], DOUBTED, false);
    assert_eq!(taken_of(bed.decide_with(&engine)), first);
}

#[test]
fn a_stalled_pair_behind_an_overloaded_encoder_is_taken_only_where_the_request_was_refused() {
    let first = ((0, 0), vec![0], DOUBTED, false);
    let mut bed = two_classes();
    bed.prefills = bed.prefills.into_iter().map(stalled).collect();
    bed.prefills[0].in_flight = 9;
    assert_eq!(taken(&bed), first, "every pair is past a stall");
    let mut bed = two_classes();
    bed.prefills[0] = stalled(bed.prefills[0]);
    bed.decodes[1] = stalled(bed.decodes[1]);
    assert_eq!(taken(&bed), first, "a healthy prefill and decode are left");
    let mut bed = two_classes();
    bed.decodes[0] = stalled(bed.decodes[0]);
    bed.prefills[1] = stalled(bed.prefills[1]);
    assert_eq!(taken(&bed), ((1, 1), vec![1], DOUBTED, true));
    let mut bed = two_classes();
    bed.decodes = bed.decodes.into_iter().map(stalled).collect();
    assert_eq!(taken(&bed), first, "every decode is stalled");
    bed.prefills[0].health.healthy = false;
    assert_eq!(taken(&bed), ((1, 1), vec![1], DOUBTED, true));
}

#[test]
fn an_overloaded_encoder_that_reaches_no_prefill_leaves_the_refusal_as_it_was() {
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

pub(super) const FLEETS: usize = 4096;

/// Each fleet of three pairs, the first behind the open encoder and two behind the other one, with
/// every worker healthy, overloaded, stalled or not ready.
pub(super) fn fleet_of(fleet: usize) -> Bed {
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

/// With the second class not ready the pass runs once: that is its answer with the class overloaded
/// too, before it looks past the veto.
#[test]
fn a_second_run_only_places_a_refused_request_or_moves_one_off_a_stalled_worker() {
    let mut refuses = engine();
    for profile in refuses.profiles.iter_mut().map(own) {
        let refused = RefusesOne(two_classes().decodes[1].id);
        profile.filters.push(Box::new(refused));
    }
    refold(&mut refuses);
    let up = |row: &Candidate| row.health.healthy && !row.health.stalled;
    let mut changed = [0; 2];
    for engine in [engine(), refuses] {
        for fleet in 0..FLEETS {
            let mut bed = fleet_of(fleet);
            let (over, placed) = bed.decide_with(&engine);
            bed.encoders[1].health.healthy = false;
            let (once, once_placed) = bed.decide_with(&engine);
            let of = |answer: &Decision| {
                let Decision::Pick(pick) = answer else {
                    return None;
                };
                let (prefill, decode) = pair_of(answer);
                let rows = (
                    &bed.prefills[prefill as usize],
                    &bed.decodes[decode as usize],
                );
                let stalled = !up(rows.0) || !up(rows.1);
                assert_eq!(
                    stalled,
                    pick.trace.lifted == DOUBTED,
                    "fleet {fleet}: {answer:?}"
                );
                Some(((prefill, decode), stalled))
            };
            let same = over == once && placed.encoders() == once_placed.encoders();
            match (of(&once), of(&over)) {
                _ if same => assert!(!placed.overload_lifted(), "fleet {fleet}"),
                (None, Some(((1 | 2, _), _))) => changed[0] += 1,
                (Some((_, true)), Some(((1 | 2, _), false))) => changed[1] += 1,
                changes => panic!("fleet {fleet}: {changes:?}"),
            }
            if !same {
                assert!(placed.overload_lifted(), "fleet {fleet}");
                assert!(
                    !up(&bed.prefills[0]) || !up(&bed.decodes[0]),
                    "fleet {fleet}"
                );
            }
        }
    }
    assert!(changed.iter().all(|&fleets| fleets > 0), "{changed:?}");
}

#[test]
fn no_filter_is_asked_past_the_veto_ahead_of_the_ordinary_pass() {
    let mut engine = engine();
    let encode = usize::from(sheds_and_declines::encode_profile(&engine).expect("the plan"));
    let filters = &mut own(&mut engine.profiles[encode]).filters;
    filters.push(Box::<KeepsTheFirst>::default());
    refold(&mut engine);
    let mut bed = two_classes();
    bed.encoders[0] = overloaded(bed.encoders[0]);
    bed.encoders[1].health.overloaded = false;
    let second = ((1, 1), vec![1], LiftedVeto::None, false);
    assert_eq!(taken_of(bed.decide_with(&engine)), second);
}

/// Each class has two encoders, so a list drawn by its count of rows alone would share one rotation
/// between them.
#[test]
fn a_second_run_shares_its_workers_out_evenly() {
    let mut spec = document();
    for profile in spec.profiles.values_mut() {
        profile.pick = "round-robin".into();
    }
    let engine = spec.validate().expect("the form validates");
    let mut bed = two_classes();
    let more = |role| overloaded(row(3, role, 0, 0));
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        row(1, Role::Encode, 0, 0),
        overloaded(row(2, Role::Encode, 0, 0)),
        more(Role::Encode),
    ];
    bed.facts = [1, 1, 2, 2].map(pushing).to_vec();
    bed.prefills.push(row(2, Role::Prefill, 2, 0));
    bed.prefill_classes.push(2);
    bed.decodes.push(row(2, Role::Decode, 2, 0));
    let spoils: [fn(&mut Bed); 2] = [
        |bed| bed.prefills[0].health.stalled = true,
        |bed| {
            bed.prefills[0].health.stalled = false;
            bed.decodes[0].health.stalled = true;
        },
    ];
    for (at, spoil) in spoils.into_iter().enumerate() {
        spoil(&mut bed);
        let mut shares: HashMap<(&str, u32), u32> = HashMap::new();
        for _ in 0..200 {
            let ((prefill, decode), encoders, ..) = taken_of(bed.decide_with(&engine));
            for of in [
                ("prefill", prefill),
                ("decode", decode),
                ("encoder", encoders[0]),
            ] {
                *shares.entry(of).or_default() += 1;
            }
        }
        for list in [("prefill", [1, 2]), ("decode", [1, 2]), ("encoder", [2, 3])] {
            let of = list
                .1
                .map(|at| shares.get(&(list.0, at)).copied().unwrap_or(0));
            assert_eq!(of, [100, 100], "spoil {at}, {}: {shares:?}", list.0);
        }
    }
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
    let mut sheds = engine();
    sheds.shed_when_all_vetoed(0);
    let refused = decide_under(&bed, &sheds, &facts, bed.pools(), [&second, &open, &open]);
    assert!(refused.0.pick().is_none(), "under a binding that sheds");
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
fn an_encoder_another_filter_refuses_is_not_offered_past_the_veto() {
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

#[cfg(feature = "in-process")]
#[test]
fn no_side_shadow_is_asked_beside_a_second_run() {
    let asked = |bed: &Bed| {
        let mut scratch = Scratch::new();
        let decision = bed.decide_in(&engine(), &mut scratch);
        let cx = Constraints::default();
        let sides = scratch.beside_encode_pair((&cx, &cx), |_, _, _| ());
        (pair_of(&decision), sides.is_some())
    };
    let mut bed = two_classes();
    assert_eq!(asked(&bed), ((0, 0), true), "the pass ran once");
    bed.prefills[0] = stalled(bed.prefills[0]);
    assert_eq!(asked(&bed), ((1, 1), false), "the second answer stands");
    bed.prefills[1] = stalled(bed.prefills[1]);
    assert_eq!(asked(&bed), ((0, 0), false), "the first answer stands");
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
    assert_eq!(rows(&bed, &engine), 3, "two rows read, one offered");
    let spoils: [fn(&mut Bed); 4] = [
        |bed| bed.decodes = bed.decodes.iter().copied().map(stalled).collect(),
        |bed| bed.encoders[1].health.healthy = false,
        |bed| bed.facts[1] = pushing(1),
        |bed| bed.encoders[1] = row(1, Role::Encode, 0, 0),
    ];
    bed.prefills[0] = stalled(bed.prefills[0]);
    assert_eq!(rows(&bed, &engine), 5, "one read again, and offered");
    for (at, spoil) in spoils.into_iter().enumerate() {
        let mut bed = two_classes();
        bed.prefills[0] = stalled(bed.prefills[0]);
        spoil(&mut bed);
        assert_eq!(
            rows(&bed, &engine),
            3,
            "spoil {at}: nothing better can come"
        );
    }

    let mut bed = two_classes();
    bed.prefills[0] = stalled(bed.prefills[0]);
    bed.encoders[1].health.overloaded = false;
    let refusing = counting(Some(bed.encoders[1].id));
    assert_eq!(rows(&bed, &refusing), 3, "another filter keeps it out");

    // The veto is lifted already where it left no encoder open.
    let mut bed = two_classes();
    bed.encoders[0] = overloaded(bed.encoders[0]);
    let engine = counting(Some(bed.encoders[1].id));
    let usable = rows(&bed, &engine);
    bed.prefills[0] = stalled(bed.prefills[0]);
    assert_eq!(rows(&bed, &engine), usable);
}
