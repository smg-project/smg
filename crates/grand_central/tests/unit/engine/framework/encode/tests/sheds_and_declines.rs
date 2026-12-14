use super::*;

/// The position of the encode profile among `engine`'s profiles.
fn encode_profile(engine: &Engine) -> Option<u16> {
    let mut names = engine
        .profiles()
        .iter()
        .map(|profile| profile.name.as_str());
    u16::try_from(names.position(|name| name == "encode")?).ok()
}

/// An encode decision says, in the scratch it is made with, the list it
/// sheds its request over as saturated: the encoders where the overload
/// veto left none of them open, and else the list its pair's decision
/// says. That decision is handed the pair's two lists whole, with the
/// workers the pass admits as each side's places, and its word is of the
/// workers at those places: the prefills an encoder serves, the decodes
/// that take the images asked of them. It says its encoders of one shed
/// with no endpoint too: the one under the places' name that it makes
/// where the encoders' own places hold the request off every encoder
/// that takes it. A side of the pair that its own places hold off is shed
/// under the same name: the prefills' side says no list, and the decodes'
/// side says the decodes, for the call that lent it the decodes a number
/// counts. Each decision takes back the word of the one before where it
/// begins, so any other answer leaves none.
#[test]
fn an_encode_decision_says_the_list_it_sheds_over() {
    let mut shedding = engine();
    shedding.shed_when_all_vetoed(0);
    let saturated = (ShedReason::Saturated, "not-overloaded");
    let mut scratch = Scratch::new();
    // The one encoder is over its thresholds.
    let mut bed = Bed::new();
    bed.encoders[0] = overloaded(bed.encoders[0]);
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Encoders));
    // No encoder is ready: a missing endpoint, which says no list.
    bed.encoders[0] = unready(bed.encoders[0]);
    let missing = (ShedReason::NoEndpoints, "encoders");
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), missing);
    assert_eq!(scratch.shed_over(), None, "behind a missing endpoint");
    // The one prefill is over its thresholds: the pair's decision says the
    // prefills.
    let mut bed = Bed::new();
    bed.prefills[0] = overloaded(bed.prefills[0]);
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Prefills));
    // A second prefill under its thresholds hands to no encoder, so it
    // stands at no place of the request. The prefill at the places is
    // over its thresholds, and the decision says the prefills.
    bed.prefills.push(row(1, Role::Prefill, 1, 0));
    bed.prefill_classes.push(2);
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Prefills));
    // A pick says no list either.
    bed.prefills[0] = row(0, Role::Prefill, 1, 0);
    let decision = bed.decide_in(&shedding, &mut scratch);
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(scratch.shed_over(), None, "behind a pick");
    // The one decode is over its thresholds: the pair's decision says the
    // decodes.
    let mut bed = Bed::new();
    bed.decodes[0] = overloaded(bed.decodes[0]);
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Decodes));
    // Beside a second prefill that no encoder serves the word stands: the
    // decode list is judged whole, whatever the prefills' places.
    bed.prefills.push(row(1, Role::Prefill, 1, 0));
    bed.prefill_classes.push(2);
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Decodes));
    // The request's decode must take images, and a second decode under
    // its thresholds takes none: it stands at no place of the request.
    // The decode at the places is over its thresholds, and the decision
    // says the decodes.
    let mut bed = Bed::new();
    bed.decode_images = true;
    bed.decodes[0] = overloaded(bed.decodes[0]);
    bed.decodes.push(Candidate {
        vision: false,
        ..row(1, Role::Decode, 1, 0)
    });
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Decodes));
    // The prefill is over its thresholds beside those places of the
    // decodes: the decision says the prefills.
    bed.decodes[0] = row(0, Role::Decode, 1, 0);
    bed.prefills[0] = overloaded(bed.prefills[0]);
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Prefills));

    // The shed of a bed held as `sides` say (the prefill's side, the
    // decode's and the encode's), and the one word its decision leaves.
    let mut held = |bed: &Bed, sides: [&Constraints<'_>; 3]| {
        let (facts, _) = bed.asked();
        let pools = bed.pools();
        let decision = decide_under_in(bed, &shedding, &facts, pools, sides, &mut scratch).0;
        (shed_of(&decision), scratch.shed_over())
    };
    let held_off = (ShedReason::NoEndpoints, "places");
    let open = Constraints::default();
    let first = Constraints {
        places: Some(&[0]),
        ..Constraints::default()
    };
    let first_two = Constraints {
        places: Some(&[0, 1]),
        ..Constraints::default()
    };
    // The encoders' places name the first of three encoders. It takes no
    // image, and the second takes none: the places hold the request off
    // the third, which does, and the decision says the encoders. That bed
    // is decided ahead of each side's bed below, so that side's decision
    // has a word to take back: under its one place here, and under two
    // places ahead of the decode's bed.
    let mut off_encoders = Bed::new();
    off_encoders.encoders = (0..3).map(|at| row(at, Role::Encode, 0, 0)).collect();
    off_encoders.encoders[0].vision = false;
    off_encoders.encoders[1].vision = false;
    off_encoders.facts = vec![pushing(1), pushing(1), pushing(1)];
    let by_encoders = (held_off, Some(ShedOver::Encoders));
    assert_eq!(held(&off_encoders, [&open, &open, &first]), by_encoders);
    // The prefill's places name the first prefill, whose class has no
    // encoder: the same name and no list, and the word before is gone.
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![2, 1];
    assert_eq!(held(&bed, [&first, &open, &open]), (held_off, None));
    // The encoders' bed once more, ahead of the decode's: its places name
    // the first two encoders, and the decision says the same.
    assert_eq!(held(&off_encoders, [&open, &open, &first_two]), by_encoders);
    // The decode's places name the first decode, which takes no image
    // under a request that asks images of its decode: the same name, and
    // the decision says the decodes.
    let mut bed = Bed::new();
    bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 1, 0)];
    bed.decodes[0].vision = false;
    bed.decode_images = true;
    let by_decodes = (held_off, Some(ShedOver::Decodes));
    assert_eq!(held(&bed, [&open, &first, &open]), by_decodes);
    // The prefill's bed once more behind it: its decision takes that word
    // back, and says none.
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![2, 1];
    assert_eq!(held(&bed, [&first, &open, &open]), (held_off, None));
}

/// Under a binding that sheds a pool the overload veto empties, encoders
/// the veto left none of are a saturated fleet: the shed names the veto's
/// stage and its reason is saturation, as a pair's side sheds under that
/// binding. A stage ahead of the veto that leaves none is a missing endpoint
/// as before, and so is one behind it that refuses an encoder the veto
/// kept. An encoder that does not take the request is not counted, and
/// under a veto its host lifted the encoders serve.
#[test]
fn encoders_the_veto_left_none_of_shed_as_saturation_under_a_binding_that_sheds() {
    let mut shedding = engine();
    shedding.shed_when_all_vetoed(0);
    let saturated = (ShedReason::Saturated, "not-overloaded");
    let missing = (ShedReason::NoEndpoints, "encoders");
    // Every encoder that takes the request is over its thresholds.
    let mut bed = Bed::new();
    bed.encoders = vec![
        overloaded(row(0, Role::Encode, 0, 0)),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(1)];
    let shed = bed.decide_with(&shedding).0;
    assert_eq!(shed_of(&shed), saturated);
    // The veto is a stage of the encode profile, and the trace says so.
    assert_eq!(shed.trace().made_under(), encode_profile(&shedding));
    assert!(shed.trace().made_under().is_some());
    // A pair's decode side says the same of its own rows under that
    // binding.
    let mut side = Bed::new();
    side.decodes = vec![overloaded(row(0, Role::Decode, 1, 0))];
    assert_eq!(shed_of(&side.pair(&shedding)), saturated);
    // The host lifted the veto on the encode side: the item is placed.
    let (facts, _) = bed.asked();
    let cx = Constraints::default();
    let lifted = Constraints {
        overload_lifted: true,
        ..Constraints::default()
    };
    let sides = [&cx, &cx, &lifted];
    let (decision, placed) = decide_under(&bed, &shedding, &facts, bed.pools(), sides);
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(decision.trace().lifted, LiftedVeto::None);
    assert_eq!(placed.encoders().len(), 1);

    // An unready encoder beside one over its thresholds was refused ahead
    // of the veto: the veto still left none.
    bed.encoders[1] = unready(row(1, Role::Encode, 0, 0));
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), saturated);
    // No encoder reached the veto: a missing endpoint.
    bed.encoders[0] = unready(row(0, Role::Encode, 0, 0));
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), missing);

    // An encoder the veto kept, refused by a hard filter listed behind it:
    // a missing endpoint, as a pair's side names rows so filtered.
    bed.encoders = vec![
        overloaded(row(0, Role::Encode, 0, 0)),
        row(1, Role::Encode, 0, 0),
    ];
    let mut behind = engine();
    behind.shed_when_all_vetoed(0);
    for profile in behind.profiles.iter_mut().map(own) {
        profile
            .filters
            .push(Box::new(RefusesOne(bed.encoders[1].id)));
    }
    assert_eq!(shed_of(&bed.decide_with(&behind).0), missing);

    // An encoder over its thresholds that takes no image is not counted:
    // the one that takes it was refused ahead of the veto.
    bed.encoders = vec![
        unready(row(0, Role::Encode, 0, 0)),
        Candidate {
            vision: false,
            ..overloaded(row(1, Role::Encode, 0, 0))
        },
    ];
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), missing);
    // A video alone asks the same of an encoder as an image does.
    (bed.images, bed.video) = (0, 1);
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), missing);
    (bed.images, bed.video) = (1, 0);
    // Nor is one over its thresholds that states no end.
    bed.encoders[1] = overloaded(row(1, Role::Encode, 0, 0));
    bed.facts[1] = pushing(0);
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), missing);
    // Nor is one over its thresholds dialed on no wire the request states.
    bed.encoders = vec![
        unready(dialed_on(WireModes::HTTP, 0, 0)),
        overloaded(dialed_on(WireModes::GRPC, 1, 0)),
    ];
    bed.facts[1] = pushing(1);
    bed.wires = WireModes::HTTP;
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), missing);
    // With no wire stated the veto left none.
    bed.wires = WireModes::NONE;
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), saturated);
    // Nor is one over its thresholds that states another runtime than the
    // request stays on.
    let on = |runtime: u32| DemandFacts {
        runtime,
        ..DemandFacts::default()
    };
    bed.demands = Demands {
        runtime: 7,
        ..Demands::default()
    };
    bed.stated = vec![on(7), on(8)];
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), missing);
    // Both on the request's runtime: the veto left none.
    bed.stated = vec![on(7), on(7)];
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), saturated);
}

/// The decision records the encoder fallback once for all the items it places.
#[test]
fn encoders_the_veto_left_none_of_take_the_items_under_a_binding_that_steers() {
    let stock = engine();
    let missing = (ShedReason::NoEndpoints, "encoders");
    // The rows of the encoders a decision placed its keys on.
    let taken = |bed: &Bed, lifted| {
        let (decision, placed) = bed.decide_with(&stock);
        assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
        assert_eq!(decision.trace().lifted, lifted);
        let rows = placed.encoders().iter().map(|target| target.position);
        rows.collect::<Vec<_>>()
    };
    // Every encoder that takes the request is over its thresholds: the
    // item goes to the one that holds fewer requests.
    let mut bed = Bed::new();
    bed.encoders = vec![
        overloaded(row(0, Role::Encode, 0, 3)),
        overloaded(row(1, Role::Encode, 0, 1)),
    ];
    bed.facts = vec![pushing(1), pushing(1)];
    assert_eq!(taken(&bed, LiftedVeto::Overload), [1]);
    // Each key's run lifts the veto: two items are placed.
    bed.keys = vec![Identity::hashed(11), Identity::hashed(12)];
    assert_eq!(taken(&bed, LiftedVeto::Overload), [1, 1]);
    bed.keys.truncate(1);
    // A pair's decode side over its thresholds is picked among under that
    // binding: the rule steers there too.
    let mut side = Bed::new();
    side.decodes = vec![overloaded(row(0, Role::Decode, 1, 0))];
    let pair = side.pair(&stock);
    assert!(matches!(pair, Decision::Pick(_)), "{pair:?}");
    // An unready encoder beside one over its thresholds takes no item.
    bed.encoders[1] = unready(row(1, Role::Encode, 0, 1));
    assert_eq!(taken(&bed, LiftedVeto::Overload), [0]);
    // No encoder reached the veto: a missing endpoint, as before.
    bed.encoders[0] = unready(row(0, Role::Encode, 0, 3));
    let shed = bed.decide().0;
    assert_eq!(shed_of(&shed), missing);
    assert_eq!(shed.trace().made_under(), encode_profile(&stock));
    assert!(shed.trace().made_under().is_some());
    // An encoder under its thresholds keeps the veto standing: it takes
    // the item, past a lighter encoder over its thresholds.
    bed.encoders = vec![
        row(0, Role::Encode, 0, 3),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    assert_eq!(taken(&bed, LiftedVeto::None), [0]);
    // A hard filter listed behind the veto refuses the one encoder, which
    // is over its thresholds: the lift opens none, a missing endpoint.
    bed.encoders = vec![overloaded(row(0, Role::Encode, 0, 0))];
    bed.facts = vec![pushing(1)];
    let mut behind = engine();
    for profile in behind.profiles.iter_mut().map(own) {
        profile
            .filters
            .push(Box::new(RefusesOne(bed.encoders[0].id)));
    }
    assert_eq!(shed_of(&bed.decide_with(&behind).0), missing);
    // Without that filter the encoder takes the item.
    assert_eq!(taken(&bed, LiftedVeto::Overload), [0]);
}

/// A pair placed by its liveness lift keeps that mark when its encoders are
/// all over their thresholds too: the encoders' overload lift does not
/// replace it.
#[test]
fn a_pair_placed_by_its_liveness_lift_keeps_its_mark_over_overloaded_encoders() {
    let mut bed = Bed::new();
    bed.encoders = vec![overloaded(row(0, Role::Encode, 0, 0))];
    bed.decodes[0].health.stalled = true;
    let (decision, placed) = bed.decide();
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(decision.trace().lifted, LiftedVeto::Liveness);
    assert_eq!(placed.encoders().len(), 1);
}

#[test]
fn a_shed_of_the_pair_is_returned_as_the_pair_gave_it() {
    let mut bed = Bed::new();
    bed.prefills = vec![unready(row(0, Role::Prefill, 1, 0))];
    assert_eq!(bed.stage(), "healthy");
    // A class with no open encoder is no candidate of the pair: beside an
    // open encoder of another class the prefill side is held to no place.
    let mut bed = Bed::new();
    bed.encoders = vec![
        unready(row(0, Role::Encode, 0, 0)),
        row(1, Role::Encode, 0, 0),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    assert_eq!(bed.stage(), "none");
}

#[test]
fn a_column_of_another_length_and_a_binding_of_another_plan_decline() {
    // A shed made once the encode profile is resolved says that profile.
    // One made where no binding gives a profile says none.
    let declined = |bed: &Bed, engine: &Engine| match bed.decide_with(engine).0 {
        Decision::Shed(shed) => (shed.reason, shed.emptied_by, shed.trace.made_under()),
        other => panic!("a shed, not {other:?}"),
    };
    let encode = encode_profile(&engine());
    assert!(encode.is_some(), "the plan has an encode profile");
    let column = (ShedReason::PolicyDeclined, "encode-column", encode);
    let mut bed = Bed::new();
    bed.facts.clear();
    assert_eq!(declined(&bed, &engine()), column);
    let mut bed = Bed::new();
    bed.prefill_classes.push(1);
    assert_eq!(declined(&bed, &engine()), column);
    let mut bed = Bed::new();
    bed.encode_affinity = vec![AffinityFacts::default(); 3];
    assert_eq!(declined(&bed, &engine()), column);

    let pair = PolicySpec::pair_presets("power_of_two", "power_of_two")
        .expect("the presets")
        .validate()
        .expect("the form validates");
    assert_eq!(
        declined(&Bed::new(), &pair),
        (ShedReason::PolicyDeclined, "binding", None)
    );
}

/// A number on an encode decision's decode side
/// ([`Constraints::target_worker`]) is counted beside places of that side,
/// with an item and with none, as the pair entry counts it: the number
/// that reaches the one decode picks it, and a number past it is shed with
/// no endpoint under `target-worker`. Beside no places the number is
/// declined under that name, as the pair entry declines it. This entry
/// declines it ahead of its pass: for a decode held to images the pass
/// states places of its own, the decodes that take them, and the pair
/// entry would count the number among those.
#[test]
fn a_number_on_the_decode_side_is_counted_beside_places_and_declined_beside_none() {
    let (bed, engine) = (Bed::new(), engine());
    let shed = |bed: &Bed, keys: &[Identity<'static>], decode_cx: &Constraints<'_>| {
        let (facts, pool) = bed.asked();
        let encode = EncodePool {
            encoders: &bed.encoders,
            facts: &bed.facts,
            prefill_classes: &bed.prefill_classes,
            affinity: &bed.encode_affinity,
            ..EncodePool::default()
        };
        let items = EncodeItems {
            keys,
            one: None,
            references: false,
            decode_images: bed.decode_images,
            ring: None,
        };
        let cx = Constraints::default();
        let decision = engine.decide_encode_pair(
            &facts,
            &pool,
            bed.pools(),
            encode,
            items,
            &cx,
            decode_cx,
            &cx,
            &mut Scratch::new(),
            &mut EncodePlaced::new(),
        );
        match decision {
            Decision::Shed(shed) => Some((shed.reason, shed.emptied_by)),
            Decision::Pick(_) | Decision::Queue(_) => None,
        }
    };
    let numbered = |places, number| Constraints {
        places,
        target_worker: Some(number),
        ..Constraints::default()
    };
    let declined = Some((ShedReason::PolicyDeclined, "target-worker"));
    let missed = Some((ShedReason::NoEndpoints, "target-worker"));
    for keys in [&bed.keys[..], &[]] {
        let reached = shed(&bed, keys, &numbered(Some(&[0]), 0));
        assert_eq!(reached, None, "the decode at the number is picked");
        assert_eq!(
            shed(&bed, keys, &numbered(Some(&[0]), 1)),
            missed,
            "past it"
        );
        assert_eq!(shed(&bed, keys, &numbered(None, 0)), declined);
        assert_eq!(shed(&bed, keys, &Constraints::default()), None, "a pick");
    }
    // A decode held to images beside one that takes none: the pass states
    // the first decode's place, and the number is declined ahead of it.
    let mut held = Bed::new();
    held.decode_images = true;
    held.decodes.push(Candidate {
        vision: false,
        ..row(1, Role::Decode, 1, 0)
    });
    for number in [0, 1] {
        let answer = shed(&held, &held.keys, &numbered(None, number));
        assert_eq!(answer, declined, "held to images, {number}");
    }
    let picked = shed(&held, &held.keys, &Constraints::default());
    assert_eq!(picked, None, "held to images: a pick with no number");
}

/// What the pair entry answers, this entry answers the same when it admits
/// every row: a pick with its alternates, a shed, and the overload veto,
/// with an item and without. No built-in stage issues a queue ticket yet,
/// so none is read here.
#[test]
fn the_pairs_own_answers_read_the_same_through_both_entries() {
    let engine = engine();
    let mut alternates = Bed::new();
    alternates.decodes = vec![row(0, Role::Decode, 1, 2), row(1, Role::Decode, 1, 1)];
    let mut shed = Bed::new();
    shed.prefills = vec![unready(row(0, Role::Prefill, 1, 0))];
    let mut vetoed = Bed::new();
    vetoed.decodes = vec![overloaded(row(0, Role::Decode, 1, 0))];
    // The beds are what they are named for.
    assert!(
        matches!(alternates.pair(&engine), Decision::Pick(pick) if pick.targets.len() == 2),
        "{:?}",
        alternates.pair(&engine)
    );
    assert!(
        matches!(shed.pair(&engine), Decision::Shed(shed) if shed.emptied_by == "healthy"),
        "{:?}",
        shed.pair(&engine)
    );
    assert!(
        matches!(vetoed.pair(&engine), Decision::Pick(pick) if pick.trace.lifted == LiftedVeto::Overload),
        "{:?}",
        vetoed.pair(&engine)
    );
    for (name, mut bed) in [
        ("alternates", alternates),
        ("a shed", shed),
        ("the veto", vetoed),
    ] {
        let pair = bed.pair(&engine);
        assert_eq!(bed.decide_with(&engine).0, pair, "{name}, with an item");
        bed.keys.clear();
        assert_eq!(bed.decide_with(&engine).0, pair, "{name}, without items");
    }
}

/// A stage that shows its rows to a plugin and counts each time it is
/// asked: a scope to open, a row to keep.
#[derive(Debug)]
struct ShowsItsRows(Arc<AtomicU32>);

impl framework::Lifecycle for ShowsItsRows {}

impl framework::DecisionScope for ShowsItsRows {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }

    fn close(&self) {}
}

impl framework::Filter for ShowsItsRows {
    fn name(&self) -> &'static str {
        "shows-its-rows"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        self.0.fetch_add(1, Ordering::Relaxed);
        true
    }

    fn scope(&self) -> Option<&dyn framework::DecisionScope> {
        Some(self)
    }
}

/// A request with items under an encode profile that shows its rows to a
/// plugin is declined before a stage of the profile is asked. Without items
/// the profile is not read, and the pair is decided.
#[test]
fn an_encode_profile_that_shows_its_rows_declines_a_request_with_items() {
    let asked = Arc::new(AtomicU32::new(0));
    let mut engine = engine();
    let encode = engine
        .binding("m", Phase::Prefill)
        .and_then(|binding| match binding.plan {
            Plan::Epd { encode } => Some(usize::from(encode)),
            Plan::Single | Plan::PdPair => None,
        })
        .expect("the epd plan");
    let shows = ShowsItsRows(Arc::clone(&asked));
    own(&mut engine.profiles[encode])
        .filters
        .push(Box::new(shows));
    engine.marks[encode] = framework::Marks::of(&engine.profiles[encode], engine.orders[encode]);
    refold(&mut engine);

    let (decision, placed) = Bed::new().decide_with(&engine);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::PolicyDeclined, "encode-scope")
    );
    assert!(placed.encoders().is_empty());
    let mut bare = Bed::new();
    bare.keys.clear();
    let (decision, _) = bare.decide_with(&engine);
    assert!(decision.pick().is_some(), "a pick, not {decision:?}");
    assert_eq!(asked.load(Ordering::Relaxed), 0, "no stage is asked");
}

/// The pair entry declines a mask beside the rows a side shows a plugin
/// (`written-rows`), and it reads the mask as this entry hands it: as the
/// side's host numbered it. So a mask declines whichever row it names, a
/// row the pass leaves out as one it admits, as it does for a pair's
/// request.
#[test]
fn a_mask_beside_the_rows_a_side_shows_declines_whichever_row_it_names() {
    let mut engine = engine();
    let binding = engine.binding("m", Phase::Prefill).expect("the binding");
    let prefill = usize::from(binding.profile);
    let shows = ShowsItsRows(Arc::new(AtomicU32::new(0)));
    own(&mut engine.profiles[prefill])
        .filters
        .push(Box::new(shows));
    engine.marks[prefill] = framework::Marks::of(&engine.profiles[prefill], engine.orders[prefill]);
    refold(&mut engine);
    // The first prefill's class holds no encoder: the pair is held to the
    // second alone.
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![2, 1];
    let (facts, _) = bed.asked();
    let cx = Constraints::default();
    let decide = |mask: &[u32]| {
        let masked = masking(mask);
        decide_under(&bed, &engine, &facts, bed.pools(), [&masked, &cx, &cx]).0
    };
    assert_eq!(pair_of(&decide(&[])), (1, 0));
    // The mask names the row the pass leaves out, then the row admitted:
    // each is a mask beside the rows shown.
    for mask in [[0], [1]] {
        assert_eq!(
            shed_of(&decide(&mask)),
            (ShedReason::PolicyDeclined, "written-rows"),
            "{mask:?}"
        );
    }
}

/// A pair column of another length than its pool declines as the pair
/// entry declines it, before a stage of the encode side is asked. Here no
/// encoder is ready: beside columns that fit, the encode side answers
/// and the pair's decision is not asked.
#[test]
fn a_pair_column_of_another_length_declines_ahead_of_the_encode_sides_answers() {
    let engine = engine();
    // Two rows a side, and the one encoder is not ready.
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![1, 1];
    bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 1, 0)];
    bed.encoders[0] = unready(bed.encoders[0]);
    let (facts, _) = bed.asked();
    let cx = Constraints::default();
    let (fitting, _) = decide_under(&bed, &engine, &facts, bed.pools(), [&cx; 3]);
    assert_eq!(shed_of(&fitting), (ShedReason::NoEndpoints, "encoders"));
    let none: &[AffinityFacts] = &[];
    let short = [AffinityFacts::default(); 1];
    let long = [AffinityFacts::default(); 3];
    for (prefill_affinity, decode_affinity) in [
        (&short[..], none),
        (none, &short[..]),
        (&long[..], none),
        (none, &long[..]),
    ] {
        let pools = PairPools {
            prefill_affinity,
            decode_affinity,
            ..bed.pools()
        };
        let (decision, _) = decide_under(&bed, &engine, &facts, pools, [&cx; 3]);
        assert_eq!(
            shed_of(&decision),
            (ShedReason::PolicyDeclined, "affinity-column")
        );
        assert_eq!(decision.trace().made_under(), None, "as the pair entry");
    }
}

/// A hard filter that counts what it is asked and keeps every row.
#[derive(Debug)]
struct CountsItsAsks(Arc<AtomicU32>);

impl framework::Filter for CountsItsAsks {
    fn name(&self) -> &'static str {
        "counts-its-asks"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        self.0.fetch_add(1, Ordering::Relaxed);
        true
    }
}

/// A request that carries a column of its own, or names rows, declines as
/// the pair entry declines it, before a stage of the encode side is asked.
#[test]
fn a_request_with_a_column_or_named_rows_declines_before_a_stage_is_asked() {
    let asked = Arc::new(AtomicU32::new(0));
    let mut engine = engine();
    for profile in engine.profiles.iter_mut().map(own) {
        let counts = CountsItsAsks(Arc::clone(&asked));
        profile.filters.push(Box::new(counts));
    }
    refold(&mut engine);
    let bed = Bed::new();
    let cx = Constraints::default();
    let holders = [crate::engine::AffinityHolder {
        row: 1,
        overlap_blocks: 8,
        predicted_blocks: 0,
    }];
    let named = RequestFacts {
        named: Some(crate::engine::AffinityRows {
            holders: &holders,
            ..crate::engine::AffinityRows::default()
        }),
        ..bed.asked().0
    };
    let column = [AffinityFacts::default()];
    let carried = RequestFacts {
        affinity: &column,
        ..bed.asked().0
    };
    for facts in [&named, &carried] {
        let (decision, placed) = decide_under(&bed, &engine, facts, bed.pools(), [&cx; 3]);
        assert_eq!(
            shed_of(&decision),
            (ShedReason::PolicyDeclined, "affinity-column")
        );
        assert_eq!(decision.trace().made_under(), None, "as the pair entry");
        assert!(placed.encoders().is_empty());
        assert_eq!(asked.load(Ordering::Relaxed), 0, "no stage is asked");
    }
    // The same engine decides a request that carries neither, and asks.
    let (decision, _) = bed.decide_with(&engine);
    assert!(decision.pick().is_some(), "a pick, not {decision:?}");
    assert_ne!(asked.load(Ordering::Relaxed), 0);
}

/// Encoders that `has-capacity` refuses only for their role limits are a
/// saturated fleet under a binding that sheds; with no free slot the shed
/// stays the gap of no open encoder.
#[test]
fn encoders_over_their_limits_under_has_capacity_are_saturated() {
    let mut spec = document();
    let encode = spec.profiles.get_mut("encode").expect("the encode profile");
    encode.filter = vec!["healthy".into(), "has-capacity".into()];
    let mut shedding = spec.validate().expect("the form validates");
    shedding.shed_when_all_vetoed(0);
    let mut bed = Bed::new();
    bed.encoders[0] = overloaded(bed.encoders[0]);
    bed.encoders[0].has_capacity = true;
    let saturated = (ShedReason::Saturated, "not-overloaded");
    assert_eq!(
        shed_of(&bed.decide_in(&shedding, &mut Scratch::new())),
        saturated
    );
    bed.encoders[0].has_capacity = false;
    let decision = bed.decide_in(&shedding, &mut Scratch::new());
    assert_eq!(shed_of(&decision).0, ShedReason::NoEndpoints);
}
