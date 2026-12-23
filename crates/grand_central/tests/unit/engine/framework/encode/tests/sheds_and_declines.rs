use super::*;
#[cfg(any(feature = "wasm", feature = "controller"))]
use crate::{
    plugins::shared::{BoundPlugin, Failure, Fallback, PluginFilter},
    stages::registry::StageRegistry,
    tracking::lease::{EventSet, Membership, Outcome, ReleaseReason, Signal},
};

fn encode_profile(engine: &Engine) -> Option<u16> {
    let mut names = engine
        .profiles()
        .iter()
        .map(|profile| profile.name.as_str());
    u16::try_from(names.position(|name| name == "encode")?).ok()
}

#[test]
fn an_encode_decision_says_the_list_it_sheds_over() {
    let mut shedding = engine();
    shedding.shed_when_all_vetoed(0);
    let saturated = (ShedReason::Saturated, "not-overloaded");
    let mut scratch = Scratch::new();
    let mut bed = Bed::new();
    bed.encoders[0] = overloaded(bed.encoders[0]);
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Encoders));
    bed.encoders[0] = unready(bed.encoders[0]);
    let missing = (ShedReason::NoEndpoints, "encoders");
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), missing);
    assert_eq!(scratch.shed_over(), None, "behind a missing endpoint");
    let mut bed = Bed::new();
    bed.prefills[0] = overloaded(bed.prefills[0]);
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Prefills));
    bed.prefills.push(row(1, Role::Prefill, 1, 0));
    bed.prefill_classes.push(2);
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Prefills));
    bed.prefills[0] = row(0, Role::Prefill, 1, 0);
    let decision = bed.decide_in(&shedding, &mut scratch);
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(scratch.shed_over(), None, "behind a pick");
    let mut bed = Bed::new();
    bed.decodes[0] = overloaded(bed.decodes[0]);
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Decodes));
    bed.prefills.push(row(1, Role::Prefill, 1, 0));
    bed.prefill_classes.push(2);
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Decodes));
    let mut bed = Bed::new();
    bed.decode_images = true;
    bed.decodes[0] = overloaded(bed.decodes[0]);
    bed.decodes.push(Candidate {
        vision: false,
        ..row(1, Role::Decode, 1, 0)
    });
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Decodes));
    bed.decodes[0] = row(0, Role::Decode, 1, 0);
    bed.prefills[0] = overloaded(bed.prefills[0]);
    assert_eq!(shed_of(&bed.decide_in(&shedding, &mut scratch)), saturated);
    assert_eq!(scratch.shed_over(), Some(ShedOver::Prefills));

    // Constraints are in prefill, decode, encode order.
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
    let mut off_encoders = Bed::new();
    off_encoders.encoders = (0..3).map(|at| row(at, Role::Encode, 0, 0)).collect();
    off_encoders.encoders[0].vision = false;
    off_encoders.encoders[1].vision = false;
    off_encoders.facts = vec![pushing(1), pushing(1), pushing(1)];
    let by_encoders = (held_off, Some(ShedOver::Encoders));
    assert_eq!(held(&off_encoders, [&open, &open, &first]), by_encoders);
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![2, 1];
    assert_eq!(held(&bed, [&first, &open, &open]), (held_off, None));
    assert_eq!(held(&off_encoders, [&open, &open, &first_two]), by_encoders);
    let mut bed = Bed::new();
    bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 1, 0)];
    bed.decodes[0].vision = false;
    bed.decode_images = true;
    let by_decodes = (held_off, Some(ShedOver::Decodes));
    assert_eq!(held(&bed, [&open, &first, &open]), by_decodes);
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![2, 1];
    assert_eq!(held(&bed, [&first, &open, &open]), (held_off, None));
}

#[test]
fn encoders_the_veto_left_none_of_shed_as_saturation_under_a_binding_that_sheds() {
    let mut shedding = engine();
    shedding.shed_when_all_vetoed(0);
    let saturated = (ShedReason::Saturated, "not-overloaded");
    let missing = (ShedReason::NoEndpoints, "encoders");
    let mut bed = Bed::new();
    bed.encoders = vec![
        overloaded(row(0, Role::Encode, 0, 0)),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(1)];
    let shed = bed.decide_with(&shedding).0;
    assert_eq!(shed_of(&shed), saturated);
    assert_eq!(shed.trace().made_under(), encode_profile(&shedding));
    assert!(shed.trace().made_under().is_some());
    let mut side = Bed::new();
    side.decodes = vec![overloaded(row(0, Role::Decode, 1, 0))];
    assert_eq!(shed_of(&side.pair(&shedding)), saturated);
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
    assert!(!placed.overload_lifted());
    assert_eq!(placed.encoders().len(), 1);

    bed.encoders[1] = unready(row(1, Role::Encode, 0, 0));
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), saturated);
    bed.encoders[0] = unready(row(0, Role::Encode, 0, 0));
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), missing);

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
    refold(&mut behind);
    assert_eq!(shed_of(&bed.decide_with(&behind).0), missing);

    bed.encoders = vec![
        unready(row(0, Role::Encode, 0, 0)),
        Candidate {
            vision: false,
            ..overloaded(row(1, Role::Encode, 0, 0))
        },
    ];
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), missing);
    (bed.images, bed.video) = (0, 1);
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), missing);
    (bed.images, bed.video) = (1, 0);
    bed.encoders[1] = overloaded(row(1, Role::Encode, 0, 0));
    bed.facts[1] = pushing(0);
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), missing);
    bed.encoders = vec![
        unready(dialed_on(WireModes::HTTP, 0, 0)),
        overloaded(dialed_on(WireModes::GRPC, 1, 0)),
    ];
    bed.facts[1] = pushing(1);
    bed.wires = WireModes::HTTP;
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), missing);
    bed.wires = WireModes::NONE;
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), saturated);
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
    bed.stated = vec![on(7), on(7)];
    assert_eq!(shed_of(&bed.decide_with(&shedding).0), saturated);
}

#[test]
fn encoders_the_veto_left_none_of_take_the_items_under_a_binding_that_steers() {
    let stock = engine();
    let missing = (ShedReason::NoEndpoints, "encoders");
    let taken = |bed: &Bed, lifted| {
        let (decision, placed) = bed.decide_with(&stock);
        assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
        assert_eq!(decision.trace().lifted, lifted);
        let rows = placed.encoders().iter().map(|target| target.position);
        rows.collect::<Vec<_>>()
    };
    let mut bed = Bed::new();
    bed.encoders = vec![
        overloaded(row(0, Role::Encode, 0, 3)),
        overloaded(row(1, Role::Encode, 0, 1)),
    ];
    bed.facts = vec![pushing(1), pushing(1)];
    assert_eq!(taken(&bed, LiftedVeto::Overload), [1]);
    bed.keys = vec![Identity::hashed(11), Identity::hashed(12)];
    assert_eq!(taken(&bed, LiftedVeto::Overload), [1, 1]);
    bed.keys.truncate(1);
    let mut side = Bed::new();
    side.decodes = vec![overloaded(row(0, Role::Decode, 1, 0))];
    let pair = side.pair(&stock);
    assert!(matches!(pair, Decision::Pick(_)), "{pair:?}");
    bed.encoders[1] = unready(row(1, Role::Encode, 0, 1));
    assert_eq!(taken(&bed, LiftedVeto::Overload), [0]);
    bed.encoders[0] = unready(row(0, Role::Encode, 0, 3));
    let shed = bed.decide().0;
    assert_eq!(shed_of(&shed), missing);
    assert_eq!(shed.trace().made_under(), encode_profile(&stock));
    assert!(shed.trace().made_under().is_some());
    bed.encoders = vec![
        row(0, Role::Encode, 0, 3),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    assert_eq!(taken(&bed, LiftedVeto::None), [0]);
    bed.encoders = vec![overloaded(row(0, Role::Encode, 0, 0))];
    bed.facts = vec![pushing(1)];
    let mut behind = engine();
    for profile in behind.profiles.iter_mut().map(own) {
        profile
            .filters
            .push(Box::new(RefusesOne(bed.encoders[0].id)));
    }
    refold(&mut behind);
    assert_eq!(shed_of(&bed.decide_with(&behind).0), missing);
    assert_eq!(taken(&bed, LiftedVeto::Overload), [0]);
}

#[test]
fn a_pair_placed_by_its_liveness_lift_keeps_its_mark_over_overloaded_encoders() {
    let mut bed = Bed::new();
    bed.encoders = vec![overloaded(row(0, Role::Encode, 0, 0))];
    bed.decodes[0].health.stalled = true;
    let (decision, placed) = bed.decide();
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(decision.trace().lifted, LiftedVeto::Liveness);
    assert!(placed.overload_lifted());
    assert_eq!(placed.encoders().len(), 1);

    bed.encoders = vec![row(0, Role::Encode, 0, 0)];
    let (decision, placed) = bed.decide();
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(decision.trace().lifted, LiftedVeto::Liveness);
    assert!(!placed.overload_lifted());

    bed.decodes[0].health.stalled = false;
    bed.encoders = vec![overloaded(row(0, Role::Encode, 0, 0))];
    let (decision, placed) = bed.decide();
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(decision.trace().lifted, LiftedVeto::Overload);
    assert!(placed.overload_lifted());

    bed.decodes[0].health.overloaded = true;
    let (decision, placed) = bed.decide();
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(decision.trace().lifted, LiftedVeto::Overload);
    assert!(placed.overload_lifted());
}

#[test]
fn a_shed_of_the_pair_is_returned_as_the_pair_gave_it() {
    let mut bed = Bed::new();
    bed.prefills = vec![unready(row(0, Role::Prefill, 1, 0))];
    assert_eq!(bed.stage(), "healthy");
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

/// The built-in stages here issue no queue tickets, so this comparison covers none.
#[test]
fn the_pairs_own_answers_read_the_same_through_both_entries() {
    let engine = engine();
    let mut alternates = Bed::new();
    alternates.decodes = vec![row(0, Role::Decode, 1, 2), row(1, Role::Decode, 1, 1)];
    let mut shed = Bed::new();
    shed.prefills = vec![unready(row(0, Role::Prefill, 1, 0))];
    let mut vetoed = Bed::new();
    vetoed.decodes = vec![overloaded(row(0, Role::Decode, 1, 0))];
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
    for mask in [[0], [1]] {
        assert_eq!(
            shed_of(&decide(&mask)),
            (ShedReason::PolicyDeclined, "written-rows"),
            "{mask:?}"
        );
    }
}

#[test]
fn a_pair_column_of_another_length_declines_ahead_of_the_encode_sides_answers() {
    let engine = engine();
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
    let (decision, _) = bed.decide_with(&engine);
    assert!(decision.pick().is_some(), "a pick, not {decision:?}");
    assert_ne!(asked.load(Ordering::Relaxed), 0);
}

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

#[test]
fn an_overloaded_encoder_beside_an_open_one_places_when_no_open_encoder_serves_a_pair() {
    let steering = engine();
    let mut shedding = engine();
    shedding.shed_when_all_vetoed(0);
    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    bed.prefills = vec![row(0, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![2];
    let (decision, placed) = bed.decide_with(&steering);
    let pick = decision.pick().expect("overloaded encoder places the pair");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(0));
    assert_eq!(placed.encoders().len(), 1);
    assert_eq!(placed.encoders()[0].position, 1);
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
    assert!(bed.decide_with(&shedding).0.pick().is_none());

    let mut stalled_prefill = row(1, Role::Prefill, 1, 0);
    stalled_prefill.health.stalled = true;
    bed.prefills.push(stalled_prefill);
    bed.prefill_classes.push(1);
    let (decision, placed) = bed.decide_with(&steering);
    let pick = decision
        .pick()
        .expect("healthy pair wins over stalled pair");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(0));
    assert_eq!(placed.encoders()[0].position, 1);
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);

    bed.prefills[1].health.stalled = false;
    let (decision, placed) = bed.decide_with(&steering);
    let pick = decision.pick().expect("open encoder serves healthy pair");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
    assert_eq!(placed.encoders()[0].position, 0);
    assert_eq!(pick.trace.lifted, LiftedVeto::None);

    let (facts, _) = bed.asked();
    let held_prefill = Constraints {
        places: Some(&[0]),
        ..Constraints::default()
    };
    let open_cx = Constraints::default();
    let (decision, placed) = decide_under(
        &bed,
        &steering,
        &facts,
        bed.pools(),
        [&held_prefill, &open_cx, &open_cx],
    );
    let pick = decision
        .pick()
        .expect("overloaded encoder serves held prefill place");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(0));
    assert_eq!(placed.encoders()[0].position, 1);
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);

    bed.encoders.push(overloaded(row(2, Role::Encode, 0, 0)));
    bed.facts.push(pushing(1));
    bed.prefills[0].health.stalled = true;
    bed.prefills[0].in_flight = 5;
    bed.prefills[1].health.stalled = true;
    bed.prefills[1].in_flight = 0;
    let (decision, placed) = bed.decide_with(&steering);
    let pick = decision.pick().expect("least-loaded stalled pair picked");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
    assert_eq!(placed.encoders()[0].position, 0);
    assert_eq!(pick.trace.lifted, LiftedVeto::Liveness);
}

#[test]
fn full_stalled_prefill_falls_back_to_overloaded_encoder_while_full_healthy_prefill_waits() {
    let mut spec = document();
    spec.profiles
        .get_mut("prefill")
        .expect("prefill")
        .filter
        .push("has-capacity".into());
    let steering = spec.validate().expect("valid");
    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    let mut stalled_full = row(1, Role::Prefill, 1, 0);
    stalled_full.health.stalled = true;
    stalled_full.has_capacity = false;
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), stalled_full];
    bed.prefill_classes = vec![2, 1];
    let (decision, placed) = bed.decide_with(&steering);
    let pick = decision
        .pick()
        .expect("full stalled prefill falls back to overloaded encoder");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(0));
    assert_eq!(placed.encoders()[0].position, 1);
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);

    bed.prefills[1].health.stalled = false;
    let (decision, _) = bed.decide_with(&steering);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "has-capacity"),
        "healthy full prefill keeps waiting instead of lifting encoder overload"
    );

    bed.prefills[1] = overloaded(bed.prefills[1]);
    let (decision, _) = bed.decide_with(&steering);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "has-capacity"),
        "overloaded full prefill keeps waiting instead of lifting encoder overload"
    );
}

#[test]
fn missed_target_worker_behind_open_encoder_does_not_retry_overloaded_encoder() {
    let steering = engine();
    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    bed.prefills = vec![row(0, Role::Prefill, 1, 5), row(1, Role::Prefill, 2, 0)];
    bed.prefill_classes = vec![1, 2];
    bed.decodes = vec![
        row(0, Role::Decode, 1, 0),
        row(1, Role::Decode, 2, 0),
        row(2, Role::Decode, 2, 0),
    ];
    let (facts, _) = bed.asked();
    let open = Constraints::default();
    let named = Constraints {
        places: Some(&[0, 1, 2]),
        target_worker: Some(1),
        ..Constraints::default()
    };
    let (decision, placed) =
        decide_under(&bed, &steering, &facts, bed.pools(), [&open, &named, &open]);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "target-worker"),
        "missed decode target behind prefill 0 must not retry across overloaded encoder"
    );
    assert!(placed.encoders().is_empty());
}

#[test]
fn open_encoder_with_overload_only_pair_does_not_widen_to_overloaded_encoder() {
    let steering = engine();
    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 2, 0)];
    bed.prefill_classes = vec![1, 2];
    bed.decodes = vec![
        overloaded(row(0, Role::Decode, 1, 0)),
        row(1, Role::Decode, 2, 0),
    ];
    let (decision, placed) = bed.decide_with(&steering);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "partnered"),
        "runtime A has an overload-only pair behind an open encoder; do not widen to runtime B"
    );
    assert!(placed.encoders().is_empty());

    let (facts, _) = bed.asked();
    let open = Constraints::default();
    let only_a = Constraints {
        places: Some(&[0]),
        ..Constraints::default()
    };
    let (decision, placed) = decide_under(
        &bed,
        &steering,
        &facts,
        bed.pools(),
        [&open, &only_a, &open],
    );
    let pick = decision
        .pick()
        .expect("narrowing decodes to runtime A lifts A's decode behind open encoder 0");
    assert_eq!(pair_of(&decision), (0, 0));
    assert_eq!(placed.encoders()[0].position, 0);
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);

    bed.decodes[0] = row(0, Role::Decode, 1, 0);
    bed.decodes[0].health.stalled = true;
    let (decision, placed) = bed.decide_with(&steering);
    let pick = decision
        .pick()
        .expect("stalled decode in runtime A falls back to runtime B's overloaded encoder");
    assert_eq!(pair_of(&decision), (1, 1));
    assert_eq!(placed.encoders()[0].position, 1);
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
}

#[test]
fn overloaded_encoder_fallback_evaluates_encoder_filters_without_rescanning_pool() {
    let asked = Arc::new(AtomicU32::new(0));
    let mut steering = engine();
    let encode = encode_profile(&steering).expect("encode profile") as usize;
    own(&mut steering.profiles[encode])
        .filters
        .push(Box::new(CountsItsAsks(Arc::clone(&asked))));
    refold(&mut steering);

    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        row(1, Role::Encode, 0, 0),
        row(2, Role::Encode, 0, 0),
        row(3, Role::Encode, 0, 0),
        overloaded(row(4, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(1), pushing(1), pushing(1), pushing(2)];
    bed.prefills = vec![row(0, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![2];
    let (decision, placed) = bed.decide_with(&steering);
    let pick = decision.pick().expect("overloaded encoder places class 2");
    assert_eq!(placed.encoders()[0].position, 4);
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
    assert_eq!(
        asked.load(Ordering::Relaxed),
        6,
        "4 open in read + 1 overloaded in widen_overloaded, plus 1 in run_profile; no pool rescan"
    );

    asked.store(0, Ordering::Relaxed);
    let mut stalled_open = row(1, Role::Prefill, 1, 0);
    stalled_open.health.stalled = true;
    bed.prefills[0].health.stalled = true;
    bed.prefills[0].in_flight = 5;
    bed.prefills.push(stalled_open);
    bed.prefill_classes.push(1);
    let (decision, placed) = bed.decide_with(&steering);
    let pick = decision.pick().expect("least-loaded stalled pair picked");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
    assert_eq!(pick.trace.lifted, LiftedVeto::Liveness);
    assert!(placed.encoders()[0].position < 4);
    assert_eq!(
        asked.load(Ordering::Relaxed),
        9,
        "4 open + 1 overloaded in widen_overloaded, plus 4 open in run_profile; no retain rescan"
    );

    asked.store(0, Ordering::Relaxed);
    bed.prefills[1].health.stalled = false;
    let (decision, placed) = bed.decide_with(&steering);
    let pick = decision.pick().expect("open encoder serves healthy pair");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
    assert_eq!(pick.trace.lifted, LiftedVeto::None);
    assert!(placed.encoders()[0].position < 4);
    assert_eq!(
        asked.load(Ordering::Relaxed),
        8,
        "hot path skips lifted filters on overloaded encoder 4 (4 in read + 4 in run_profile)"
    );

    asked.store(0, Ordering::Relaxed);
    bed.encoders = (0..4)
        .map(|at| overloaded(row(at, Role::Encode, 0, 0)))
        .collect();
    bed.facts = vec![pushing(1); 4];
    bed.prefills = vec![row(0, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![1];
    let (decision, placed) = bed.decide_with(&steering);
    let pick = decision
        .pick()
        .expect("all-overloaded pool places after lifting overload");
    assert_eq!(placed.encoders().len(), 1);
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
    assert_eq!(
        asked.load(Ordering::Relaxed),
        8,
        "all-overloaded pool runs lifted filters once (4 in read_lifted + 4 in run_profile)"
    );
}

#[test]
fn a_stalled_pair_behind_an_open_encoder_survives_a_retry_that_finds_no_pair() {
    let steering = engine();
    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    let mut stalled_prefill = row(0, Role::Prefill, 1, 0);
    stalled_prefill.health.stalled = true;
    bed.prefills = vec![stalled_prefill, row(1, Role::Prefill, 2, 0)];
    bed.prefill_classes = vec![1, 2];
    let mut stalled_decode = row(1, Role::Decode, 2, 0);
    stalled_decode.health.stalled = true;
    bed.decodes = vec![row(0, Role::Decode, 1, 0), stalled_decode];
    let mut scratch = Scratch::new();
    let (facts, pool) = bed.asked();
    let (decision, placed) = bed.decide_asked_in(&steering, &facts, &pool, &mut scratch);
    let pick = decision
        .pick()
        .expect("the stalled pair behind open encoder 0 still places");
    assert_eq!(pair_of(&decision), (0, 0));
    assert_eq!(placed.encoders().len(), 1);
    assert_eq!(placed.encoders()[0].position, 0);
    assert_eq!(pick.trace.lifted, LiftedVeto::Liveness);
    assert_eq!(scratch.shed_over(), None);
}

#[test]
fn plain_pd_and_non_widening_encode_skip_overload_pair_scan() {
    let asked = Arc::new(AtomicU32::new(0));
    let mut steering = engine();
    let decode = steering
        .profiles()
        .iter()
        .position(|profile| profile.name == "decode")
        .expect("decode profile");
    own(&mut steering.profiles[decode])
        .filters
        .push(Box::new(CountsItsAsks(Arc::clone(&asked))));
    refold(&mut steering);

    let mut bed = Bed::new();
    let mut stalled_prefill = row(1, Role::Prefill, 2, 0);
    stalled_prefill.health.stalled = true;
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), stalled_prefill];
    bed.decodes = vec![
        overloaded(row(0, Role::Decode, 1, 0)),
        row(1, Role::Decode, 2, 0),
    ];

    assert_eq!(
        shed_of(&bed.pair(&steering)),
        (ShedReason::NoEndpoints, "partnered")
    );
    assert_eq!(
        asked.load(Ordering::Relaxed),
        3,
        "plain PD skips has_overload_pair on steered early None"
    );

    asked.store(0, Ordering::Relaxed);
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 0)];
    bed.facts = vec![pushing(1), pushing(2)];
    bed.prefill_classes = vec![1, 2];
    assert_eq!(
        shed_of(&bed.decide_with(&steering).0),
        (ShedReason::NoEndpoints, "partnered")
    );
    assert_eq!(
        asked.load(Ordering::Relaxed),
        3,
        "encode pass with every_prefill (lift == false) skips has_overload_pair"
    );

    asked.store(0, Ordering::Relaxed);
    bed.encoders = vec![row(0, Role::Encode, 0, 0)];
    bed.facts = vec![pushing(1)];
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 2, 0)];
    assert_eq!(
        shed_of(&bed.decide_with(&steering).0),
        (ShedReason::NoEndpoints, "partnered")
    );
    assert_eq!(
        asked.load(Ordering::Relaxed),
        3,
        "encode pass with no overloaded encoders skips has_overload_pair"
    );

    asked.store(0, Ordering::Relaxed);
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(1)];
    bed.prefill_classes = vec![1, 0];
    assert_eq!(
        shed_of(&bed.decide_with(&steering).0),
        (ShedReason::NoEndpoints, "partnered")
    );
    assert_eq!(
        asked.load(Ordering::Relaxed),
        3,
        "overloaded encoder in an already-open class skips has_overload_pair"
    );

    asked.store(0, Ordering::Relaxed);
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    let mut stalled_decode = row(0, Role::Decode, 1, 0);
    stalled_decode.health.stalled = true;
    bed.prefills = vec![
        row(0, Role::Prefill, 1, 0),
        overloaded(row(1, Role::Prefill, 2, 0)),
        row(2, Role::Prefill, 3, 0),
    ];
    bed.prefill_classes = vec![1, 1, 2];
    bed.decodes = vec![
        stalled_decode,
        row(1, Role::Decode, 2, 0),
        row(2, Role::Decode, 3, 0),
    ];
    assert!(bed.decide_with(&steering).0.pick().is_none());
    assert_eq!(
        asked.load(Ordering::Relaxed),
        3,
        "has_overload_pair reuses open_classes without rescanning decodes"
    );

    asked.store(0, Ordering::Relaxed);
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 2, 0)];
    bed.prefill_classes = vec![1, 2];
    bed.decodes = vec![
        overloaded(row(0, Role::Decode, 1, 0)),
        row(1, Role::Decode, 2, 0),
        row(2, Role::Decode, 2, 0),
    ];
    assert_eq!(
        shed_of(&bed.decide_with(&steering).0),
        (ShedReason::NoEndpoints, "partnered")
    );
    assert_eq!(
        asked.load(Ordering::Relaxed),
        5,
        "has_overload_pair tests only partner classes and short-circuits on the first hit"
    );
}

#[test]
fn a_full_stalled_prefill_behind_an_open_encoder_still_waits_when_the_retry_finds_no_pair() {
    let mut spec = document();
    spec.profiles
        .get_mut("prefill")
        .expect("prefill")
        .filter
        .push("has-capacity".into());
    let steering = spec.validate().expect("valid");
    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    let mut stalled_full = row(0, Role::Prefill, 1, 0);
    stalled_full.health.stalled = true;
    stalled_full.has_capacity = false;
    bed.prefills = vec![stalled_full, row(1, Role::Prefill, 2, 0)];
    bed.prefill_classes = vec![1, 2];
    let mut stalled_decode = row(1, Role::Decode, 2, 0);
    stalled_decode.health.stalled = true;
    bed.decodes = vec![row(0, Role::Decode, 1, 0), stalled_decode];
    let mut scratch = Scratch::new();
    let (facts, pool) = bed.asked();
    let (decision, placed) = bed.decide_asked_in(&steering, &facts, &pool, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "has-capacity"),
        "the full stalled prefill behind open encoder 0 still waits"
    );
    assert!(placed.encoders().is_empty());
    assert_eq!(scratch.shed_over(), None);
}

#[test]
fn widened_retry_preserves_terminal_refusals_and_non_liveness_waits() {
    let steering = engine();
    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    let mut stalled_prefill = row(0, Role::Prefill, 1, 0);
    stalled_prefill.health.stalled = true;
    bed.prefills = vec![stalled_prefill, row(1, Role::Prefill, 2, 0)];
    bed.prefill_classes = vec![1, 2];
    bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 2, 0)];
    let (facts, _) = bed.asked();
    let open = Constraints::default();
    let named = Constraints {
        places: Some(&[0, 1]),
        target_worker: Some(1),
        ..Constraints::default()
    };
    let (decision, placed) =
        decide_under(&bed, &steering, &facts, bed.pools(), [&open, &named, &open]);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "target-worker"),
        "widened target-worker miss must not replay first-pass liveness pick"
    );
    assert!(placed.encoders().is_empty());

    let mut spec = document();
    spec.profiles
        .get_mut("prefill")
        .expect("prefill")
        .filter
        .push("has-capacity".into());
    let capacity = spec.validate().expect("valid");
    let mut full_healthy = row(1, Role::Prefill, 2, 0);
    full_healthy.has_capacity = false;
    bed.prefills = vec![stalled_prefill, full_healthy];
    let (decision, placed) = bed.decide_with(&capacity);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "has-capacity"),
        "widened non-liveness capacity wait must not replay first-pass liveness pick"
    );
    assert!(placed.encoders().is_empty());
}

#[test]
fn restoring_first_pick_reuses_scratch_without_rerunning_pair_decision() {
    use std::collections::BTreeMap;

    let asked = Arc::new(AtomicU32::new(0));
    let mut spec = document();
    let shadow_prefill = spec.profiles.get("prefill").expect("prefill").clone();
    let shadow_decode = spec.profiles.get("decode").expect("decode").clone();
    spec.profiles
        .insert("shadow_prefill".into(), shadow_prefill);
    spec.profiles.insert("shadow_decode".into(), shadow_decode);
    spec.bindings[0].shadow = Some(spec::ShadowSpec::Sides(BTreeMap::from([
        ("prefill".into(), "shadow_prefill".into()),
        ("decode".into(), "shadow_decode".into()),
    ])));
    let shadowed = spec.validate().expect("valid");
    let mut counted = spec.validate().expect("valid");
    let decode = counted
        .profiles()
        .iter()
        .position(|profile| profile.name == "decode")
        .expect("decode profile");
    own(&mut counted.profiles[decode])
        .filters
        .push(Box::new(CountsItsAsks(Arc::clone(&asked))));
    refold(&mut counted);

    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    let mut stalled_prefill = row(0, Role::Prefill, 1, 0);
    stalled_prefill.health.stalled = true;
    bed.prefills = vec![stalled_prefill, row(1, Role::Prefill, 2, 0)];
    bed.prefill_classes = vec![1, 2];
    let mut stalled_decode = row(1, Role::Decode, 2, 0);
    stalled_decode.health.stalled = true;
    bed.decodes = vec![row(0, Role::Decode, 1, 0), stalled_decode];

    let mut scratch = Scratch::new();
    let (facts, pool) = bed.asked();
    for pass in 0..2 {
        asked.store(0, Ordering::Relaxed);
        let (decision, placed) = bed.decide_asked_in(&counted, &facts, &pool, &mut scratch);
        let pick = decision
            .pick()
            .expect("the stalled pair behind open encoder 0 still places");
        assert_eq!(pair_of(&decision), (0, 0), "pass {pass}");
        assert_eq!(placed.encoders()[0].position, 0, "pass {pass}");
        assert_eq!(pick.trace.lifted, LiftedVeto::Liveness, "pass {pass}");
        assert_eq!(scratch.shed_over(), None, "pass {pass}");
        assert_eq!(
            asked.load(Ordering::Relaxed),
            6,
            "pass {pass}: restore must reuse scratch instead of running decide_pair_into a 3rd time"
        );
    }

    #[cfg(feature = "in-process")]
    for pass in 0..2 {
        let (decision, placed) = bed.decide_asked_in(&shadowed, &facts, &pool, &mut scratch);
        let pick = decision
            .pick()
            .expect("the stalled pair behind open encoder 0 still places");
        assert_eq!(pair_of(&decision), (0, 0), "shadow pass {pass}");
        assert_eq!(placed.encoders()[0].position, 0, "shadow pass {pass}");
        assert!(scratch.sides_shadowed(), "shadow pass {pass}");
        assert_eq!(scratch.pair_turns(), (None, None), "shadow pass {pass}");
        let open = Constraints::default();
        let pools = bed.pools();
        let checked = scratch
            .beside_encode_pair((&open, &open), |cx, decode_cx, scratch| {
                assert_eq!(cx.places, Some(&[0][..]), "shadow pass {pass}");
                let (at, _) = shadowed
                    .shadow_found(scratch)
                    .expect("side shadow binding preserved");
                let prefill_shadow = shadowed
                    .shadow_side(
                        at,
                        PairSide::Prefill,
                        &facts,
                        &pool,
                        pools,
                        cx,
                        decode_cx,
                        pick,
                        scratch,
                        &|_| None,
                    )
                    .expect("prefill shadow ran");
                let decode_shadow = shadowed
                    .shadow_side(
                        at,
                        PairSide::Decode,
                        &facts,
                        &pool,
                        pools,
                        cx,
                        decode_cx,
                        pick,
                        scratch,
                        &|_| None,
                    )
                    .expect("decode shadow ran");
                (prefill_shadow, decode_shadow)
            })
            .expect("beside_encode_pair kept narrow pass state");
        let prefill_pick = checked.0.pick().expect("prefill shadow picked");
        assert_eq!(prefill_pick.targets.first().map(|t| t.position), Some(0));
        assert_eq!(prefill_pick.trace.lifted, LiftedVeto::Liveness);
        let decode_pick = checked.1.pick().expect("decode shadow picked");
        assert_eq!(decode_pick.targets.first().map(|t| t.position), Some(0));
        assert_eq!(decode_pick.trace.lifted, LiftedVeto::Liveness);
    }
    #[cfg(not(feature = "in-process"))]
    let _ = shadowed;
}

#[cfg(any(feature = "wasm", feature = "controller"))]
#[derive(Debug)]
struct FailsFromScope {
    fail_from: AtomicU32,
    opens: AtomicU32,
}

#[cfg(any(feature = "wasm", feature = "controller"))]
impl FailsFromScope {
    fn new(fail_from: u32) -> Arc<Self> {
        Arc::new(Self {
            fail_from: AtomicU32::new(fail_from),
            opens: AtomicU32::new(0),
        })
    }

    fn failed(&self) -> bool {
        self.opens.load(Ordering::Relaxed) >= self.fail_from.load(Ordering::Relaxed)
    }

    fn registry(self: &Arc<Self>) -> StageRegistry {
        let mut registry = StageRegistry::builtin();
        let bound = Arc::clone(self);
        registry
            .filter("fails-closed", move || {
                Box::new(PluginFilter::new(Arc::clone(&bound), None).failing(Failure::Closed))
            })
            .expect("register fail-closed plugin filter");
        registry
    }
}

#[cfg(any(feature = "wasm", feature = "controller"))]
impl framework::DecisionScope for FailsFromScope {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
        self.opens.fetch_add(1, Ordering::Relaxed);
    }

    fn close(&self) {}
}

#[cfg(any(feature = "wasm", feature = "controller"))]
impl BoundPlugin for FailsFromScope {
    fn name(&self) -> &'static str {
        "fails-closed"
    }

    fn failure(&self) -> Failure {
        Failure::Closed
    }

    fn needs(&self) -> spec::Needs {
        spec::Needs::default()
    }

    fn observes(&self) -> EventSet {
        EventSet::NONE
    }

    fn take_observer(&self) -> bool {
        false
    }

    fn retain(&self, _: &RequestFacts<'_>, _: &mut Vec<u32>) -> Result<(), Fallback> {
        if self.failed() {
            Err(Fallback)
        } else {
            Ok(())
        }
    }

    fn keep(&self, _: &RequestFacts<'_>, _: u32) -> Result<bool, Fallback> {
        if self.failed() {
            Err(Fallback)
        } else {
            Ok(true)
        }
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        _: &[u32],
        _: &mut [f32],
    ) -> Result<framework::TieBand, Fallback> {
        Err(Fallback)
    }

    fn pick(&self, _: &RequestFacts<'_>, _: &[u32], _: &[f32]) -> Result<u32, Fallback> {
        Err(Fallback)
    }

    fn observe_issued(&self, _: &Lease, _: &Decision) {}

    fn observe_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {}

    fn observe_completed(&self, _: &Lease, _: &Outcome) {}

    fn observe_released(&self, _: &Lease, _: ReleaseReason) {}

    fn observe_membership(&self, _: &Membership<'_>) {}

    fn observe_signal(&self, _: &Signal<'_>) {}
}

#[cfg(any(feature = "wasm", feature = "controller"))]
#[test]
fn widened_retry_does_not_override_fail_closed_hard_prefill_plugin() {
    let plugin = FailsFromScope::new(2);
    let registry = plugin.registry();
    let mut spec = document();
    spec.profiles
        .get_mut("prefill")
        .expect("prefill")
        .filter
        .push("fails-closed".into());
    let steering = spec.validate_in(&registry, &[]).expect("valid");

    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    let mut stalled_prefill = row(0, Role::Prefill, 1, 0);
    stalled_prefill.health.stalled = true;
    bed.prefills = vec![stalled_prefill, row(1, Role::Prefill, 2, 0)];
    bed.prefill_classes = vec![1, 2];
    let mut stalled_decode = row(1, Role::Decode, 2, 0);
    stalled_decode.health.stalled = true;
    bed.decodes = vec![row(0, Role::Decode, 1, 0), stalled_decode];

    let (decision, placed) = bed.decide_with(&steering);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed"),
        "fail-closed timeout on widened scope must not restore first-pass cached pick"
    );
    assert!(
        placed.encoders().is_empty(),
        "no encoder returned on closed failure"
    );
    assert_eq!(plugin.opens.load(Ordering::Relaxed), 2);

    plugin.opens.store(0, Ordering::Relaxed);
    bed.decodes[1].health.stalled = false;
    let (decision, placed) = bed.decide_with(&steering);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    assert!(placed.encoders().is_empty());
    assert_eq!(plugin.opens.load(Ordering::Relaxed), 2);

    plugin.opens.store(0, Ordering::Relaxed);
    plugin.fail_from.store(1, Ordering::Relaxed);
    let (decision, placed) = bed.decide_with(&steering);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed"),
        "fail-closed failure during first-pass liveness check attributes refusal to the plugin"
    );
    assert!(placed.encoders().is_empty());
    assert_eq!(
        plugin.opens.load(Ordering::Relaxed),
        1,
        "fail-closed failure during first-pass liveness check is terminal without widening"
    );

    plugin.opens.store(0, Ordering::Relaxed);
    bed.prefills[0].health.stalled = false;
    let (decision, placed) = bed.decide_with(&steering);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    assert!(placed.encoders().is_empty());
    assert_eq!(
        plugin.opens.load(Ordering::Relaxed),
        1,
        "fail-closed failure on healthy first pass is terminal without widening"
    );

    plugin.opens.store(0, Ordering::Relaxed);
    plugin.fail_from.store(u32::MAX, Ordering::Relaxed);
    bed.prefills[0].health.stalled = true;
    bed.decodes[1].health.stalled = true;
    let (decision, placed) = bed.decide_with(&steering);
    let pick = decision
        .pick()
        .expect("healthy plugin on both scopes still restores stalled first pick");
    assert_eq!(pair_of(&decision), (0, 0));
    assert_eq!(placed.encoders()[0].position, 0);
    assert_eq!(pick.trace.lifted, LiftedVeto::Liveness);
    assert_eq!(plugin.opens.load(Ordering::Relaxed), 2);
}

#[cfg(any(feature = "wasm", feature = "controller"))]
#[test]
fn nested_decision_fail_closed_plugin_does_not_suppress_outer_restore() {
    #[derive(Debug)]
    struct RunsNested {
        pair_engine: Engine,
        single_engine: Engine,
        runs: Arc<AtomicU32>,
    }

    impl framework::Filter for RunsNested {
        fn name(&self) -> &'static str {
            "runs-nested"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            let nested_pair = Bed::new().pair(&self.pair_engine);
            assert_eq!(
                shed_of(&nested_pair),
                (ShedReason::NoEndpoints, "fails-closed")
            );
            let (facts, pool) = Bed::new().asked();
            let single_rows = [row(0, Role::Single, 0, 0)];
            let nested_single = self.single_engine.decide(
                &facts,
                &pool,
                &single_rows,
                &Constraints::default(),
                &mut Scratch::new(),
            );
            assert_eq!(
                shed_of(&nested_single),
                (ShedReason::NoEndpoints, "fails-closed")
            );
            self.runs.fetch_add(1, Ordering::Relaxed);
            true
        }
    }

    let plugin = FailsFromScope::new(1);
    let registry = plugin.registry();

    let mut pair_spec =
        PolicySpec::pair_presets("power_of_two", "power_of_two").expect("pair presets");
    pair_spec
        .profiles
        .get_mut("prefill")
        .expect("prefill")
        .filter
        .push("fails-closed".into());
    let pair_engine = pair_spec.validate_in(&registry, &[]).expect("valid pair");

    let mut single_spec = PolicySpec::preset("power_of_two").expect("single preset");
    single_spec
        .profiles
        .get_mut("power_of_two")
        .expect("single")
        .filter
        .push("fails-closed".into());
    let single_engine = single_spec
        .validate_in(&registry, &[])
        .expect("valid single");

    let runs = Arc::new(AtomicU32::new(0));
    let mut outer = engine();
    let decode = outer
        .profiles()
        .iter()
        .position(|profile| profile.name == "decode")
        .expect("decode profile");
    own(&mut outer.profiles[decode])
        .filters
        .push(Box::new(RunsNested {
            pair_engine,
            single_engine,
            runs: Arc::clone(&runs),
        }));
    refold(&mut outer);

    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    let mut stalled_prefill = row(0, Role::Prefill, 1, 0);
    stalled_prefill.health.stalled = true;
    bed.prefills = vec![stalled_prefill, row(1, Role::Prefill, 2, 0)];
    bed.prefill_classes = vec![1, 2];
    let mut stalled_decode = row(1, Role::Decode, 2, 0);
    stalled_decode.health.stalled = true;
    bed.decodes = vec![row(0, Role::Decode, 1, 0), stalled_decode];

    let (decision, placed) = bed.decide_with(&outer);
    let pick = decision
        .pick()
        .expect("nested fail-closed plugin must not prevent restoring outer P0/D0");
    assert_eq!(pair_of(&decision), (0, 0));
    assert_eq!(placed.encoders()[0].position, 0);
    assert_eq!(pick.trace.lifted, LiftedVeto::Liveness);
    assert!(runs.load(Ordering::Relaxed) > 0);

    runs.store(0, Ordering::Relaxed);
    let mut widen_bed = Bed::new();
    widen_bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    widen_bed.facts = vec![pushing(1), pushing(2)];
    widen_bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 2, 0)];
    widen_bed.prefill_classes = vec![1, 2];
    widen_bed.decodes = vec![row(0, Role::Decode, 2, 0)];
    let (decision, placed) = widen_bed.decide_with(&outer);
    let pick = decision
        .pick()
        .expect("nested fail-closed plugin in first pass must not block widening");
    assert_eq!(pair_of(&decision), (1, 0));
    assert_eq!(placed.encoders()[0].position, 1);
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
    assert!(runs.load(Ordering::Relaxed) > 0);
}

#[test]
fn fast_path_widening_gate_reads_only_reached_encoders() {
    let asked = Arc::new(AtomicU32::new(0));
    let mut steering = engine();
    let encode = encode_profile(&steering).expect("encode profile") as usize;
    own(&mut steering.profiles[encode])
        .filters
        .insert(0, Box::new(CountsItsAsks(Arc::clone(&asked))));
    refold(&mut steering);

    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
        row(2, Role::Encode, 0, 0),
        overloaded(row(3, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(1), pushing(2), pushing(3)];
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 2, 0)];
    bed.prefill_classes = vec![1, 2];
    bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 2, 0)];
    let (facts, _) = bed.asked();
    let open = Constraints::default();
    let held = Constraints {
        places: Some(&[0, 1]),
        ..Constraints::default()
    };
    let (decision, placed) =
        decide_under(&bed, &steering, &facts, bed.pools(), [&open, &open, &held]);
    assert_eq!(pair_of(&decision), (0, 0));
    assert_eq!(placed.encoders()[0].position, 0);
    assert_eq!(
        asked.load(Ordering::Relaxed),
        3,
        "2 reached encoders in read + 1 open encoder in run_profile; unreached places skipped"
    );
}

#[cfg(any(feature = "wasm", feature = "controller"))]
#[test]
fn closed_decode_plugin_failure_preserves_no_stage_shed_when_prefills_empty() {
    let plugin = FailsFromScope::new(1);
    let registry = plugin.registry();
    let mut spec = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("pair presets");
    spec.profiles
        .get_mut("decode")
        .expect("decode")
        .filter
        .push("fails-closed".into());
    let pair_engine = spec.validate_in(&registry, &[]).expect("valid pair");

    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0)];
    bed.decodes = vec![row(0, Role::Decode, 1, 0)];
    let (facts, pool) = bed.asked();
    let open = Constraints::default();
    let empty_places = Constraints {
        places: Some(&[]),
        ..Constraints::default()
    };
    let mut scratch = Scratch::new();

    let decision = pair_engine.decide_pair(
        &facts,
        &pool,
        bed.pools(),
        &empty_places,
        &open,
        &mut scratch,
    );
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "direct decide_pair with empty prefill places keeps NO_STAGE after a closed decode failure"
    );
    assert_eq!(scratch.closed_failure, Some("fails-closed"));
    assert_eq!(plugin.opens.load(Ordering::Relaxed), 1);

    plugin.opens.store(0, Ordering::Relaxed);
    bed.prefills.clear();
    let decision = pair_engine.decide_pair(&facts, &pool, bed.pools(), &open, &open, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "empty prefill list keeps NO_STAGE for controller unproven-list Busy"
    );
    assert_eq!(scratch.closed_failure, Some("fails-closed"));

    plugin.opens.store(0, Ordering::Relaxed);
    bed.prefills = vec![row(0, Role::Prefill, 1, 0)];
    let decision = pair_engine.decide_pair(&facts, &pool, bed.pools(), &open, &open, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed"),
        "non-NO_STAGE shed still attributes closed decode plugin failure to the plugin"
    );
}

#[cfg(any(feature = "wasm", feature = "controller"))]
#[test]
fn populated_epd_closed_decode_plugin_failure_attributes_to_plugin_when_widening_blocked() {
    let plugin = FailsFromScope::new(1);
    let registry = plugin.registry();
    let mut spec = document();
    spec.profiles
        .get_mut("decode")
        .expect("decode")
        .filter
        .push("fails-closed".into());
    let steering = spec.validate_in(&registry, &[]).expect("valid steering");
    let mut shedding = spec.validate_in(&registry, &[]).expect("valid shedding");
    shedding.shed_when_all_vetoed(0);

    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    bed.prefills = vec![row(0, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![2];
    bed.decodes = vec![row(0, Role::Decode, 1, 0)];

    let (decision, placed) = bed.decide_with(&steering);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed"),
        "populated EPD shed whose widening was blocked only by a closed plugin must not stay NO_STAGE"
    );
    assert!(placed.encoders().is_empty());

    let (facts, _) = bed.asked();
    let open = Constraints::default();
    let held_prefill = Constraints {
        places: Some(&[0]),
        ..Constraints::default()
    };
    let (decision, placed) = decide_under(
        &bed,
        &steering,
        &facts,
        bed.pools(),
        [&held_prefill, &open, &open],
    );
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed"),
        "explicit prefill place served by the overloaded encoder still attributes to the plugin"
    );
    assert!(placed.encoders().is_empty());

    let empty_places = Constraints {
        places: Some(&[]),
        ..Constraints::default()
    };
    let (decision, placed) = decide_under(
        &bed,
        &steering,
        &facts,
        bed.pools(),
        [&empty_places, &open, &open],
    );
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "empty caller prefill places keep NO_STAGE"
    );
    assert!(placed.encoders().is_empty());

    let (decision, placed) = bed.decide_with(&shedding);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "shedding binding cannot widen to overloaded encoders, so NO_STAGE stands"
    );
    assert!(placed.encoders().is_empty());

    bed.encoders[1] = overloaded(unready(row(1, Role::Encode, 0, 0)));
    assert!(bed.encoders[1].health.overloaded && !bed.encoders[1].health.healthy);
    let (decision, _) = bed.decide_with(&steering);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "an unready overloaded encoder cannot widen, so NO_STAGE stands"
    );

    let mut unready_compatible = Bed::new();
    unready_compatible.encoders = vec![
        unready(row(0, Role::Encode, 0, 0)),
        row(1, Role::Encode, 0, 0),
    ];
    unready_compatible.facts = vec![pushing(1), pushing(2)];
    let (decision, _) = unready_compatible.decide_with(&steering);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "unready compatible encoder beside open incompatible encoder keeps NO_STAGE"
    );

    bed.encoders[1] = overloaded(row(1, Role::Encode, 0, 0));
    bed.prefills.clear();
    bed.prefill_classes.clear();
    let (decision, _) = bed.decide_with(&steering);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "genuinely empty prefill pool keeps NO_STAGE"
    );
}

#[cfg(any(feature = "wasm", feature = "controller"))]
#[test]
fn closed_decode_plugin_diagnosis_reuses_single_pass_eligibility() {
    #[derive(Debug)]
    struct RejectsPosition(u32);

    impl framework::Filter for RejectsPosition {
        fn name(&self) -> &'static str {
            "rejects-position"
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            c.position != self.0
        }
    }

    let plugin = FailsFromScope::new(1);
    let registry = plugin.registry();
    let mut spec = document();
    spec.profiles
        .get_mut("decode")
        .expect("decode")
        .filter
        .push("fails-closed".into());

    let asked = Arc::new(AtomicU32::new(0));
    let mut leading = spec.validate_in(&registry, &[]).expect("valid leading");
    let enc = encode_profile(&leading).expect("encode profile") as usize;
    own(&mut leading.profiles[enc])
        .filters
        .insert(0, Box::new(CountsItsAsks(Arc::clone(&asked))));
    refold(&mut leading);

    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2)];
    bed.prefills = vec![
        row(0, Role::Prefill, 1, 0),
        row(1, Role::Prefill, 1, 0),
        row(2, Role::Prefill, 1, 0),
    ];
    bed.prefill_classes = vec![99, 99, 2];
    bed.decodes = vec![row(0, Role::Decode, 1, 0)];

    let (decision, placed) = bed.decide_with(&leading);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed"),
        "last caller-allowed prefill served by overloaded encoder attributes refusal to plugin"
    );
    assert!(placed.encoders().is_empty());
    assert_eq!(
        asked.load(Ordering::Relaxed),
        3,
        "unproven prefix filter revalidates only matched overloaded encoder under lift (2 in read + 1 lifted)"
    );

    asked.store(0, Ordering::Relaxed);
    let (facts, _) = bed.asked();
    let open = Constraints::default();
    let only_unserved = Constraints {
        places: Some(&[0]),
        ..Constraints::default()
    };
    let (decision, _) = decide_under(
        &bed,
        &leading,
        &facts,
        bed.pools(),
        [&only_unserved, &open, &open],
    );
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "unstated prefill served by overloaded encoder must not leak past caller places"
    );
    assert_eq!(
        asked.load(Ordering::Relaxed),
        2,
        "unmatched caller places must not rerun encoder hard filters"
    );

    asked.store(0, Ordering::Relaxed);
    bed.encoders[1] = overloaded(unready(row(1, Role::Encode, 0, 0)));
    assert!(bed.encoders[1].health.overloaded && !bed.encoders[1].health.healthy);
    let (decision, _) = bed.decide_with(&leading);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "unready overloaded encoder fails health in the first pass and keeps NO_STAGE"
    );
    assert_eq!(
        asked.load(Ordering::Relaxed),
        2,
        "unready overloaded encoder must not trigger a lifted hard-filter rerun"
    );

    let mut reversed_spec = spec.clone();
    reversed_spec
        .profiles
        .get_mut("encode")
        .expect("encode")
        .filter = vec!["not-overloaded".into(), "healthy".into()];
    let reversed = reversed_spec
        .validate_in(&registry, &[])
        .expect("valid reversed");
    let (decision, _) = bed.decide_with(&reversed);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "reversed built-in filter order still rejects unready overloaded encoder"
    );
    bed.encoders[1] = overloaded(row(1, Role::Encode, 0, 0));
    let (decision, _) = bed.decide_with(&reversed);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed"),
        "reversed built-in filter order still attributes healthy overloaded encoder to plugin"
    );

    asked.store(0, Ordering::Relaxed);
    let mut trailing = spec.validate_in(&registry, &[]).expect("valid trailing");
    let enc = encode_profile(&trailing).expect("encode profile") as usize;
    own(&mut trailing.profiles[enc])
        .filters
        .push(Box::new(CountsItsAsks(Arc::clone(&asked))));
    refold(&mut trailing);

    bed.encoders.push(overloaded(row(2, Role::Encode, 0, 0)));
    bed.facts.push(pushing(3));
    let (decision, _) = bed.decide_with(&trailing);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed"),
        "deferred trailing filter attributes matched overloaded class to plugin"
    );
    assert_eq!(
        asked.load(Ordering::Relaxed),
        2,
        "deferred check evaluates only matched class 2 encoder (1 open + 1 matched), skipping class 3"
    );

    asked.store(0, Ordering::Relaxed);
    bed.encoders.push(unready(row(3, Role::Encode, 0, 0)));
    bed.facts.push(pushing(99));
    bed.prefill_classes = vec![99, 99, 99];
    let (decision, _) = bed.decide_with(&trailing);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "unmatched prefill classes keep NO_STAGE"
    );
    assert_eq!(
        asked.load(Ordering::Relaxed),
        1,
        "no caller-allowed prefill matched an overload class, so trailing filter skips overloaded encoders"
    );

    let mut rejects_class2 = spec.validate_in(&registry, &[]).expect("valid rejecting");
    let enc = encode_profile(&rejects_class2).expect("encode profile") as usize;
    own(&mut rejects_class2.profiles[enc])
        .filters
        .push(Box::new(RejectsPosition(1)));
    refold(&mut rejects_class2);
    bed.prefill_classes = vec![99, 99, 2];
    let (decision, _) = bed.decide_with(&rejects_class2);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "trailing filter rejecting matched class 2 while accepting unmatched class 3 keeps NO_STAGE"
    );
}

#[cfg(any(feature = "wasm", feature = "controller"))]
#[test]
fn unscoped_pair_decision_skips_closed_failure_guard() {
    struct ResetSlot;
    impl Drop for ResetSlot {
        fn drop(&mut self) {
            framework::CLOSED_FAILURE.set(None);
        }
    }

    #[derive(Debug)]
    struct ChecksSlot {
        expected: Option<&'static str>,
        seen: Arc<AtomicU32>,
    }

    impl framework::Filter for ChecksSlot {
        fn name(&self) -> &'static str {
            "checks-slot"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            assert_eq!(framework::CLOSED_FAILURE.get(), self.expected);
            self.seen.fetch_add(1, Ordering::Relaxed);
            true
        }
    }

    let _reset = ResetSlot;
    let bed = Bed::new();
    let (facts, pool) = bed.asked();
    let open = Constraints::default();

    let seen = Arc::new(AtomicU32::new(0));
    let mut unscoped = PolicySpec::pair_presets("power_of_two", "power_of_two")
        .expect("pair presets")
        .validate()
        .expect("valid");
    let decode = unscoped
        .profiles()
        .iter()
        .position(|profile| profile.name == "decode")
        .expect("decode profile");
    own(&mut unscoped.profiles[decode])
        .filters
        .push(Box::new(ChecksSlot {
            expected: Some("outer"),
            seen: Arc::clone(&seen),
        }));
    refold(&mut unscoped);

    framework::CLOSED_FAILURE.set(Some("outer"));
    let mut scratch = Scratch::new();
    scratch.closed_failure = Some("stale");
    let decision = unscoped.decide_pair(&facts, &pool, bed.pools(), &open, &open, &mut scratch);
    assert!(decision.pick().is_some());
    assert!(seen.load(Ordering::Relaxed) > 0);
    assert_eq!(
        framework::CLOSED_FAILURE.get(),
        Some("outer"),
        "unscoped pair decision must not touch CLOSED_FAILURE"
    );
    assert_eq!(
        scratch.closed_failure, None,
        "unscoped pair decision still clears stale Scratch::closed_failure"
    );

    let plugin = FailsFromScope::new(u32::MAX);
    let registry = plugin.registry();
    let mut scoped_spec =
        PolicySpec::pair_presets("power_of_two", "power_of_two").expect("pair presets");
    scoped_spec
        .profiles
        .get_mut("decode")
        .expect("decode")
        .filter
        .push("fails-closed".into());
    let mut scoped = scoped_spec
        .validate_in(&registry, &[])
        .expect("valid scoped");
    let decode = scoped
        .profiles()
        .iter()
        .position(|profile| profile.name == "decode")
        .expect("decode profile");
    let scoped_seen = Arc::new(AtomicU32::new(0));
    own(&mut scoped.profiles[decode])
        .filters
        .push(Box::new(ChecksSlot {
            expected: None,
            seen: Arc::clone(&scoped_seen),
        }));
    refold(&mut scoped);

    framework::CLOSED_FAILURE.set(Some("outer"));
    let decision = scoped.decide_pair(&facts, &pool, bed.pools(), &open, &open, &mut scratch);
    assert!(decision.pick().is_some());
    assert!(scoped_seen.load(Ordering::Relaxed) > 0);
    assert_eq!(
        framework::CLOSED_FAILURE.get(),
        Some("outer"),
        "scoped pair decision enters guard and restores outer CLOSED_FAILURE"
    );
}

#[test]
fn overloaded_peers_of_open_dense_and_sparse_classes_skip_lifted_checks() {
    #[derive(Debug)]
    struct CountsLiftedOverload(Arc<AtomicU32>);

    impl framework::Filter for CountsLiftedOverload {
        fn name(&self) -> &'static str {
            "counts-lifted-overload"
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
            if cx.overload_lifted {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
            cx.overload_lifted || !c.health.overloaded
        }
    }

    for reversed in [false, true] {
        let lifted_asks = Arc::new(AtomicU32::new(0));
        let trailing_asks = Arc::new(AtomicU32::new(0));
        let mut spec = document();
        spec.profiles.get_mut("encode").expect("encode").filter = vec!["healthy".into()];
        let mut steering = spec.validate().expect("valid");
        let enc = encode_profile(&steering).expect("encode profile") as usize;
        let filters = &mut own(&mut steering.profiles[enc]).filters;
        if reversed {
            filters.insert(0, Box::new(CountsLiftedOverload(Arc::clone(&lifted_asks))));
            filters.push(Box::new(CountsItsAsks(Arc::clone(&trailing_asks))));
        } else {
            filters.push(Box::new(CountsLiftedOverload(Arc::clone(&lifted_asks))));
        }
        refold(&mut steering);

        for class in [1u32, u32::MAX] {
            lifted_asks.store(0, Ordering::Relaxed);
            trailing_asks.store(0, Ordering::Relaxed);
            let mut bed = Bed::new();
            bed.encoders = vec![
                row(0, Role::Encode, 0, 0),
                overloaded(row(1, Role::Encode, 0, 0)),
                overloaded(row(2, Role::Encode, 0, 0)),
                overloaded(row(3, Role::Encode, 0, 0)),
            ];
            bed.facts = vec![pushing(class); 4];
            bed.prefills = vec![row(0, Role::Prefill, 1, 0)];
            bed.prefill_classes = vec![class];
            bed.decodes = vec![row(0, Role::Decode, 1, 0)];

            let (facts, _) = bed.asked();
            let open = Constraints::default();
            let masked_encode = Constraints {
                stalled: &[99],
                ..Constraints::default()
            };
            let (decision, placed) = decide_under(
                &bed,
                &steering,
                &facts,
                bed.pools(),
                [&open, &open, &masked_encode],
            );
            assert!(decision.pick().is_some());
            assert_eq!(placed.encoders()[0].position, 0);
            assert_eq!(
                lifted_asks.load(Ordering::Relaxed),
                0,
                "overloaded peers of already-open class {class} (reversed={reversed}) must skip lifted re-checks"
            );
            if reversed {
                assert_eq!(
                    trailing_asks.load(Ordering::Relaxed),
                    2,
                    "class {class}: trailing filter runs only on open encoder 0 (read + run_profile)"
                );
            }

            lifted_asks.store(0, Ordering::Relaxed);
            let other = if class == 1 { 2 } else { u32::MAX - 1 };
            bed.facts[3] = pushing(other);
            let (decision, placed) = decide_under(
                &bed,
                &steering,
                &facts,
                bed.pools(),
                [&open, &open, &masked_encode],
            );
            assert!(decision.pick().is_some());
            assert_eq!(placed.encoders()[0].position, 0);
            assert_eq!(
                lifted_asks.load(Ordering::Relaxed),
                1,
                "overloaded encoder in non-open class {other} still evaluates its lifted check once"
            );
        }
    }
}

#[test]
fn prefix_filter_rejecting_under_lift_preserves_stalled_pair_on_ready_and_deferred_paths() {
    #[derive(Debug)]
    struct RejectsWhenLifted;

    impl framework::Filter for RejectsWhenLifted {
        fn name(&self) -> &'static str {
            "rejects-when-lifted"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, cx: &Constraints<'_>) -> bool {
            !cx.overload_lifted
        }
    }

    let make_bed = || {
        let mut bed = Bed::new();
        bed.encoders = vec![
            row(0, Role::Encode, 0, 0),
            overloaded(row(1, Role::Encode, 0, 0)),
        ];
        bed.facts = vec![pushing(1), pushing(2)];
        let mut stalled_prefill = row(1, Role::Prefill, 1, 0);
        stalled_prefill.health.stalled = true;
        bed.prefills = vec![row(0, Role::Prefill, 1, 0), stalled_prefill];
        bed.prefill_classes = vec![2, 1];
        bed.decodes = vec![row(0, Role::Decode, 1, 0)];
        bed
    };

    let mut ready_engine = engine();
    let enc = encode_profile(&ready_engine).expect("encode profile") as usize;
    own(&mut ready_engine.profiles[enc])
        .filters
        .insert(0, Box::new(RejectsWhenLifted));
    refold(&mut ready_engine);

    let bed = make_bed();
    let (decision, placed) = bed.decide_with(&ready_engine);
    let pick = decision
        .pick()
        .expect("ready path: prefix filter rejecting under lift must retain stalled P1");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
    assert_eq!(placed.encoders()[0].position, 0);
    assert_eq!(pick.trace.lifted, LiftedVeto::Liveness);

    let mut deferred_spec = document();
    deferred_spec
        .profiles
        .get_mut("encode")
        .expect("encode")
        .filter = vec!["not-overloaded".into(), "healthy".into()];
    let mut deferred_engine = deferred_spec.validate().expect("valid");
    let enc = encode_profile(&deferred_engine).expect("encode profile") as usize;
    own(&mut deferred_engine.profiles[enc])
        .filters
        .insert(0, Box::new(RejectsWhenLifted));
    refold(&mut deferred_engine);

    let (decision, placed) = bed.decide_with(&deferred_engine);
    let pick = decision.pick().expect(
        "deferred built-in tail: prefix filter rejecting under lift must retain stalled P1",
    );
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
    assert_eq!(placed.encoders()[0].position, 0);
    assert_eq!(pick.trace.lifted, LiftedVeto::Liveness);

    let trailing_asks = Arc::new(AtomicU32::new(0));
    let mut custom_tail_spec = document();
    custom_tail_spec
        .profiles
        .get_mut("encode")
        .expect("encode")
        .filter = vec!["not-overloaded".into()];
    let mut custom_tail_engine = custom_tail_spec.validate().expect("valid");
    let enc = encode_profile(&custom_tail_engine).expect("encode profile") as usize;
    let filters = &mut own(&mut custom_tail_engine.profiles[enc]).filters;
    filters.insert(0, Box::new(RejectsWhenLifted));
    filters.push(Box::new(CountsItsAsks(Arc::clone(&trailing_asks))));
    refold(&mut custom_tail_engine);

    let (decision, placed) = bed.decide_with(&custom_tail_engine);
    let pick = decision
        .pick()
        .expect("deferred custom tail: prefix filter rejecting under lift must retain stalled P1");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
    assert_eq!(placed.encoders()[0].position, 0);
    assert_eq!(pick.trace.lifted, LiftedVeto::Liveness);
    assert_eq!(
        trailing_asks.load(Ordering::Relaxed),
        2,
        "deferred prefix rejection short-circuits before trailing custom filter (open encoder read + run_profile only)"
    );

    let mut all_over = make_bed();
    all_over.encoders = vec![overloaded(row(0, Role::Encode, 0, 0))];
    all_over.facts = vec![pushing(2)];
    for eng in [&ready_engine, &deferred_engine] {
        let (decision, placed) = all_over.decide_with(eng);
        assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, ENCODERS));
        assert!(placed.encoders().is_empty());
    }
}

#[test]
fn restricted_prefill_places_served_by_open_encoder_skip_widening() {
    #[derive(Debug)]
    struct CountsLiftedPrefix(Arc<AtomicU32>);

    impl framework::Filter for CountsLiftedPrefix {
        fn name(&self) -> &'static str {
            "counts-lifted-prefix"
        }

        fn keep(&self, facts: &RequestFacts<'_>, _: &Candidate, cx: &Constraints<'_>) -> bool {
            if cx.overload_lifted && facts.session_key.is_none() {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
            true
        }
    }

    let lifted_asks = Arc::new(AtomicU32::new(0));
    let mut steering = engine();
    let enc = encode_profile(&steering).expect("encode profile") as usize;
    own(&mut steering.profiles[enc])
        .filters
        .insert(0, Box::new(CountsLiftedPrefix(Arc::clone(&lifted_asks))));
    refold(&mut steering);

    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
        overloaded(row(2, Role::Encode, 0, 0)),
        overloaded(row(3, Role::Encode, 0, 0)),
        overloaded(row(4, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2), pushing(2), pushing(2), pushing(2)];
    let mut stalled_prefill = row(1, Role::Prefill, 1, 0);
    stalled_prefill.health.stalled = true;
    bed.prefills = vec![
        row(0, Role::Prefill, 1, 0),
        stalled_prefill,
        row(2, Role::Prefill, 1, 0),
    ];
    bed.prefill_classes = vec![2, 1, 0];
    bed.decodes = vec![row(0, Role::Decode, 1, 0)];

    let (facts, _) = bed.asked();
    let open = Constraints::default();
    let only_stalled = Constraints {
        places: Some(&[1]),
        ..Constraints::default()
    };
    let (decision, placed) = decide_under(
        &bed,
        &steering,
        &facts,
        bed.pools(),
        [&only_stalled, &open, &open],
    );
    let pick = decision.pick().expect("stalled prefill 1 still picked");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
    assert_eq!(placed.encoders()[0].position, 0);
    assert_eq!(pick.trace.lifted, LiftedVeto::Liveness);
    assert_eq!(
        lifted_asks.load(Ordering::Relaxed),
        0,
        "restricted prefill places already served by an open encoder must skip widening and prefix rechecks"
    );

    let stalled_and_unserved = Constraints {
        places: Some(&[1, 2]),
        ..Constraints::default()
    };
    let (decision, placed) = decide_under(
        &bed,
        &steering,
        &facts,
        bed.pools(),
        [&stalled_and_unserved, &open, &open],
    );
    let pick = decision
        .pick()
        .expect("stalled prefill 1 still picked with class-0 prefill allowed");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
    assert_eq!(placed.encoders()[0].position, 0);
    assert_eq!(pick.trace.lifted, LiftedVeto::Liveness);
    assert_eq!(
        lifted_asks.load(Ordering::Relaxed),
        0,
        "class-0 prefill outside open encoders must not trigger widening"
    );

    let only_unserved = Constraints {
        places: Some(&[2]),
        ..Constraints::default()
    };
    let (decision, placed) = decide_under(
        &bed,
        &steering,
        &facts,
        bed.pools(),
        [&only_unserved, &open, &open],
    );
    assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, PLACES));
    assert!(placed.encoders().is_empty());
    assert_eq!(
        lifted_asks.load(Ordering::Relaxed),
        0,
        "held-off class-0 prefill must not trigger widening"
    );

    let empty_places = Constraints {
        places: Some(&[]),
        ..Constraints::default()
    };
    let (decision, placed) = decide_under(
        &bed,
        &steering,
        &facts,
        bed.pools(),
        [&empty_places, &open, &open],
    );
    assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, NO_STAGE));
    assert!(placed.encoders().is_empty());
    assert_eq!(
        lifted_asks.load(Ordering::Relaxed),
        0,
        "empty caller prefill places must not trigger widening"
    );

    let both_places = Constraints {
        places: Some(&[0, 1]),
        ..Constraints::default()
    };
    let (decision, placed) = decide_under(
        &bed,
        &steering,
        &facts,
        bed.pools(),
        [&both_places, &open, &open],
    );
    let pick = decision
        .pick()
        .expect("allowing class-2 prefill still widens to healthy pair");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(0));
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
    assert!(matches!(placed.encoders()[0].position, 1..=4));
    assert_eq!(
        lifted_asks.load(Ordering::Relaxed),
        4,
        "widening must re-evaluate lifted eligibility prefix once per overloaded encoder"
    );
}

#[test]
fn all_overloaded_has_capacity_steering_evaluates_lifted_prefix_once_per_encoder() {
    #[derive(Debug)]
    struct MaskedWhenLifted(Arc<AtomicU32>);

    impl framework::Filter for MaskedWhenLifted {
        fn name(&self) -> &'static str {
            "masked-when-lifted"
        }

        fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, cx: &Constraints<'_>) -> bool {
            if !cx.overload_lifted {
                return true;
            }
            self.0.fetch_add(1, Ordering::Relaxed);
            !cx.masks(row.position)
        }
    }

    let make_engine = |sheds: bool, lifted_asks: &Arc<AtomicU32>| {
        let mut spec = document();
        spec.profiles.get_mut("encode").expect("encode").filter = vec!["has-capacity".into()];
        let mut eng = spec.validate().expect("valid");
        if sheds {
            eng.shed_when_all_vetoed(0);
        }
        let enc = encode_profile(&eng).expect("encode profile") as usize;
        own(&mut eng.profiles[enc])
            .filters
            .insert(0, Box::new(MaskedWhenLifted(Arc::clone(lifted_asks))));
        refold(&mut eng);
        eng
    };

    let lifted_asks = Arc::new(AtomicU32::new(0));
    let steering = make_engine(false, &lifted_asks);
    let shedding = make_engine(true, &lifted_asks);

    let mut bed = Bed::new();
    bed.encoders = (0u32..4)
        .map(|at| {
            let mut c = overloaded(row(at, Role::Encode, 0, 0));
            c.has_capacity = true;
            c
        })
        .collect();
    bed.facts = vec![pushing(1); 4];
    bed.prefills = vec![row(0, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![1];
    bed.decodes = vec![row(0, Role::Decode, 1, 0)];

    let (facts, _) = bed.asked();
    let open = Constraints::default();
    let mask_first_three = Constraints {
        stalled: &[0, 1, 2],
        ..Constraints::default()
    };
    let (decision, placed) = decide_under(
        &bed,
        &steering,
        &facts,
        bed.pools(),
        [&open, &open, &mask_first_three],
    );
    let pick = decision.pick().expect("last unmasked encoder opens");
    assert_eq!(placed.encoders()[0].position, 3);
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
    assert_eq!(
        lifted_asks.load(Ordering::Relaxed),
        5,
        "steering must evaluate lifted prefix once per encoder in read_lifted (4) plus offered run_profile (1)"
    );

    lifted_asks.store(0, Ordering::Relaxed);
    let mask_all = Constraints {
        stalled: &[0, 1, 2, 3],
        ..Constraints::default()
    };
    let (decision, placed) = decide_under(
        &bed,
        &steering,
        &facts,
        bed.pools(),
        [&open, &open, &mask_all],
    );
    assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, ENCODERS));
    assert!(placed.encoders().is_empty());
    assert_eq!(
        lifted_asks.load(Ordering::Relaxed),
        4,
        "steering when all masked must evaluate lifted prefix once per encoder (read_lifted only)"
    );

    lifted_asks.store(0, Ordering::Relaxed);
    let (decision, placed) = decide_under(
        &bed,
        &shedding,
        &facts,
        bed.pools(),
        [&open, &open, &mask_first_three],
    );
    assert_eq!(
        shed_of(&decision),
        (ShedReason::Saturated, "not-overloaded"),
        "shedding retains opens() probe when an encoder opens under lift"
    );
    assert!(placed.encoders().is_empty());
    assert_eq!(lifted_asks.load(Ordering::Relaxed), 4);

    lifted_asks.store(0, Ordering::Relaxed);
    let (decision, placed) = decide_under(
        &bed,
        &shedding,
        &facts,
        bed.pools(),
        [&open, &open, &mask_all],
    );
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, ENCODERS),
        "shedding retains opens() probe and reports NoEndpoints when no encoder opens under lift"
    );
    assert!(placed.encoders().is_empty());
    assert_eq!(lifted_asks.load(Ordering::Relaxed), 4);

    lifted_asks.store(0, Ordering::Relaxed);
    for enc in &mut bed.encoders {
        enc.has_capacity = false;
    }
    let (decision, placed) = decide_under(
        &bed,
        &steering,
        &facts,
        bed.pools(),
        [&open, &open, &mask_first_three],
    );
    assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, ENCODERS));
    assert!(placed.encoders().is_empty());
    assert_eq!(
        lifted_asks.load(Ordering::Relaxed),
        0,
        "steering skips lifted prefix checks when no encoder has capacity"
    );
}

#[test]
fn unscoped_pair_profiles_skip_deferred_over_match_queueing() {
    let asked = Arc::new(AtomicU32::new(0));
    let mut steering = engine();
    let enc = encode_profile(&steering).expect("encode profile") as usize;
    own(&mut steering.profiles[enc])
        .filters
        .insert(0, Box::new(CountsItsAsks(Arc::clone(&asked))));
    refold(&mut steering);

    let mut bed = Bed::new();
    bed.encoders = vec![
        overloaded(row(0, Role::Encode, 0, 0)),
        overloaded(row(1, Role::Encode, 0, 0)),
        overloaded(row(2, Role::Encode, 0, 0)),
        overloaded(row(3, Role::Encode, 0, 0)),
        row(4, Role::Encode, 0, 0),
    ];
    bed.facts = vec![
        pushing(2),
        pushing(3),
        pushing(4),
        pushing(u32::MAX),
        pushing(1),
    ];
    bed.prefills = (0u32..5).map(|at| row(at, Role::Prefill, 1, 0)).collect();
    bed.prefill_classes = vec![2, 3, 4, u32::MAX, 1];
    bed.decodes = vec![row(0, Role::Decode, 1, 0)];

    let mut scratch = Scratch::new();
    let decision = bed.decide_in(&steering, &mut scratch);
    let pick = decision.pick().expect("open prefill 4 succeeds");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(4));
    assert_eq!(pick.trace.lifted, LiftedVeto::None);
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert!(
        enc_classes.queued_over_matches().is_empty(),
        "unscoped pair profiles must not queue deferred overload classes in far_over"
    );
    assert_eq!(
        enc_classes.queued_over_capacity(),
        0,
        "unscoped pair profiles must not allocate far_over"
    );

    #[cfg(any(feature = "wasm", feature = "controller"))]
    {
        let plugin = FailsFromScope::new(1);
        let registry = plugin.registry().following_first_decisions();
        let mut spec = document();
        let mut scoped_decode = spec.profiles["decode"].clone();
        scoped_decode.filter.push("fails-closed".into());
        spec.profiles
            .insert("scoped-decode".to_owned(), scoped_decode);
        spec.view.headers.insert(0, "x-canary".to_owned());
        spec.bindings[0].canary = serde_json::from_str(
            r#"{"profile":{"decode":"scoped-decode"},"header":{"name":"x-canary"}}"#,
        )
        .ok();
        let mut canaried = spec.validate_in(&registry, &[]).expect("valid canaried");
        let enc = encode_profile(&canaried).expect("encode profile") as usize;
        own(&mut canaried.profiles[enc])
            .filters
            .insert(0, Box::new(CountsItsAsks(Arc::clone(&asked))));
        refold(&mut canaried);

        let mut live_scratch = Scratch::new();
        let decision = bed.decide_in(&canaried, &mut live_scratch);
        assert!(decision.pick().is_some());
        let enc_classes = &live_scratch
            .encode
            .as_ref()
            .expect("encode scratch")
            .encoders;
        assert!(
            enc_classes.queued_over_matches().is_empty(),
            "non-canary request with unscoped live pair profiles skips over-match queueing"
        );
        assert_eq!(enc_classes.queued_over_capacity(), 0);

        let mut closed_bed = Bed::new();
        closed_bed.encoders = bed.encoders.clone();
        closed_bed.facts = bed.facts.clone();
        closed_bed.prefills = (0u32..4).map(|at| row(at, Role::Prefill, 1, 0)).collect();
        closed_bed.prefill_classes = vec![2, 3, 4, u32::MAX];
        closed_bed.decodes = vec![row(0, Role::Decode, 1, 0)];

        let (mut facts, pool) = closed_bed.asked();
        let header = [crate::engine::view::Header {
            name: 0,
            value: "1",
        }];
        facts.headers = &header;
        let mut canary_scratch = Scratch::new();
        let (decision, placed) =
            closed_bed.decide_asked_in(&canaried, &facts, &pool, &mut canary_scratch);
        assert_eq!(
            shed_of(&decision),
            (ShedReason::NoEndpoints, "fails-closed"),
            "canary selecting a scoped decode profile still tracks deferred overload matches"
        );
        assert!(placed.encoders().is_empty());
        assert_eq!(
            plugin.opens.load(Ordering::Relaxed),
            1,
            "fail-closed decode plugin must not retry under widened encoders"
        );
    }
}

#[test]
fn places_refusal_holds_off_verified_overload_only_class_without_widening() {
    let steering = engine();
    let mut shedding = engine();
    shedding.shed_when_all_vetoed(0);

    let trailing_asks = Arc::new(AtomicU32::new(0));
    let mut deferred = engine();
    let enc = encode_profile(&deferred).expect("encode profile") as usize;
    own(&mut deferred.profiles[enc])
        .filters
        .push(Box::new(CountsItsAsks(Arc::clone(&trailing_asks))));
    refold(&mut deferred);

    let open = Constraints::default();
    let only_unserved = Constraints {
        places: Some(&[0]),
        ..Constraints::default()
    };
    let only_overloaded = Constraints {
        places: Some(&[1]),
        ..Constraints::default()
    };
    let empty_places = Constraints {
        places: Some(&[]),
        ..Constraints::default()
    };

    for class in [2u32, u32::MAX] {
        let mut bed = Bed::new();
        bed.encoders = vec![
            row(0, Role::Encode, 0, 0),
            overloaded(row(1, Role::Encode, 0, 0)),
        ];
        bed.facts = vec![pushing(1), pushing(class)];
        bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
        bed.prefill_classes = vec![0, class];
        bed.decodes = vec![row(0, Role::Decode, 1, 0)];
        let (facts, _) = bed.asked();

        let mut scratch = Scratch::new();
        let (decision, placed) = decide_under_in(
            &bed,
            &steering,
            &facts,
            bed.pools(),
            [&only_unserved, &open, &open],
            &mut scratch,
        );
        assert_eq!(
            shed_of(&decision),
            (ShedReason::NoEndpoints, PLACES),
            "class {class}: excluded verified overload-only prefill must shed PLACES, not NO_STAGE"
        );
        assert!(placed.encoders().is_empty());
        let side = scratch.encode.as_ref().expect("encode scratch");
        assert!(
            side.encoders.can_widen(),
            "class {class}: places refusal must not widen or retry excluded overloaded encoders"
        );
        assert_eq!(
            side.pair_under, None,
            "class {class}: places refusal must return before running an empty pair pass"
        );

        let mut scratch = Scratch::new();
        let (decision, placed) = decide_under_in(
            &bed,
            &steering,
            &facts,
            bed.pools(),
            [&only_overloaded, &open, &open],
            &mut scratch,
        );
        let pick = decision
            .pick()
            .expect("allowing verified overload-only prefill still widens");
        assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
        assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
        assert_eq!(placed.encoders()[0].position, 1);
        assert!(!scratch
            .encode
            .as_ref()
            .expect("encode scratch")
            .encoders
            .can_widen());

        let (decision, placed) = decide_under(
            &bed,
            &shedding,
            &facts,
            bed.pools(),
            [&only_unserved, &open, &open],
        );
        assert_eq!(
            shed_of(&decision),
            (ShedReason::NoEndpoints, NO_STAGE),
            "class {class}: shedding binding cannot widen to overloaded class, so NO_STAGE stands"
        );
        assert!(placed.encoders().is_empty());

        let (decision, placed) = decide_under(
            &bed,
            &steering,
            &facts,
            bed.pools(),
            [&empty_places, &open, &open],
        );
        assert_eq!(
            shed_of(&decision),
            (ShedReason::NoEndpoints, NO_STAGE),
            "class {class}: empty caller prefill places keep NO_STAGE"
        );
        assert!(placed.encoders().is_empty());

        trailing_asks.store(0, Ordering::Relaxed);
        let mut scratch = Scratch::new();
        let (decision, placed) = decide_under_in(
            &bed,
            &deferred,
            &facts,
            bed.pools(),
            [&only_unserved, &open, &open],
            &mut scratch,
        );
        assert_eq!(
            shed_of(&decision),
            (ShedReason::NoEndpoints, NO_STAGE),
            "class {class}: unverified deferred overload-only class does not forge a PLACES refusal"
        );
        assert!(placed.encoders().is_empty());
        assert_eq!(
            trailing_asks.load(Ordering::Relaxed),
            1,
            "class {class}: deferred filter must run only on open encoder 0, never excluded encoder 1"
        );
        assert!(scratch
            .encode
            .as_ref()
            .expect("encode scratch")
            .encoders
            .can_widen());
    }
}

#[cfg(any(feature = "wasm", feature = "controller"))]
#[test]
fn closed_decode_plugin_deferred_diagnosis_visits_only_matched_class() {
    use crate::{
        engine::{EncodeClasses, EncodeMember},
        store::EncodeOffer,
    };

    #[derive(Debug)]
    struct RowWiseCounts(Arc<AtomicU32>);

    impl framework::Filter for RowWiseCounts {
        fn name(&self) -> &'static str {
            "row-wise-counts"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            self.0.fetch_add(1, Ordering::Relaxed);
            true
        }

        fn row_wise(&self) -> bool {
            true
        }
    }

    #[derive(Debug)]
    struct RejectsPosition(u32);

    impl framework::Filter for RejectsPosition {
        fn name(&self) -> &'static str {
            "rejects-position"
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            c.position != self.0
        }

        fn row_wise(&self) -> bool {
            true
        }
    }

    let derive_facts = |tags: &[&str]| -> (EncodeClasses, Vec<EncoderFacts>) {
        let offers: Vec<EncodeOffer> = tags
            .iter()
            .map(|tag| EncodeOffer {
                handoff: EncodeHandoff::Push,
                producer: true,
                connector: Some((*tag).to_owned()),
                ..EncodeOffer::default()
            })
            .collect();
        let derived = EncodeClasses::derive(
            offers.iter().map(|o| EncodeMember::of("r", o)),
            std::iter::empty(),
        );
        let facts = derived.encoder_facts(&offers);
        (derived, facts)
    };

    const UNRELATED: u32 = 64;
    let plugin = FailsFromScope::new(1);
    let registry = plugin.registry();
    let mut spec = document();
    spec.profiles
        .get_mut("decode")
        .expect("decode")
        .filter
        .push("fails-closed".into());

    let built_in = spec.validate_in(&registry, &[]).expect("valid built-in");
    let asked = Arc::new(AtomicU32::new(0));
    let mut trailing = spec.validate_in(&registry, &[]).expect("valid trailing");
    let enc = encode_profile(&trailing).expect("encode profile") as usize;
    own(&mut trailing.profiles[enc])
        .filters
        .push(Box::new(RowWiseCounts(Arc::clone(&asked))));
    refold(&mut trailing);

    let prefix_asked = Arc::new(AtomicU32::new(0));
    let mut leading = spec.validate_in(&registry, &[]).expect("valid leading");
    let enc = encode_profile(&leading).expect("encode profile") as usize;
    own(&mut leading.profiles[enc])
        .filters
        .insert(0, Box::new(RowWiseCounts(Arc::clone(&prefix_asked))));
    refold(&mut leading);

    let mut tags: Vec<String> = Vec::with_capacity((UNRELATED + 3) as usize);
    tags.push("open".to_owned());
    for i in 0..UNRELATED {
        tags.push(format!("u{i}"));
    }
    tags.push("matched".to_owned());
    let tag_refs: Vec<&str> = tags.iter().map(String::as_str).collect();
    let (derived, derived_facts) = derive_facts(&tag_refs);
    let matched = derived_facts.last().expect("matched").class;

    let mut bed = Bed::new();
    bed.encoders = (0..=UNRELATED + 1)
        .map(|at| {
            let base = row(at, Role::Encode, 0, 0);
            if at == 0 {
                base
            } else {
                overloaded(base)
            }
        })
        .collect();
    bed.facts = derived_facts;
    bed.classes = Some(derived);
    bed.prefills = vec![
        row(0, Role::Prefill, 1, 0),
        row(1, Role::Prefill, 1, 0),
        row(2, Role::Prefill, 1, 0),
    ];
    bed.prefill_classes = vec![0, 0, matched];
    bed.decodes = vec![row(0, Role::Decode, 1, 0)];

    let mut built_in_scratch = Scratch::new();
    let decision = bed.decide_in(&built_in, &mut built_in_scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    let built_in_classes = &built_in_scratch
        .encode
        .as_ref()
        .expect("encode scratch")
        .encoders;
    assert_eq!(built_in_classes.deferred_visits(), 0);

    asked.store(0, Ordering::Relaxed);
    let mut scratch = Scratch::new();
    let decision = bed.decide_in(&trailing, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed"),
        "last overloaded encoder matching class attributes refusal to plugin"
    );
    assert_eq!(
        asked.load(Ordering::Relaxed),
        2,
        "trailing filter runs once for open encoder 0 and once for matched class"
    );
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(
        enc_classes.deferred_visits(),
        1,
        "fail-closed deferred diagnosis must visit only matched class directly, not {UNRELATED} unrelated classes"
    );

    asked.store(0, Ordering::Relaxed);
    let decision = bed.decide_in(&trailing, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    assert_eq!(asked.load(Ordering::Relaxed), 2);
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 1);

    prefix_asked.store(0, Ordering::Relaxed);
    let decision = bed.decide_in(&leading, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    assert_eq!(
        prefix_asked.load(Ordering::Relaxed),
        UNRELATED + 3,
        "leading native filter runs in read ({} rows) plus 1 lifted recheck on matched class only",
        UNRELATED + 2
    );
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 1);

    let mut rejects_last = spec.validate_in(&registry, &[]).expect("valid rejecting");
    let enc = encode_profile(&rejects_last).expect("encode profile") as usize;
    own(&mut rejects_last.profiles[enc])
        .filters
        .push(Box::new(RejectsPosition(UNRELATED + 1)));
    refold(&mut rejects_last);
    let decision = bed.decide_in(&rejects_last, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "rejecting matched class keeps NO_STAGE despite {UNRELATED} accepting unrelated classes"
    );
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 1);

    tags.push("matched".to_owned());
    let two_refs: Vec<&str> = tags.iter().map(String::as_str).collect();
    let (two_derived, two_facts) = derive_facts(&two_refs);
    bed.encoders
        .push(overloaded(row(UNRELATED + 2, Role::Encode, 0, 0)));
    bed.facts = two_facts;
    bed.classes = Some(two_derived);
    asked.store(0, Ordering::Relaxed);
    let decision = bed.decide_in(&trailing, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    assert_eq!(
        asked.load(Ordering::Relaxed),
        2,
        "within matched class, diagnosis stops after the first opening encoder"
    );
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 1);

    let decision = bed.decide_in(&rejects_last, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed"),
        "rejecting first encoder in matched class advances to second encoder in same class"
    );
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 2);

    let total = 2 * UNRELATED + 2;
    let last_a = total - 1;
    let mut alt_tags: Vec<String> = Vec::with_capacity(total as usize);
    alt_tags.push("open".to_owned());
    for pos in 1..total {
        if pos % 2 == 1 {
            alt_tags.push("target-a".to_owned());
        } else {
            alt_tags.push(format!("alt{pos}"));
        }
    }
    let alt_refs: Vec<&str> = alt_tags.iter().map(String::as_str).collect();
    let (alt_derived, alt_facts) = derive_facts(&alt_refs);
    let alt_a = alt_facts[1].class;
    let alt_encoders: Vec<Candidate> = (0..total)
        .map(|at| {
            let base = row(at, Role::Encode, 0, 0);
            if at == 0 {
                base
            } else {
                overloaded(base)
            }
        })
        .collect();
    let mut alt_places: Vec<u32> = Vec::with_capacity((UNRELATED + 2) as usize);
    alt_places.push(0);
    for pos in (2..last_a).step_by(2) {
        alt_places.push(pos);
    }
    alt_places.push(last_a);
    let alt_prefills = [row(0, Role::Prefill, 1, 0)];
    let alt_decodes = [row(0, Role::Decode, 1, 0)];
    let alt_prefill_classes = [alt_a];
    let alt_pools = PairPools::of(&alt_prefills, &alt_decodes);
    let alt_encode = EncodePool {
        encoders: &alt_encoders,
        facts: &alt_facts,
        prefill_classes: &alt_prefill_classes,
        classes: Some(&alt_derived),
        ..EncodePool::default()
    };
    let (alt_req, alt_pool) = bed.asked();
    let alt_cx = Constraints::default();
    let alt_encode_cx = Constraints {
        places: Some(&alt_places),
        ..Constraints::default()
    };
    let alt_items = EncodeItems {
        keys: &bed.keys,
        ..EncodeItems::default()
    };
    asked.store(0, Ordering::Relaxed);
    let mut alt_placed = EncodePlaced::new();
    let decision = trailing.decide_encode_pair(
        &alt_req,
        &alt_pool,
        alt_pools,
        alt_encode,
        alt_items,
        &alt_cx,
        &alt_cx,
        &alt_encode_cx,
        &mut scratch,
        &mut alt_placed,
    );
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    assert_eq!(asked.load(Ordering::Relaxed), 2);
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(
        enc_classes.deferred_visits(),
        1,
        "alternating places must resolve the sole eligible encoder of class A in 1 probe"
    );

    let alt_encode_no_classes = EncodePool {
        classes: None,
        ..alt_encode
    };
    asked.store(0, Ordering::Relaxed);
    let decision = trailing.decide_encode_pair(
        &alt_req,
        &alt_pool,
        alt_pools,
        alt_encode_no_classes,
        alt_items,
        &alt_cx,
        &alt_cx,
        &alt_encode_cx,
        &mut scratch,
        &mut alt_placed,
    );
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    assert_eq!(asked.load(Ordering::Relaxed), 2);
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(
        enc_classes.deferred_visits(),
        1,
        "alternating places without EncodeClasses must resolve the sole eligible encoder in 1 probe"
    );

    let narrow_places = [0, last_a];
    let narrow_encode_cx = Constraints {
        places: Some(&narrow_places),
        ..Constraints::default()
    };
    asked.store(0, Ordering::Relaxed);
    let decision = trailing.decide_encode_pair(
        &alt_req,
        &alt_pool,
        alt_pools,
        alt_encode,
        alt_items,
        &alt_cx,
        &alt_cx,
        &narrow_encode_cx,
        &mut scratch,
        &mut alt_placed,
    );
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    assert_eq!(asked.load(Ordering::Relaxed), 2);
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(
        enc_classes.deferred_visits(),
        1,
        "narrow places shorter than derived.list(alt_a) walks overloaded directly"
    );

    let mut sparse_bed = Bed::new();
    sparse_bed.encoders = (0..=UNRELATED + 1)
        .map(|at| {
            let base = row(at, Role::Encode, 0, 0);
            if at == 0 {
                base
            } else {
                overloaded(base)
            }
        })
        .collect();
    sparse_bed.facts = Vec::with_capacity(sparse_bed.encoders.len());
    sparse_bed.facts.push(pushing(1));
    for i in 0..UNRELATED {
        sparse_bed.facts.push(pushing(u32::MAX - UNRELATED + i));
    }
    sparse_bed.facts.push(pushing(u32::MAX));
    sparse_bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    sparse_bed.prefill_classes = vec![0, u32::MAX];
    sparse_bed.decodes = vec![row(0, Role::Decode, 1, 0)];

    asked.store(0, Ordering::Relaxed);
    let decision = sparse_bed.decide_in(&trailing, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    assert_eq!(
        asked.load(Ordering::Relaxed),
        2,
        "sparse fallback without EncodeClasses runs trailing filter only for open encoder 0 and matched encoder"
    );
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(
        enc_classes.deferred_visits(),
        1,
        "sparse deferred diagnosis without EncodeClasses must visit only matched class, not {UNRELATED} unrelated classes"
    );
    let decision = sparse_bed.decide_in(&rejects_last, &mut scratch);
    assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, NO_STAGE));
}

#[cfg(any(feature = "wasm", feature = "controller"))]
#[test]
fn closed_decode_plugin_deferred_diagnosis_preserves_encoder_order_across_matched_classes() {
    use std::sync::atomic::AtomicU64;

    use crate::{
        engine::{EncodeClasses, EncodeMember},
        store::EncodeOffer,
    };

    #[derive(Debug)]
    struct KeepsFirstLiftedId(Arc<AtomicU64>);

    impl framework::Filter for KeepsFirstLiftedId {
        fn name(&self) -> &'static str {
            "keeps-first-lifted-id"
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
            if !cx.overload_lifted {
                return true;
            }
            let first =
                match self
                    .0
                    .compare_exchange(0, c.id.0, Ordering::Relaxed, Ordering::Relaxed)
                {
                    Ok(_) => c.id.0,
                    Err(existing) => existing,
                };
            c.id.0 == first
        }
    }

    #[derive(Debug)]
    struct RejectsPosition(u32);

    impl framework::Filter for RejectsPosition {
        fn name(&self) -> &'static str {
            "rejects-position"
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            c.position != self.0
        }
    }

    let make_closed = |reject_pos: u32, first_lifted: &Arc<AtomicU64>| {
        let plugin = FailsFromScope::new(1);
        let registry = plugin.registry();
        let mut closed_spec = document();
        closed_spec
            .profiles
            .get_mut("decode")
            .expect("decode")
            .filter
            .push("fails-closed".into());
        let mut closed = closed_spec
            .validate_in(&registry, &[])
            .expect("valid closed engine");
        let enc = encode_profile(&closed).expect("encode profile") as usize;
        own(&mut closed.profiles[enc])
            .filters
            .push(Box::new(KeepsFirstLiftedId(Arc::clone(first_lifted))));
        own(&mut closed.profiles[enc])
            .filters
            .push(Box::new(RejectsPosition(reject_pos)));
        refold(&mut closed);
        closed
    };

    let first_lifted = Arc::new(AtomicU64::new(0));
    let mut widening = document().validate().expect("valid widening engine");
    let enc = encode_profile(&widening).expect("encode profile") as usize;
    own(&mut widening.profiles[enc])
        .filters
        .push(Box::new(KeepsFirstLiftedId(Arc::clone(&first_lifted))));
    own(&mut widening.profiles[enc])
        .filters
        .push(Box::new(RejectsPosition(2)));
    refold(&mut widening);
    let closed = make_closed(2, &first_lifted);
    let mut bed = Bed::new();
    bed.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
        overloaded(row(2, Role::Encode, 0, 0)),
    ];
    bed.facts = vec![pushing(1), pushing(2), pushing(3)];
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![3, 2];
    bed.decodes = vec![row(0, Role::Decode, 1, 0)];

    first_lifted.store(0, Ordering::Relaxed);
    let mut scratch = Scratch::new();
    let (decision, placed) =
        bed.decide_asked_in(&widening, &bed.asked().0, &bed.asked().1, &mut scratch);
    let pick = decision
        .pick()
        .expect("widening visits encoder A before B and admits A");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
    assert_eq!(placed.encoders().first().map(|t| t.position), Some(1));
    assert_eq!(first_lifted.load(Ordering::Relaxed), bed.encoders[1].id.0);

    first_lifted.store(0, Ordering::Relaxed);
    let decision = bed.decide_in(&closed, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed"),
        "deferred diagnosis must preserve ascending encoder order across matched classes (A before B)"
    );
    assert_eq!(
        first_lifted.load(Ordering::Relaxed),
        bed.encoders[1].id.0,
        "non-row-wise filter must see encoder A before B even when prefills list class B then A"
    );

    const UNRELATED: u32 = 64;
    let pos_a = UNRELATED + 1;
    let pos_b = UNRELATED + 2;
    let mut offers: Vec<EncodeOffer> = Vec::with_capacity((pos_b + 1) as usize);
    let push_offer = |tag: String| EncodeOffer {
        handoff: EncodeHandoff::Push,
        producer: true,
        connector: Some(tag),
        ..EncodeOffer::default()
    };
    offers.push(push_offer("open".to_owned()));
    for i in 0..UNRELATED {
        offers.push(push_offer(format!("u{i}")));
    }
    offers.push(push_offer("a".to_owned()));
    offers.push(push_offer("b".to_owned()));
    let derived = EncodeClasses::derive(
        offers.iter().map(|o| EncodeMember::of("r", o)),
        std::iter::empty(),
    );
    let derived_facts: Vec<EncoderFacts> = derived.encoder_facts(&offers);
    let class_a = derived_facts[pos_a as usize].class;
    let class_b = derived_facts[pos_b as usize].class;

    let mut widening_indexed = document().validate().expect("valid widening engine");
    let enc = encode_profile(&widening_indexed).expect("encode profile") as usize;
    own(&mut widening_indexed.profiles[enc])
        .filters
        .push(Box::new(KeepsFirstLiftedId(Arc::clone(&first_lifted))));
    own(&mut widening_indexed.profiles[enc])
        .filters
        .push(Box::new(RejectsPosition(pos_b)));
    refold(&mut widening_indexed);

    let closed_indexed = make_closed(pos_b, &first_lifted);
    let mut indexed_bed = Bed::new();
    indexed_bed.encoders = (0..=pos_b)
        .map(|at| {
            let base = row(at, Role::Encode, 0, 0);
            if at == 0 {
                base
            } else {
                overloaded(base)
            }
        })
        .collect();
    indexed_bed.facts = derived_facts;
    indexed_bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    indexed_bed.prefill_classes = vec![class_b, class_a];
    indexed_bed.decodes = vec![row(0, Role::Decode, 1, 0)];

    first_lifted.store(0, Ordering::Relaxed);
    let decision = indexed_bed.decide_in(&widening_indexed, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "widening keeps unrelated encoder 1 and rejects both matched classes"
    );
    assert_eq!(
        first_lifted.load(Ordering::Relaxed),
        indexed_bed.encoders[1].id.0
    );

    first_lifted.store(0, Ordering::Relaxed);
    let decision = indexed_bed.decide_in(&closed_indexed, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, NO_STAGE),
        "non-row-wise diagnosis sees unrelated encoder 1 first just like widening and keeps NO_STAGE"
    );
    assert_eq!(
        first_lifted.load(Ordering::Relaxed),
        indexed_bed.encoders[1].id.0
    );
}

#[cfg(any(feature = "wasm", feature = "controller"))]
#[test]
fn closed_decode_plugin_non_row_wise_matches_widening_with_unrelated_encoders() {
    use std::sync::atomic::AtomicU64;

    use crate::{
        engine::{EncodeClasses, EncodeMember},
        store::EncodeOffer,
    };

    #[derive(Debug)]
    struct RefusesFirstLiftedId(Arc<AtomicU64>);

    impl framework::Filter for RefusesFirstLiftedId {
        fn name(&self) -> &'static str {
            "refuses-first-lifted-id"
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
            if !cx.overload_lifted {
                return true;
            }
            let first =
                match self
                    .0
                    .compare_exchange(0, c.id.0, Ordering::Relaxed, Ordering::Relaxed)
                {
                    Ok(_) => c.id.0,
                    Err(existing) => existing,
                };
            c.id.0 != first
        }
    }

    #[derive(Debug)]
    struct KeepsFirstLiftedId(Arc<AtomicU64>);

    impl framework::Filter for KeepsFirstLiftedId {
        fn name(&self) -> &'static str {
            "keeps-first-lifted-id"
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
            if !cx.overload_lifted {
                return true;
            }
            let first =
                match self
                    .0
                    .compare_exchange(0, c.id.0, Ordering::Relaxed, Ordering::Relaxed)
                {
                    Ok(_) => c.id.0,
                    Err(existing) => existing,
                };
            c.id.0 == first
        }
    }

    #[derive(Debug)]
    struct RejectsPosition(u32);

    impl framework::Filter for RejectsPosition {
        fn name(&self) -> &'static str {
            "rejects-position"
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            c.position != self.0
        }
    }

    const UNRELATED: u32 = 64;
    let pos_a = UNRELATED + 1;
    let pos_b = UNRELATED + 2;
    let push_offer = |tag: String| EncodeOffer {
        handoff: EncodeHandoff::Push,
        producer: true,
        connector: Some(tag),
        ..EncodeOffer::default()
    };
    let mut offers: Vec<EncodeOffer> = Vec::with_capacity((pos_b + 1) as usize);
    offers.push(push_offer("open".to_owned()));
    for i in 0..UNRELATED {
        offers.push(push_offer(format!("u{i}")));
    }
    offers.push(push_offer("a".to_owned()));
    offers.push(push_offer("b".to_owned()));
    let derived = EncodeClasses::derive(
        offers.iter().map(|o| EncodeMember::of("r", o)),
        std::iter::empty(),
    );
    let derived_facts: Vec<EncoderFacts> = derived.encoder_facts(&offers);
    let class_a = derived_facts[pos_a as usize].class;
    let class_b = derived_facts[pos_b as usize].class;

    let mut bed = Bed::new();
    bed.encoders = (0..=pos_b)
        .map(|at| {
            let base = row(at, Role::Encode, 0, 0);
            if at == 0 {
                base
            } else {
                overloaded(base)
            }
        })
        .collect();
    bed.facts = derived_facts;
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    bed.prefill_classes = vec![class_b, class_a];
    bed.decodes = vec![row(0, Role::Decode, 1, 0)];

    let first_lifted = Arc::new(AtomicU64::new(0));
    let mut widening = document().validate().expect("valid widening engine");
    let enc = encode_profile(&widening).expect("encode profile") as usize;
    own(&mut widening.profiles[enc])
        .filters
        .push(Box::new(RefusesFirstLiftedId(Arc::clone(&first_lifted))));
    own(&mut widening.profiles[enc])
        .filters
        .push(Box::new(RejectsPosition(pos_b)));
    refold(&mut widening);

    let plugin = FailsFromScope::new(1);
    let registry = plugin.registry();
    let mut closed_spec = document();
    closed_spec
        .profiles
        .get_mut("decode")
        .expect("decode")
        .filter
        .push("fails-closed".into());
    let mut closed = closed_spec
        .validate_in(&registry, &[])
        .expect("valid closed engine");
    let enc = encode_profile(&closed).expect("encode profile") as usize;
    own(&mut closed.profiles[enc])
        .filters
        .push(Box::new(RefusesFirstLiftedId(Arc::clone(&first_lifted))));
    own(&mut closed.profiles[enc])
        .filters
        .push(Box::new(RejectsPosition(pos_b)));
    refold(&mut closed);

    let mut scratch = Scratch::new();
    first_lifted.store(0, Ordering::Relaxed);
    let (decision, placed) =
        bed.decide_asked_in(&widening, &bed.asked().0, &bed.asked().1, &mut scratch);
    assert!(
        decision.pick().is_some(),
        "widening sees unrelated encoder 1 first and admits A"
    );
    assert_eq!(placed.encoders().first().map(|t| t.position), Some(pos_a));
    assert_eq!(first_lifted.load(Ordering::Relaxed), bed.encoders[1].id.0);

    first_lifted.store(0, Ordering::Relaxed);
    let decision = bed.decide_in(&closed, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed"),
        "non-row-wise deferred diagnosis must see the same ordered inputs as widening and preserve fails-closed"
    );
    assert_eq!(
        first_lifted.load(Ordering::Relaxed),
        bed.encoders[1].id.0,
        "non-row-wise diagnosis must visit unrelated encoder 1 first just like widen_overloaded"
    );

    // An unrelated class opened later in `read` is skipped before `open_tail` in both paths.
    let mut later_open = Bed::new();
    later_open.encoders = vec![
        row(0, Role::Encode, 0, 0),
        overloaded(row(1, Role::Encode, 0, 0)),
        row(2, Role::Encode, 0, 0),
        overloaded(row(3, Role::Encode, 0, 0)),
        overloaded(row(4, Role::Encode, 0, 0)),
    ];
    later_open.facts = vec![pushing(1), pushing(2), pushing(2), pushing(3), pushing(4)];
    later_open.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    later_open.prefill_classes = vec![4, 3];
    later_open.decodes = vec![row(0, Role::Decode, 1, 0)];

    let mut keeps_wide = document().validate().expect("valid widening");
    let enc = encode_profile(&keeps_wide).expect("encode profile") as usize;
    own(&mut keeps_wide.profiles[enc])
        .filters
        .push(Box::new(KeepsFirstLiftedId(Arc::clone(&first_lifted))));
    own(&mut keeps_wide.profiles[enc])
        .filters
        .push(Box::new(RejectsPosition(4)));
    refold(&mut keeps_wide);

    let mut keeps_closed = closed_spec
        .validate_in(&registry, &[])
        .expect("valid closed");
    let enc = encode_profile(&keeps_closed).expect("encode profile") as usize;
    own(&mut keeps_closed.profiles[enc])
        .filters
        .push(Box::new(KeepsFirstLiftedId(Arc::clone(&first_lifted))));
    own(&mut keeps_closed.profiles[enc])
        .filters
        .push(Box::new(RejectsPosition(4)));
    refold(&mut keeps_closed);

    first_lifted.store(0, Ordering::Relaxed);
    let (decision, placed) = later_open.decide_asked_in(
        &keeps_wide,
        &later_open.asked().0,
        &later_open.asked().1,
        &mut scratch,
    );
    assert!(decision.pick().is_some());
    assert_eq!(placed.encoders().first().map(|t| t.position), Some(3));
    assert_eq!(
        first_lifted.load(Ordering::Relaxed),
        later_open.encoders[3].id.0
    );

    first_lifted.store(0, Ordering::Relaxed);
    let decision = later_open.decide_in(&keeps_closed, &mut scratch);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    assert_eq!(
        first_lifted.load(Ordering::Relaxed),
        later_open.encoders[3].id.0
    );
}

#[cfg(any(feature = "wasm", feature = "controller"))]
#[test]
fn deferred_diagnosis_reuses_generation_lists_without_per_class_indexing() {
    use crate::{
        engine::{EncodeClasses, EncodeMember},
        store::EncodeOffer,
    };

    #[derive(Debug)]
    struct RowWisePass;

    impl framework::Filter for RowWisePass {
        fn name(&self) -> &'static str {
            "row-wise-pass"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn row_wise(&self) -> bool {
            true
        }
    }

    #[derive(Debug)]
    struct RowWiseRejectRange(u32, u32);

    impl framework::Filter for RowWiseRejectRange {
        fn name(&self) -> &'static str {
            "row-wise-reject-range"
        }

        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            c.position < self.0 || c.position > self.1
        }

        fn row_wise(&self) -> bool {
            true
        }
    }

    #[derive(Debug)]
    struct NonRowWisePass;

    impl framework::Filter for NonRowWisePass {
        fn name(&self) -> &'static str {
            "non-row-wise-pass"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
    }

    let derive = |tags: &[String]| -> (EncodeClasses, Vec<EncoderFacts>) {
        let offers: Vec<EncodeOffer> = tags
            .iter()
            .map(|tag| EncodeOffer {
                handoff: EncodeHandoff::Push,
                producer: true,
                connector: Some(tag.clone()),
                ..EncodeOffer::default()
            })
            .collect();
        let classes = EncodeClasses::derive(
            offers.iter().map(|o| EncodeMember::of("r", o)),
            std::iter::empty(),
        );
        let facts = classes.encoder_facts(&offers);
        (classes, facts)
    };

    let plugin = FailsFromScope::new(u32::MAX);
    let registry = plugin.registry();
    let mut scoped_spec = document();
    scoped_spec
        .profiles
        .get_mut("decode")
        .expect("decode")
        .filter
        .push("fails-closed".into());

    let mut scoped_row_wise = scoped_spec
        .validate_in(&registry, &[])
        .expect("valid scoped row-wise");
    let enc = encode_profile(&scoped_row_wise).expect("encode profile") as usize;
    own(&mut scoped_row_wise.profiles[enc])
        .filters
        .push(Box::new(RowWisePass));
    refold(&mut scoped_row_wise);

    let scoped_built_in = scoped_spec
        .validate_in(&registry, &[])
        .expect("valid scoped built-in");

    let mut scoped_non_row_wise = scoped_spec
        .validate_in(&registry, &[])
        .expect("valid scoped non-row-wise");
    let enc = encode_profile(&scoped_non_row_wise).expect("encode profile") as usize;
    own(&mut scoped_non_row_wise.profiles[enc])
        .filters
        .push(Box::new(NonRowWisePass));
    refold(&mut scoped_non_row_wise);

    let mut unscoped_row_wise = document().validate().expect("valid unscoped");
    let enc = encode_profile(&unscoped_row_wise).expect("encode profile") as usize;
    own(&mut unscoped_row_wise.profiles[enc])
        .filters
        .push(Box::new(RowWisePass));
    refold(&mut unscoped_row_wise);

    const OVER: u32 = 64;
    let make_same_class = || {
        let mut bed = Bed::new();
        bed.encoders = (0..=OVER)
            .map(|at| {
                let base = row(at, Role::Encode, 0, 0);
                if at == 0 {
                    base
                } else {
                    overloaded(base)
                }
            })
            .collect();
        bed.facts = (0..=OVER)
            .map(|at| pushing(if at == 0 { 1 } else { 2 }))
            .collect();
        bed.prefills = vec![row(0, Role::Prefill, 1, 0)];
        bed.prefill_classes = vec![1];
        bed.decodes = vec![row(0, Role::Decode, 1, 0)];
        bed
    };
    let same_class = make_same_class();

    let mut scratch = Scratch::new();
    let decision = same_class.decide_in(&scoped_row_wise, &mut scratch);
    assert_eq!(pair_of(&decision), (0, 0));
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 0);
    assert_eq!(
        enc_classes.deferred_setup_writes(),
        0,
        "successful placement with classes=None must perform 0 deferred setup writes"
    );

    let same_tags: Vec<String> = (0..=OVER)
        .map(|at| if at == 0 { "open" } else { "over" }.to_owned())
        .collect();
    let (same_derived, same_facts) = derive(&same_tags);
    let mut same_class_derived = make_same_class();
    same_class_derived.facts = same_facts;
    same_class_derived.classes = Some(same_derived);
    let decision = same_class_derived.decide_in(&scoped_row_wise, &mut scratch);
    assert_eq!(pair_of(&decision), (0, 0));
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 0);
    assert_eq!(
        enc_classes.deferred_setup_writes(),
        0,
        "successful placement with classes=Some must perform 0 deferred setup writes"
    );

    let mut distinct_classes = make_same_class();
    distinct_classes.facts = (0..=OVER).map(|at| pushing(at + 1)).collect();
    let decision = distinct_classes.decide_in(&scoped_row_wise, &mut scratch);
    assert_eq!(pair_of(&decision), (0, 0));
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 0);
    assert_eq!(enc_classes.deferred_setup_writes(), 0);

    let mut sparse = make_same_class();
    sparse.facts = (0..=OVER)
        .map(|at| pushing(if at == 0 { 1 } else { u32::MAX }))
        .collect();
    let decision = sparse.decide_in(&scoped_row_wise, &mut scratch);
    assert_eq!(pair_of(&decision), (0, 0));
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 0);
    assert_eq!(
        enc_classes.deferred_setup_writes(),
        0,
        "scoped row-wise sparse placement must perform 0 setup writes for unrelated sparse classes"
    );
    for (label, eng) in [
        ("scoped built-in", &scoped_built_in),
        ("scoped non-row-wise", &scoped_non_row_wise),
        ("unscoped row-wise", &unscoped_row_wise),
    ] {
        let mut fresh = Scratch::new();
        let decision = sparse.decide_in(eng, &mut fresh);
        assert_eq!(pair_of(&decision), (0, 0), "{label} sparse pick");
        let enc_classes = &fresh.encode.as_ref().expect("encode scratch").encoders;
        assert_eq!(enc_classes.deferred_visits(), 0);
        assert_eq!(
            enc_classes.deferred_setup_writes(),
            0,
            "{label} must perform 0 sparse chain setup writes"
        );
    }

    let mut sparse_open_last = make_same_class();
    sparse_open_last.encoders = (0..=OVER)
        .map(|at| {
            let base = row(at, Role::Encode, 0, 0);
            if at == OVER {
                base
            } else {
                overloaded(base)
            }
        })
        .collect();
    sparse_open_last.facts = (0..=OVER)
        .map(|at| pushing(if at == OVER { 1 } else { u32::MAX }))
        .collect();
    let decision = sparse_open_last.decide_in(&scoped_row_wise, &mut scratch);
    assert_eq!(pair_of(&decision), (0, 0));
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 0);
    assert_eq!(
        enc_classes.deferred_setup_writes(),
        0,
        "unreachable sparse encoders preceding the open encoder must perform 0 setup writes"
    );

    let mut sparse_three = make_same_class();
    sparse_three.facts = sparse.facts.clone();
    sparse_three.prefills = (0..3).map(|at| row(at, Role::Prefill, 1, 0)).collect();
    sparse_three.prefill_classes = vec![1, 1, 1];
    let decision = sparse_three.decide_in(&scoped_row_wise, &mut scratch);
    let (picked_prefill, picked_decode) = pair_of(&decision);
    assert!(picked_prefill < 3 && picked_decode == 0);
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 0);
    assert_eq!(
        enc_classes.deferred_setup_writes(),
        0,
        "no-derivation [1, 1, 1] sparse placement must perform 0 setup writes"
    );

    let mut open_last_no_classes = make_same_class();
    open_last_no_classes.encoders = sparse_open_last.encoders.clone();
    open_last_no_classes.facts = (0..=OVER)
        .map(|at| pushing(if at == OVER { 1 } else { 2 }))
        .collect();
    open_last_no_classes.prefills = (0..OVER).map(|at| row(at, Role::Prefill, 1, 0)).collect();
    open_last_no_classes.prefill_classes = vec![1; OVER as usize];
    let decision = open_last_no_classes.decide_in(&scoped_row_wise, &mut scratch);
    let (picked_prefill, picked_decode) = pair_of(&decision);
    assert!(picked_prefill < OVER && picked_decode == 0);
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 0);
    assert_eq!(
        enc_classes.deferred_setup_writes(),
        0,
        "no-derivation open_last with repeated class-1 prefills must perform 0 setup writes"
    );

    let mut open_last_same_no_classes = make_same_class();
    open_last_same_no_classes.encoders = sparse_open_last.encoders.clone();
    open_last_same_no_classes.facts = vec![pushing(1); (OVER + 1) as usize];
    open_last_same_no_classes.prefills = (0..OVER).map(|at| row(at, Role::Prefill, 1, 0)).collect();
    open_last_same_no_classes.prefill_classes = vec![1; OVER as usize];
    let decision = open_last_same_no_classes.decide_in(&scoped_row_wise, &mut scratch);
    let (picked_prefill, picked_decode) = pair_of(&decision);
    assert!(picked_prefill < OVER && picked_decode == 0);
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 0);
    assert_eq!(
        enc_classes.deferred_setup_writes(),
        0,
        "no-derivation open_last_same_class must perform 0 setup writes"
    );

    let derive_with_prefills = |enc_tags: &[String], prefill_tags: &[String]| {
        let enc_offers: Vec<EncodeOffer> = enc_tags
            .iter()
            .map(|tag| EncodeOffer {
                handoff: EncodeHandoff::Push,
                producer: true,
                connector: Some(tag.clone()),
                ..EncodeOffer::default()
            })
            .collect();
        let prefill_offers: Vec<EncodeOffer> = prefill_tags
            .iter()
            .map(|tag| EncodeOffer {
                handoff: EncodeHandoff::Push,
                consumer: true,
                connector: Some(tag.clone()),
                ..EncodeOffer::default()
            })
            .collect();
        let classes = EncodeClasses::derive(
            enc_offers.iter().map(|o| EncodeMember::of("r", o)),
            prefill_offers.iter().map(|o| EncodeMember::of("r", o)),
        );
        let facts = classes.encoder_facts(&enc_offers);
        let prefill_classes = classes.prefills().to_vec();
        (classes, facts, prefill_classes)
    };

    let open_last_enc_tags: Vec<String> = (0..=OVER)
        .map(|at| if at == OVER { "open" } else { "over" }.to_owned())
        .collect();
    let open_last_prefill_tags = vec!["open".to_owned(); OVER as usize];
    let (open_last_derived, open_last_facts, open_last_prefill_classes) =
        derive_with_prefills(&open_last_enc_tags, &open_last_prefill_tags);
    let mut open_last = make_same_class();
    open_last.encoders = sparse_open_last.encoders.clone();
    open_last.facts = open_last_facts;
    open_last.classes = Some(open_last_derived);
    open_last.prefills = (0..OVER).map(|at| row(at, Role::Prefill, 1, 0)).collect();
    open_last.prefill_classes = open_last_prefill_classes;
    let decision = open_last.decide_in(&scoped_row_wise, &mut scratch);
    let (picked_prefill, picked_decode) = pair_of(&decision);
    assert!(picked_prefill < OVER && picked_decode == 0);
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 0);
    assert_eq!(enc_classes.deferred_setup_writes(), 0);

    let same_enc_tags = vec!["open".to_owned(); (OVER + 1) as usize];
    let (same_open_derived, same_open_facts, same_open_prefill_classes) =
        derive_with_prefills(&same_enc_tags, &open_last_prefill_tags);
    let mut open_last_same_class = make_same_class();
    open_last_same_class.encoders = open_last.encoders.clone();
    open_last_same_class.facts = same_open_facts;
    open_last_same_class.classes = Some(same_open_derived);
    open_last_same_class.prefills = (0..OVER).map(|at| row(at, Role::Prefill, 1, 0)).collect();
    open_last_same_class.prefill_classes = same_open_prefill_classes;
    let decision = open_last_same_class.decide_in(&scoped_row_wise, &mut scratch);
    let (picked_prefill, picked_decode) = pair_of(&decision);
    assert!(picked_prefill < OVER && picked_decode == 0);
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 0);
    assert_eq!(enc_classes.deferred_setup_writes(), 0);

    let mut partial_open = make_same_class();
    partial_open.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    partial_open.prefill_classes = vec![1, 2];
    let decision = partial_open.decide_in(&scoped_row_wise, &mut scratch);
    assert_eq!(pair_of(&decision), (0, 0));
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 0);
    assert_eq!(enc_classes.deferred_setup_writes(), 0);

    let mut needs_widen = make_same_class();
    needs_widen.prefill_classes = vec![2];
    let mut needs_widen_derived = same_class_derived;
    needs_widen_derived.prefill_classes = vec![2];
    for (bed_label, bed) in [
        ("classes=None", &needs_widen),
        ("classes=Some", &needs_widen_derived),
    ] {
        for (label, eng) in [
            ("scoped row-wise", &scoped_row_wise),
            ("scoped built-in", &scoped_built_in),
            ("scoped non-row-wise", &scoped_non_row_wise),
            ("unscoped row-wise", &unscoped_row_wise),
        ] {
            let mut fresh = Scratch::new();
            let decision = bed.decide_in(eng, &mut fresh);
            assert_eq!(
                pair_of(&decision),
                (0, 0),
                "{label} ({bed_label}) still widens and picks"
            );
            let enc_classes = &fresh.encode.as_ref().expect("encode scratch").encoders;
            assert_eq!(enc_classes.deferred_visits(), 0);
            assert_eq!(
                enc_classes.deferred_setup_writes(),
                0,
                "{label} ({bed_label}) must perform 0 deferred setup writes"
            );
            assert_eq!(
                enc_classes.deferred_setup_probes(),
                0,
                "{label} ({bed_label}) must perform 0 deferred setup probes"
            );
        }
    }

    // Derived gapped placement beds pin the in-tree host path after an intervening open encoder
    // and after a late excluded class-A encoder behind N deferred class-B encoders.
    let gap_enc_tags: Vec<String> = ["a", "b", "a", "a"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let (gap_derived, gap_facts, gap_prefills) =
        derive_with_prefills(&gap_enc_tags, &["a".to_owned()]);
    let mut gapped_open = Bed::new();
    gapped_open.encoders = vec![
        overloaded(row(0, Role::Encode, 0, 0)),
        row(1, Role::Encode, 0, 0),
        overloaded(row(2, Role::Encode, 0, 0)),
        row(3, Role::Encode, 0, 0),
    ];
    gapped_open.facts = gap_facts;
    gapped_open.classes = Some(gap_derived);
    gapped_open.prefills = vec![row(0, Role::Prefill, 1, 0)];
    gapped_open.prefill_classes = gap_prefills;
    gapped_open.decodes = vec![row(0, Role::Decode, 1, 0)];
    let decision = gapped_open.decide_in(&scoped_row_wise, &mut scratch);
    assert_eq!(pair_of(&decision), (0, 0));
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 0);
    assert_eq!(enc_classes.deferred_setup_writes(), 0);
    assert_eq!(enc_classes.deferred_setup_probes(), 0);

    let mut late_tags: Vec<String> = (0..OVER).map(|_| "b".to_owned()).collect();
    late_tags.push("a".to_owned());
    late_tags.push("a".to_owned());
    let (late_derived, late_facts, late_prefills) =
        derive_with_prefills(&late_tags, &["a".to_owned()]);
    let mut late_bed = Bed::new();
    late_bed.encoders = (0..OVER + 2)
        .map(|at| {
            let base = row(at, Role::Encode, 0, 0);
            if at <= OVER {
                overloaded(base)
            } else {
                base
            }
        })
        .collect();
    late_bed.facts = late_facts;
    late_bed.classes = Some(late_derived);
    late_bed.prefills = vec![row(0, Role::Prefill, 1, 0)];
    late_bed.prefill_classes = late_prefills;
    late_bed.decodes = vec![row(0, Role::Decode, 1, 0)];
    let mut late_places: Vec<u32> = (0..OVER).collect();
    late_places.push(OVER + 1);
    let (late_req, late_pool) = late_bed.asked();
    let late_pools = PairPools::of(&late_bed.prefills, &late_bed.decodes);
    let late_encode = EncodePool {
        encoders: &late_bed.encoders,
        facts: &late_bed.facts,
        prefill_classes: &late_bed.prefill_classes,
        classes: late_bed.classes.as_ref(),
        ..EncodePool::default()
    };
    let late_items = EncodeItems {
        keys: &late_bed.keys,
        ..EncodeItems::default()
    };
    let late_cx = Constraints::default();
    let late_enc_cx = Constraints {
        places: Some(&late_places),
        ..Constraints::default()
    };
    let mut late_placed = EncodePlaced::new();
    let decision = scoped_row_wise.decide_encode_pair(
        &late_req,
        &late_pool,
        late_pools,
        late_encode,
        late_items,
        &late_cx,
        &late_cx,
        &late_enc_cx,
        &mut scratch,
        &mut late_placed,
    );
    assert_eq!(pair_of(&decision), (0, 0));
    let enc_classes = &scratch.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 0);
    assert_eq!(enc_classes.deferred_setup_writes(), 0);
    assert_eq!(
        enc_classes.deferred_setup_probes(),
        0,
        "late exclusion behind {OVER} deferred class-B encoders must perform 0 setup probes"
    );

    plugin.opens.store(0, Ordering::Relaxed);
    plugin.fail_from.store(1, Ordering::Relaxed);
    let single_tags: Vec<String> = (0..=OVER + 1).map(|at| format!("s{at}")).collect();
    let (single_derived, single_facts) = derive(&single_tags);
    let single_matched = single_facts.last().expect("matched").class;
    let mut blocked_single = Bed::new();
    blocked_single.encoders = (0..=OVER + 1)
        .map(|at| {
            let base = row(at, Role::Encode, 0, 0);
            if at == 0 {
                base
            } else {
                overloaded(base)
            }
        })
        .collect();
    blocked_single.facts = single_facts;
    blocked_single.classes = Some(single_derived);
    blocked_single.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    blocked_single.prefill_classes = vec![0, single_matched];
    blocked_single.decodes = vec![row(0, Role::Decode, 1, 0)];

    let mut fresh = Scratch::new();
    let decision = blocked_single.decide_in(&scoped_row_wise, &mut fresh);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    let enc_classes = &fresh.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_setup_writes(), 0);
    assert_eq!(
        enc_classes.deferred_visits(),
        1,
        "single-class diagnosis must probe only the 1 matched encoder, not {OVER} unrelated classes"
    );

    let mut multi_tags: Vec<String> = (0..=OVER).map(|at| format!("m{at}")).collect();
    multi_tags.extend(["a", "b", "a", "b"].into_iter().map(str::to_owned));
    let (multi_derived, multi_facts) = derive(&multi_tags);
    let class_a = multi_facts[(OVER + 1) as usize].class;
    let class_b = multi_facts[(OVER + 2) as usize].class;
    let mut blocked_multi = Bed::new();
    blocked_multi.encoders = (0..=OVER + 4)
        .map(|at| {
            let base = row(at, Role::Encode, 0, 0);
            if at == 0 {
                base
            } else {
                overloaded(base)
            }
        })
        .collect();
    blocked_multi.facts = multi_facts;
    blocked_multi.classes = Some(multi_derived);
    blocked_multi.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 0)];
    blocked_multi.prefill_classes = vec![class_b, class_a];
    blocked_multi.decodes = vec![row(0, Role::Decode, 1, 0)];

    let decision = blocked_multi.decide_in(&scoped_row_wise, &mut fresh);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    let enc_classes = &fresh.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_setup_writes(), 0);
    assert_eq!(
        enc_classes.deferred_visits(),
        1,
        "multi-class diagnosis stops on the first matched encoder without scanning {OVER} unrelated classes"
    );
    let warmed_classes_cap = enc_classes.over_classes_capacity();
    assert!(warmed_classes_cap >= blocked_multi.encoders.len() - 1);

    let decision = blocked_multi.decide_in(&scoped_row_wise, &mut fresh);
    assert_eq!(
        shed_of(&decision),
        (ShedReason::NoEndpoints, "fails-closed")
    );
    let enc_classes = &fresh.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(enc_classes.deferred_visits(), 1);
    assert_eq!(
        enc_classes.over_classes_capacity(),
        warmed_classes_cap,
        "warmed multi-class fail-closed diagnosis reuses over_classes without reallocating"
    );

    let mut rejecting = scoped_spec
        .validate_in(&registry, &[])
        .expect("valid rejecting row-wise");
    let enc = encode_profile(&rejecting).expect("encode profile") as usize;
    own(&mut rejecting.profiles[enc])
        .filters
        .push(Box::new(RowWiseRejectRange(OVER + 1, OVER + 4)));
    refold(&mut rejecting);
    let decision = blocked_multi.decide_in(&rejecting, &mut fresh);
    assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, NO_STAGE));
    let enc_classes = &fresh.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(
        enc_classes.deferred_visits(),
        4,
        "exhausting both matched classes visits only their 4 positions, never all 68 overloaded encoders"
    );

    const SPARSE_CLASSES: u32 = 32;
    let sparse_base = u32::MAX - SPARSE_CLASSES;
    let mut sparse_rejecting = scoped_spec
        .validate_in(&registry, &[])
        .expect("valid sparse rejecting row-wise");
    let enc = encode_profile(&sparse_rejecting).expect("encode profile") as usize;
    own(&mut sparse_rejecting.profiles[enc])
        .filters
        .push(Box::new(RowWiseRejectRange(1, 2 * SPARSE_CLASSES)));
    refold(&mut sparse_rejecting);
    let mut interleaved_sparse = Bed::new();
    interleaved_sparse.encoders = (0..=2 * SPARSE_CLASSES)
        .map(|at| {
            let base = row(at, Role::Encode, 0, 0);
            if at == 0 {
                base
            } else {
                overloaded(base)
            }
        })
        .collect();
    interleaved_sparse.facts = vec![pushing(1)];
    for _ in 0..2 {
        for i in 0..SPARSE_CLASSES {
            interleaved_sparse.facts.push(pushing(sparse_base + i));
        }
    }
    interleaved_sparse.prefills = (0..SPARSE_CLASSES)
        .map(|at| row(at, Role::Prefill, 1, 0))
        .collect();
    interleaved_sparse.prefill_classes = (0..SPARSE_CLASSES).map(|i| sparse_base + i).collect();
    interleaved_sparse.decodes = vec![row(0, Role::Decode, 1, 0)];
    let decision = interleaved_sparse.decide_in(&sparse_rejecting, &mut fresh);
    assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, NO_STAGE));
    let enc_classes = &fresh.encode.as_ref().expect("encode scratch").encoders;
    assert_eq!(
        enc_classes.deferred_visits(),
        (2 * SPARSE_CLASSES) as usize,
        "interleaved sparse fail-closed diagnosis must visit only 2*N entries, never N*(N+1)"
    );
}
