use super::{
    lent_rings::{addressed, encoders_of, encoding_by, reaches, TEXTS},
    *,
};

const ORDER: [u32; 4] = [2, 0, 3, 1];

/// One item on a lent ring. `None` means the encoder has no stated limit.
fn fleet(counts: [u32; 4], limits: [Option<u32>; 4], text: &'static str) -> Bed {
    let mut bed = Bed::new();
    bed.encoders = addressed(4);
    for (row, held) in bed.encoders.iter_mut().zip(counts) {
        row.in_flight = held;
    }
    bed.facts = vec![prepared(1); 4];
    bed.limits = limits.map(|limit| limit.unwrap_or(u32::MAX)).to_vec();
    bed.keys = vec![Identity::plain(text)];
    bed.ring = Some(Box::new(reaches(&ORDER)));
    bed
}

fn encoder_of(bed: &Bed, engine: &Engine) -> u32 {
    let [encoder] = encoders_of(bed, engine)[..] else {
        panic!("one encoder for one item");
    };
    encoder
}

const ALL: [usize; 4] = [0, 1, 2, 3];

/// Reference for the gateway's `bounded_load_cap` and `find_by_bounded_hash` on this ring.
fn classic(counts: [u32; 4], limits: [Option<u32>; 4], among: &[usize], place: u64) -> u32 {
    let n = among.len();
    let total: u64 = among.iter().map(|&at| u64::from(counts[at])).sum();
    let ceiling = if total < n as u64 {
        1
    } else {
        ((total + 1) * 5).div_ceil(n as u64 * 4)
    };
    let cap = |at: usize| limits[at].map_or(ceiling, |limit| ceiling.min(u64::from(limit)));
    let reached = (0..4).map(|step| ORDER[((place % 4) as usize + step) % 4] as usize);
    let mut walk = reached.filter(|at| among.contains(at));
    if let Some(at) = walk.find(|&at| u64::from(counts[at]) < cap(at)) {
        return at as u32;
    }
    let full = |at: usize| limits[at].is_some_and(|limit| counts[at] >= limit);
    let listed = (0..n).map(|step| among[((place % n as u64) as usize + step) % n]);
    let least = listed.min_by_key(|&at| (full(at), counts[at]));
    least.expect("an encoder") as u32
}

fn classic_spread(counts: [u32; 4], limits: [Option<u32>; 4], places: &[u64]) -> Vec<u32> {
    let is_light =
        |&at: &usize| counts[at] < 2 && limits[at].is_none_or(|limit| counts[at] < limit);
    let mut light: Vec<usize> = ALL.into_iter().filter(is_light).collect();
    match light.len() {
        0 => return vec![classic(counts, limits, &ALL, places[0])],
        1 => return vec![classic(counts, limits, &light, places[0])],
        _ => {}
    }
    let chunks = places.len().min(light.len());
    let (base, rest) = (places.len() / chunks, places.len() % chunks);
    let mut taken = Vec::new();
    for chunk in 0..chunks {
        let first = chunk * base + chunk.min(rest);
        let encoder = classic(counts, limits, &light, places[first]);
        light.retain(|&at| at as u32 != encoder);
        taken.push(encoder);
    }
    taken
}

#[test]
fn one_item_of_a_prepared_input_is_placed_under_the_load_bound() {
    let engine = encoding_by("consistent_hashing");
    let ring = reaches(&ORDER);
    let none = [None; 4];
    let fleets = [
        ([0, 0, 0, 0], none),
        ([0, 0, 1, 0], none),
        ([4, 3, 3, 3], none),
        ([5, 3, 3, 3], none),
        ([2, 2, 2, 2], [Some(2), None, None, None]),
        ([2, 1, 1, 2], [Some(2), Some(1), Some(1), Some(2)]),
        // With none under cap, the unlimited encoder wins despite having the highest load.
        ([9, 1, 1, 1], [None, Some(1), Some(1), Some(1)]),
        ([1, 1, 1, 1], [Some(1); 4]),
    ];
    let mut places = [false; 4];
    for (counts, limits) in fleets {
        for text in TEXTS {
            let place = ring.position(text);
            places[(place % 4) as usize] = true;
            let bed = fleet(counts, limits, text);
            assert_eq!(
                encoder_of(&bed, &engine),
                classic(counts, limits, &ALL, place),
                "{counts:?} under {limits:?}, the key at {}",
                place % 4
            );
        }
    }
    assert_eq!(places, [true; 4], "the texts stand at every place");
    let at_zero = TEXTS
        .into_iter()
        .find(|text| ORDER[(ring.position(text) % 4) as usize] == 0);
    let text = at_zero.expect("a text whose walk starts at encoder 0");
    let placed = |counts, limits| encoder_of(&fleet(counts, limits, text), &engine);
    assert_eq!(
        placed([4, 3, 3, 3], none),
        0,
        "four under a ceiling of five"
    );
    assert_eq!(placed([5, 3, 3, 3], none), 3, "five at a ceiling of five");
    let limited = [Some(2), None, None, None];
    assert_eq!(placed([2, 2, 2, 2], limited), 3, "two at a limit of two");
    assert_eq!(
        placed([2, 2, 2, 2], none),
        0,
        "two under a ceiling of three"
    );
}

#[test]
fn a_class_of_another_form_reads_no_bound() {
    let engine = encoding_by("consistent_hashing");
    let ring = reaches(&ORDER);
    let limits = [Some(1); 4];
    for text in TEXTS {
        let mut bed = fleet([5, 5, 5, 5], limits, text);
        bed.facts = vec![pushing(1); 4];
        let owner = ORDER[(ring.position(text) % 4) as usize];
        assert_eq!(encoder_of(&bed, &engine), owner, "{text}");
    }
}

#[test]
fn a_profile_that_places_by_no_text_reads_no_bound() {
    let counts = [1, 2, 2, 2];
    let limits = [Some(1), None, None, None];
    for text in TEXTS {
        let bed = fleet(counts, limits, text);
        assert_eq!(encoder_of(&bed, &engine()), 0, "{text}");
        let bounded = encoder_of(&bed, &encoding_by("consistent_hashing"));
        assert_ne!(bounded, 0, "{text}");
    }
}

#[test]
fn a_key_with_no_place_on_a_lent_ring_is_held_to_the_bound_too() {
    let engine = encoding_by("consistent_hashing");
    for key in 0..8 {
        let mut bed = fleet([1, 1, 0, 1], [None; 4], "unread");
        bed.ring = None;
        bed.keys = vec![Identity::hashed(key)];
        assert_eq!(encoder_of(&bed, &engine), 2, "the key {key}");
        let mut bed = fleet([1, 1, 1, 1], [Some(1); 4], "unread");
        bed.ring = None;
        bed.keys = vec![Identity::hashed(key)];
        assert_eq!(encoder_of(&bed, &engine), (key % 4) as u32, "the key {key}");
    }
}

#[test]
fn several_items_of_a_prepared_input_are_spread_as_the_gateway_spreads_them() {
    let engine = encoding_by("consistent_hashing");
    let ring = reaches(&ORDER);
    let none = [None; 4];
    let fleets = [
        ([0, 0, 0, 0], none),
        ([1, 0, 1, 0], none),
        ([1, 1, 1, 1], none),
        ([2, 0, 1, 5], none),
        ([1, 0, 0, 1], [Some(1), None, None, Some(2)]),
        ([2, 1, 2, 2], none),
        ([2, 2, 3, 2], none),
        ([2, 1, 1, 2], [Some(2), Some(1), Some(1), Some(2)]),
    ];
    let mut spreads = [0; 5];
    for (counts, limits) in fleets {
        for first in 0..TEXTS.len() {
            for items in 2..=5 {
                let texts = (0..items).map(|item| TEXTS[(first + item * 3) % TEXTS.len()]);
                let texts: Vec<&str> = texts.collect();
                let mut bed = fleet(counts, limits, texts[0]);
                bed.keys = texts.iter().copied().map(Identity::plain).collect();
                let places: Vec<u64> = texts.iter().map(|text| ring.position(text)).collect();
                let spread = classic_spread(counts, limits, &places);
                assert_eq!(
                    encoders_of(&bed, &engine),
                    spread,
                    "{counts:?} under {limits:?}, the items {texts:?}"
                );
                spreads[spread.len()] += 1;
            }
        }
    }
    assert!(
        spreads[1..].iter().all(|&answers| answers > 0),
        "{spreads:?}"
    );
}

#[test]
fn a_chunk_is_keyed_by_the_first_item_of_its_run() {
    let engine = encoding_by("consistent_hashing");
    let ring = reaches(&ORDER);
    for first in 0..TEXTS.len() {
        let texts: Vec<&str> = (0..7).map(|item| TEXTS[(first + item) % 8]).collect();
        let mut bed = fleet([0; 4], [None; 4], texts[0]);
        bed.keys = texts.iter().copied().map(Identity::plain).collect();
        let (decision, placed) = bed.decide_with(&engine);
        assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
        let runs: Vec<_> = placed.runs(texts.len()).collect();
        let cut: Vec<_> = runs.iter().map(|(_, run)| run.clone()).collect();
        assert_eq!(cut, [0..2, 2..4, 4..6, 6..7]);
        let mut left = ALL.to_vec();
        for (encoder, run) in runs {
            let place = ring.position(texts[run.start]);
            let keyed = classic([0; 4], [None; 4], &left, place);
            assert_eq!(encoder.position, keyed, "the run {run:?} of {texts:?}");
            left.retain(|&at| at as u32 != keyed);
        }
    }
}

#[test]
fn a_profile_that_places_by_no_text_spreads_over_the_light_encoders_too() {
    let engine = engine();
    let three = |counts, limits| {
        let mut bed = fleet(counts, limits, TEXTS[0]);
        bed.keys = TEXTS[..3]
            .iter()
            .map(|text| Identity::plain(text))
            .collect();
        encoders_of(&bed, &engine)
    };
    let at_its_limit = [None, None, Some(0), None];
    assert_eq!(three([1, 0, 0, 2], at_its_limit), [1, 0]);
    assert_eq!(three([2, 1, 0, 2], at_its_limit), [1]);
    assert_eq!(three([3, 2, 4, 5], [None; 4]), [1]);
}

#[test]
#[expect(clippy::single_range_in_vec_init, reason = "a list of the one run")]
fn a_chunk_that_is_turned_away_leaves_the_request_to_one_encoder() {
    for mut engine in [engine(), encoding_by("consistent_hashing")] {
        for profile in engine.profiles.iter_mut().map(own) {
            profile.filters.push(Box::new(RefusesTheKey));
        }
        refold(&mut engine);
        let mut bed = fleet([0; 4], [None; 4], "unread");
        bed.ring = None;
        bed.keys = vec![Identity::hashed(11), Identity::hashed(12)];
        let (decision, placed) = bed.decide_with(&engine);
        assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
        let runs: Vec<_> = placed.runs(2).map(|(_, run)| run).collect();
        assert_eq!(runs, [0..2], "one encoder takes both items");
        bed.keys.reverse();
        let (decision, placed) = bed.decide_with(&engine);
        assert_eq!(shed_of(&decision).1, "refuses-the-key");
        assert!(placed.encoders().is_empty(), "no key stays placed");
    }
}

#[test]
#[expect(clippy::single_range_in_vec_init, reason = "a list of the one run")]
fn an_answer_names_the_run_of_items_each_encoder_takes() {
    let runs_of = |placed: &EncodePlaced, items: usize| -> Vec<Range<usize>> {
        placed.runs(items).map(|(_, run)| run).collect()
    };
    let mut bed = Bed::new();
    bed.keys = (0..3).map(|item| Identity::hashed(100 + item)).collect();
    let (decision, placed) = bed.decide();
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(runs_of(&placed, 3), [0..1, 1..2, 2..3]);
    bed.one = Some(Identity::hashed(12));
    let (_, placed) = bed.decide();
    assert!(placed.one());
    assert_eq!(runs_of(&placed, 3), [0..3]);
    assert_eq!(runs_of(&placed, 0), [0..0]);
    let mut bed = fleet([0, 0, 2, 0], [None; 4], TEXTS[0]);
    bed.keys = TEXTS[..7]
        .iter()
        .map(|text| Identity::plain(text))
        .collect();
    let (decision, placed) = bed.decide();
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(runs_of(&placed, 7), [0..3, 3..5, 5..7]);
    assert_eq!(runs_of(&placed, 2), [0..1, 1..2, 2..2]);
    assert_eq!(runs_of(&placed, 0), [0..0, 0..0, 0..0]);
    let most = runs_of(&placed, usize::MAX);
    assert_eq!(most.last().map(|run| run.end), Some(usize::MAX));
    bed.encoders = bed.encoders.into_iter().map(unready).collect();
    let (decision, placed) = bed.decide();
    assert!(decision.pick().is_none(), "a shed, not {decision:?}");
    assert_eq!(placed.runs(7).count(), 0);
}

#[test]
fn retired_encoder_is_excluded_before_availability_overload_steering_and_load_bounds() {
    use crate::{
        document::spec::OverloadSpec, engine::decision::ShedReason, stages::Lifecycle as _,
        tracking::lease::Membership,
    };

    let engine = encoding_by("consistent_hashing");
    let mut bed = Bed::new();
    bed.encoders = addressed(2);
    bed.encoders[0].in_flight = 0;
    bed.encoders[1].in_flight = 4;
    bed.facts = vec![prepared(1); 2];
    bed.keys = vec![Identity::plain(TEXTS[0])];
    bed.ring = Some(Box::new(reaches(&[0, 1])));
    engine.on_membership(&Membership::Removed(bed.encoders[0].id));
    assert_eq!(
        encoders_of(&bed, &engine),
        [1],
        "idle retired encoder must not starve live encoder under load bound"
    );

    let mut over_bed = Bed::new();
    over_bed.encoders = addressed(2);
    over_bed.encoders[1].health.overloaded = true;
    over_bed.facts = vec![prepared(1); 2];
    over_bed.keys = vec![Identity::plain(TEXTS[0])];
    let (over_decision, over_placed) = over_bed.decide_with(&engine);
    let over_pick = over_decision
        .pick()
        .expect("overload steering keeps live encoder");
    assert_eq!(over_pick.trace.lifted, LiftedVeto::Overload);
    let chosen: Vec<u32> = over_placed.encoders().iter().map(|t| t.position).collect();
    assert_eq!(chosen, [1]);

    let mut shed_doc =
        PolicySpec::epd_presets("consistent_hashing", "power_of_two", "power_of_two")
            .expect("the presets");
    shed_doc.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    let shed_engine = shed_doc.validate().expect("shed epd validates");
    let mut sat_bed = Bed::new();
    sat_bed.encoders = addressed(2);
    sat_bed.encoders[0].health.overloaded = true;
    sat_bed.encoders[1] = unready(sat_bed.encoders[1]);
    sat_bed.facts = vec![prepared(1); 2];
    sat_bed.keys = vec![Identity::plain(TEXTS[0])];
    shed_engine.on_membership(&Membership::Removed(sat_bed.encoders[0].id));
    let (sat_decision, _) = sat_bed.decide_with(&shed_engine);
    let Decision::Shed(sat_shed) = sat_decision else {
        panic!("retired overloaded + unhealthy live must shed, got {sat_decision:?}");
    };
    assert_eq!(
        sat_shed.reason,
        ShedReason::NoEndpoints,
        "retired overloaded encoder must not report Saturated"
    );
}

#[test]
fn retired_encoder_does_not_count_toward_class_membership_or_held_places() {
    use crate::{
        engine::decision::ShedReason, stages::Lifecycle as _, tracking::lease::Membership,
    };

    let engine = encoding_by("consistent_hashing");
    let mut bed = Bed::new();
    bed.encoders = addressed(2);
    bed.facts = vec![prepared(1), prepared(2)];
    bed.prefill_classes = vec![1];
    bed.keys = vec![Identity::plain(TEXTS[0])];
    engine.on_membership(&Membership::Removed(bed.encoders[0].id));

    let (decision, _) = bed.decide_with(&engine);
    let Decision::Shed(shed) = decision else {
        panic!("retired class-A encoder with live class-B encoder must shed, got {decision:?}");
    };
    assert_eq!(shed.reason, ShedReason::NoEndpoints);
    assert_eq!(
        shed.emptied_by, "ec-compatible",
        "retired class-A encoder must not suppress ec-compatible"
    );
    assert_eq!(
        shed.side, None,
        "ec-compatible gap must stay side-less so named prefill does not report target-worker"
    );

    let engine_held = encoding_by("consistent_hashing");
    let mut held_bed = Bed::new();
    held_bed.encoders = addressed(2);
    held_bed.facts = vec![prepared(1), prepared(1)];
    held_bed.prefill_classes = vec![1];
    held_bed.keys = vec![Identity::plain(TEXTS[0])];
    engine_held.on_membership(&Membership::Removed(held_bed.encoders[0].id));

    let (facts, pool) = held_bed.asked();
    let pools = held_bed.pools();
    let encode = EncodePool {
        encoders: &held_bed.encoders,
        facts: &held_bed.facts,
        prefill_classes: &held_bed.prefill_classes,
        affinity: &[],
        signal_cells: None,
        demands: &[],
        limit: None,
        places: None,
    };
    let items = EncodeItems {
        keys: &held_bed.keys,
        one: None,
        references: false,
        decode_images: false,
        ring: None,
    };
    let cx = Constraints::default();
    let places = [0u32];
    let encode_cx = Constraints {
        places: Some(&places),
        ..Constraints::default()
    };
    let mut scratch = Scratch::new();
    let mut placed = EncodePlaced::new();
    let held_decision = engine_held.decide_encode_pair(
        &facts,
        &pool,
        pools,
        encode,
        items,
        &cx,
        &cx,
        &encode_cx,
        &mut scratch,
        &mut placed,
    );
    let Decision::Shed(held_shed) = held_decision else {
        panic!("held places naming only a retired encoder must shed, got {held_decision:?}");
    };
    assert_eq!(
        held_shed.emptied_by, "places",
        "retired encoder at held place must be excluded from held-places check"
    );
    assert_eq!(scratch.shed_over, Some(ShedOver::Encoders));
}

#[test]
fn retired_decoder_and_encoder_in_matching_class_shed_decode_partnered_not_ec_compatible() {
    use crate::{
        engine::{decision::ShedReason, framework::PairSide},
        stages::Lifecycle as _,
        tracking::lease::Membership,
    };

    let engine = PolicySpec::epd_presets(
        "consistent_hashing",
        "consistent_hashing",
        "consistent_hashing",
    )
    .expect("epd consistent_hashing presets")
    .validate()
    .expect("epd engine validates");

    let mut bed = Bed::new();
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 0)];
    bed.facts = vec![prepared(1), prepared(2)];
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 2, 0)];
    bed.prefill_classes = vec![1, 2];
    bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 3, 0)];
    bed.keys = vec![Identity::plain(TEXTS[0])];

    engine.on_membership(&Membership::Removed(bed.encoders[0].id));
    engine.on_membership(&Membership::Removed(bed.decodes[0].id));

    let (decision, _) = bed.decide_with(&engine);
    let Decision::Shed(shed) = decision else {
        panic!("missing live PD partner must shed, got {decision:?}");
    };
    assert_eq!(shed.reason, ShedReason::NoEndpoints);
    assert_eq!(
        shed.emptied_by, "partnered",
        "retired class-1 decoder must not fabricate an ec-compatible gap"
    );
    assert_eq!(
        shed.side,
        Some(PairSide::Decode),
        "missing live PD partner must attribute to decode side"
    );

    let prefill_engine = PolicySpec::epd_presets(
        "consistent_hashing",
        "consistent_hashing",
        "consistent_hashing",
    )
    .expect("epd consistent_hashing presets")
    .validate()
    .expect("epd engine validates");
    prefill_engine.on_membership(&Membership::Removed(bed.encoders[0].id));
    prefill_engine.on_membership(&Membership::Removed(bed.prefills[0].id));
    let (prefill_decision, _) = bed.decide_with(&prefill_engine);
    let Decision::Shed(prefill_shed) = prefill_decision else {
        panic!("missing live PD partner with retired prefill must shed, got {prefill_decision:?}");
    };
    assert_eq!(prefill_shed.reason, ShedReason::NoEndpoints);
    assert_eq!(
        prefill_shed.emptied_by, "partnered",
        "retired class-1 prefill must not fabricate an ec-compatible gap"
    );
    assert_eq!(prefill_shed.side, Some(PairSide::Decode));
}

#[test]
fn epd_carries_preflight_fence_snapshot_into_pair_selection_across_readmission() {
    use std::sync::atomic::AtomicBool;

    use crate::{
        document::Needs,
        engine::{
            decision::Decision,
            framework::{Binding, Filter, Plan, Profile, WeightedScorer},
        },
        policies::consistent_hashing::ConsistentHash,
        stages::{
            filters::Healthy, pickers::Best, scorers::LeastRequests, Lifecycle as _, RetiredFence,
        },
        tracking::lease::Membership,
    };

    #[derive(Debug)]
    struct AdmitOnce {
        fence: Arc<RetiredFence>,
        id: WorkerId,
        fired: Arc<AtomicBool>,
    }

    impl Filter for AdmitOnce {
        fn name(&self) -> &'static str {
            "admit-once"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            if !self.fired.swap(true, Ordering::AcqRel) {
                self.fence.admit(self.id);
            }
            true
        }
    }

    let fence = Arc::new(RetiredFence::default());
    let fired = Arc::new(AtomicBool::new(false));
    let prefill = row(0, Role::Prefill, 1, 0);
    let mut non_vision = row(0, Role::Decode, 1, 0);
    non_vision.vision = false;
    let mut vision = row(1, Role::Decode, 1, 5);
    vision.vision = true;

    let encode_profile = Profile {
        name: "encode".into(),
        filters: vec![
            Box::new(Healthy),
            Box::new(AdmitOnce {
                fence: Arc::clone(&fence),
                id: prefill.id,
                fired: Arc::clone(&fired),
            }),
        ],
        scorers: vec![WeightedScorer {
            scorer: Box::new(ConsistentHash::new(None).with_fence(Arc::clone(&fence))),
            weight: 1.0,
        }],
        picker: Box::new(Best),
    };
    let prefill_profile = Profile {
        name: "prefill".into(),
        filters: vec![Box::new(Healthy)],
        scorers: vec![WeightedScorer {
            scorer: Box::new(ConsistentHash::new(None).with_fence(Arc::clone(&fence))),
            weight: 1.0,
        }],
        picker: Box::new(Best),
    };
    let decode_profile = Profile {
        name: "decode".into(),
        filters: vec![Box::new(Healthy)],
        scorers: vec![
            WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 10.0,
            },
            WeightedScorer {
                scorer: Box::new(ConsistentHash::new(None).with_fence(Arc::clone(&fence))),
                weight: 1.0,
            },
        ],
        picker: Box::new(Best),
    };
    let engine = Engine::new(
        vec![encode_profile, prefill_profile, decode_profile],
        vec![Binding {
            model: "*".into(),
            plan: Plan::Epd { encode: 0 },
            profile: 1,
            decode_profile: Some(2),
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }],
        1,
        Needs::default(),
    );

    engine.on_membership(&Membership::Removed(prefill.id));

    let encoders = [row(0, Role::Encode, 0, 0)];
    let enc_facts = [EncoderFacts {
        references: true,
        ..prepared(1)
    }];
    let prefill_classes = [1u32];
    let prefills = [prefill];
    let decodes = [non_vision, vision];
    let keys = [Identity::plain(TEXTS[0])];
    let facts = RequestFacts {
        model: "m",
        seed: 7,
        media: MediaCounts {
            images: 1,
            ..MediaCounts::default()
        },
        ..RequestFacts::default()
    };
    let encode = EncodePool {
        encoders: &encoders,
        facts: &enc_facts,
        prefill_classes: &prefill_classes,
        affinity: &[],
        signal_cells: None,
        demands: &[],
        limit: None,
        places: None,
    };
    let items = EncodeItems {
        keys: &keys,
        one: None,
        references: true,
        decode_images: false,
        ring: None,
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let mut placed = EncodePlaced::new();
    let decision = engine.decide_encode_pair(
        &facts,
        &PoolFacts::default(),
        PairPools::of(&prefills, &decodes),
        encode,
        items,
        &cx,
        &cx,
        &cx,
        &mut scratch,
        &mut placed,
    );
    assert!(
        fired.load(Ordering::Acquire),
        "mid-decision readmission fired"
    );
    assert!(
        matches!(decision, Decision::Shed(_)),
        "EPD must carry preflight snapshot into pair selection and never pick non-vision decode: {decision:?}"
    );
}

#[test]
fn epd_compatibility_pass_avoids_per_candidate_fence_probes_with_places_index() {
    use rustc_hash::FxHashSet;

    use crate::{
        stages::{
            retired_workers::{tests::take_probes, PoolPlaces},
            Lifecycle as _,
        },
        tracking::lease::Membership,
    };

    let engine = PolicySpec::epd_presets(
        "consistent_hashing",
        "consistent_hashing",
        "consistent_hashing",
    )
    .expect("epd presets")
    .validate()
    .expect("validates");
    let n = 32u32;
    let encoders: Vec<Candidate> = (0..n).map(|i| row(i, Role::Encode, 0, 0)).collect();
    let enc_facts: Vec<EncoderFacts> = (0..n)
        .map(|_| EncoderFacts {
            references: true,
            ..prepared(1)
        })
        .collect();
    let prefills: Vec<Candidate> = (0..n).map(|i| row(i, Role::Prefill, 1, 0)).collect();
    let prefill_classes: Vec<u32> = vec![1; n as usize];
    let mut decodes: Vec<Candidate> = (0..n).map(|i| row(i, Role::Decode, 1, 0)).collect();
    for d in decodes.iter_mut().step_by(2) {
        d.vision = false;
    }
    let encode_places = PoolPlaces::of_candidates(&encoders);
    let prefill_places = PoolPlaces::of_candidates(&prefills);
    let decode_places = PoolPlaces::of_candidates(&decodes);
    engine.register_pool(&encode_places);
    engine.register_pool(&prefill_places);
    engine.register_pool(&decode_places);

    let keys = [Identity::plain(TEXTS[0])];
    let facts = RequestFacts {
        model: "m",
        seed: 7,
        media: MediaCounts {
            images: 1,
            ..MediaCounts::default()
        },
        ..RequestFacts::default()
    };
    let mut pools = PairPools::of(&prefills, &decodes);
    pools.prefill_places = Some(&prefill_places);
    pools.decode_places = Some(&decode_places);
    let encode = EncodePool {
        encoders: &encoders,
        facts: &enc_facts,
        prefill_classes: &prefill_classes,
        affinity: &[],
        signal_cells: None,
        demands: &[],
        limit: None,
        places: Some(&encode_places),
    };
    let items = EncodeItems {
        keys: &keys,
        one: None,
        references: true,
        decode_images: false,
        ring: None,
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let mut placed = EncodePlaced::new();

    // Warm the rings before an unrelated worker is retired, matching steady-state traffic.
    assert!(engine
        .decide_encode_pair(
            &facts,
            &PoolFacts::default(),
            pools,
            encode,
            items,
            &cx,
            &cx,
            &cx,
            &mut scratch,
            &mut placed,
        )
        .pick()
        .is_some());
    engine.on_membership(&Membership::Removed(WorkerId(999_999)));

    let _ = take_probes();
    let decision = engine.decide_encode_pair(
        &facts,
        &PoolFacts::default(),
        pools,
        encode,
        items,
        &cx,
        &cx,
        &cx,
        &mut scratch,
        &mut placed,
    );
    let probes = take_probes();
    assert!(decision.pick().is_some(), "disjoint EPD pick must succeed");
    assert_eq!(
        probes, 0,
        "unrelated retirement must not cause O(P+D) fence probes in EPD compatibility pass"
    );

    // 32 unrelated retirements against 32 indexed rows must also avoid RetiredRows::Scan probes.
    for i in 1..32u64 {
        engine.on_membership(&Membership::Removed(WorkerId(999_000 + i)));
    }
    let _ = take_probes();
    let decision = engine.decide_encode_pair(
        &facts,
        &PoolFacts::default(),
        pools,
        encode,
        items,
        &cx,
        &cx,
        &cx,
        &mut scratch,
        &mut placed,
    );
    let probes_32 = take_probes();
    assert!(
        decision.pick().is_some(),
        "disjoint EPD pick with 32 unrelated retirements must succeed"
    );
    assert_eq!(
        probes_32, 0,
        "32 unrelated retirements against 32 indexed rows must not fall back to O(P+D) fence probes"
    );

    // A single retired decoder in a stale indexed slice also resolves without per-candidate probes.
    let engine_hit = PolicySpec::epd_presets(
        "consistent_hashing",
        "consistent_hashing",
        "consistent_hashing",
    )
    .expect("epd presets")
    .validate()
    .expect("validates");
    engine_hit.register_pool(&encode_places);
    engine_hit.register_pool(&prefill_places);
    engine_hit.register_pool(&decode_places);
    assert!(engine_hit
        .decide_encode_pair(
            &facts,
            &PoolFacts::default(),
            pools,
            encode,
            items,
            &cx,
            &cx,
            &cx,
            &mut scratch,
            &mut placed,
        )
        .pick()
        .is_some());
    let retired_decode = decodes[1].id;
    engine_hit.on_membership(&Membership::Removed(retired_decode));
    let _ = take_probes();
    let decision = engine_hit.decide_encode_pair(
        &facts,
        &PoolFacts::default(),
        pools,
        encode,
        items,
        &cx,
        &cx,
        &cx,
        &mut scratch,
        &mut placed,
    );
    let hit_probes = take_probes();
    let pick = decision.pick().expect("remaining vision decoders pick");
    assert_eq!(
        hit_probes, 0,
        "single in-pool decoder retirement must not probe fence per candidate on indexed EPD"
    );
    assert!(
        pick.targets
            .iter()
            .filter_map(|t| Some(t.pair?.decode_id))
            .all(|id| id != retired_decode),
        "retired decoder must be excluded from pick"
    );

    // 12 in-pool decoder retirements (> INDEX_CAP) use the precomputed bitmask with zero probes.
    let retired_many: FxHashSet<WorkerId> = decodes[..12].iter().map(|r| r.id).collect();
    for &id in &retired_many {
        engine_hit.on_membership(&Membership::Removed(id));
    }
    let _ = take_probes();
    let decision = engine_hit.decide_encode_pair(
        &facts,
        &PoolFacts::default(),
        pools,
        encode,
        items,
        &cx,
        &cx,
        &cx,
        &mut scratch,
        &mut placed,
    );
    let many_probes = take_probes();
    let pick = decision.pick().expect("remaining vision decoders pick");
    assert_eq!(
        many_probes, 0,
        "12 in-pool decoder retirements must resolve via precomputed bitmask without map probes"
    );
    assert!(
        pick.targets
            .iter()
            .filter_map(|t| Some(t.pair?.decode_id))
            .all(|id| !retired_many.contains(&id)),
        "all 12 retired decoders must be excluded from pick"
    );
}

#[test]
fn epd_encoder_preflight_captures_one_valid_mask_without_per_encoder_time_reads() {
    use std::time::{Duration, Instant};

    use rustc_hash::FxHashSet;

    use crate::stages::retired_workers::{
        tests::{take_mask_loads, take_probes, take_time_reads, take_window_builds},
        PoolPlaces, RETIRED_WORKER_TTL,
    };

    let Some(past_t0) = Instant::now().checked_sub(RETIRED_WORKER_TTL + Duration::from_millis(500))
    else {
        return;
    };
    let past_t1 = past_t0 + (RETIRED_WORKER_TTL - Duration::from_millis(500));

    let engine = PolicySpec::epd_presets(
        "consistent_hashing",
        "consistent_hashing",
        "consistent_hashing",
    )
    .expect("epd presets")
    .validate()
    .expect("validates");
    let n = 32u32;
    let encoders: Vec<Candidate> = (0..n).map(|i| row(i, Role::Encode, 0, 0)).collect();
    let enc_facts: Vec<EncoderFacts> = (0..n)
        .map(|_| EncoderFacts {
            references: true,
            ..prepared(1)
        })
        .collect();
    let prefills: Vec<Candidate> = (0..n).map(|i| row(i, Role::Prefill, 1, 0)).collect();
    let prefill_classes: Vec<u32> = vec![1; n as usize];
    let decodes: Vec<Candidate> = (0..n).map(|i| row(i, Role::Decode, 1, 0)).collect();
    let encode_places = PoolPlaces::of_candidates(&encoders);
    let prefill_places = PoolPlaces::of_candidates(&prefills);
    let decode_places = PoolPlaces::of_candidates(&decodes);
    engine.register_pool(&encode_places);
    engine.register_pool(&prefill_places);
    engine.register_pool(&decode_places);

    let keys = [Identity::plain(TEXTS[0])];
    let mut pools = PairPools::of(&prefills, &decodes);
    pools.prefill_places = Some(&prefill_places);
    pools.decode_places = Some(&decode_places);
    let encode = EncodePool {
        encoders: &encoders,
        facts: &enc_facts,
        prefill_classes: &prefill_classes,
        affinity: &[],
        signal_cells: None,
        demands: &[],
        limit: None,
        places: Some(&encode_places),
    };
    let items = EncodeItems {
        keys: &keys,
        one: None,
        references: true,
        decode_images: false,
        ring: None,
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let mut placed = EncodePlaced::new();
    let warmup = RequestFacts {
        model: "m",
        seed: 0,
        media: MediaCounts {
            images: 1,
            ..MediaCounts::default()
        },
        ..RequestFacts::default()
    };
    assert!(engine
        .decide_encode_pair(
            &warmup,
            &PoolFacts::default(),
            pools,
            encode,
            items,
            &cx,
            &cx,
            &cx,
            &mut scratch,
            &mut placed,
        )
        .pick()
        .is_some());

    let fence = engine
        .profiles()
        .iter()
        .flat_map(|p| p.scorers.iter())
        .find_map(|w| w.scorer.retirement_fence())
        .expect("fence");
    fence.edit(true, |w| {
        for r in &encoders[..16] {
            w.retire(r.id, past_t0);
        }
        for r in &encoders[16..32] {
            w.retire(r.id, past_t1);
        }
    });
    let expired_ids: FxHashSet<WorkerId> = encoders[..16].iter().map(|r| r.id).collect();

    // Even before upkeep publishes expiry, preflight captures one mask for all 32 encoders
    // without rebuilding on the request path.
    let pre_sweep_facts = RequestFacts {
        model: "m",
        seed: 99,
        media: MediaCounts {
            images: 1,
            ..MediaCounts::default()
        },
        ..RequestFacts::default()
    };
    let _ = (
        take_probes(),
        take_window_builds(),
        take_time_reads(),
        take_mask_loads(),
    );
    let decision = engine.decide_encode_pair(
        &pre_sweep_facts,
        &PoolFacts::default(),
        pools,
        encode,
        items,
        &cx,
        &cx,
        &cx,
        &mut scratch,
        &mut placed,
    );
    assert!(decision.pick().is_some());
    assert_eq!(take_window_builds(), 0);
    assert_eq!(take_mask_loads(), 1);
    assert_eq!(take_time_reads(), 32);

    // Publish expiry independently outside placement (16 expired in by_time; 16..32 are newest).
    let _ = (take_window_builds(), take_time_reads());
    engine.sweep_retired(Instant::now());
    assert_eq!(take_window_builds(), 1);
    assert_eq!(take_time_reads(), 16);

    for seed in 1..=4u64 {
        let facts = RequestFacts {
            model: "m",
            seed,
            media: MediaCounts {
                images: 1,
                ..MediaCounts::default()
            },
            ..RequestFacts::default()
        };
        let _ = (
            take_probes(),
            take_window_builds(),
            take_time_reads(),
            take_mask_loads(),
        );
        let decision = engine.decide_encode_pair(
            &facts,
            &PoolFacts::default(),
            pools,
            encode,
            items,
            &cx,
            &cx,
            &cx,
            &mut scratch,
            &mut placed,
        );
        assert!(decision.pick().is_some(), "EPD pick must succeed");
        assert!(
            !placed.encoders.is_empty()
                && placed.encoders.iter().all(|t| expired_ids.contains(&t.id)),
            "EPD must pick expired encoders and exclude live retired encoders"
        );
        assert_eq!(take_probes(), 0);
        assert_eq!(take_window_builds(), 0);
        assert_eq!(
            take_mask_loads(),
            1,
            "EPD encoder preflight must capture one mask per decision, not reload per encoder"
        );
        assert_eq!(
            take_time_reads(),
            0,
            "EPD encoder preflight must not repeatedly read retirement timestamps"
        );
    }
}
