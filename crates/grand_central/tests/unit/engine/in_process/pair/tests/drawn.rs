use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use super::*;

const UNMASKED: [[&[u32]; 2]; 2] = [[&[], &[]], [&[], &[]]];

fn presets(prefill: &str, decode: &str) -> AppliedSpec {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("the pair presets");
    document.generation = 3;
    AppliedSpec::validate(&document).expect("a valid document")
}

fn drawn_in(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    rows: [usize; 2],
    rests: bool,
    cx: &Constraints<'_>,
) -> bool {
    if rests {
        engine
            .pair_drawn_for::<true>(facts, pool, rows, cx)
            .is_some()
    } else {
        engine
            .pair_drawn_for::<false>(facts, pool, rows, cx)
            .is_some()
    }
}

fn second_word_of(
    engine: &Engine,
    rows: [usize; 2],
    (facts, cx): (&RequestFacts<'_>, &Constraints<'_>),
    classes: &PartnerClasses,
) -> [bool; 2] {
    [false, true].map(|rests| engine.pairs_drawn_over(rests, rows, facts, cx, classes))
}

fn second_word(engine: &Engine, rows: [usize; 2]) -> [bool; 2] {
    let plain = (&facts(), &Constraints::default());
    second_word_of(engine, rows, plain, &every(rows[0], rows[1] as u32))
}

fn two_classes() -> PartnerClasses {
    let partners = [[0, 2, 4, 6], [1, 3, 5, 7]];
    PartnerClasses::number(8, (0..8).map(|at| &partners[at % 2][..]))
}

fn drawing(prefills: usize, decodes: usize) -> Host {
    let spec = presets("power_of_two", "power_of_two");
    Host::under((spec, Arc::default()), prefills, decodes)
}

#[derive(Debug, Default)]
struct Counted {
    places: AtomicU32,
    rooms: AtomicU32,
    refused: Option<usize>,
    full: Option<usize>,
    first: [AtomicU32; 2],
}

impl Counted {
    fn asked(&self) -> (u32, u32) {
        (
            self.places.load(Ordering::Relaxed),
            self.rooms.load(Ordering::Relaxed),
        )
    }

    fn first_asked(&self) -> (usize, usize) {
        let [prefill, decode] = &self.first;
        let place = |first: &AtomicU32| first.load(Ordering::Relaxed) as usize - 1;
        (place(prefill), place(decode))
    }
}

fn named_first(host: &Host, seed: u64) -> (usize, usize) {
    let counted = Counted::default();
    assert!(host.decide(&counted, seed, None).pick().is_some());
    counted.first_asked()
}

#[derive(Debug)]
struct Turning(Vec<Arc<dyn Worker>>);

impl PairAdmission for Turning {
    fn has_capacity(&self, _: usize) -> bool {
        for worker in &self.0 {
            worker.set_status(WorkerStatus::NotReady);
        }
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

impl PairAdmission for Counted {
    fn has_capacity(&self, prefill: usize) -> bool {
        if self.places.fetch_add(1, Ordering::Relaxed) == 0 {
            self.first[0].store(prefill as u32 + 1, Ordering::Relaxed);
        }
        self.refused != Some(prefill)
    }

    fn has_room(&self, decode: usize) -> bool {
        if self.rooms.fetch_add(1, Ordering::Relaxed) == 0 {
            self.first[1].store(decode as u32 + 1, Ordering::Relaxed);
        }
        self.full != Some(decode)
    }
}

#[derive(Debug)]
struct Refusing {
    prefills: &'static [usize],
    decodes: &'static [usize],
}

impl PairAdmission for Refusing {
    fn has_capacity(&self, prefill: usize) -> bool {
        !self.prefills.contains(&prefill)
    }

    fn has_room(&self, decode: usize) -> bool {
        !self.decodes.contains(&decode)
    }
}

const WINDOW_MICROS: u64 = 100_000;

fn stamped_at(host: &Host, start: Instant, micros: u64) {
    *host.stamped.lock() = Some(start + Duration::from_micros(micros));
}

fn written_by(host: &Host, admission: &dyn PairAdmission, seed: u64) -> (u32, Decision) {
    use crate::engine::records::RECORDS_WRITTEN;

    RECORDS_WRITTEN.with(|written| written.set(0));
    let decision = host.decide(admission, seed, None);
    (RECORDS_WRITTEN.with(Cell::get), decision)
}

// These three hold only for lists of 8 and 8, where a whole pass over fresh rows writes 16.
fn over_its_rows(preset: &str) -> u32 {
    if preset == "power_of_two" {
        16
    } else {
        0
    }
}

fn by_its_draws(written: u32) -> bool {
    (1..16).contains(&written)
}

fn behind_a_refused_draw(written: u32) -> bool {
    written > 16
}

fn traced_by(mut decision: Decision, seed: u64) -> Decision {
    match &mut decision {
        Decision::Pick(pick) => pick.trace.seed = seed,
        Decision::Shed(shed) => shed.trace.seed = seed,
        Decision::Queue(queue) => queue.trace.seed = seed,
    }
    decision
}

#[test]
fn a_place_is_asked_once_a_decision_and_its_answer_is_kept() {
    let counted = Counted {
        refused: Some(2),
        full: Some(1),
        ..Counted::default()
    };
    let mut read = GatesRead::default();
    assert!(!read.asked());
    let capacity = |read: &mut GatesRead, at: u32| {
        let asks = || counted.has_capacity(at as usize);
        GatesRead::once(&mut read.prefills, at, asks)
    };
    assert!(capacity(&mut read, 0));
    assert!(!read.refused(), "no place asked was refused yet");
    assert!(!capacity(&mut read, 2), "the prefill at place 2 refuses");
    let again = capacity(&mut read, 0) && !capacity(&mut read, 2);
    assert!(again, "each from the answer kept");
    assert_eq!(counted.asked(), (2, 0));
    assert!(read.asked() && read.refused());
    let row = |at: u32| Candidate {
        position: at,
        ..Candidate::default()
    };
    let mut prefills: Vec<Candidate> = (0..4).map(row).collect();
    let mut decodes: Vec<Candidate> = (0..3).map(row).collect();
    read.stamp(&mut prefills, &mut decodes, &every(4, 3), &counted);
    assert_eq!(counted.asked(), (4, 3), "two prefills stood asked");
    let has_capacity: Vec<bool> = prefills.iter().map(|row| row.has_capacity).collect();
    let has_room: Vec<bool> = decodes.iter().map(|row| row.has_room).collect();
    assert_eq!(has_capacity, [true, true, false, true]);
    assert_eq!(has_room, [true, false, true]);
}

#[test]
fn every_row_pairs_under_one_class_a_side_alone() {
    let all = every(8, 8);
    assert!(all.one_pair_over(8, 8));
    assert!(!all.one_pair_over(9, 8));
    assert!(!all.one_pair_over(8, 9));
    let narrowed = PartnerClasses::number(2, [&[0, 1][..], &[0][..]]);
    assert!(!narrowed.one_pair_over(2, 2));
}

#[test]
fn a_pair_whose_binding_names_a_canary_is_asked_by_no_draw() {
    for (preset, drawn) in [("power_of_two", [true, false]), ("random", [false, true])] {
        let document = PolicySpec::pair_presets(preset, preset);
        let mut document = document.expect("the pair presets");
        document.generation = 3;
        let plain = AppliedSpec::validate(&document).expect("a valid document");
        assert!(plain.engine().pairs_drawn(), "{preset}");
        assert_eq!(second_word(plain.engine(), [8, 8]), drawn, "{preset}");
        let mut sides = std::collections::BTreeMap::new();
        for side in ["prefill", "decode"] {
            let twin = document.profiles[side].clone();
            document.profiles.insert(format!("{side}-next"), twin);
            sides.insert(side, format!("{side}-next"));
        }
        let canary = serde_json::json!({ "profile": sides, "percent": 5 });
        document.bindings[0].canary = serde_json::from_value(canary).ok();
        assert!(document.bindings[0].canary.is_some());
        let says = StageRegistry::builtin().following_first_decisions();
        let canaried = AppliedSpec::validate_in(&document, &says, &[]);
        let canaried = canaried.expect("a valid document");
        assert!(!canaried.engine().pairs_drawn(), "{preset}");
        let word = second_word(canaried.engine(), [8, 8]);
        assert_eq!(word, [false; 2], "{preset}");
    }
}

#[test]
fn a_binding_says_at_one_byte_whether_its_pair_draws() {
    use crate::document::spec::Assignment;

    let spec = presets("power_of_two", "power_of_two");
    let engine = spec.engine();
    let (unsaid, plain) = (pool(&[]), Constraints::default());
    assert!(engine.pairs_drawn());
    assert_eq!(second_word(engine, [8, 8]), [true, false]);
    assert_eq!(second_word(engine, [7, 8]), [false, false]);
    assert_eq!(second_word(engine, [8, 7]), [false, false]);
    let column = [AffinityFacts::default()];
    let carried = RequestFacts {
        affinity: &column,
        ..facts()
    };
    let named = RequestFacts {
        named: Some(crate::engine::AffinityRows::default()),
        ..facts()
    };
    let numbered = Constraints {
        target_worker: Some(1),
        ..Constraints::default()
    };
    let all = every(8, 8);
    for (what, stated, cx) in [
        ("a session key", keyed(), &plain),
        ("a column of its own", carried, &plain),
        ("named rows", named, &plain),
        ("a number beside no places", facts(), &numbered),
    ] {
        let word = second_word_of(engine, [8, 8], (&stated, cx), &all);
        assert_eq!(word, [false, false], "{what}");
        let drawn = drawn_in(engine, &stated, &unsaid, [8, 8], false, cx);
        assert!(!drawn, "{what}: the question's own no");
    }
    let apart = two_classes();
    assert!(!apart.one_pair_over(8, 8));
    let word = second_word_of(engine, [8, 8], (&facts(), &plain), &apart);
    assert_eq!(word, [false, false], "two partner classes a side");
    let word = second_word_of(engine, [9, 8], (&facts(), &plain), &all);
    assert_eq!(word, [false, false], "a list longer than its classes");
    let asked = |facts: &RequestFacts<'_>, rows, rests| {
        drawn_in(engine, facts, &unsaid, rows, rests, &plain)
    };
    assert!(asked(&facts(), [8, 8], false));
    assert!(!asked(&facts(), [8, 8], true), "its records never rest");
    assert!(!asked(&facts(), [7, 8], false));
    assert!(!asked(&facts(), [8, 7], false));
    let side = "power_of_two";
    let three = PolicySpec::epd_presets("consistent_hashing", side, side).expect("the presets");
    let three = AppliedSpec::validate(&three).expect("a valid document");
    assert!(three.engine().pairs_drawn());
    assert_eq!(second_word(three.engine(), [8, 8]), [true, false]);
    for (rows, drawn) in [([8, 8], true), ([7, 8], false), ([8, 7], false)] {
        let yes = drawn_in(three.engine(), &facts(), &unsaid, rows, false, &plain);
        assert_eq!(yes, drawn, "three sides over {rows:?}");
    }
    assert!(!asked(&keyed(), [8, 8], false));
    for (prefill, decode) in [("random", "random"), ("passthrough", "random")] {
        let spec = presets(prefill, decode);
        let engine = spec.engine();
        assert!(engine.pairs_drawn(), "{prefill} and {decode}");
        assert_eq!(
            second_word(engine, [8, 8]),
            [false, true],
            "{prefill} and {decode}"
        );
        assert_eq!(second_word(engine, [7, 8]), [false, false]);
        assert_eq!(second_word(engine, [8, 7]), [false, false]);
        let request = (&facts(), &Constraints::default());
        let word = second_word_of(engine, [8, 8], request, &two_classes());
        assert_eq!(word, [false, false], "{prefill} and {decode}: two classes");
        for (rows, rests, asked) in [
            ([8, 8], true, true),
            ([8, 8], false, false),
            ([7, 8], true, false),
            ([8, 7], true, false),
        ] {
            let drawn = drawn_in(engine, &facts(), &unsaid, rows, rests, &plain);
            assert_eq!(
                drawn, asked,
                "{prefill} and {decode} over {rows:?}, records at rest: {rests}"
            );
        }
    }
    let spec = presets("random", "power_of_two");
    assert!(!spec.engine().pairs_drawn());
    assert_eq!(second_word(spec.engine(), [64, 64]), [false, false]);
    for (rows, rests) in [([8, 8], true), ([8, 16], false), ([16, 16], false)] {
        let drawn = drawn_in(spec.engine(), &facts(), &unsaid, rows, rests, &plain);
        assert!(!drawn, "random and a pick of two over {rows:?}");
    }
    let mut scored = PolicySpec::pair_presets("random", "random").expect("the pair presets");
    for profile in scored.profiles.values_mut() {
        profile.score = vec!["least-load".into()];
    }
    let spec = AppliedSpec::validate(&scored).expect("a valid document");
    assert!(!spec.engine().pairs_drawn(), "random beside a scorer");
    for rests in [false, true] {
        let drawn = drawn_in(spec.engine(), &facts(), &unsaid, [64, 64], rests, &plain);
        assert!(!drawn, "random beside a scorer");
    }
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    let stock = manual.rule(0).cloned().expect("its rule");
    for (assignment, kinds) in [
        (Assignment::MinLoad, [false, false]),
        (Assignment::Random, [false, true]),
    ] {
        let mut ruled = PolicySpec::pair_presets("random", "random").expect("the pair presets");
        ruled.view.headers.clone_from(&manual.view.headers);
        let mut rule = stock.clone();
        (rule.assignment, rule.inflight_cap) = (assignment, u16::MAX);
        ruled.set_rule(0, Some(rule));
        let spec = AppliedSpec::validate(&ruled).expect("a valid document");
        let engine = spec.engine();
        assert_eq!(engine.pairs_drawn(), kinds[1], "{assignment:?}");
        assert_eq!(second_word(engine, [8, 8]), kinds, "{assignment:?}");
        let asked =
            [false, true].map(|rests| drawn_in(engine, &facts(), &unsaid, [8, 8], rests, &plain));
        assert_eq!(asked, kinds, "{assignment:?}");
    }
    for (prefill, decode) in [
        ("round_robin", "round_robin"),
        ("power_of_two", "round_robin"),
        ("round_robin", "power_of_two"),
        ("random", "round_robin"),
    ] {
        let spec = presets(prefill, decode);
        assert!(!spec.engine().pairs_drawn(), "{prefill} and {decode}");
        for rests in [false, true] {
            let drawn = drawn_in(spec.engine(), &facts(), &unsaid, [64, 64], rests, &plain);
            assert!(!drawn, "{prefill} and {decode}");
        }
    }
}

#[test]
fn each_binding_is_asked_by_its_draws_in_its_own_kind_of_decision() {
    use super::binding_rest::beside;

    let (unsaid, plain) = (pool(&[]), Constraints::default());
    let other = RequestFacts {
        model: "model-b",
        ..facts()
    };
    for mine in ["random", "passthrough"] {
        let mut document = beside(mine, "power_of_two");
        document.generation = 3;
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        let engine = spec.engine();
        assert!(engine.pairs_drawn(), "{mine}");
        assert_eq!(second_word(engine, [16, 16]), [true, true], "{mine}");
        let asked = |facts: &RequestFacts<'_>, rows, rests| {
            drawn_in(engine, facts, &unsaid, rows, rests, &plain)
        };
        let whole = [16, 16];
        let mine_asked = [asked(&facts(), whole, true), asked(&facts(), whole, false)];
        let other_asked = [asked(&other, whole, true), asked(&other, whole, false)];
        assert_eq!(mine_asked, [true, false], "{mine}: at rest alone");
        assert_eq!(other_asked, [false, true], "a pick of two: read whole");
        assert!(asked(&facts(), [8, 8], true), "{mine}");
        assert!(!asked(&facts(), [7, 8], true), "{mine}");
        assert!(asked(&other, [8, 8], false), "a pick of two");
        assert!(!asked(&other, [8, 7], false), "a pick of two");
    }
}

#[test]
fn a_pair_is_decided_by_its_draws_under_its_own_binding_s_word() {
    use super::binding_rest::beside;

    for mine in ["random", "passthrough"] {
        let pair = PolicySpec::pair_presets(mine, mine).expect("the pair presets");
        let alone = both_ways_writing(&host_of(pair, 8, 8), 8, 8, 5);
        let three = PolicySpec::epd_presets("consistent_hashing", mine, mine);
        let documents = [
            ("a pick of two", beside(mine, "power_of_two")),
            ("a scoring binding", beside(mine, "least_load")),
            ("an encode side that scores", three.expect("the presets")),
        ];
        for (what, document) in documents {
            let host = host_of(document, 8, 8);
            host.prefills[1].increment_load();
            host.decodes[2].increment_load();
            let beside_it = both_ways_writing(&host, 8, 8, 5);
            assert_eq!(alone, beside_it, "{mine} beside {what}");
        }
        let host = host_of(beside("power_of_two", mine), 16, 16);
        both_ways(&host, 16, 16);
    }
}

fn both_ways(host: &Host, prefills: usize, decodes: usize) -> Vec<(usize, usize)> {
    both_ways_writing(host, prefills, decodes, 4)
}

fn both_ways_writing(
    host: &Host,
    prefills: usize,
    decodes: usize,
    records: u32,
) -> Vec<(usize, usize)> {
    use crate::engine::records::RECORDS_WRITTEN;

    let every_prefill: Vec<u32> = (0..prefills as u32).collect();
    let mut picks = Vec::new();
    for seed in 0..256 {
        let counted = Counted::default();
        RECORDS_WRITTEN.with(|written| written.set(0));
        let drawn = host.decide_vetoed(
            &counted,
            (seed, None),
            Constraints::default(),
            [None, None],
            UNMASKED,
        );
        assert_eq!(
            RECORDS_WRITTEN.with(Cell::get),
            records,
            "seed {seed}: the pair is decided by its draws"
        );
        let (places, rooms) = counted.asked();
        assert_eq!(
            places + rooms,
            records,
            "seed {seed}: the draw asks the place of each row it writes"
        );
        let counted = Counted::default();
        let whole = host.decide_vetoed(
            &counted,
            (seed, None),
            Constraints::default(),
            [Some(&every_prefill), None],
            UNMASKED,
        );
        assert_eq!(
            counted.asked(),
            (prefills as u32, decodes as u32),
            "the whole pass asks each place once"
        );
        assert!(drawn.pick().is_some(), "seed {seed}: {drawn:?}");
        assert_eq!(
            format!("{drawn:?}"),
            format!("{whole:?}"),
            "seed {seed} over {prefills} and {decodes}"
        );
        picks.push(host.picked(&drawn));
    }
    picks
}

#[test]
fn a_pick_of_two_pair_is_decided_by_its_draws_as_the_whole_pass_decides_it() {
    for (prefills, decodes) in [(8_usize, 8_usize), (16, 9), (16, 16), (64, 64)] {
        let level = both_ways(&drawing(prefills, decodes), prefills, decodes);
        let host = drawing(prefills, decodes);
        for (at, worker) in host.prefills.iter().chain(host.decodes.iter()).enumerate() {
            for _ in 0..at % 3 {
                worker.increment_load();
            }
        }
        let loaded = both_ways(&host, prefills, decodes);
        assert_ne!(
            level, loaded,
            "the loads move a pick over {prefills} and {decodes}"
        );
    }
}

#[test]
fn a_pick_of_two_pair_beside_another_profile_is_decided_by_its_draws_from_eight_rows() {
    use super::binding_rest::beside;

    let side = "power_of_two";
    let loaded = |host: Host| {
        for (at, worker) in host.prefills.iter().chain(host.decodes.iter()).enumerate() {
            for _ in 0..at % 3 {
                worker.increment_load();
            }
        }
        host
    };
    for (prefills, decodes) in [(8_usize, 8_usize), (15, 9), (16, 16)] {
        let alone = both_ways(&loaded(drawing(prefills, decodes)), prefills, decodes);
        let three = PolicySpec::epd_presets("consistent_hashing", side, side);
        let documents = [
            (
                "an encode side under a hash ring",
                three.expect("the presets"),
            ),
            ("a binding under `random`", beside(side, "random")),
            ("a binding that scores", beside(side, "least_load")),
        ];
        for (what, document) in documents {
            let host = loaded(host_of(document, prefills, decodes));
            let beside_it = both_ways(&host, prefills, decodes);
            assert_eq!(alone, beside_it, "{what} over {prefills} and {decodes}");
        }
    }
}

#[test]
fn a_pair_whose_draw_is_its_pass_is_decided_by_its_draws_as_the_whole_pass_decides_it() {
    for (prefill, decode) in [
        ("random", "random"),
        ("passthrough", "passthrough"),
        ("random", "passthrough"),
        ("passthrough", "random"),
    ] {
        for (prefills, decodes) in [(8_usize, 8_usize), (16, 9), (64, 64)] {
            let spec = presets(prefill, decode);
            let host = Host::under((spec, Arc::default()), prefills, decodes);
            let level = both_ways_writing(&host, prefills, decodes, 5);
            for (at, worker) in host.prefills.iter().chain(host.decodes.iter()).enumerate() {
                for _ in 0..at % 3 {
                    worker.increment_load();
                }
            }
            let loaded = both_ways_writing(&host, prefills, decodes, 5);
            assert_eq!(
                level, loaded,
                "{prefill} and {decode}: no count moves a pick"
            );
            if prefill == "random" {
                let places: BTreeSet<usize> = level.iter().map(|pair| pair.0).collect();
                assert!(places.len() > 4, "the seeds' prefills spread: {places:?}");
            }
        }
    }
}

#[test]
fn a_pair_whose_draw_is_its_pass_is_decided_whole_where_its_records_do_not_rest() {
    use crate::engine::records::RECORDS_WRITTEN;

    let every_prefill: Vec<u32> = (0..8).collect();
    for (prefill, decode) in [("random", "random"), ("passthrough", "passthrough")] {
        let host = Host::under((presets(prefill, decode), Arc::default()), 8, 8);
        host.decodes[1].set_status(WorkerStatus::Draining);
        for seed in 0..256 {
            RECORDS_WRITTEN.with(|written| written.set(0));
            let decision = host.decide_vetoed(
                &Counted::default(),
                (seed, None),
                Constraints::default(),
                [None, None],
                UNMASKED,
            );
            assert_eq!(
                RECORDS_WRITTEN.with(Cell::get),
                16,
                "{prefill} and {decode}, seed {seed}: every record once"
            );
            assert_ne!(host.picked(&decision).1, 1, "seed {seed}: {decision:?}");
            let whole = host.decide_vetoed(
                &Counted::default(),
                (seed, None),
                Constraints::default(),
                [Some(&every_prefill), None],
                UNMASKED,
            );
            assert_eq!(format!("{decision:?}"), format!("{whole:?}"), "seed {seed}");
        }
    }
}

#[test]
fn a_worker_that_turns_not_ready_inside_the_admission_takes_no_part_of_a_drawn_pair() {
    turns_inside_the_admission(false);
}

#[test]
fn a_worker_that_turns_not_ready_inside_the_admission_takes_no_part_of_a_pair_with_summaries() {
    turns_inside_the_admission(true);
}

fn turns_inside_the_admission(summed: bool) {
    use crate::engine::records::RECORDS_WRITTEN;

    for (preset, drawn) in [("random", 5), ("passthrough", 5), ("power_of_two", 4)] {
        let mut host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        if !summed {
            host.lists =
                [&host.prefills, &host.decodes].map(|list| PublishedList::new(Arc::clone(list)));
        }
        assert!(host
            .lists
            .iter()
            .all(|list| list.summary().is_some() == summed));
        let expected = if summed { drawn } else { 16 };
        let turned = host.prefills[..7].iter().chain(&host.decodes[..7]);
        let turning = Turning(turned.cloned().collect());
        for seed in 0..32 {
            for worker in &turning.0 {
                worker.set_status(WorkerStatus::Ready);
            }
            RECORDS_WRITTEN.with(|written| written.set(0));
            assert!(host.decide(&OPEN, seed, None).pick().is_some());
            assert_eq!(
                RECORDS_WRITTEN.with(Cell::get),
                expected,
                "{preset}, first, summed={summed}"
            );
            RECORDS_WRITTEN.with(|written| written.set(0));
            assert!(host.decide(&OPEN, seed, None).pick().is_some());
            let written = RECORDS_WRITTEN.with(Cell::get);
            assert_eq!(written, expected, "{preset}, summed={summed}");
            let decision = host.decide(&turning, seed, None);
            assert_eq!(host.picked(&decision), (7, 7), "{preset}, seed {seed}");
        }
    }
}

#[test]
fn a_pair_at_rest_with_a_refused_place_is_its_draws_where_they_name_no_record_of_it() {
    use crate::engine::records::RECORDS_WRITTEN;

    let every_prefill: Vec<u32> = (0..8).collect();
    for preset in ["random", "passthrough"] {
        let host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        let (start, mut windows) = (Instant::now(), 0..);
        let decided = |admission: &dyn PairAdmission, seed: u64, places: Option<&[u32]>| {
            let cx = Constraints::default();
            host.decide_vetoed(admission, (seed, None), cx, [places, None], UNMASKED)
        };
        let refusals = [
            (Some(3), None),
            (Some(0), None),
            (None, Some(7)),
            (None, Some(2)),
        ];
        let (mut drawn, mut whole) = (0, 0);
        for (refused, full) in refusals {
            let gates = || Counted {
                refused,
                full,
                ..Counted::default()
            };
            for seed in 0..64 {
                let case = format!("{preset}, seed {seed}, {refused:?} and {full:?}");
                let window: u64 = windows.next().expect("a window");
                stamped_at(&host, start, window * WINDOW_MICROS);
                assert!(host.decide(&OPEN, seed, None).pick().is_some());
                let asked = gates();
                RECORDS_WRITTEN.with(|written| written.set(0));
                let decision = decided(&asked, seed, None);
                let written = RECORDS_WRITTEN.with(Cell::get);
                assert!(decision.pick().is_some(), "{case}: {decision:?}");
                let (prefill, decode) = host.picked(&decision);
                assert_ne!(Some(prefill), refused, "{case}: {decision:?}");
                assert_ne!(Some(decode), full, "{case}: {decision:?}");
                if asked.asked() == (1, 4) {
                    drawn += 1;
                    assert_eq!(written, 5, "{case}: the draws' records");
                    let open = decided(&OPEN, seed, None);
                    assert_eq!(format!("{decision:?}"), format!("{open:?}"), "{case}");
                } else {
                    whole += 1;
                    assert_eq!(asked.asked(), (8, 8), "{case}: a place is asked once");
                    assert!(behind_a_refused_draw(written), "{case}: {written}");
                    let again = gates();
                    // The whole pass behind a refused draw decides under the seed masked
                    // ([`REFUSED_DRAW_STREAM`]), and its trace keeps the request's seed.
                    let apart = seed ^ REFUSED_DRAW_STREAM;
                    let from_its_start = decided(&again, apart, Some(&every_prefill[..]));
                    assert_eq!(again.asked(), (8, 8), "{case}: each place");
                    assert_eq!(decision.trace().seed, seed, "{case}: {decision:?}");
                    let decided_whole = format!("{:?}", traced_by(from_its_start, seed));
                    assert_eq!(format!("{decision:?}"), decided_whole, "{case}");
                }
            }
        }
        assert!(
            drawn > 0 && whole > 0,
            "{preset}: {drawn} drawn, {whole} whole"
        );
    }
}

#[test]
fn a_pair_with_a_refused_place_spreads_its_picks_level_over_the_places_admitted() {
    const SEEDS: u64 = 7_000;
    const REFUSED: usize = 3;
    const FULL: usize = 6;
    for preset in ["random", "power_of_two"] {
        let host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        let start = Instant::now();
        stamped_at(&host, start, 0);
        assert!(host.decide(&OPEN, 0, None).pick().is_some());
        let (mut prefills, mut decodes) = ([0_u32; 8], [0_u32; 8]);
        let (mut drawn, mut whole) = (0, 0);
        for seed in 0..SEEDS {
            stamped_at(&host, start, (seed + 1) * WINDOW_MICROS);
            let asked = Counted {
                refused: Some(REFUSED),
                full: Some(FULL),
                ..Counted::default()
            };
            let decision = host.decide(&asked, seed, None);
            assert!(decision.pick().is_some(), "{preset}, seed {seed}");
            let (prefill, decode) = host.picked(&decision);
            prefills[prefill] += 1;
            decodes[decode] += 1;
            if asked.asked() == (8, 8) {
                whole += 1;
            } else {
                drawn += 1;
            }
        }
        assert!(
            drawn > 1_000 && whole > 1_000,
            "{preset}: {drawn} drawn, {whole} whole"
        );
        for (side, picks, none) in [("prefill", prefills, REFUSED), ("decode", decodes, FULL)] {
            for (place, &picked) in picks.iter().enumerate() {
                let case = format!("{preset}: {side} {place} picked {picked} of {SEEDS}");
                if place == none {
                    assert_eq!(picked, 0, "{case}");
                } else {
                    assert!((850..=1150).contains(&picked), "{case}");
                }
            }
        }
    }
}

#[test]
fn a_pair_with_four_places_of_eight_refused_spreads_its_picks_level_over_the_other_four() {
    const SEEDS: u64 = 8_000;
    const ODD: &[usize] = &[1, 3, 5, 7];
    for preset in ["random", "power_of_two"] {
        for side in 0..2 {
            let host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
            let start = Instant::now();
            stamped_at(&host, start, 0);
            assert!(host.decide(&OPEN, 0, None).pick().is_some());
            let refusing = Refusing {
                prefills: if side == 0 { ODD } else { &[] },
                decodes: if side == 0 { &[] } else { ODD },
            };
            let (mut picks, mut whole) = ([[0_u32; 8]; 2], 0_u64);
            for seed in 0..SEEDS {
                stamped_at(&host, start, (seed + 1) * WINDOW_MICROS);
                let (written, decision) = written_by(&host, &refusing, seed);
                assert!(decision.pick().is_some(), "{preset}, seed {seed}");
                whole += u64::from(behind_a_refused_draw(written));
                let (prefill, decode) = host.picked(&decision);
                picks[0][prefill] += 1;
                picks[1][decode] += 1;
            }
            let roads = format!("{preset}, side {side}: {whole} of {SEEDS} whole");
            assert!((SEEDS / 4..SEEDS).contains(&whole), "{roads}");
            for (place, &picked) in picks[side].iter().enumerate() {
                let case = format!("{preset}, side {side}: place {place} picked {picked}");
                if place % 2 == 1 {
                    assert_eq!(picked, 0, "{case}");
                } else {
                    assert!((1_800..=2_200).contains(&picked), "{case}");
                }
            }
            for (place, &picked) in picks[1 - side].iter().enumerate() {
                let case = format!("{preset}, side {side}: open place {place} picked {picked}");
                assert!((850..=1_150).contains(&picked), "{case}");
            }
        }
    }
}

#[test]
fn a_pair_decided_whole_behind_a_refused_draw_keeps_the_request_s_seed_in_its_trace() {
    const EVEN: &[usize] = &[0, 2, 4, 6];
    const EVERY: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7];
    for preset in ["random", "passthrough", "power_of_two"] {
        let host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        let (start, mut windows) = (Instant::now(), 1..);
        stamped_at(&host, start, 0);
        assert!(host.decide(&OPEN, 0, None).pick().is_some());
        let mut a_window_on = || {
            let window: u64 = windows.next().expect("a window");
            stamped_at(&host, start, window * WINDOW_MICROS);
        };
        let refusing = Refusing {
            prefills: EVEN,
            decodes: EVEN,
        };
        let mut whole = 0;
        for seed in 0..64 {
            let case = format!("{preset}, seed {seed}");
            a_window_on();
            let (written, decision) = written_by(&host, &refusing, seed);
            assert!(decision.pick().is_some(), "{case}: {decision:?}");
            assert_eq!(decision.trace().seed, seed, "{case}: {decision:?}");
            if !behind_a_refused_draw(written) {
                continue;
            }
            whole += 1;
            a_window_on();
            let (again, replayed) = written_by(&host, &refusing, decision.trace().seed);
            assert!(behind_a_refused_draw(again), "{case}: {again} records");
            assert_eq!(format!("{decision:?}"), format!("{replayed:?}"), "{case}");
        }
        assert!(whole > 0, "{preset}: no draw named a refused place");
        let full = Refusing {
            prefills: EVERY,
            decodes: &[],
        };
        a_window_on();
        let (written, shed) = written_by(&host, &full, 5);
        assert!(shed.pick().is_none(), "{preset}: {shed:?}");
        assert!(
            behind_a_refused_draw(written),
            "{preset}: {written} records"
        );
        assert_eq!(shed.trace().seed, 5, "{preset}: {shed:?}");
    }
}

fn drawing_by(picks: [&'static str; 2], prefills: usize, decodes: usize) -> Host {
    let mut document =
        PolicySpec::pair_presets("power_of_two", "power_of_two").expect("the pair presets");
    document.generation = 3;
    for (side, pick) in ["prefill", "decode"].into_iter().zip(picks) {
        let profile = document.profiles.get_mut(side).expect("the side's profile");
        profile.pick = pick.into();
    }
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let (unsaid, plain) = (pool(&[]), Constraints::default());
    let rows = [prefills, decodes];
    let draws = drawn_in(spec.engine(), &facts(), &unsaid, rows, false, &plain);
    assert!(draws, "{picks:?} over {prefills} and {decodes}");
    Host::under((spec, Arc::default()), prefills, decodes)
}

#[test]
fn a_count_first_side_of_a_pair_is_decided_by_its_draw_as_the_whole_pass_decides_it() {
    const PLAIN: &str = "power-of-two";
    const COUNT_FIRST: &str = "power-of-two-count-first";
    for picks in [
        [COUNT_FIRST, COUNT_FIRST],
        [COUNT_FIRST, PLAIN],
        [PLAIN, COUNT_FIRST],
    ] {
        for (prefills, decodes) in [(8_usize, 8_usize), (16, 9), (64, 64)] {
            let level = both_ways(&drawing_by(picks, prefills, decodes), prefills, decodes);
            let host = drawing_by(picks, prefills, decodes);
            for (at, worker) in host.prefills.iter().chain(host.decodes.iter()).enumerate() {
                for _ in 0..at % 3 {
                    worker.increment_load();
                }
            }
            let loaded = both_ways(&host, prefills, decodes);
            assert_ne!(
                level, loaded,
                "the counts move a pick of {picks:?} over {prefills} and {decodes}"
            );
        }
    }
}

fn drawing_by_requests(prefills: usize, decodes: usize) -> Host {
    let mut document =
        PolicySpec::pair_presets("power_of_two", "power_of_two").expect("the pair presets");
    document.generation = 3;
    for side in ["prefill", "decode"] {
        let profile = document.profiles.get_mut(side).expect("the side's profile");
        profile.score = vec!["least-requests".into()];
    }
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let (unsaid, plain) = (pool(&[]), Constraints::default());
    let rows = [prefills, decodes];
    let draws = drawn_in(spec.engine(), &facts(), &unsaid, rows, false, &plain);
    assert!(draws, "over {prefills} and {decodes}");
    Host::under((spec, Arc::default()), prefills, decodes)
}

#[test]
fn a_pair_that_picks_of_two_by_requests_is_decided_by_its_draws_as_the_whole_pass_decides_it() {
    for (prefills, decodes) in [(8_usize, 8_usize), (16, 16), (64, 64)] {
        let level = both_ways(&drawing_by_requests(prefills, decodes), prefills, decodes);
        let host = drawing_by_requests(prefills, decodes);
        for (at, worker) in host.prefills.iter().chain(host.decodes.iter()).enumerate() {
            for _ in 0..at % 3 {
                worker.increment_load();
            }
        }
        let loaded = both_ways(&host, prefills, decodes);
        assert_ne!(
            level, loaded,
            "the counts move a pick over {prefills} and {decodes}"
        );
    }
}

fn drawing_by_sessions(prefills: usize, decodes: usize) -> Host {
    let mut document =
        PolicySpec::pair_presets("power_of_two", "power_of_two").expect("the pair presets");
    document.generation = 3;
    for side in ["prefill", "decode"] {
        let profile = document.profiles.get_mut(side).expect("the side's profile");
        profile.score = vec!["fewest-sessions".into()];
    }
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let (unsaid, plain) = (pool(&[]), Constraints::default());
    let rows = [prefills, decodes];
    let draws = drawn_in(spec.engine(), &facts(), &unsaid, rows, false, &plain);
    assert!(draws, "over {prefills} and {decodes}");
    Host::under((spec, Arc::default()), prefills, decodes)
}

#[test]
fn a_pair_that_picks_of_two_by_sessions_is_decided_by_its_draws_as_the_whole_pass_decides_it() {
    for (prefills, decodes) in [(8_usize, 8_usize), (16, 16), (64, 64)] {
        let level = both_ways(&drawing_by_sessions(prefills, decodes), prefills, decodes);
        let host = drawing_by_sessions(prefills, decodes);
        for (at, worker) in host.prefills.iter().chain(host.decodes.iter()).enumerate() {
            for key in 0..at % 3 {
                worker.increment_routing_key_load(&format!("talk-{at}-{key}"));
            }
        }
        let keyed = both_ways(&host, prefills, decodes);
        assert_ne!(
            level, keyed,
            "the keys move a pick over {prefills} and {decodes}"
        );
    }
}

fn reported(host: &Host) -> Arc<LoadSnapshot> {
    let report = |side: &str, at| {
        let url = format!("grpc://{side}-{at}:9000");
        (url, one_rank_load(0, 0.1, 1_000.0))
    };
    let prefills = (0..host.prefills.len()).map(|at| report("prefill", at));
    let decodes = (0..host.decodes.len()).map(|at| report("decode", at));
    LoadSnapshot::from_loads_for_test(prefills.chain(decodes).collect())
}

#[test]
fn a_whole_decode_pair_prices_only_the_permitted_reports() {
    let pick = |n, paired, places: Option<&[u32]>| {
        let host = Host::under((presets("least_load", "least_load"), Arc::default()), 2, n);
        let partners: Vec<_> = (0..paired).collect();
        let classes = PartnerClasses::number(n, [partners.as_slice(); 2]);
        let loads = LoadSnapshot::from_loads_with_sources_for_test(
            host.decodes
                .iter()
                .enumerate()
                .map(|(i, worker)| {
                    let mut load = one_rank_load(0, [0.65, 0.03, 0.10, 0.20][i], 0.0);
                    load.loads[0].num_running_reqs = [3, 8, 10, 12][i];
                    load.loads[0].max_total_num_tokens = if i == 3 { 0 } else { 128_000 };
                    (worker.url().to_owned(), load)
                })
                .collect(),
            |url| host.decodes.iter().find(|w| w.url() == url).cloned(),
        );
        let mut ask = host.asks_by(&classes, (7, false), Some(loads));
        ask.1.decode_places = places;
        host.first(&ask).1
    };
    assert_eq!(pick(3, 3, None), 1);
    assert_eq!(pick(4, 4, None), 0);
    assert_eq!(pick(4, 4, Some(&[0, 1, 2])), 1);
    assert_eq!(pick(4, 3, None), 1);
}

#[test]
fn a_drawn_decode_pair_prices_active_kv_before_and_after_conversion() {
    let seed = 7;
    for verified in [false, true] {
        let host = drawing(8, 8);
        let classes = every(8, 8);
        let long = named_first(&host, seed).1;
        let loads = LoadSnapshot::from_loads_with_sources_for_test(
            host.decodes
                .iter()
                .enumerate()
                .map(|(i, worker)| {
                    let mut load = one_rank_load(0, if i == long { 0.65 } else { 0.03 }, 0.0);
                    load.loads[0].num_running_reqs = if i == long { 3 } else { 8 };
                    load.loads[0].max_total_num_tokens = 128_000;
                    load.dp_rank_count_unverified = i == long && !verified;
                    (worker.url().to_owned(), load)
                })
                .collect(),
            |url| host.decodes.iter().find(|w| w.url() == url).cloned(),
        );
        let mut asks = host.asks_by(&classes, (seed, false), Some(loads));
        for decision in 1..=5 {
            assert_eq!(host.first(&asks).1 != long, verified, "decision {decision}");
            assert_eq!(host.engine.conversions(host.lists[1].lent()), 0);
        }
        let all_decodes: [u32; 8] = std::array::from_fn(|i| i as u32);
        asks.1.decode_places = Some(&all_decodes);
        assert_eq!(host.first(&asks).1 != long, verified, "whole-pair decision");
        assert_eq!(host.engine.conversions(host.lists[1].lent()), 1);
        asks.1.decode_places = None;
        assert_eq!(
            host.first(&asks).1 != long,
            verified,
            "drawn decision after conversion"
        );
        assert_eq!(host.engine.conversions(host.lists[1].lent()), 1);
    }
}

#[test]
fn a_drawn_decode_pair_matches_the_whole_pass_with_off_list_reports_and_unaccounted_load() {
    use openai_protocol::model_card::ModelCard;

    let make_decode = |url: String| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new(url)
                .models(vec![ModelCard::new(MODEL)])
                .worker_type(WorkerType::Decode)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };
    let prefills: Arc<[Arc<dyn Worker>]> = (0..8)
        .map(|at| worker(format!("grpc://prefill-{at}:9000"), WorkerType::Prefill))
        .collect();
    let decodes: Arc<[Arc<dyn Worker>]> = (0..8)
        .map(|at| make_decode(format!("grpc://decode-{at}:9000")))
        .collect();
    let host = Host::over(
        (presets("power_of_two", "power_of_two"), Arc::default()),
        prefills,
        decodes,
    );
    let off_list = make_decode("grpc://off-list-decode:9000".to_owned());
    for (i, w) in host.decodes.iter().enumerate() {
        let n = if i % 2 == 0 { 2 } else { 3 };
        for _ in 0..n {
            w.increment_load();
        }
    }
    for _ in 0..8 {
        off_list.increment_load();
    }
    let make_load = |running: i32, active: f64| {
        let mut load = one_rank_load(0, active, 0.0);
        load.loads[0].num_running_reqs = running;
        load.loads[0].max_total_num_tokens = 1_000_000;
        load.loads[0].active_token_usage = Some(active);
        load
    };
    let mut entries: Vec<_> = host
        .decodes
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let load = if i % 2 == 0 {
                make_load(2, 0.40)
            } else {
                make_load(0, 0.0)
            };
            (w.url().to_owned(), load)
        })
        .collect();
    entries.push((off_list.url().to_owned(), make_load(8, 0.10)));
    let loads = LoadSnapshot::from_loads_with_sources_for_test(entries, |url| {
        if url == off_list.url() {
            Some(Arc::clone(&off_list))
        } else {
            host.decodes.iter().find(|w| w.url() == url).cloned()
        }
    });
    assert_eq!(
        loads.decode_active_kv_mean(MODEL),
        106_250,
        "off-list report moves model-a bucket mean from 200,000 to (1,600,000 + 100,000) / 16"
    );
    let classes = every(8, 8);
    let every_prefill: Vec<u32> = (0..8).collect();
    let every_decode: Vec<u32> = (0..8).collect();
    let now = Instant::now();
    let run = |seed: u64, places: [Option<&[u32]>; 2], admission: &dyn PairAdmission| {
        let [prefill, decode] = &host.lists;
        let lists = PairLists {
            prefill: prefill.lent(),
            decode: decode.lent(),
            classes: &classes,
            admission,
            prefill_places: places[0],
            decode_places: places[1],
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let mut request = Request {
            id: b"",
            facts: RequestFacts { seed, ..facts() },
            constraints: Constraints::default(),
        };
        lists.decide(&host.engine, Some(&loads), now, &mut request, None)
    };
    for seed in 0..64 {
        let drawn = run(seed, [None, None], &OPEN);
        let whole_none = run(seed, [Some(&every_prefill), None], &OPEN);
        let whole_all = run(seed, [None, Some(&every_decode)], &OPEN);
        assert_eq!(
            format!("{drawn:?}"),
            format!("{whole_none:?}"),
            "seed {seed}: drawn and whole (decode_places=None) must agree"
        );
        assert_eq!(
            format!("{drawn:?}"),
            format!("{whole_all:?}"),
            "seed {seed}: drawn and whole (decode_places=all) must agree"
        );
    }

    // When an exact RefusedSet narrows the decode pool to two survivors (0 and 1), the accelerated
    // drawn path (4 RECORDS_WRITTEN) and whole passes must use the same pair-scoped active KV mean
    // and both pick decoder 0 over decoder 1.
    use crate::engine::{records::RECORDS_WRITTEN, refused_places::RefusedSet};

    #[derive(Debug)]
    struct ExactTwoDecodes {
        prefills: RefusedSet,
        decodes: RefusedSet,
    }
    impl PairAdmission for ExactTwoDecodes {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }
        fn has_room(&self, decode: usize) -> bool {
            decode < 2
        }
        fn refused_places(&self) -> (Option<&dyn RefusedPlaces>, Option<&dyn RefusedPlaces>) {
            (Some(&self.prefills), Some(&self.decodes))
        }
    }
    let refused_decodes = RefusedSet::new(8);
    for at in 2..8 {
        refused_decodes.refuse(at);
    }
    let only_two = ExactTwoDecodes {
        prefills: RefusedSet::new(8),
        decodes: refused_decodes,
    };
    let expected_decode = worker_id(host.decodes[0].as_ref());
    let run_at = |seed: u64, places: [Option<&[u32]>; 2], at: Instant| {
        let [prefill, decode] = &host.lists;
        let lists = PairLists {
            prefill: prefill.lent(),
            decode: decode.lent(),
            classes: &classes,
            admission: &only_two,
            prefill_places: places[0],
            decode_places: places[1],
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let mut request = Request {
            id: b"",
            facts: RequestFacts { seed, ..facts() },
            constraints: Constraints::default(),
        };
        lists.decide(&host.engine, Some(&loads), at, &mut request, None)
    };
    for seed in 0..32 {
        let at = now + Duration::from_micros((seed + 1) * WINDOW_MICROS);
        for (label, places) in [
            ("drawn", [None, None]),
            ("whole_none", [Some(&every_prefill[..]), None]),
            ("whole_all", [None, Some(&every_decode[..])]),
        ] {
            RECORDS_WRITTEN.with(|written| written.set(0));
            let decision = run_at(seed, places, at);
            if label == "drawn" {
                assert_eq!(
                    RECORDS_WRITTEN.with(Cell::get),
                    4,
                    "seed {seed}: two-survivor RefusedSet must stay on accelerated drawn path"
                );
            }
            let picked = decision
                .pick()
                .expect("a pick")
                .targets
                .first()
                .expect("a target")
                .pair
                .expect("a pair")
                .decode_id;
            assert_eq!(
                picked, expected_decode,
                "seed {seed} ({label}): two-survivor RefusedSet must pick decoder 0"
            );
        }
    }
}

#[test]
fn pinned_dp_decode_ranks_price_active_kv_in_grand_central() {
    let prefills: Arc<[Arc<dyn Worker>]> = [worker(
        "grpc://prefill-0:9000".to_owned(),
        WorkerType::Prefill,
    )]
    .into_iter()
    .collect();
    let pinned_decodes = || -> Vec<Arc<dyn Worker>> {
        (0..4)
            .map(|rank| -> Arc<dyn Worker> {
                Arc::new(
                    <BasicWorkerBuilder>::new("grpc://decode:9000")
                        .worker_type(WorkerType::Decode)
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(no_health_check())
                        .dp_config(rank, 4)
                        .build(),
                )
            })
            .collect()
    };
    let rank_load = |rank: usize, verified: bool| {
        let mut load = one_rank_load(0, if rank == 0 { 0.65 } else { 0.03 }, 0.0);
        load.loads[0].dp_rank = rank as i32;
        load.loads[0].num_running_reqs = if rank == 0 { 3 } else { 8 };
        load.loads[0].max_total_num_tokens = 128_000;
        load.loads[0].active_token_usage = Some(if rank == 0 { 0.65 } else { 0.03 });
        load.dp_rank_count_unverified = rank == 0 && !verified;
        load
    };

    for verified in [false, true] {
        let host = Host::over(
            (presets("least_load", "least_load"), Arc::default()),
            Arc::clone(&prefills),
            pinned_decodes().into(),
        );
        let classes = every(1, 4);
        let loads = LoadSnapshot::from_loads_with_sources_for_test(
            host.decodes
                .iter()
                .enumerate()
                .map(|(rank, worker)| (worker.url().to_owned(), rank_load(rank, verified)))
                .collect(),
            |url| host.decodes.iter().find(|w| w.url() == url).cloned(),
        );
        assert_eq!(loads.all_decodes_measured(), verified);
        let asks = host.asks_by(&classes, (7, false), Some(loads));
        assert_eq!(
            host.first(&asks).1 != 0,
            verified,
            "verified={verified} must control active-KV steering away from rank 0"
        );
    }

    // Mixing a grouped DP decode peer disables active KV across the comparison.
    let mut grouped_spec = WorkerSpec::new("grpc://grouped-decode:9000");
    grouped_spec.worker_type = WorkerType::Decode;
    grouped_spec.connection_mode = ConnectionMode::Grpc;
    grouped_spec.dp_size = Some(4);
    let grouped: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::from_spec(grouped_spec)
            .health_config(no_health_check())
            .build(),
    );
    let mut mixed_decodes = pinned_decodes();
    mixed_decodes.push(Arc::clone(&grouped));
    let mixed_host = Host::over(
        (presets("least_load", "least_load"), Arc::default()),
        prefills,
        mixed_decodes.into(),
    );
    let mut grouped_load = rank_load(1, true);
    grouped_load.dp_rank_count = 4;
    for extra in 2..=4 {
        let mut row = grouped_load.loads[0].clone();
        row.dp_rank = extra;
        grouped_load.loads.push(row);
    }
    let mut entries: Vec<_> = mixed_host.decodes[..4]
        .iter()
        .enumerate()
        .map(|(rank, worker)| (worker.url().to_owned(), rank_load(rank, true)))
        .collect();
    entries.push((grouped.url().to_owned(), grouped_load));
    let mixed_loads = LoadSnapshot::from_loads_with_sources_for_test(entries, |url| {
        mixed_host.decodes.iter().find(|w| w.url() == url).cloned()
    });
    assert!(!mixed_loads.all_decodes_measured());
    let mixed_classes = every(1, 5);
    let mixed_asks = mixed_host.asks_by(&mixed_classes, (7, false), Some(mixed_loads));
    assert_eq!(
        mixed_host.first(&mixed_asks).1,
        0,
        "mixed pool with grouped DP peer must fall back to count scoring"
    );
}

#[test]
fn neither_side_of_a_drawn_pair_converts_its_list() {
    for lengths in [[8_u32, 16], [16, 8]] {
        let host = drawing(lengths[0] as usize, lengths[1] as usize);
        let (loads, classes) = (reported(&host), every(lengths[0] as usize, lengths[1]));
        let converted = || {
            host.lists
                .each_ref()
                .map(|list| host.engine.conversions(list.lent()))
        };
        for decision in 1..=40_u64 {
            let asks = host.asks_by(&classes, (decision, false), Some(Arc::clone(&loads)));
            let _ = host.first(&asks);
            assert_eq!(
                converted(),
                [0, 0],
                "lists of {lengths:?}, decision {decision}"
            );
        }
    }
}

#[test]
fn a_request_or_a_list_the_draw_is_not_asked_of_is_decided_whole() {
    let host = drawing(8, 8);
    let whole = |decision: Decision, counted: &Counted| {
        let (places, _) = counted.asked();
        assert!(decision.pick().is_some(), "{decision:?}");
        assert!(places >= 7, "{places} capacity bits read by the whole pass");
        places
    };
    let counted = Counted::default();
    let failed = [worker_id(host.decodes[0].as_ref())];
    let decision = host.decide_excluding(&counted, 5, None, &failed);
    assert!(whole(decision, &counted) <= 8);
    let counted = Counted::default();
    let every_prefill = [0, 1, 2, 3, 4, 5, 6, 7];
    let places = [Some(&every_prefill[..]), Some(&[1, 2, 3][..])];
    let decision = host.decide_among(&counted, 5, None, Constraints::default(), places);
    assert!(whole(decision, &counted) <= 8);
    let small = drawing(7, 8);
    let counted = Counted::default();
    let decision = small.decide(&counted, 5, None);
    assert_eq!(whole(decision, &counted), 7);
    let turns = Host::under(
        (presets("round_robin", "round_robin"), Arc::default()),
        8,
        8,
    );
    let counted = Counted::default();
    let decision = turns.decide(&counted, 5, None);
    assert_eq!(whole(decision, &counted), 8);
}

#[test]
fn a_retry_that_names_a_tried_worker_is_decided_whole() {
    let host = drawing(8, 8);
    let every_prefill = [0, 1, 2, 3, 4, 5, 6, 7];
    let tried = [worker_id(host.prefills[3].as_ref())];
    for seed in 0..256 {
        let stated = || RequestFacts {
            seed,
            tried: &tried,
            ..facts()
        };
        let counted = Counted::default();
        let retried = host.decide_stated(
            &counted,
            (stated(), None),
            Constraints::default(),
            [None, None],
            UNMASKED,
        );
        let (places, _) = counted.asked();
        let whole = host.decide_stated(
            &Counted::default(),
            (stated(), None),
            Constraints::default(),
            [Some(&every_prefill[..]), None],
            UNMASKED,
        );
        assert_ne!(host.picked(&retried).0, 3, "seed {seed}: {retried:?}");
        assert_eq!(
            format!("{retried:?}"),
            format!("{whole:?}"),
            "seed {seed}: a retry names the pair of the whole pass"
        );
        assert!(
            (7..=8).contains(&places),
            "seed {seed}: {places} capacity bits read by the whole pass"
        );
    }
}

#[test]
fn a_pair_with_a_refused_place_is_its_draws_where_they_name_no_record_of_it() {
    let host = drawing(8, 8);
    let every_prefill: Vec<u32> = (0..8).collect();
    let (start, mut windows) = (Instant::now(), 0..);
    let decided = |admission: &Counted, seed: u64, places: Option<&[u32]>| {
        let cx = Constraints::default();
        host.decide_vetoed(admission, (seed, None), cx, [places, None], UNMASKED)
    };
    for (refused, full) in [(None, Some(7)), (Some(3), None)] {
        let gates = || Counted {
            refused,
            full,
            ..Counted::default()
        };
        let (mut drawn, mut whole) = (0, 0);
        for seed in 0..256 {
            let window: u64 = windows.next().expect("a window");
            stamped_at(&host, start, window * WINDOW_MICROS);
            let asked = gates();
            let decision = decided(&asked, seed, None);
            assert!(decision.pick().is_some(), "seed {seed}: {decision:?}");
            let (prefill, decode) = host.picked(&decision);
            assert_ne!(Some(prefill), refused, "seed {seed}: {decision:?}");
            assert_ne!(Some(decode), full, "seed {seed}: {decision:?}");
            if asked.asked() == (2, 2) {
                drawn += 1;
                let open = decided(&Counted::default(), seed, None);
                assert_eq!(format!("{decision:?}"), format!("{open:?}"), "seed {seed}");
            } else {
                whole += 1;
                assert_eq!(asked.asked(), (8, 8), "seed {seed}: a place is asked once");
                let again = gates();
                let apart = seed ^ REFUSED_DRAW_STREAM;
                let from_its_start = decided(&again, apart, Some(&every_prefill[..]));
                assert_eq!(again.asked(), (8, 8), "the whole pass asks each place");
                assert_eq!(decision.trace().seed, seed, "seed {seed}: {decision:?}");
                let decided_whole = format!("{:?}", traced_by(from_its_start, seed));
                assert_eq!(format!("{decision:?}"), decided_whole, "seed {seed}");
            }
        }
        assert!(drawn > 0 && whole > 0, "{drawn} drawn and {whole} whole");
    }
}

#[derive(Debug)]
struct Loading {
    worker: Arc<dyn Worker>,
    asked: AtomicU32,
}

impl PairAdmission for Loading {
    fn has_capacity(&self, _: usize) -> bool {
        if self.asked.fetch_add(1, Ordering::Relaxed) == 0 {
            self.worker.increment_load();
        }
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

#[test]
fn a_pair_decided_by_its_draws_asks_of_a_place_ahead_of_the_rows_it_writes_later() {
    let host = drawing(8, 8);
    let mut moved = false;
    for seed in 0..256 {
        let level = host.decide_vetoed(
            &Counted::default(),
            (seed, None),
            Constraints::default(),
            [None, None],
            UNMASKED,
        );
        let (prefill, _) = host.picked(&level);
        let loading = Loading {
            worker: Arc::clone(&host.prefills[prefill]),
            asked: AtomicU32::new(0),
        };
        let drawn = host.decide_vetoed(
            &loading,
            (seed, None),
            Constraints::default(),
            [None, None],
            UNMASKED,
        );
        host.prefills[prefill].decrement_load();
        moved |= host.picked(&drawn).0 != prefill;
    }
    assert!(
        moved,
        "no seed moved off the prefill loaded as its host first answered"
    );
}

#[test]
fn a_pair_with_a_worker_that_is_not_available_takes_the_whole_pass_before_asking_the_host() {
    use crate::engine::records::RECORDS_WRITTEN;

    let host = drawing(8, 8);
    host.decodes[7].set_status(WorkerStatus::Draining);
    let mut moved = false;
    for seed in 0..256 {
        let counted = Counted::default();
        RECORDS_WRITTEN.with(|written| written.set(0));
        let level = host.decide_vetoed(
            &counted,
            (seed, None),
            Constraints::default(),
            [None, None],
            UNMASKED,
        );
        assert_eq!(counted.asked(), (8, 8), "seed {seed}: whole pass asks all");
        assert_eq!(
            RECORDS_WRITTEN.with(Cell::get),
            16,
            "seed {seed}: whole pass reads all rows once"
        );
        let (prefill, decode) = host.picked(&level);
        assert_ne!(decode, 7, "seed {seed}: draining decode excluded");
        let loading = Loading {
            worker: Arc::clone(&host.prefills[prefill]),
            asked: AtomicU32::new(0),
        };
        let whole = host.decide_vetoed(
            &loading,
            (seed, None),
            Constraints::default(),
            [None, None],
            UNMASKED,
        );
        host.prefills[prefill].decrement_load();
        assert_ne!(
            host.picked(&whole).1,
            7,
            "seed {seed}: draining decode excluded"
        );
        moved |= host.picked(&whole).0 != prefill;
    }
    assert!(
        moved,
        "whole pass reads live worker state after admission gates"
    );
}

#[test]
fn a_pair_decided_by_its_draws_writes_two_records_a_side() {
    // A draw that names the full decode ends at that record, and the whole pass behind it writes
    // every row of both lists, so the record count tells the two apart.
    use crate::engine::records::RECORDS_WRITTEN;

    let host = drawing(8, 8);
    let written = |admission: &Counted, seed| {
        RECORDS_WRITTEN.with(|written| written.set(0));
        let _decision = host.decide_vetoed(
            admission,
            (seed, None),
            Constraints::default(),
            [None, None],
            UNMASKED,
        );
        RECORDS_WRITTEN.with(Cell::get)
    };
    let full = Counted {
        full: Some(7),
        ..Counted::default()
    };
    let mut drawn = BTreeSet::new();
    let mut refused = BTreeSet::new();
    let start = Instant::now();
    for seed in 0..256 {
        stamped_at(&host, start, seed * WINDOW_MICROS);
        drawn.insert(written(&Counted::default(), seed));
        refused.insert(written(&full, seed));
    }
    assert_eq!(drawn, BTreeSet::from([4]), "a drawn pair's records");
    let under_a_full_decode = BTreeSet::from([4, 19, 20]);
    assert_eq!(refused, under_a_full_decode, "under a full decode");
}

/// A refused draw opens a window of a tenth of a second on its prefill list; decisions stamped
/// inside it go to the whole pass even if the host admits again.
#[test]
fn a_refused_draw_leaves_its_list_s_pairs_to_the_whole_pass_for_one_window() {
    let every_prefill: Vec<u32> = (0..8).collect();
    for preset in ["random", "passthrough", "power_of_two"] {
        let host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        let start = Instant::now();
        stamped_at(&host, start, 0);
        assert!(host.decide(&OPEN, 0, None).pick().is_some());
        let (written, _) = written_by(&host, &OPEN, 0);
        assert!(by_its_draws(written), "{preset}: {written} by its draws");
        let refusing = Counted {
            refused: Some(named_first(&host, 0).0),
            ..Counted::default()
        };
        stamped_at(&host, start, 1_000);
        let (written, _) = written_by(&host, &refusing, 0);
        assert!(behind_a_refused_draw(written), "{preset}: {written}");
        assert_eq!(refusing.asked(), (8, 8), "{preset}: a place once");
        for seed in 0..64 {
            let case = format!("{preset}, seed {seed}");
            stamped_at(&host, start, 1_000 + seed * 1_587);
            let admitting = Counted::default();
            let (written, decision) = written_by(&host, &admitting, seed);
            assert_eq!(written, over_its_rows(preset), "{case}: the whole pass");
            assert_eq!(admitting.asked(), (8, 8), "{case}: a place is asked once");
            let whole = host.decide_vetoed(
                &OPEN,
                (seed, None),
                Constraints::default(),
                [Some(&every_prefill), None],
                UNMASKED,
            );
            assert_eq!(format!("{decision:?}"), format!("{whole:?}"), "{case}");
        }
        stamped_at(&host, start, 1_000 + WINDOW_MICROS - 1);
        let (written, _) = written_by(&host, &OPEN, 0);
        let whole = over_its_rows(preset);
        assert_eq!(written, whole, "{preset}: the window's last instant");
        stamped_at(&host, start, 1_000 + WINDOW_MICROS);
        let (written, _) = written_by(&host, &OPEN, 0);
        assert!(by_its_draws(written), "{preset}: {written} at its end");
    }
}

#[test]
fn a_draw_refused_at_its_window_s_end_opens_the_window_anew() {
    for preset in ["random", "passthrough", "power_of_two"] {
        let host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        let start = Instant::now();
        stamped_at(&host, start, 0);
        assert!(host.decide(&OPEN, 0, None).pick().is_some());
        let refusing = |decode: usize| Counted {
            full: Some(decode),
            ..Counted::default()
        };
        let decodes = [1, 2].map(|seed| named_first(&host, seed).1);
        let first = refusing(decodes[0]);
        let (written, _) = written_by(&host, &first, 1);
        assert!(behind_a_refused_draw(written), "{preset}: {written}");
        assert_eq!(first.asked(), (8, 8), "{preset}: a place once");
        stamped_at(&host, start, WINDOW_MICROS);
        let second = refusing(decodes[1]);
        let (written, _) = written_by(&host, &second, 2);
        assert!(behind_a_refused_draw(written), "{preset}: {written}");
        assert_eq!(second.asked(), (8, 8), "{preset}: a place once");
        for inside in [WINDOW_MICROS + 1, 2 * WINDOW_MICROS - 1] {
            stamped_at(&host, start, inside);
            let (written, _) = written_by(&host, &OPEN, 3);
            let whole = over_its_rows(preset);
            assert_eq!(written, whole, "{preset}: {inside} is inside the second");
        }
        stamped_at(&host, start, 2 * WINDOW_MICROS);
        let (written, _) = written_by(&host, &OPEN, 4);
        assert!(by_its_draws(written), "{preset}: {written} at its end");
    }
}

#[test]
fn a_refused_draw_s_window_is_its_own_prefill_list_s() {
    for preset in ["random", "passthrough", "power_of_two"] {
        let mut host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        let start = Instant::now();
        stamped_at(&host, start, 0);
        assert!(host.decide(&OPEN, 0, None).pick().is_some());
        let refusing = Counted {
            refused: Some(named_first(&host, 1).0),
            ..Counted::default()
        };
        let (written, _) = written_by(&host, &refusing, 1);
        assert!(behind_a_refused_draw(written), "{preset}: {written}");
        assert_eq!(refusing.asked(), (8, 8), "{preset}: a place once");
        stamped_at(&host, start, 1_000);
        let (written, _) = written_by(&host, &OPEN, 2);
        let whole = over_its_rows(preset);
        assert_eq!(written, whole, "{preset}: inside the list's window");
        let others = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        let another = PublishedList::with_summary(
            Arc::clone(&others.prefills),
            smg_worker::runtime::PoolRoutingSummary::from_workers(&others.prefills),
        );
        let refused = std::mem::replace(&mut host.lists[0], another);
        stamped_at(&host, start, 2_000);
        assert!(host.decide(&OPEN, 3, None).pick().is_some());
        let (written, _) = written_by(&host, &OPEN, 4);
        assert!(by_its_draws(written), "{preset}: another list, {written}");
        host.lists[0] = PublishedList::with_summary(
            Arc::clone(&host.prefills),
            smg_worker::runtime::PoolRoutingSummary::from_workers(&host.prefills),
        );
        stamped_at(&host, start, 3_000);
        assert!(host.decide(&OPEN, 5, None).pick().is_some());
        let (written, _) = written_by(&host, &OPEN, 6);
        assert!(by_its_draws(written), "{preset}: a list anew, {written}");
        host.lists[0] = refused;
        stamped_at(&host, start, 4_000);
        let (written, _) = written_by(&host, &OPEN, 7);
        assert_eq!(written, 16, "{preset}: the refused list's window stands");
    }
}

#[derive(Debug, Default)]
struct EveryEighthFull {
    prefills: bool,
    refusals: AtomicU32,
}

impl EveryEighthFull {
    fn open(&self, place: usize) -> bool {
        let open = !place.is_multiple_of(8);
        if !open {
            self.refusals.fetch_add(1, Ordering::Relaxed);
        }
        open
    }
}

impl PairAdmission for EveryEighthFull {
    fn has_capacity(&self, prefill: usize) -> bool {
        !self.prefills || self.open(prefill)
    }

    fn has_room(&self, decode: usize) -> bool {
        self.open(decode)
    }
}

#[test]
fn a_pick_of_two_pair_draws_past_a_full_decode() {
    const PLACES: usize = 64;
    let host = drawing_over(PLACES);
    let full = EveryEighthFull::default();
    for seed in 0..256 {
        let (written, decision) = written_by(&host, &full, seed);
        let (_, decode) = host.picked(&decision);
        assert!(
            !decode.is_multiple_of(8),
            "seed {seed}: a full decode picked"
        );
        let whole_pass = 2 * PLACES as u32;
        assert!(
            written < whole_pass,
            "seed {seed}: {written} records written"
        );
    }
    assert!(
        full.refusals.load(Ordering::Relaxed) > 0,
        "no draw met a full decode"
    );
}

fn drawing_over(places: usize) -> Host {
    let host = Host::under(
        (presets("power_of_two", "power_of_two"), Arc::default()),
        places,
        places,
    );
    stamped_at(&host, Instant::now(), 0);
    assert!(host.decide(&OPEN, 0, None).pick().is_some());
    host
}

#[test]
fn a_pick_of_two_pair_past_full_places_spreads_its_picks_level_over_the_open_ones() {
    const PLACES: usize = 16;
    const SEEDS: u64 = 14_000;
    let host = drawing_over(PLACES);
    let full = EveryEighthFull {
        prefills: true,
        ..EveryEighthFull::default()
    };
    let mut picks = [[0_u32; PLACES]; 2];
    for seed in 0..SEEDS {
        let (written, decision) = written_by(&host, &full, seed);
        assert!(
            written < 2 * PLACES as u32,
            "seed {seed}: {written} records written"
        );
        let (prefill, decode) = host.picked(&decision);
        picks[0][prefill] += 1;
        picks[1][decode] += 1;
    }
    for (side, picks) in picks.iter().enumerate() {
        for (place, &picked) in picks.iter().enumerate() {
            let case = format!("side {side}: place {place} picked {picked} of {SEEDS}");
            if place.is_multiple_of(8) {
                assert_eq!(picked, 0, "{case}");
            } else {
                assert!((850..=1_150).contains(&picked), "{case}");
            }
        }
    }
}

#[test]
fn a_tie_behind_a_full_place_goes_to_either_decode_alike() {
    const PLACES: usize = 64;
    const SEEDS: u64 = 32_000;
    let host = drawing_over(PLACES);
    let low_half_full = Gates(|_| true, |decode| decode >= PLACES / 2);
    let start = Instant::now();
    // A tie bit read from a draw's own values favours even places in the
    // lower open quarter and odd places in the upper one.
    let mut favoured = 0_u64;
    for seed in 0..SEEDS {
        stamped_at(&host, start, (seed + 1) * WINDOW_MICROS);
        let (_, decode) = host.picked(&host.decide(&low_half_full, seed, None));
        favoured += u64::from((decode < PLACES * 3 / 4) == decode.is_multiple_of(2));
    }
    let share = favoured as f64 / SEEDS as f64;
    assert!((share - 0.5).abs() < 0.012, "share {share:.4}");
}

#[test]
fn a_pick_of_two_pair_with_every_prefill_full_is_shed_by_the_whole_pass() {
    const PLACES: usize = 16;
    let host = drawing_over(PLACES);
    let every_place: Vec<u32> = (0..PLACES as u32).collect();
    let none_open = Gates(|_| false, |_| true);
    let start = Instant::now();
    for seed in 1..32 {
        stamped_at(&host, start, seed * WINDOW_MICROS);
        let decision = host.decide(&none_open, seed, None);
        assert!(prefills_full(&decision), "seed {seed}: {decision:?}");
        let apart = seed ^ REFUSED_DRAW_STREAM;
        let cx = Constraints::default();
        let places = [Some(&every_place[..]), None];
        let whole = host.decide_vetoed(&none_open, (apart, None), cx, places, UNMASKED);
        let whole = format!("{:?}", traced_by(whole, seed));
        assert_eq!(format!("{decision:?}"), whole, "seed {seed}");
    }
}

#[test]
fn a_give_up_over_sixteen_places_opens_the_window() {
    const PLACES: usize = 16;
    let host = drawing_over(PLACES);
    let (_, shed) = written_by(&host, &Gates(|_| false, |_| true), 1);
    assert!(prefills_full(&shed), "{shed:?}");
    let (written, _) = written_by(&host, &OPEN, 2);
    assert_eq!(written, 2 * PLACES as u32, "inside the window");
}

#[derive(Debug, Default)]
struct FullSides {
    full: [bool; 2],
    asked_full: [AtomicBool; 2],
}

impl FullSides {
    fn answer(&self, side: usize, place: usize) -> bool {
        let refused = self.full[side] && place.is_multiple_of(8);
        if refused {
            self.asked_full[side].store(true, Ordering::Relaxed);
        }
        !refused
    }
}

impl PairAdmission for FullSides {
    fn has_capacity(&self, prefill: usize) -> bool {
        self.answer(0, prefill)
    }

    fn has_room(&self, decode: usize) -> bool {
        self.answer(1, decode)
    }
}

fn filtered_over(kept: [bool; 2]) -> Host {
    let mut document =
        PolicySpec::pair_presets("power_of_two", "power_of_two").expect("the pair presets");
    document.generation = 3;
    for (side, filter, keeps) in [
        ("prefill", "has-capacity", kept[0]),
        ("decode", "has-room", kept[1]),
    ] {
        let profile = document.profiles.get_mut(side).expect("the side's profile");
        profile.filter.retain(|f| keeps || f.name() != filter);
    }
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let host = Host::under((spec, Arc::default()), 16, 16);
    stamped_at(&host, Instant::now(), 0);
    assert!(host.decide(&OPEN, 0, None).pick().is_some());
    host
}

#[test]
fn a_drawn_pair_is_the_whole_pass_s_under_every_filter_and_fullness() {
    use crate::engine::records::RECORDS_WRITTEN;

    let every_prefill: Vec<u32> = (0..16).collect();
    let both = [false, true];
    for kept in both.into_iter().flat_map(|a| both.map(|b| [a, b])) {
        let host = filtered_over(kept);
        let start = Instant::now();
        for full in both.into_iter().flat_map(|a| both.map(|b| [a, b])) {
            for seed in 0..1_000 {
                let case = format!("filters {kept:?}, full {full:?}, seed {seed}");
                stamped_at(&host, start, (seed + 1) * WINDOW_MICROS);
                let drawn_gates = FullSides {
                    full,
                    ..FullSides::default()
                };
                RECORDS_WRITTEN.with(|written| written.set(0));
                let drawn = host.decide(&drawn_gates, seed, None);
                if RECORDS_WRITTEN.with(Cell::get) >= 32 {
                    continue;
                }
                let whole_gates = FullSides {
                    full,
                    ..FullSides::default()
                };
                let cx = Constraints::default();
                let places = [Some(&every_prefill[..]), None];
                let whole = host.decide_vetoed(&whole_gates, (seed, None), cx, places, UNMASKED);
                let refused = |side: usize| {
                    kept[side] && drawn_gates.asked_full[side].load(Ordering::Relaxed)
                };
                let (prefill, decode) = host.picked(&drawn);
                assert!(
                    !(kept[0] && full[0] && prefill.is_multiple_of(8)),
                    "{case}: {drawn:?}"
                );
                assert!(
                    !(kept[1] && full[1] && decode.is_multiple_of(8)),
                    "{case}: {drawn:?}"
                );
                // A full place no draw asked of is the draws' to pass over:
                // the whole pass, which reads it, may pick another pair.
                let filtered_full = |side: usize| kept[side] && full[side];
                if refused(0) {
                    assert_eq!(drawn.trace().survivors.get(), None, "{case}: {drawn:?}");
                } else if filtered_full(0) {
                    assert_eq!(drawn.trace().survivors.get(), Some(16), "{case}");
                } else if filtered_full(1) {
                    assert_eq!(prefill, host.picked(&whole).0, "{case}");
                    assert_eq!(drawn.trace().survivors, whole.trace().survivors, "{case}");
                } else {
                    assert_eq!(format!("{drawn:?}"), format!("{whole:?}"), "{case}");
                }
            }
        }
    }
}

#[test]
fn a_draw_past_a_full_place_no_filter_reads_writes_four_records() {
    let host = filtered_over([false, false]);
    let every_prefill: Vec<u32> = (0..16).collect();
    let start = Instant::now();
    for (side, seed) in [(0, 6), (1, 17)] {
        let case = format!("side {side}, seed {seed}");
        stamped_at(&host, start, (seed + 1) * WINDOW_MICROS);
        let mut full = [false; 2];
        full[side] = true;
        let drawn_gates = FullSides {
            full,
            ..FullSides::default()
        };
        let (written, drawn) = written_by(&host, &drawn_gates, seed);
        assert!(
            drawn_gates.asked_full[side].load(Ordering::Relaxed),
            "{case}"
        );
        assert_eq!(written, 4, "{case}: {drawn:?}");
        let whole_gates = FullSides {
            full,
            ..FullSides::default()
        };
        let places = [Some(&every_prefill[..]), None];
        let cx = Constraints::default();
        let whole = host.decide_vetoed(&whole_gates, (seed, None), cx, places, UNMASKED);
        assert_eq!(format!("{drawn:?}"), format!("{whole:?}"), "{case}");
    }
}

#[test]
fn a_prefill_draw_past_a_full_prefill_counts_no_survivors() {
    let host = drawing_over(16);
    let first_full = Gates(|prefill| prefill != 0, |_| true);
    let (written, decision) = written_by(&host, &first_full, 6);
    assert!(written < 32, "{written} records written");
    assert_eq!(decision.trace().survivors.get(), None, "{decision:?}");
}

struct RevalidationGates<F: Fn() + Send + Sync> {
    prefill_calls: Vec<AtomicU32>,
    decode_calls: Vec<AtomicU32>,
    prefill_total: AtomicU32,
    refuse_prefill: Option<usize>,
    fire_at_prefill_ask: u32,
    turn_on_decode: bool,
    fired: AtomicBool,
    on_turn: F,
}

impl<F: Fn() + Send + Sync> fmt::Debug for RevalidationGates<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RevalidationGates")
            .field("refuse_prefill", &self.refuse_prefill)
            .field("fire_at_prefill_ask", &self.fire_at_prefill_ask)
            .field("turn_on_decode", &self.turn_on_decode)
            .finish_non_exhaustive()
    }
}

impl<F: Fn() + Send + Sync> RevalidationGates<F> {
    fn new(prefills: usize, decodes: usize, turn_on_decode: bool, on_turn: F) -> Self {
        Self {
            prefill_calls: (0..prefills).map(|_| AtomicU32::new(0)).collect(),
            decode_calls: (0..decodes).map(|_| AtomicU32::new(0)).collect(),
            prefill_total: AtomicU32::new(0),
            refuse_prefill: None,
            fire_at_prefill_ask: 1,
            turn_on_decode,
            fired: AtomicBool::new(false),
            on_turn,
        }
    }

    fn fire_once(&self) {
        if !self.fired.swap(true, Ordering::AcqRel) {
            (self.on_turn)();
        }
    }

    fn prefill_counts(&self) -> Vec<u32> {
        self.prefill_calls
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect()
    }

    fn decode_counts(&self) -> Vec<u32> {
        self.decode_calls
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect()
    }
}

impl<F: Fn() + Send + Sync> PairAdmission for RevalidationGates<F> {
    fn has_capacity(&self, prefill: usize) -> bool {
        self.prefill_calls[prefill].fetch_add(1, Ordering::Relaxed);
        let asked = self.prefill_total.fetch_add(1, Ordering::Relaxed) + 1;
        if self.refuse_prefill == Some(prefill) {
            return false;
        }
        if !self.turn_on_decode && asked >= self.fire_at_prefill_ask {
            self.fire_once();
        }
        true
    }

    fn has_room(&self, decode: usize) -> bool {
        self.decode_calls[decode].fetch_add(1, Ordering::Relaxed);
        if self.turn_on_decode {
            self.fire_once();
        }
        true
    }
}

fn with_optional_summary(host: &mut Host, summed: bool) {
    use smg_worker::runtime::PoolRoutingSummary;

    host.lists = [&host.prefills, &host.decodes].map(|list| {
        if summed {
            let summary = PoolRoutingSummary::from_workers(list);
            PublishedList::with_summary(Arc::clone(list), summary)
        } else {
            PublishedList::new(Arc::clone(list))
        }
    });
}

#[test]
fn a_worker_that_turns_not_ready_inside_admission_takes_no_part_of_a_non_standing_whole_pass() {
    for summed in [false, true] {
        for turn_on_decode in [false, true] {
            for preset in [
                "random",
                "passthrough",
                "power_of_two",
                "least_load",
                "round_robin",
            ] {
                let mut host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
                with_optional_summary(&mut host, summed);
                host.decodes[0].set_status(WorkerStatus::NotReady);
                let to_turn: Vec<Arc<dyn Worker>> = host.prefills[..7]
                    .iter()
                    .chain(&host.decodes[1..7])
                    .cloned()
                    .collect();
                for seed in 0..16 {
                    for worker in &to_turn {
                        worker.set_status(WorkerStatus::Ready);
                    }
                    let gates = RevalidationGates::new(8, 8, turn_on_decode, || {
                        for worker in &to_turn {
                            worker.set_status(WorkerStatus::NotReady);
                        }
                    });
                    let decision = host.decide(&gates, seed, None);
                    let case = format!(
                        "{preset}, summed={summed}, on_decode={turn_on_decode}, seed={seed}"
                    );
                    assert_eq!(host.picked(&decision), (7, 7), "{case}");
                    assert_eq!(gates.prefill_counts(), vec![1; 8], "{case}: prefill gates");
                    assert_eq!(gates.decode_counts(), vec![1; 8], "{case}: decode gates");
                }
            }
        }
    }
}

#[test]
fn a_resting_whole_pass_revalidates_after_admission_and_recovers() {
    for summed in [false, true] {
        for (preset, count, forced_places) in [
            ("round_robin", 8, false),
            ("random", 4, false),
            ("passthrough", 4, false),
            ("random", 8, true),
        ] {
            let mut host = Host::under((presets(preset, preset), Arc::default()), count, count);
            with_optional_summary(&mut host, summed);
            let every_prefill: Vec<u32> = (0..count as u32).collect();
            let places = [forced_places.then_some(every_prefill.as_slice()), None];
            let last = count - 1;
            let to_turn: Vec<Arc<dyn Worker>> = host.prefills[..last]
                .iter()
                .chain(&host.decodes[..last])
                .cloned()
                .collect();
            let case = format!("{preset}, count={count}, forced={forced_places}, summed={summed}");
            assert!(host
                .decide_vetoed(&OPEN, (0, None), Constraints::default(), places, UNMASKED)
                .pick()
                .is_some());
            assert!(host
                .decide_vetoed(&OPEN, (1, None), Constraints::default(), places, UNMASKED)
                .pick()
                .is_some());

            let gates = RevalidationGates::new(count, count, false, || {
                for worker in &to_turn {
                    worker.set_status(WorkerStatus::NotReady);
                }
            });
            let decision =
                host.decide_vetoed(&gates, (2, None), Constraints::default(), places, UNMASKED);
            assert_eq!(host.picked(&decision), (last, last), "{case}");
            assert_eq!(gates.prefill_counts(), vec![1; count], "{case}: prefills");
            assert_eq!(gates.decode_counts(), vec![1; count], "{case}: decodes");

            for worker in &to_turn {
                worker.set_status(WorkerStatus::Ready);
            }
            let mut saw_other_prefill = false;
            let mut saw_other_decode = false;
            for seed in 0..32 {
                let recovered = host.decide_vetoed(
                    &OPEN,
                    (seed, None),
                    Constraints::default(),
                    places,
                    UNMASKED,
                );
                let (prefill, decode) = host.picked(&recovered);
                saw_other_prefill |= prefill < last;
                saw_other_decode |= decode < last;
            }
            assert!(
                saw_other_prefill && saw_other_decode,
                "{case}: kept resting rows must recover after workers turn ready again"
            );
        }
    }
}

#[test]
fn workers_removed_from_registry_inside_admission_take_no_part_of_a_whole_pass() {
    use smg_worker::registry::{RoutingSnapshot, WorkerRegistry};

    for summed in [false, true] {
        for preset in ["random", "power_of_two", "round_robin"] {
            let registry = WorkerRegistry::<RoutingSnapshot>::new();
            let mut host = Host::under((presets(preset, preset), Arc::default()), 4, 4);
            let prefill_ids: Vec<_> = host
                .prefills
                .iter()
                .map(|w| registry.register(Arc::clone(w)).expect("register prefill"))
                .collect();
            let decode_ids: Vec<_> = host
                .decodes
                .iter()
                .map(|w| registry.register(Arc::clone(w)).expect("register decode"))
                .collect();
            with_optional_summary(&mut host, summed);
            let case = format!("{preset}, summed={summed}");

            let gates = RevalidationGates::new(4, 4, false, || {
                for id in &prefill_ids[..3] {
                    assert!(registry.remove(id).is_some());
                }
                for id in &decode_ids[..3] {
                    assert!(registry.remove(id).is_some());
                }
            });
            let decision = host.decide(&gates, 5, None);
            assert_eq!(host.picked(&decision), (3, 3), "{case}: partial removal");
            assert_eq!(gates.prefill_counts(), vec![1; 4], "{case}: prefill gates");
            assert_eq!(gates.decode_counts(), vec![1; 4], "{case}: decode gates");

            let remove_last = RevalidationGates::new(4, 4, false, || {
                assert!(registry.remove(&prefill_ids[3]).is_some());
            });
            let shed = host.decide(&remove_last, 6, None);
            assert_eq!(
                shed_for(&shed),
                (ShedReason::NoEndpoints, "healthy"),
                "{case}: removing the last prefill sheds"
            );
            assert_eq!(remove_last.prefill_counts(), vec![1; 4], "{case}: shed");
            assert_eq!(remove_last.decode_counts(), vec![1; 4], "{case}: shed");
        }
    }
}

#[test]
fn a_worker_that_turns_not_ready_during_fallback_stamp_takes_no_part_of_the_pair() {
    for summed in [false, true] {
        for preset in ["random", "power_of_two"] {
            let mut host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
            with_optional_summary(&mut host, summed);
            let start = Instant::now();
            for seed in 0..8_u64 {
                for worker in host.prefills.iter().chain(host.decodes.iter()) {
                    worker.set_status(WorkerStatus::Ready);
                }
                stamped_at(&host, start, (seed * 2) * WINDOW_MICROS);
                assert!(host.decide(&OPEN, seed, None).pick().is_some());
                let (first_prefill, _) = named_first(&host, seed);
                let survivor = if first_prefill == 7 { 6 } else { 7 };
                let to_turn: Vec<Arc<dyn Worker>> = host
                    .prefills
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != survivor)
                    .map(|(_, w)| Arc::clone(w))
                    .chain(host.decodes[..7].iter().cloned())
                    .collect();
                stamped_at(&host, start, (seed * 2 + 1) * WINDOW_MICROS);
                let mut gates = RevalidationGates::new(8, 8, false, || {
                    for worker in &to_turn {
                        worker.set_status(WorkerStatus::NotReady);
                    }
                });
                gates.refuse_prefill = Some(first_prefill);
                gates.fire_at_prefill_ask = 5;
                let decision = host.decide(&gates, seed, None);
                let case =
                    format!("{preset}, summed={summed}, seed={seed}, refused={first_prefill}");
                assert!(gates.fired.load(Ordering::Acquire), "{case}: must fire");
                assert_eq!(host.picked(&decision), (survivor, 7), "{case}");
                assert_eq!(gates.prefill_counts(), vec![1; 8], "{case}: prefill gates");
                assert_eq!(gates.decode_counts(), vec![1; 8], "{case}: decode gates");
            }
        }
    }
}

#[test]
fn a_decode_that_turns_not_ready_inside_admission_takes_no_part_of_decode_again() {
    for preset in ["round_robin", "least_load"] {
        let host = Host::under((presets(preset, preset), Arc::default()), 4, 4);
        let held = first_target(&host.decide(&OPEN, 0, None));
        let held_prefill = held.position as usize;
        let to_turn: Vec<Arc<dyn Worker>> = host.decodes[..3].to_vec();
        let gates = RevalidationGates::new(4, 4, true, || {
            for worker in &to_turn {
                worker.set_status(WorkerStatus::NotReady);
            }
        });
        let cx = Constraints {
            counted_on_decode: true,
            ..Constraints::default()
        };
        let again = host.decide_vetoed(&gates, (1, Some(&held)), cx, [None, None], UNMASKED);
        assert_eq!(host.picked(&again), (held_prefill, 3), "{preset}");
        let mut expected_prefills = vec![0; 4];
        expected_prefills[held_prefill] = 1;
        assert_eq!(gates.prefill_counts(), expected_prefills, "{preset}");
        assert_eq!(gates.decode_counts(), vec![1; 4], "{preset}");
    }

    let host = Host::under((presets("least_load", "least_load"), Arc::default()), 2, 4);
    let held = Target {
        id: worker_id(host.prefills[0].as_ref()),
        position: 0,
        pair: Some(Pair {
            decode_id: worker_id(host.decodes[0].as_ref()),
            decode_position: 0,
            ..Pair::default()
        }),
        ..Target::default()
    };
    host.decodes[0].increment_load();
    host.decodes[1].increment_load();
    host.decodes[2].set_status(WorkerStatus::NotReady);
    let turn_third = Arc::clone(&host.decodes[3]);
    let make_gates = || {
        turn_third.set_status(WorkerStatus::Ready);
        RevalidationGates::new(2, 4, true, || {
            turn_third.set_status(WorkerStatus::NotReady);
        })
    };
    let uncounted_gates = make_gates();
    let uncounted = host.decide_vetoed(
        &uncounted_gates,
        (2, Some(&held)),
        Constraints::default(),
        [None, None],
        UNMASKED,
    );
    assert_eq!(
        host.picked(&uncounted),
        (0, 1),
        "seed 2 must select decode 1 when loads tie without the counted-decode decrement"
    );
    let gates = make_gates();
    let cx = Constraints {
        counted_on_decode: true,
        ..Constraints::default()
    };
    let again = host.decide_vetoed(&gates, (2, Some(&held)), cx, [None, None], UNMASKED);
    assert_eq!(
        host.picked(&again),
        (0, 0),
        "revalidation must keep the counted decode's decremented in-flight count"
    );
    assert_eq!(gates.decode_counts(), vec![1; 4]);
}

#[test]
fn revalidation_after_admission_preserves_admission_overload_verdicts() {
    use serde_json::json;

    use crate::document::spec::Admission;

    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 3;
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("valid admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    let host = Host::under((spec, Arc::default()), 3, 2);
    let classes = every(3, 2);
    let now = Instant::now();

    let mut first_asks = host.asks(&classes, false);
    first_asks.0.facts = RequestFacts {
        priority: 0,
        ..facts()
    };
    let first = host
        .engine
        .decide_under(GatewayId::LOCAL, &first_asks, now)
        .expect("first decision")
        .whole()
        .expect("whole first decision")
        .0;
    let overloaded_prefill = host.picked(&first.decision).0;
    let lease = first.lease.expect("first lease").lease;
    let first_target = first_target(&first.decision);
    let held = HeldDecision {
        decision: &first.decision,
        lease: &lease,
        index: 0,
        target: &first_target,
        decode: HeldDecode {
            session: first.decode_session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: true,
        },
    };
    host.engine
        .say(GatewayId::LOCAL, &held, dispatched(Side::Prefill, 0), now);

    let to_turn = (overloaded_prefill + 1) % 3;
    let expected = (overloaded_prefill + 2) % 3;
    let turned = Arc::clone(&host.prefills[to_turn]);
    for seed in 0..8 {
        turned.set_status(WorkerStatus::Ready);
        let gates = RevalidationGates::new(3, 2, false, || {
            turned.set_status(WorkerStatus::NotReady);
        });
        let mut asks = host.asks(&classes, false);
        asks.0.facts = RequestFacts {
            seed,
            priority: 0,
            ..facts()
        };
        asks.1.admission = &gates;
        let second = host
            .engine
            .decide_under(GatewayId::LOCAL, &asks, now)
            .expect("second decision")
            .whole()
            .expect("whole second decision")
            .0;
        assert_eq!(
            host.picked(&second.decision).0,
            expected,
            "seed {seed}: must avoid both load-limit-overloaded {overloaded_prefill} and turned {to_turn}"
        );
        assert_eq!(gates.prefill_counts(), vec![1; 3], "seed {seed}");
        assert_eq!(gates.decode_counts(), vec![1; 2], "seed {seed}");
    }
}

#[test]
fn a_resting_pair_breaking_rest_into_liveness_fallback_uses_live_counts_on_both_sides() {
    use smg_worker::runtime::StallReason;

    for summed in [false, true] {
        let mut host = Host::under(
            (presets("round_robin", "round_robin"), Arc::default()),
            2,
            2,
        );
        with_optional_summary(&mut host, summed);
        assert!(host.decide(&OPEN, 0, None).pick().is_some());
        host.prefills[0].increment_load();
        let prefills: Vec<Arc<dyn Worker>> = host.prefills.to_vec();
        let gates = RevalidationGates::new(2, 2, false, || {
            for worker in &prefills {
                worker.set_stall(Some(StallReason::Unreachable));
            }
        });
        let decision = host.decide(&gates, 0, None);
        assert_eq!(
            host.picked(&decision).0,
            1,
            "summed={summed}: prefill liveness fallback must use live in-flight counts"
        );
        assert_eq!(gates.prefill_counts(), vec![1, 1], "summed={summed}");
        assert_eq!(gates.decode_counts(), vec![1, 1], "summed={summed}");

        let mut host = Host::under(
            (presets("round_robin", "round_robin"), Arc::default()),
            2,
            2,
        );
        with_optional_summary(&mut host, summed);
        assert!(host.decide(&OPEN, 0, None).pick().is_some());
        host.decodes[0].increment_load();
        let prefills: Vec<Arc<dyn Worker>> = host.prefills.to_vec();
        let gates = RevalidationGates::new(2, 2, false, || {
            for worker in &prefills {
                worker.set_stall(Some(StallReason::Unreachable));
            }
        });
        let decision = host.decide(&gates, 0, None);
        assert_eq!(
            host.picked(&decision).1,
            1,
            "summed={summed}: standing decode side must also receive live counts on liveness fallback"
        );
        assert_eq!(gates.prefill_counts(), vec![1, 1], "summed={summed}");
        assert_eq!(gates.decode_counts(), vec![1, 1], "summed={summed}");

        let mut host = Host::under(
            (presets("round_robin", "round_robin"), Arc::default()),
            2,
            2,
        );
        with_optional_summary(&mut host, summed);
        assert!(host.decide(&OPEN, 0, None).pick().is_some());
        host.decodes[0].increment_load();
        host.decodes[1].increment_load();
        let held = Target {
            id: worker_id(host.prefills[0].as_ref()),
            position: 0,
            pair: Some(Pair {
                decode_id: worker_id(host.decodes[0].as_ref()),
                decode_position: 0,
                ..Pair::default()
            }),
            ..Target::default()
        };
        let decodes: Vec<Arc<dyn Worker>> = host.decodes.to_vec();
        let stall_decodes = || {
            for worker in &decodes {
                worker.set_stall(None);
            }
            RevalidationGates::new(2, 2, true, || {
                for worker in &decodes {
                    worker.set_stall(Some(StallReason::Unreachable));
                }
            })
        };
        let uncounted_gates = stall_decodes();
        let uncounted = host.decide_vetoed(
            &uncounted_gates,
            (2, Some(&held)),
            Constraints::default(),
            [None, None],
            UNMASKED,
        );
        assert_eq!(
            host.picked(&uncounted),
            (0, 1),
            "summed={summed}: seed 2 uncounted tie picks decode 1"
        );
        let counted_gates = stall_decodes();
        let cx = Constraints {
            counted_on_decode: true,
            ..Constraints::default()
        };
        let counted =
            host.decide_vetoed(&counted_gates, (2, Some(&held)), cx, [None, None], UNMASKED);
        assert_eq!(
            host.picked(&counted),
            (0, 0),
            "summed={summed}: counted decode decrement must apply once when breaking rest"
        );
        host.decodes[0].increment_load();
        let counted_two_gates = stall_decodes();
        let counted_two = host.decide_vetoed(
            &counted_two_gates,
            (2, Some(&held)),
            cx,
            [None, None],
            UNMASKED,
        );
        assert_eq!(
            host.picked(&counted_two),
            (0, 1),
            "summed={summed}: [2, 1] with one decrement ties and picks decode 1, not 0"
        );
    }
}

#[test]
fn an_overloaded_decode_that_stalls_during_admission_is_excluded_when_overload_lifts() {
    use smg_worker::runtime::StallReason;

    for summed in [false, true] {
        let mut host = Host::under((presets("least_load", "least_load"), Arc::default()), 2, 2);
        with_optional_summary(&mut host, summed);
        host.decodes[0].set_overloaded(true);
        host.decodes[1].set_overloaded(true);
        host.decodes[1].increment_load();
        host.decodes[1].increment_load();
        let stalled = Arc::clone(&host.decodes[0]);
        let gates = RevalidationGates::new(2, 2, true, || {
            stalled.set_stall(Some(StallReason::Unreachable));
        });
        let decision = host.decide(&gates, 0, None);
        assert_eq!(
            host.picked(&decision).1,
            1,
            "summed={summed}: overloaded decode that stalled during has_room must be excluded"
        );
        assert_eq!(gates.prefill_counts(), vec![1, 1], "summed={summed}");
        assert_eq!(gates.decode_counts(), vec![1, 1], "summed={summed}");
    }
}

#[test]
fn an_unrelated_pools_publication_during_admission_causes_no_extra_worker_scan() {
    use std::{cell::Cell, sync::atomic::AtomicUsize};

    use smg_worker::test_support::{count_worker_reads, ready_worker};

    use crate::engine::records::RECORDS_WRITTEN;

    let reads = Arc::new(AtomicUsize::new(0));
    let mut host = Host::under((presets("least_load", "least_load"), Arc::default()), 8, 8);
    let wrapped_prefills: Arc<[Arc<dyn Worker>]> = host
        .prefills
        .iter()
        .map(|w| count_worker_reads(Arc::clone(w), Arc::clone(&reads)))
        .collect();
    let wrapped_decodes: Arc<[Arc<dyn Worker>]> = host
        .decodes
        .iter()
        .map(|w| count_worker_reads(Arc::clone(w), Arc::clone(&reads)))
        .collect();
    host.lists = [
        PublishedList::new(wrapped_prefills),
        PublishedList::new(wrapped_decodes),
    ];
    let unrelated = ready_worker("http://unrelated-a:8000", "other");
    let gates = RevalidationGates::new(8, 8, false, || {
        unrelated.set_status(WorkerStatus::NotReady);
    });
    reads.store(0, Ordering::Relaxed);
    assert!(host.decide(&gates, 0, None).pick().is_some());
    assert_eq!(
        reads.load(Ordering::Relaxed),
        16,
        "non-resting whole pass must read each worker once even when an unrelated pool publishes"
    );

    let mut rested = Host::under(
        (presets("round_robin", "round_robin"), Arc::default()),
        8,
        8,
    );
    with_optional_summary(&mut rested, true);
    assert!(rested.decide(&OPEN, 0, None).pick().is_some());
    let unrelated = ready_worker("http://unrelated-b:8000", "other");
    let gates = RevalidationGates::new(8, 8, false, || {
        unrelated.set_status(WorkerStatus::NotReady);
    });
    RECORDS_WRITTEN.with(|written| written.set(0));
    assert!(rested.decide(&gates, 1, None).pick().is_some());
    assert_eq!(
        RECORDS_WRITTEN.with(Cell::get),
        0,
        "resting summed pair must keep standing in O(1) when an unrelated pool publishes"
    );

    let drawn_reads = Arc::new(AtomicUsize::new(0));
    let mut drawn = Host::under(
        (presets("power_of_two", "power_of_two"), Arc::default()),
        8,
        8,
    );
    drawn.decodes[7].set_status(WorkerStatus::Draining);
    let drawn_prefills: Arc<[Arc<dyn Worker>]> = drawn
        .prefills
        .iter()
        .map(|w| count_worker_reads(Arc::clone(w), Arc::clone(&drawn_reads)))
        .collect();
    let drawn_decodes: Arc<[Arc<dyn Worker>]> = drawn
        .decodes
        .iter()
        .map(|w| count_worker_reads(Arc::clone(w), Arc::clone(&drawn_reads)))
        .collect();
    drawn.lists = [
        PublishedList::new(drawn_prefills),
        PublishedList::new(drawn_decodes),
    ];
    let unrelated = ready_worker("http://unrelated-c:8000", "other");
    let gates = RevalidationGates::new(8, 8, false, || {
        unrelated.set_status(WorkerStatus::NotReady);
    });
    drawn_reads.store(0, Ordering::Relaxed);
    RECORDS_WRITTEN.with(|written| written.set(0));
    assert!(drawn.decide(&gates, 0, None).pick().is_some());
    assert_eq!(
        drawn_reads.load(Ordering::Relaxed),
        16,
        "unsummarized power_of_two draw fallback must read each worker once with no availability scan"
    );
    assert_eq!(
        RECORDS_WRITTEN.with(Cell::get),
        16,
        "unsummarized power_of_two draw fallback must write each worker once"
    );
}

#[test]
fn a_resting_pair_recovering_during_admission_after_a_failed_draw_probe_stays_at_rest() {
    use std::cell::Cell;

    use crate::engine::records::RECORDS_WRITTEN;

    let places = [0u32, 1, 2, 3, 4, 5, 6, 7];
    let mut host = Host::under((presets("random", "random"), Arc::default()), 8, 8);
    with_optional_summary(&mut host, true);
    assert!(host
        .decide_among(
            &OPEN,
            0,
            None,
            Constraints::default(),
            [Some(&places), None]
        )
        .pick()
        .is_some());

    for (seed, prefill_places) in [(1, Some(&places[..])), (2, None)] {
        host.decodes[7].set_status(WorkerStatus::NotReady);
        let restore = Arc::clone(&host.decodes[7]);
        let gates = RevalidationGates::new(8, 8, true, || {
            restore.set_status(WorkerStatus::Ready);
        });
        RECORDS_WRITTEN.with(|written| written.set(0));
        let decision = host.decide_among(
            &gates,
            seed,
            None,
            Constraints::default(),
            [prefill_places, None],
        );
        assert!(decision.pick().is_some(), "seed={seed}");
        assert_eq!(
            RECORDS_WRITTEN.with(Cell::get),
            0,
            "seed={seed}: summary-backed recovery after failed draw probe must stay at rest"
        );
    }

    for prefill_summed in [false, true] {
        let mut fallback = Host::under((presets("random", "random"), Arc::default()), 8, 8);
        with_optional_summary(&mut fallback, false);
        if prefill_summed {
            let summary = smg_worker::runtime::PoolRoutingSummary::from_workers(&fallback.prefills);
            fallback.lists[0] =
                PublishedList::with_summary(Arc::clone(&fallback.prefills), summary);
        }
        fallback.decodes[7].set_status(WorkerStatus::NotReady);
        let restore = Arc::clone(&fallback.decodes[7]);
        let gates = RevalidationGates::new(8, 8, true, || {
            restore.set_status(WorkerStatus::Ready);
        });
        RECORDS_WRITTEN.with(|written| written.set(0));
        assert!(fallback
            .decide_among(
                &gates,
                0,
                None,
                Constraints::default(),
                [Some(&places), None]
            )
            .pick()
            .is_some());
        assert_eq!(
            RECORDS_WRITTEN.with(Cell::get),
            16,
            "prefill_summed={prefill_summed}: failed draw probe must write each worker once"
        );
    }
}
