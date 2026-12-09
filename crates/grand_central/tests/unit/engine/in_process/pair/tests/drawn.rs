//! A pair whose two sides pick of two, or pick under `random` or
//! `passthrough`, is decided by each side's draw where its request states
//! nothing beside its two lists. The cases here decide such a pair both
//! ways and hold the two answers together, and state the requests, the
//! lists and the documents the draw is not asked of.

use super::*;

/// No standing veto of the host on either list.
const UNMASKED: [[&[u32]; 2]; 2] = [[&[], &[]], [&[], &[]]];

/// The pair presets under `prefill` and `decode`, validated.
fn presets(prefill: &str, decode: &str) -> AppliedSpec {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("the pair presets");
    document.generation = 3;
    AppliedSpec::validate(&document).expect("a valid document")
}

/// Whether `engine` asks the pair of the request's binding by its draws
/// over lists of `rows`, in one kind of decision: one whose records rest
/// (`rests`), or one that reads them whole. The engine's question takes
/// the kind as its type's.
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

/// The engine's second word of a pair's draws over lists of `rows` and
/// of `classes`, for a request that states `facts` under `cx`
/// ([`Engine::pairs_drawn_over`]): in a decision that reads its records
/// whole, then in one whose records rest.
fn second_word_of(
    engine: &Engine,
    rows: [usize; 2],
    (facts, cx): (&RequestFacts<'_>, &Constraints<'_>),
    classes: &PartnerClasses,
) -> [bool; 2] {
    [false, true].map(|rests| engine.pairs_drawn_over(rests, rows, facts, cx, classes))
}

/// [`second_word_of`] a request that states nothing beside its lists,
/// over lists every prefill of which pairs with every decode.
fn second_word(engine: &Engine, rows: [usize; 2]) -> [bool; 2] {
    let plain = (&facts(), &Constraints::default());
    second_word_of(engine, rows, plain, &every(rows[0], rows[1] as u32))
}

/// The classes of 8 prefills and 8 decodes where a prefill pairs with the
/// decodes of its own parity: two partner classes a side.
fn two_classes() -> PartnerClasses {
    let partners = [[0, 2, 4, 6], [1, 3, 5, 7]];
    PartnerClasses::number(8, (0..8).map(|at| &partners[at % 2][..]))
}

/// A host of `prefills` and `decodes` whose two sides pick of two.
fn drawing(prefills: usize, decodes: usize) -> Host {
    let spec = presets("power_of_two", "power_of_two");
    Host::under((spec, Arc::default()), prefills, decodes)
}

#[test]
fn every_row_pairs_under_one_class_a_side_alone() {
    let all = every(8, 8);
    assert!(all.one_pair_over(8, 8));
    // A list longer than its classes holds a row of no class.
    assert!(!all.one_pair_over(9, 8));
    assert!(!all.one_pair_over(8, 9));
    // The second prefill pairs with the first decode alone: two classes.
    let narrowed = PartnerClasses::number(2, [&[0, 1][..], &[0][..]]);
    assert!(!narrowed.one_pair_over(2, 2));
}

/// A binding that names a canary is asked by no draw of its sides: a draw
/// is the binding's own profiles', and a pair of it may be its canary's.
/// The document's words of its drawn pairs say so at their one load, so no
/// pair's decision asks the binding. The same document less the canary is
/// asked by its draws, each preset in its own kind of decision.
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
        let canary = serde_json::json!({ "profiles": sides, "percent": 5 });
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
    // The engine's own word, asked first: its one byte. A pick of two
    // reads a count, so its decision's records never rest: it is asked
    // over records read whole, and a decision whose records rest is no
    // pick of two's.
    assert!(engine.pairs_drawn());
    // The engine's second word, behind the byte: the decision's kind and
    // the pair's floor. A decision whose records rest, and a list under
    // the floor on either side, are told no before the request is asked.
    assert_eq!(second_word(engine, [8, 8]), [true, false]);
    assert_eq!(second_word(engine, [7, 8]), [false, false]);
    assert_eq!(second_word(engine, [8, 7]), [false, false]);
    // The request's own words, the question's first line: a session key,
    // a column of its own, named rows and a number beside no places are
    // each told no at the second word, in either kind of decision. The
    // question says the same no by itself.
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
    // The lists' own fact, written where their classes were built: lists
    // of two partner classes a side are told no at the word, and so are
    // lists longer than their classes. No draw is tried over either.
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
    // A list under the floor of a pair's pick of two, on either side.
    assert!(!asked(&facts(), [7, 8], false));
    assert!(!asked(&facts(), [8, 7], false));
    // The floor is a pair's in any document: under the document of three
    // sides, whose encode side is a hash ring's, the pick of two's pair is
    // asked from the same eight rows a side.
    let side = "power_of_two";
    let three = PolicySpec::epd_presets("consistent_hashing", side, side).expect("the presets");
    let three = AppliedSpec::validate(&three).expect("a valid document");
    assert!(three.engine().pairs_drawn());
    assert_eq!(second_word(three.engine(), [8, 8]), [true, false]);
    for (rows, drawn) in [([8, 8], true), ([7, 8], false), ([8, 7], false)] {
        let yes = drawn_in(three.engine(), &facts(), &unsaid, rows, false, &plain);
        assert_eq!(yes, drawn, "three sides over {rows:?}");
    }
    // A request with a session key.
    assert!(!asked(&keyed(), [8, 8], false));
    // A pair of the two pickers whose draw is its pass's is asked from the
    // same floor of a pair, on either side, and in a decision whose
    // records rest alone: there no row of its lists carries a veto.
    for (prefill, decode) in [("random", "random"), ("passthrough", "random")] {
        let spec = presets(prefill, decode);
        let engine = spec.engine();
        assert!(engine.pairs_drawn(), "{prefill} and {decode}");
        // The second word says so of that kind alone: a decision that
        // reads its records whole, with a worker that is not available,
        // asks nothing more of such a document.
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
    // A pick of two on the other side reads a count: the binding's own
    // pair never rests, so such a picker's draw is not asked. Its side is
    // no pick of two either, and the pair is decided whole at every size.
    let spec = presets("random", "power_of_two");
    assert!(!spec.engine().pairs_drawn());
    assert_eq!(second_word(spec.engine(), [64, 64]), [false, false]);
    for (rows, rests) in [([8, 8], true), ([8, 16], false), ([16, 16], false)] {
        let drawn = drawn_in(spec.engine(), &facts(), &unsaid, rows, rests, &plain);
        assert!(!drawn, "random and a pick of two over {rows:?}");
    }
    // A scorer beside such a picker: its whole pass scores every row and
    // its trace names the best of them, which a draw never scores. The
    // profile's own word says no, and so does the engine's.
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
    // A rule that places a key by the fewest requests reads a count: the
    // binding's own pair does not rest, so its sides are not asked by
    // their draws in either kind of decision. Under a rule that assigns
    // at random the pair rests, and is asked in that kind.
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    let stock = manual.bindings[0].sessions.clone().expect("its rule");
    for (assignment, kinds) in [
        (Assignment::MinLoad, [false, false]),
        (Assignment::Random, [false, true]),
    ] {
        let mut ruled = PolicySpec::pair_presets("random", "random").expect("the pair presets");
        ruled.view.headers.clone_from(&manual.view.headers);
        let mut rule = stock.clone();
        (rule.assignment, rule.inflight_cap) = (assignment, u16::MAX);
        ruled.bindings[0].sessions = Some(rule);
        let spec = AppliedSpec::validate(&ruled).expect("a valid document");
        let engine = spec.engine();
        assert_eq!(engine.pairs_drawn(), kinds[1], "{assignment:?}");
        assert_eq!(second_word(engine, [8, 8]), kinds, "{assignment:?}");
        let asked =
            [false, true].map(|rests| drawn_in(engine, &facts(), &unsaid, [8, 8], rests, &plain));
        assert_eq!(asked, kinds, "{assignment:?}");
    }
    // A side that takes turns: the binding's byte says no, and a document
    // with no drawing pair says so at the engine's one byte.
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

/// A pair is asked by its draws under its own binding's word of rest, not
/// its document's. Beside a binding whose pair picks of two the pair of a
/// binding under `random` or `passthrough` is asked in a decision whose
/// records rest, and the pick of two's pair over records read whole, each
/// from a pair's one floor: eight rows a side in any document.
/// Each is refused in the other's kind of decision, by the engine's
/// question of the request's own binding.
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
        // A document of both kinds: the second word says yes in either
        // kind of decision, and the question of the request's own binding
        // answers behind it.
        assert_eq!(second_word(engine, [16, 16]), [true, true], "{mine}");
        let asked = |facts: &RequestFacts<'_>, rows, rests| {
            drawn_in(engine, facts, &unsaid, rows, rests, &plain)
        };
        let whole = [16, 16];
        let mine_asked = [asked(&facts(), whole, true), asked(&facts(), whole, false)];
        let other_asked = [asked(&other, whole, true), asked(&other, whole, false)];
        assert_eq!(mine_asked, [true, false], "{mine}: at rest alone");
        assert_eq!(other_asked, [false, true], "a pick of two: read whole");
        // Each pair keeps one floor: eight rows a side, where its draw
        // is its pass's and where it picks of two beside another profile.
        assert!(asked(&facts(), [8, 8], true), "{mine}");
        assert!(!asked(&facts(), [7, 8], true), "{mine}");
        assert!(asked(&other, [8, 8], false), "a pick of two");
        assert!(!asked(&other, [8, 7], false), "a pick of two");
    }
}

/// A pair under `random` or `passthrough` is decided by its draws beside
/// a binding whose pair picks of two, beside one whose stages score, and
/// under an encode side that scores: seed for seed the pair a document
/// that holds its binding alone names, with five records written and no
/// worker object read. The pick of two's own pair beside it is decided by
/// its draws as the whole pass decides it, two records a side.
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
            // What the object alone knows: no stage of the pair reads it.
            host.prefills[1].increment_load();
            host.decodes[2].increment_load();
            let beside_it = both_ways_writing(&host, 8, 8, 5);
            assert_eq!(alone, beside_it, "{mine} beside {what}");
        }
        let host = host_of(beside("power_of_two", mine), 16, 16);
        both_ways(&host, 16, 16);
    }
}

/// The pair of each of 256 seeds over `host`'s two lists, decided by its
/// draws and decided whole, the two answers of a seed held together: the
/// places every seed's pair names. The records a seed's first decision
/// writes say that its draws decided it: two a side under a pick of two.
fn both_ways(host: &Host, prefills: usize, decodes: usize) -> Vec<(usize, usize)> {
    both_ways_writing(host, prefills, decodes, 4)
}

/// [`both_ways`] for a pair whose draws write `records` records a
/// decision.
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
        RECORDS_WRITTEN.with(|written| written.set(0));
        let drawn =
            host.decide_vetoed((seed, None), Constraints::default(), [None, None], UNMASKED);
        // The records its draws name, whatever the lists hold: a pair
        // that fell to the whole pass writes every row of both lists.
        assert_eq!(
            RECORDS_WRITTEN.with(Cell::get),
            records,
            "seed {seed}: the pair is decided by its draws"
        );
        // Stating every prefill place forces a whole pass over the same pool.
        let whole = host.decide_vetoed(
            (seed, None),
            Constraints::default(),
            [Some(&every_prefill), None],
            UNMASKED,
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
        // Every load equal: the two rows a side draws tie, and the
        // request's seed orders them.
        let level = both_ways(&drawing(prefills, decodes), prefills, decodes);
        // Loads that differ: the less loaded of two rows leads, and two
        // rows of one load still tie.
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

/// A pick of two's pair keeps a pair's floor in any document: under the
/// document of three sides, whose encode side is a hash ring's, and beside
/// a binding whose pair is of another kind. From eight rows a side its
/// draws name, seed for seed, the pair its whole pass names, two records
/// written a side, and the pair a document of its binding alone names.
#[test]
fn a_pick_of_two_pair_beside_another_profile_is_decided_by_its_draws_from_eight_rows() {
    use super::binding_rest::beside;

    let side = "power_of_two";
    // Loads that differ: the less loaded of two rows leads.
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

/// A pair under `random` or `passthrough` on each side is decided by its
/// draws as the whole pass decides it. Where both lists stand no row is
/// refused, and such a picker's draw then hands out its pass's targets
/// row for row. The rows the draws name are written at rest, whatever the
/// lists hold, with no read of a worker object: a count the object alone
/// holds moves no pick. The prefill side writes one, the row the pair
/// names, and the decode side four, the pair's targets.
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
            // What the object alone knows: no stage of the pair reads it.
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

/// A pair under `random` or `passthrough` whose list holds a worker that
/// is not available is decided whole: its decision's records do not rest,
/// and the engine's word keeps it off the draw before anything is asked of
/// its request. Every record of both lists is written once, by the whole
/// pass, and the pair is the one the whole pass names from its start.
#[test]
fn a_pair_whose_draw_is_its_pass_is_decided_whole_where_its_records_do_not_rest() {
    use crate::engine::records::RECORDS_WRITTEN;

    let every_prefill: Vec<u32> = (0..8).collect();
    for (prefill, decode) in [("random", "random"), ("passthrough", "passthrough")] {
        let host = Host::under((presets(prefill, decode), Arc::default()), 8, 8);
        host.decodes[1].set_status(WorkerStatus::Draining);
        for seed in 0..256 {
            RECORDS_WRITTEN.with(|written| written.set(0));
            let decision =
                host.decide_vetoed((seed, None), Constraints::default(), [None, None], UNMASKED);
            assert_eq!(
                RECORDS_WRITTEN.with(Cell::get),
                16,
                "{prefill} and {decode}, seed {seed}: every record once"
            );
            assert_ne!(host.picked(&decision).1, 1, "seed {seed}: {decision:?}");
            let whole = host.decide_vetoed(
                (seed, None),
                Constraints::default(),
                [Some(&every_prefill), None],
                UNMASKED,
            );
            assert_eq!(format!("{decision:?}"), format!("{whole:?}"), "seed {seed}");
        }
    }
}

/// [`drawing`]'s host with each side's picker named: the count-first pick
/// of two is a form of the preset's profile, not a preset of its own.
fn drawing_by(picks: [&'static str; 2], prefills: usize, decodes: usize) -> Host {
    let mut document =
        PolicySpec::pair_presets("power_of_two", "power_of_two").expect("the pair presets");
    document.generation = 3;
    for (side, pick) in ["prefill", "decode"].into_iter().zip(picks) {
        let profile = document.profiles.get_mut(side).expect("the side's profile");
        profile.pick = pick.into();
    }
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    // The binding's byte: a pair of these two pickers is asked by its draws.
    let (unsaid, plain) = (pool(&[]), Constraints::default());
    let rows = [prefills, decodes];
    let draws = drawn_in(spec.engine(), &facts(), &unsaid, rows, false, &plain);
    assert!(draws, "{picks:?} over {prefills} and {decodes}");
    Host::under((spec, Arc::default()), prefills, decodes)
}

/// The count-first pick of two draws its two rows as the plain one does
/// and compares their requests in flight ahead of their scores. A pair
/// with it on both sides, or on one side beside the plain pick, is decided
/// by its draws as the whole pass decides it.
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
            // Every count equal: the two rows a side draws tie, and the
            // request's seed orders them.
            let level = both_ways(&drawing_by(picks, prefills, decodes), prefills, decodes);
            // Counts that differ: the row with fewer requests in flight
            // leads, and two rows of one count still tie.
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

/// [`drawing`]'s host with `least-requests` as each side's one scorer, as
/// a document of an operator's own writes it. The scorer reads each row it
/// is handed alone, so the binding's byte says that the pair is asked by
/// its draws.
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

/// A pair whose two sides pick of two by their requests in flight is
/// decided by its draws as the whole pass decides it, seed for seed, in a
/// pool where no place is refused: the whole pass hands a side's scorer the
/// two rows its picker's narrowing draws, the rows the draw hands it.
#[test]
fn a_pair_that_picks_of_two_by_requests_is_decided_by_its_draws_as_the_whole_pass_decides_it() {
    for (prefills, decodes) in [(8_usize, 8_usize), (16, 16), (64, 64)] {
        // Every count equal: the two rows a side draws tie, and the
        // request's seed orders them.
        let level = both_ways(&drawing_by_requests(prefills, decodes), prefills, decodes);
        // Counts that differ: the row with fewer requests in flight
        // leads, and two rows of one count still tie.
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

/// A snapshot of one report a worker of `host`, every queue empty.
fn reported(host: &Host) -> Arc<LoadSnapshot> {
    let report = |side: &str, at| {
        let url = format!("grpc://{side}-{at}:9000");
        (url, one_rank_load(0, 0.1, 1_000.0))
    };
    let prefills = (0..host.prefills.len()).map(|at| report("prefill", at));
    let decodes = (0..host.decodes.len()).map(|at| report("decode", at));
    LoadSnapshot::from_loads_for_test(prefills.chain(decodes).collect())
}

/// Each side of a drawn pair pays the records it wrote without its
/// list's rows toward its own list's conversion: two a decision. So a
/// list converts at the decision that brings its paid records to its
/// length, one of eight at the fourth and one of sixteen at the eighth,
/// whichever side holds which, and the decisions behind copy the rows.
#[test]
fn each_side_of_a_drawn_pair_pays_toward_its_own_lists_conversion() {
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
            let want = lengths.map(|length| u64::from(2 * decision >= u64::from(length)));
            assert_eq!(
                converted(),
                want,
                "lists of {lengths:?}, decision {decision}"
            );
        }
    }
}

#[test]
fn a_request_or_a_list_the_draw_is_not_asked_of_is_decided_whole() {
    use crate::engine::records::RECORDS_WRITTEN;

    let host = drawing(8, 8);
    let whole = |rows, decide: &dyn Fn() -> Decision| {
        RECORDS_WRITTEN.with(|written| written.set(0));
        let decision = decide();
        assert!(decision.pick().is_some(), "{decision:?}");
        assert_eq!(RECORDS_WRITTEN.with(Cell::get), rows);
    };
    // A retry: the host names a worker it just failed to reach.
    let failed = [worker_id(host.decodes[0].as_ref())];
    whole(16, &|| host.decide_excluding(5, None, &failed));
    // The host holds the request to places of its decode list.
    let every_prefill = [0, 1, 2, 3, 4, 5, 6, 7];
    let places = [Some(&every_prefill[..]), Some(&[1, 2, 3][..])];
    whole(16, &|| {
        host.decide_among(5, None, Constraints::default(), places)
    });
    // A prefill list under the floor of a pair's pick of two.
    let small = drawing(7, 8);
    whole(15, &|| small.decide(5, None));
    // A document whose sides do not pick of two.
    let turns = Host::under(
        (presets("round_robin", "round_robin"), Arc::default()),
        8,
        8,
    );
    whole(16, &|| turns.decide(5, None));
}

#[test]
fn a_retry_that_names_a_tried_worker_is_decided_whole() {
    use crate::engine::records::RECORDS_WRITTEN;

    let host = drawing(8, 8);
    let every_prefill = [0, 1, 2, 3, 4, 5, 6, 7];
    // A retry: the request names the prefill it tried. The whole pass
    // drops that row ahead of its two draws, which then stand over seven
    // rows: the draw of a side is not asked.
    let tried = [worker_id(host.prefills[3].as_ref())];
    for seed in 0..256 {
        let stated = || RequestFacts {
            seed,
            tried: &tried,
            ..facts()
        };
        RECORDS_WRITTEN.with(|written| written.set(0));
        let retried = host.decide_stated(
            (stated(), None),
            Constraints::default(),
            [None, None],
            UNMASKED,
        );
        assert_eq!(RECORDS_WRITTEN.with(Cell::get), 16);
        let whole = host.decide_stated(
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
    }
}

#[test]
fn a_pair_decided_by_its_draws_writes_two_records_a_side() {
    use crate::engine::records::RECORDS_WRITTEN;

    let host = drawing(8, 8);
    for seed in 0..256 {
        RECORDS_WRITTEN.with(|written| written.set(0));
        let decision = host.decide(seed, None);
        assert!(decision.pick().is_some());
        assert_eq!(RECORDS_WRITTEN.with(Cell::get), 4, "seed {seed}");
    }
}
