//! A pair whose two sides pick of two, or pick under `random` or
//! `passthrough`, is decided by each side's draw where its request states
//! nothing beside its two lists. The cases here decide such a pair both
//! ways and hold the two answers together, and state the requests, the
//! lists and the documents the draw is not asked of.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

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

/// An admission that counts what it is asked: each prefill's capacity bit
/// and each decode's room bit. The prefill at `refused` has no capacity
/// and the decode at `full` no room. It keeps the first place of each
/// list it is asked of, as that place and one.
#[derive(Debug, Default)]
struct Counted {
    places: AtomicU32,
    rooms: AtomicU32,
    refused: Option<usize>,
    full: Option<usize>,
    first: [AtomicU32; 2],
}

impl Counted {
    /// The capacity bits and the room bits asked.
    fn asked(&self) -> (u32, u32) {
        (
            self.places.load(Ordering::Relaxed),
            self.rooms.load(Ordering::Relaxed),
        )
    }

    /// The prefill and the decode it was asked of first.
    fn first_asked(&self) -> (usize, usize) {
        let [prefill, decode] = &self.first;
        let place = |first: &AtomicU32| first.load(Ordering::Relaxed) as usize - 1;
        (place(prefill), place(decode))
    }
}

/// The prefill and the decode the draws of `seed` name first over `host`,
/// read under an admission that refuses no place: a host that refuses one
/// of the two refuses a place those draws ask of.
fn named_first(host: &Host, seed: u64) -> (usize, usize) {
    let counted = Counted::default();
    assert!(host.decide(&counted, seed, None).pick().is_some());
    counted.first_asked()
}

/// An admission that turns its workers not ready while it answers, and
/// refuses no place: a host's call takes its own time, and a worker may
/// publish a veto inside it.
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

/// An admission that refuses the prefills and the decodes at the places
/// it names, and counts nothing.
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

/// The window a refused draw opens on its prefill list, as a case states
/// it: a tenth of a second of the decision clock, in microseconds.
const WINDOW_MICROS: u64 = 100_000;

/// Stamps the next decisions of `host` at `micros` behind `start`.
fn stamped_at(host: &Host, start: Instant, micros: u64) {
    *host.stamped.lock() = Some(start + Duration::from_micros(micros));
}

/// One decision of `host` under `admission`, drawing by `seed`, with the
/// records it wrote. The whole pass over 8 and 8 writes sixteen, or what
/// [`over_its_rows`] says where its rows stand. A pair decided by its
/// draws writes the rows they ask about ([`by_its_draws`]).
fn written_by(host: &Host, admission: &dyn PairAdmission, seed: u64) -> (u32, Decision) {
    use crate::engine::records::RECORDS_WRITTEN;

    RECORDS_WRITTEN.with(|written| written.set(0));
    let decision = host.decide(admission, seed, None);
    (RECORDS_WRITTEN.with(Cell::get), decision)
}

/// The records the whole pass of a pair under `preset` writes over 8 and 8
/// behind another whole pass of its thread, whose rows stand there. At
/// rest it writes none: the rows are kept as copied. The pick of two reads
/// a count, so all sixteen are read again.
fn over_its_rows(preset: &str) -> u32 {
    if preset == "power_of_two" {
        16
    } else {
        0
    }
}

/// Whether `written` records are a draw's over 8 and 8: the rows it asks
/// about, some and never all. The whole pass writes all or none, so the
/// count tells the two apart.
fn by_its_draws(written: u32) -> bool {
    (1..16).contains(&written)
}

/// Whether `written` records are those of a draw its host refused over 8
/// and 8 and of the whole pass behind it: every row of both lists once,
/// behind the rows the draw wrote, one at the least. How many a refused
/// draw writes is its picker's own rule: a pick of two ends at the row
/// refused, and a picker whose draw is its pass's draws on past it.
fn behind_a_refused_draw(written: u32) -> bool {
    written > 16
}

/// `decision` with `seed` in its trace. The whole pass behind a refused
/// draw decides under the request's seed masked, and its trace keeps the
/// request's seed: a request decided whole from its start under the masked
/// seed says the same in every other word.
fn traced_by(mut decision: Decision, seed: u64) -> Decision {
    match &mut decision {
        Decision::Pick(pick) => pick.trace.seed = seed,
        Decision::Shed(shed) => shed.trace.seed = seed,
        Decision::Queue(queue) => queue.trace.seed = seed,
    }
    decision
}

/// A decision asks its host of a place once: the answer is kept, and a
/// place asked again is answered from it. The whole pass behind a draw
/// that gave up stamps the places asked from the answers kept and asks the
/// host of every other place.
#[test]
fn a_place_is_asked_once_a_decision_and_its_answer_is_kept() {
    // The prefill at place 2 has no capacity and the decode at place 1 no
    // room, and the host counts what it is asked.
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
        // The draw: its host is asked of the place of each row it writes,
        // once, and of no other place.
        let counted = Counted::default();
        RECORDS_WRITTEN.with(|written| written.set(0));
        let drawn = host.decide_vetoed(
            &counted,
            (seed, None),
            Constraints::default(),
            [None, None],
            UNMASKED,
        );
        // The records its draws name, whatever the lists hold: a pair
        // that fell to the whole pass writes every row of both lists.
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
        // A host that holds the request to every place of its prefill
        // list narrows nothing, and its pair is decided whole: every
        // prefill's capacity bit is read.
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

/// A pair asked by its draws asks its host's admission of each row its
/// draws name. A pair at rest writes those rows ready, and a pair read
/// whole writes each from the state its list keeps while the list stands.
/// A worker that turns not ready while the admission answers takes no
/// part of the pair, in either kind: both lists are asked again behind the
/// draws, the draws' answer is dropped, and the whole pass behind it
/// reads every worker's object, as a decision that is not at rest does.
/// Every worker published available where the decision began.
#[test]
fn a_worker_that_turns_not_ready_inside_the_admission_takes_no_part_of_a_drawn_pair() {
    use crate::engine::records::RECORDS_WRITTEN;

    // The records a pair's draws write: five at rest, four of a pick of
    // two.
    for (preset, drawn) in [("random", 5), ("passthrough", 5), ("power_of_two", 4)] {
        let host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        // Every worker of both lists but the last of each.
        let turned = host.prefills[..7].iter().chain(&host.decodes[..7]);
        let turning = Turning(turned.cloned().collect());
        for seed in 0..32 {
            for worker in &turning.0 {
                worker.set_status(WorkerStatus::Ready);
            }
            // A first decision leaves each list's answer: the two stand.
            // The next one is the pair's draws'.
            assert!(host.decide(&OPEN, seed, None).pick().is_some());
            RECORDS_WRITTEN.with(|written| written.set(0));
            assert!(host.decide(&OPEN, seed, None).pick().is_some());
            let written = RECORDS_WRITTEN.with(Cell::get);
            assert_eq!(written, drawn, "{preset}: decided by its draws");
            let decision = host.decide(&turning, seed, None);
            assert_eq!(host.picked(&decision), (7, 7), "{preset}, seed {seed}");
        }
    }
}

/// A pair at rest whose host's admission refuses a place, under a picker
/// whose draw is its pass's. Its draws ask their host of the places they
/// name, each behind its record. Where they name no record of the refused
/// place the pair is theirs, five records written: the pair the same
/// draws name under a host that refuses nothing. Where a draw names the
/// refused place, the whole pass behind it writes every row of both lists
/// once and asks its host of every other place: no place is asked twice,
/// and the decision is the one a request decided whole from its start
/// names under the seed masked, the stream of that road
/// ([`REFUSED_DRAW_STREAM`]), with the request's seed in its trace. The
/// refused place is part of no pair. Under `passthrough` the draws name
/// the lists' first rows, so a place refused past them is never asked.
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
        // One prefill has no capacity, past the first rows and at the
        // first; then one decode has no room, the last and the third.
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
                // A refused draw sends its list's pairs to the whole pass
                // for one window. Each seed is stamped a window on, at
                // the end of the last one: its draws are asked.
                let window: u64 = windows.next().expect("a window");
                stamped_at(&host, start, window * WINDOW_MICROS);
                // A first decision leaves each list's answer: the two
                // stand, and the next decision's records rest.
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
                    // The draws named no record of the refused place.
                    drawn += 1;
                    assert_eq!(written, 5, "{case}: the draws' records");
                    let open = decided(&OPEN, seed, None);
                    assert_eq!(format!("{decision:?}"), format!("{open:?}"), "{case}");
                } else {
                    // A draw named the refused place: its records, and
                    // every row of both lists behind them.
                    whole += 1;
                    assert_eq!(asked.asked(), (8, 8), "{case}: a place is asked once");
                    assert!(behind_a_refused_draw(written), "{case}: {written}");
                    let again = gates();
                    // The whole pass behind a refused draw decides under
                    // the seed masked, a stream of its own, and its trace
                    // keeps the request's seed.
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

/// The picks of a pair whose host refuses one place a side spread level
/// over the places it admits. A seed's draws decide where they name no
/// record of a refused place, and the whole pass decides behind a draw
/// that names one. Over a run of seeds both roads are taken, each admitted
/// place of a side is picked alike, and a refused place never. Under
/// `random`, whose draws are their passes', and under a pick of two.
#[test]
fn a_pair_with_a_refused_place_spreads_its_picks_level_over_the_places_admitted() {
    const SEEDS: u64 = 7_000;
    // One prefill has no capacity and one decode no room.
    const REFUSED: usize = 3;
    const FULL: usize = 6;
    for preset in ["random", "power_of_two"] {
        let host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        let start = Instant::now();
        stamped_at(&host, start, 0);
        // A first decision leaves each list's answer: the two stand.
        assert!(host.decide(&OPEN, 0, None).pick().is_some());
        let (mut prefills, mut decodes) = ([0_u32; 8], [0_u32; 8]);
        let (mut drawn, mut whole) = (0, 0);
        for seed in 0..SEEDS {
            // A refused draw sends its list's pairs to the whole pass for
            // one window. Each seed is stamped a window on: its draws are
            // asked.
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
        // Seven places a side are admitted: a thousand picks each where
        // the spread is level.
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

/// The picks of a pair spread level over the places its host admits where
/// the host refuses four places of eight on one side. A draw that names a
/// refused place leaves the pair to the whole pass, which draws by a
/// stream of its own ([`REFUSED_DRAW_STREAM`]). By the seed as it came it
/// would read the values the refused draw read: under `random` two of the
/// four prefills admitted would take three picks of four. Each seed is
/// stamped a window on, so that each is asked by its draws. Under `random`
/// and under a pick of two, with the odd prefills refused and then the
/// odd decodes.
#[test]
fn a_pair_with_four_places_of_eight_refused_spreads_its_picks_level_over_the_other_four() {
    const SEEDS: u64 = 8_000;
    const ODD: &[usize] = &[1, 3, 5, 7];
    for preset in ["random", "power_of_two"] {
        for side in 0..2 {
            let host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
            let start = Instant::now();
            stamped_at(&host, start, 0);
            // A first decision leaves each list's answer: the two stand.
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
            // Both roads are taken, the whole pass behind a refused draw
            // by a seed in four at the least: the spread is of the two.
            let roads = format!("{preset}, side {side}: {whole} of {SEEDS} whole");
            assert!((SEEDS / 4..SEEDS).contains(&whole), "{roads}");
            // The side with four places refused: two thousand picks a
            // place admitted where the spread is level.
            for (place, &picked) in picks[side].iter().enumerate() {
                let case = format!("{preset}, side {side}: place {place} picked {picked}");
                if place % 2 == 1 {
                    assert_eq!(picked, 0, "{case}");
                } else {
                    assert!((1_800..=2_200).contains(&picked), "{case}");
                }
            }
            // The side its host refuses no place of: a thousand a place.
            for (place, &picked) in picks[1 - side].iter().enumerate() {
                let case = format!("{preset}, side {side}: open place {place} picked {picked}");
                assert!((850..=1_150).contains(&picked), "{case}");
            }
        }
    }
}

/// A pair decided whole behind a draw its host refused keeps the request's
/// seed in its trace: that pass decided under the seed masked
/// ([`REFUSED_DRAW_STREAM`]), and the mask is no word of the decision. So
/// the decision replays from its trace: the request decided again by its
/// trace's seed, a window on and under a host that answers alike, is
/// decided alike. A pair that pass sheds, whose host leaves no prefill
/// capacity, keeps the request's seed too. Under each kind of drawn pair,
/// with the even places of each side refused: the lists' first rows among
/// them, which the draws of `passthrough` name.
#[test]
fn a_pair_decided_whole_behind_a_refused_draw_keeps_the_request_s_seed_in_its_trace() {
    const EVEN: &[usize] = &[0, 2, 4, 6];
    const EVERY: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7];
    for preset in ["random", "passthrough", "power_of_two"] {
        let host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        let (start, mut windows) = (Instant::now(), 1..);
        stamped_at(&host, start, 0);
        // A first decision leaves each list's answer: the two stand.
        assert!(host.decide(&OPEN, 0, None).pick().is_some());
        // Each decision is stamped a window on: its draws are asked.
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
        // No prefill has capacity: the whole pass behind the refused draw
        // sheds. A decode's room is a soft bit, under which a pair lands.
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

/// [`drawing`]'s host with `fewest-sessions` as each side's one scorer, as
/// a document of an operator's own writes it. The scorer reads each row it
/// is handed alone, so the binding's byte says that the pair is asked by
/// its draws.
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

/// A pair whose two sides pick of two by their session keys is decided by
/// its draws as the whole pass decides it, seed for seed, in a pool where
/// no place is refused: the whole pass hands a side's scorer the two rows
/// its picker's narrowing draws, the rows the draw hands it. A decision
/// writes two records a side, each with its worker's count of keys, where
/// the whole pass counts the keys of every worker of both lists.
#[test]
fn a_pair_that_picks_of_two_by_sessions_is_decided_by_its_draws_as_the_whole_pass_decides_it() {
    for (prefills, decodes) in [(8_usize, 8_usize), (16, 16), (64, 64)] {
        // Every count equal: the two rows a side draws tie, and the
        // request's seed orders them.
        let level = both_ways(&drawing_by_sessions(prefills, decodes), prefills, decodes);
        // Counts that differ: the row that holds fewer keys leads, and
        // two rows of one count still tie.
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
    let host = drawing(8, 8);
    // The whole pass asks a prefill's capacity bit once at most.
    let whole = |decision: Decision, counted: &Counted| {
        let (places, _) = counted.asked();
        assert!(decision.pick().is_some(), "{decision:?}");
        assert!(places >= 7, "{places} capacity bits read by the whole pass");
        places
    };
    // A retry: the host names a worker it just failed to reach.
    let counted = Counted::default();
    let failed = [worker_id(host.decodes[0].as_ref())];
    let decision = host.decide_excluding(&counted, 5, None, &failed);
    assert!(whole(decision, &counted) <= 8);
    // The host holds the request to places of its decode list.
    let counted = Counted::default();
    let every_prefill = [0, 1, 2, 3, 4, 5, 6, 7];
    let places = [Some(&every_prefill[..]), Some(&[1, 2, 3][..])];
    let decision = host.decide_among(&counted, 5, None, Constraints::default(), places);
    assert!(whole(decision, &counted) <= 8);
    // A prefill list under the floor of a pair's pick of two.
    let small = drawing(7, 8);
    let counted = Counted::default();
    let decision = small.decide(&counted, 5, None);
    assert_eq!(whole(decision, &counted), 7);
    // A document whose sides do not pick of two.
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

/// A pair whose host refuses one place, under a pick of two. Its draws ask
/// their host of the places they name. Where they name no record of the
/// refused place the pair is theirs: the pair the same draws name under a
/// host that refuses nothing. Where a draw names the refused place the
/// whole pass decides and asks every place once, the draws' among them:
/// its pair is the one a request decided whole from its start names under
/// the seed masked, the stream of that road ([`REFUSED_DRAW_STREAM`]),
/// with the request's seed in its trace. The refused place is part of no
/// pair.
#[test]
fn a_pair_with_a_refused_place_is_its_draws_where_they_name_no_record_of_it() {
    let host = drawing(8, 8);
    let every_prefill: Vec<u32> = (0..8).collect();
    let (start, mut windows) = (Instant::now(), 0..);
    let decided = |admission: &Counted, seed: u64, places: Option<&[u32]>| {
        let cx = Constraints::default();
        host.decide_vetoed(admission, (seed, None), cx, [places, None], UNMASKED)
    };
    // The last decode has no room; then one prefill has no capacity.
    for (refused, full) in [(None, Some(7)), (Some(3), None)] {
        let gates = || Counted {
            refused,
            full,
            ..Counted::default()
        };
        let (mut drawn, mut whole) = (0, 0);
        for seed in 0..256 {
            // Each seed is stamped at the end of the window a refused
            // draw before it opened: its draws are asked.
            let window: u64 = windows.next().expect("a window");
            stamped_at(&host, start, window * WINDOW_MICROS);
            let asked = gates();
            let decision = decided(&asked, seed, None);
            assert!(decision.pick().is_some(), "seed {seed}: {decision:?}");
            let (prefill, decode) = host.picked(&decision);
            assert_ne!(Some(prefill), refused, "seed {seed}: {decision:?}");
            assert_ne!(Some(decode), full, "seed {seed}: {decision:?}");
            if asked.asked() == (2, 2) {
                // The draws named no record of the refused place.
                drawn += 1;
                let open = decided(&Counted::default(), seed, None);
                assert_eq!(format!("{decision:?}"), format!("{open:?}"), "seed {seed}");
            } else {
                // A draw named the refused place, and the whole pass asked
                // its host of every other place.
                whole += 1;
                assert_eq!(asked.asked(), (8, 8), "seed {seed}: a place is asked once");
                let again = gates();
                // The whole pass behind a refused draw decides under the
                // seed masked, a stream of its own, and its trace keeps
                // the request's seed.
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

/// An admission that refuses no place and lays one request on `worker` at
/// the first place it is asked of: a host whose answer moves a load.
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
    // The draw asks its host of a place behind that place's row and
    // ahead of the rows it writes later; the whole pass writes every row
    // and asks behind them. So a load the host lays at its first answer
    // is read by a draw's later row alone: the prefill a seed picks at
    // level loads loses its tie where its row is the second its draw
    // writes. Decided whole, no seed moves its pick.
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
fn a_pair_with_a_worker_that_is_not_available_asks_its_places_behind_its_rows() {
    // A list with a worker whose published state is not available leaves
    // the draw before the host is asked: its whole pass writes every row
    // and asks behind them, as for a pair no draw is asked of. So a load
    // the host lays at its first answer is read by no row, and no seed
    // moves its pick.
    let host = drawing(8, 8);
    host.decodes[7].set_status(WorkerStatus::Draining);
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
        let whole = host.decide_vetoed(
            &loading,
            (seed, None),
            Constraints::default(),
            [None, None],
            UNMASKED,
        );
        host.prefills[prefill].decrement_load();
        assert_eq!(
            host.picked(&whole).0,
            prefill,
            "seed {seed}: the prefill loaded as its gates were read lost its pick"
        );
    }
}

#[test]
fn a_pair_decided_by_its_draws_writes_two_records_a_side() {
    // The draw writes the two rows a side its seed's stream names, and
    // decides where its host refuses none of them: four records, also
    // under a host whose one full decode no draw names. A draw that names
    // the full decode ends at that record, its third or its fourth, and
    // the whole pass behind it writes every row of both lists. So the
    // count of the records a decision writes tells the two apart.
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
        // The refused pair opens a window on its prefill list. Each seed
        // is stamped at the end of the last one's: its draws are asked.
        stamped_at(&host, start, seed * WINDOW_MICROS);
        drawn.insert(written(&Counted::default(), seed));
        refused.insert(written(&full, seed));
    }
    assert_eq!(drawn, BTreeSet::from([4]), "a drawn pair's records");
    let under_a_full_decode = BTreeSet::from([4, 19, 20]);
    assert_eq!(refused, under_a_full_decode, "under a full decode");
}

/// A draw its host's admission refuses opens a window on its prefill
/// list, a tenth of a second behind that request's instant. A decision
/// stamped inside it is told no ahead of the road to its draws, though
/// its host admits every place again: the whole pass decides it over the
/// rows the refusal's own pass left ([`over_its_rows`]) and asks each
/// place once, and its pick is the one a request decided whole from its
/// start names, over a run of seeds and to the window's last instant. At
/// the window's end a host that admits is drawn again. Under each kind of
/// drawn pair: the two whose draws are their passes' and the pick of
/// two's.
#[test]
fn a_refused_draw_leaves_its_list_s_pairs_to_the_whole_pass_for_one_window() {
    let every_prefill: Vec<u32> = (0..8).collect();
    for preset in ["random", "passthrough", "power_of_two"] {
        let host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        let start = Instant::now();
        stamped_at(&host, start, 0);
        // A first decision leaves each list's answer: the two stand.
        assert!(host.decide(&OPEN, 0, None).pick().is_some());
        let (written, _) = written_by(&host, &OPEN, 0);
        assert!(by_its_draws(written), "{preset}: {written} by its draws");
        // The refusal, a millisecond on: the prefill the seed's draws
        // name first has no capacity. The draws give up behind that
        // record, and the whole pass behind them writes every row.
        let refusing = Counted {
            refused: Some(named_first(&host, 0).0),
            ..Counted::default()
        };
        stamped_at(&host, start, 1_000);
        let (written, _) = written_by(&host, &refusing, 0);
        assert!(behind_a_refused_draw(written), "{preset}: {written}");
        assert_eq!(refusing.asked(), (8, 8), "{preset}: a place once");
        // Inside the window, from the refusal's own instant on.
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
        // The window's last instant, and its end.
        stamped_at(&host, start, 1_000 + WINDOW_MICROS - 1);
        let (written, _) = written_by(&host, &OPEN, 0);
        let whole = over_its_rows(preset);
        assert_eq!(written, whole, "{preset}: the window's last instant");
        stamped_at(&host, start, 1_000 + WINDOW_MICROS);
        let (written, _) = written_by(&host, &OPEN, 0);
        assert!(by_its_draws(written), "{preset}: {written} at its end");
    }
}

/// A decision stamped at a window's end is asked by its draws again.
/// Where its host still refuses a place, that draw opens the window anew
/// from its own instant: a decision stamped inside the second window is
/// the whole pass's though its host admits again, and one stamped at the
/// second window's end is drawn.
#[test]
fn a_draw_refused_at_its_window_s_end_opens_the_window_anew() {
    for preset in ["random", "passthrough", "power_of_two"] {
        let host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        let start = Instant::now();
        stamped_at(&host, start, 0);
        assert!(host.decide(&OPEN, 0, None).pick().is_some());
        // At each refusal the decode its seed's draws name first has no
        // room: the draws give up behind that record, and the whole pass
        // behind them writes every row.
        let refusing = |decode: usize| Counted {
            full: Some(decode),
            ..Counted::default()
        };
        let decodes = [1, 2].map(|seed| named_first(&host, seed).1);
        let first = refusing(decodes[0]);
        let (written, _) = written_by(&host, &first, 1);
        assert!(behind_a_refused_draw(written), "{preset}: {written}");
        assert_eq!(first.asked(), (8, 8), "{preset}: a place once");
        // The first window's end: the draw is asked, and refused again.
        stamped_at(&host, start, WINDOW_MICROS);
        let second = refusing(decodes[1]);
        let (written, _) = written_by(&host, &second, 2);
        assert!(behind_a_refused_draw(written), "{preset}: {written}");
        assert_eq!(second.asked(), (8, 8), "{preset}: a place once");
        // The second window stands from that instant to its last one.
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

/// A refused draw's window is its own prefill list's. Another prefill
/// list over the same decodes is asked by its draws meanwhile, and so is
/// a list made anew of the refused list's own workers, as a registry
/// publishes one at a membership change: its records are new, and hold
/// no window. The refused list's own pairs stay the whole pass's.
#[test]
fn a_refused_draw_s_window_is_its_own_prefill_list_s() {
    for preset in ["random", "passthrough", "power_of_two"] {
        let mut host = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        let start = Instant::now();
        stamped_at(&host, start, 0);
        assert!(host.decide(&OPEN, 0, None).pick().is_some());
        // The prefill the seed's draws name first has no capacity.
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
        // Another prefill list, of other workers, over the same decodes.
        let others = Host::under((presets(preset, preset), Arc::default()), 8, 8);
        let another = PublishedList::new(Arc::clone(&others.prefills));
        let refused = std::mem::replace(&mut host.lists[0], another);
        stamped_at(&host, start, 2_000);
        assert!(host.decide(&OPEN, 3, None).pick().is_some());
        let (written, _) = written_by(&host, &OPEN, 4);
        assert!(by_its_draws(written), "{preset}: another list, {written}");
        // The refused list's workers, published as a new list.
        host.lists[0] = PublishedList::new(Arc::clone(&host.prefills));
        stamped_at(&host, start, 3_000);
        assert!(host.decide(&OPEN, 5, None).pick().is_some());
        let (written, _) = written_by(&host, &OPEN, 6);
        assert!(by_its_draws(written), "{preset}: a list anew, {written}");
        // The refused list itself, still inside its window. The rows in
        // the thread are a draw's now: the whole pass writes every record.
        host.lists[0] = refused;
        stamped_at(&host, start, 4_000);
        let (written, _) = written_by(&host, &OPEN, 7);
        assert_eq!(written, 16, "{preset}: the refused list's window stands");
    }
}

/// An admission whose prefill at every eighth place has no capacity, if
/// `prefills` says so, and whose decode at every eighth place has no room.
/// It counts the places it refuses.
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

/// A pick of two draws again past a full decode, so no decision is the whole pass's.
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

/// The pick-of-two pair the cases below decide, over `places` a side.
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

/// Past full places each decision is its draws', and a side's picks spread level over its open places.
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
    // Fourteen open places a side: a thousand picks each, within 15 %.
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

/// Two drawn decodes that tie are ordered by no value the draws past a full place read.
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

/// With every prefill full the draws give up, and the pair is shed by the whole pass as before.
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

/// From sixteen places, draws that give up behind a full place still send the list's next pairs to the whole pass.
#[test]
fn a_give_up_over_sixteen_places_opens_the_window() {
    const PLACES: usize = 16;
    let host = drawing_over(PLACES);
    let (_, shed) = written_by(&host, &Gates(|_| false, |_| true), 1);
    assert!(prefills_full(&shed), "{shed:?}");
    let (written, _) = written_by(&host, &OPEN, 2);
    assert_eq!(written, 2 * PLACES as u32, "inside the window");
}

/// An admission that refuses every eighth place of the sides it names, and
/// says whether a draw asked it of such a place on each side.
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

/// The pick-of-two pair over 16 places a side, whose prefill profile keeps
/// `has-capacity` and whose decode profile keeps `has-room` where `kept` says.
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

/// Where the draws decide a pair, they pick as the whole pass does under every filter and fullness.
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

/// A draw that meets a full place no filter of its side reads writes its four records alone.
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

/// A prefill draw that went past a full prefill counts no survivors.
#[test]
fn a_prefill_draw_past_a_full_prefill_counts_no_survivors() {
    let host = drawing_over(16);
    let first_full = Gates(|prefill| prefill != 0, |_| true);
    let (written, decision) = written_by(&host, &first_full, 6);
    assert!(written < 32, "{written} records written");
    assert_eq!(decision.trace().survivors.get(), None, "{decision:?}");
}

/// What the engine says a pair reads of its lists
/// ([`Engine::worker_reads`]) is what a pair's placing reads. A pair that
/// picks of two under a scorer that reads a row alone is decided by its
/// draws: the host is asked of the places they name and of no other. Under
/// `prefix-affinity` a request reads the workers its host lists, and the
/// pair is decided over its two lists whole: the host is asked of every
/// prefill. The engine words each of the two as its row says.
#[test]
fn a_pair_reads_its_lists_as_the_engine_says_of_its_profiles() {
    for (scorer, draws) in [("least-requests", true), ("prefix-affinity", false)] {
        let document = PolicySpec::pair_presets("power_of_two", "power_of_two");
        let mut document = document.expect("the pair presets");
        document.generation = 3;
        for side in ["prefill", "decode"] {
            let profile = document.profiles.get_mut(side).expect("the side's profile");
            profile.score = vec![scorer.into()];
        }
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        let said = spec.engine().worker_reads().to_string();
        let whole = said.matches("every worker of its side.").count();
        let drawn = said.matches("draws, in lists of 8 workers or more").count();
        let rows = if draws { (0, 2) } else { (2, 0) };
        assert_eq!((whole, drawn), rows, "{scorer}: {said}");
        let host = Host::under((spec, Arc::default()), 16, 16);
        let counted = Counted::default();
        let decision = host.decide(&counted, 5, None);
        assert!(decision.pick().is_some(), "{scorer}: {decision:?}");
        let (places, _) = counted.asked();
        assert_eq!(places < 16, draws, "{scorer}: {places} capacity bits read");
    }
}
