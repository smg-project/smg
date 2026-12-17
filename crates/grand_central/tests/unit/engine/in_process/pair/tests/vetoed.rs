//! Each side's vetoes index only its own list, including for decisions without a lease.
//! When a side is fully masked, the pair default or the later decode's all-vetoed rule can
//! lift liveness as a last resort. Holds still apply. A fully held side sheds at `healthy`.

use std::sync::atomic::AtomicU64;

use super::*;
use crate::engine::{decision::LiftedVeto, framework::DecisionScope, view::Header};

/// Prefill then decode, each with stalled places followed by held places.
type Vetoes<'a> = [[&'a [u32]; 2]; 2];

const NONE: Vetoes<'static> = [[&[], &[]], [&[], &[]]];

/// Check alternates as well as the first target for veto violations.
fn note<const P: usize, const D: usize>(seen: &mut ([bool; P], [bool; D]), decision: &Decision) {
    let targets = named(decision);
    assert!(!targets.is_empty(), "no pick: {decision:?}");
    for target in targets {
        seen.0[target.position as usize] = true;
        let pair = target.pair.expect("a pair");
        seen.1[pair.decode_position as usize] = true;
    }
}

#[test]
fn each_sides_vetoes_mask_that_sides_list_alone() {
    let host = Host::of(3, 3);
    let vetoes: Vetoes<'_> = [[&[1], &[]], [&[2], &[]]];
    let free = Constraints::default();
    let mut seen = ([false; 3], [false; 3]);
    for seed in 0..64 {
        let decision = host.decide_vetoed(&OPEN, (seed, None), free, [None; 2], vetoes);
        note(&mut seen, &decision);
    }
    assert_eq!(seen, ([true, false, true], [true, true, false]));

    let (classes, now) = (every(3, 3), Instant::now());
    let mut seen = ([false; 3], [false; 3]);
    for seed in 0..64 {
        let mut stated = host.asks_by(&classes, (seed, false), None);
        stated.1.prefill_stalled = &[1];
        stated.1.decode_stalled = &[2];
        let decided = host.engine.decide_without_lease(&stated, now);
        let (decision, _) = decided.expect("a decision");
        note(&mut seen, &decision);
    }
    assert_eq!(seen, ([true, false, true], [true, true, false]));
}

/// Mask places each preset actually picked, including picks made by the sessions assignment.
#[test]
fn a_masked_place_is_in_no_pick_under_any_pair_preset() {
    use crate::document::spec::PRESETS;
    let free = Constraints::default();
    for name in PRESETS {
        let mut document = PolicySpec::pair_presets(name, name).expect("presets");
        document.generation = 3;
        let spec = AppliedSpec::validate(&document).unwrap_or_else(|err| panic!("{name}: {err}"));
        let host = Host::under((spec, Arc::default()), 4, 4);
        let named_under = |vetoes: Vetoes<'_>| {
            let mut seen = ([false; 4], [false; 4]);
            for seed in 0..32 {
                let decision = host.decide_vetoed(&OPEN, (seed, None), free, [None; 2], vetoes);
                note(&mut seen, &decision);
            }
            seen
        };
        let lowest = |seen: [bool; 4]| seen.iter().position(|&seen| seen).expect("a place");
        let unmasked = named_under(NONE);
        let (prefill, decode) = (lowest(unmasked.0), lowest(unmasked.1));
        let (on_prefill, on_decode) = ([prefill as u32], [decode as u32]);
        for held in [false, true] {
            let (holds_prefill, holds_decode): (&[u32], &[u32]) = if held {
                (&on_prefill, &on_decode)
            } else {
                (&[], &[])
            };
            let vetoes: Vetoes<'_> = [[&on_prefill, holds_prefill], [&on_decode, holds_decode]];
            let masked = named_under(vetoes);
            assert!(!masked.0[prefill], "{name}, held {held}: the prefill");
            assert!(!masked.1[decode], "{name}, held {held}: the decode");
        }
    }
}

#[test]
fn a_sides_mask_is_read_among_that_sides_places() {
    let host = Host::of(3, 3);
    let places = [Some(&[0, 1][..]), Some(&[1, 2][..])];
    let vetoes: Vetoes<'_> = [[&[1], &[]], [&[2], &[]]];
    let mut seen = ([false; 3], [false; 3]);
    for seed in 0..32 {
        let free = Constraints::default();
        let decision = host.decide_vetoed(&OPEN, (seed, None), free, places, vetoes);
        note(&mut seen, &decision);
    }
    assert_eq!(seen, ([true, false, false], [false, true, false]));
}

/// Only the places and mask override request constraints. Exclusions survive both calls.
#[test]
fn a_sides_mask_keeps_what_the_request_states() {
    let host = Host::under(presets("round_robin"), 1, 3);
    let excluded = [worker_id(host.decodes[0].as_ref())];
    let stated = Constraints {
        excluded: &excluded,
        ..Constraints::default()
    };
    let vetoes: Vetoes<'_> = [[&[], &[]], [&[2], &[]]];
    let held = prefill_alone(worker_id(host.prefills[0].as_ref()));
    for seed in 0..16 {
        let first = host.decide_vetoed(&OPEN, (seed, None), stated, [None; 2], vetoes);
        assert_eq!(host.picked(&first).1, 1, "seed {seed}");
        let again = host.decide_vetoed(&OPEN, (seed, Some(&held)), stated, [None; 2], vetoes);
        assert_eq!(host.picked(&again).1, 1, "seed {seed}, asked again");
    }
}

/// When the prefill run sheds here, the pair default retries the refused pool.
#[test]
fn a_side_masked_whole_is_paired_past_its_mask_and_never_onto_a_hold() {
    let host = Host::of(2, 2);
    let (all, first): (&[u32], &[u32]) = (&[0, 1], &[0]);
    let free = Constraints::default();
    let named = |vetoes: Vetoes<'_>| {
        let mut seen = ([false; 2], [false; 2]);
        for seed in 0..16 {
            let decision = host.decide_vetoed(&OPEN, (seed, None), free, [None; 2], vetoes);
            note(&mut seen, &decision);
            assert_eq!(decision.trace().lifted, LiftedVeto::Liveness, "{vetoes:?}");
        }
        seen
    };
    let (prefills, decodes) = (0, 1);
    for side in [prefills, decodes] {
        let on = |holds: &'static [u32]| -> Vetoes<'static> {
            let mut vetoes = NONE;
            vetoes[side] = [&[0, 1], holds];
            vetoes
        };
        named(on(&[]));
        let seen = named(on(first));
        let of_side = if side == prefills { seen.0 } else { seen.1 };
        assert_eq!(of_side, [false, true], "side {side}");
        let decision = host.decide_vetoed(&OPEN, (1, None), free, [None; 2], on(all));
        let shed = (ShedReason::NoEndpoints, "healthy");
        assert_eq!(shed_for(&decision), shed, "side {side}");
    }
}

/// A hold added between calls does not prevent lookup of the sent prefill.
#[test]
fn the_decode_asked_again_reads_the_decode_sides_mask_alone() {
    let host = Host::of(2, 3);
    let (sent, _) = host.picked(&host.decide(&OPEN, 3, None));
    let held = prefill_alone(worker_id(host.prefills[sent].as_ref()));
    let on_sent = [sent as u32];
    let vetoes: Vetoes<'_> = [[&on_sent, &on_sent], [&[0, 2], &[]]];
    let mut seen = ([false; 2], [false; 3]);
    for seed in 0..16 {
        let free = Constraints::default();
        let again = host.decide_vetoed(&OPEN, (seed, Some(&held)), free, [None; 2], vetoes);
        note(&mut seen, &again);
        assert_eq!(again.trace().lifted, LiftedVeto::None, "seed {seed}");
    }
    let mut sent_alone = [false; 2];
    sent_alone[sent] = true;
    assert_eq!(seen, (sent_alone, [false, true, false]));
}

/// With alternatives available, a new veto prevents round robin from keeping the first decode.
#[test]
fn a_decode_held_back_between_the_two_calls_is_not_kept() {
    let host = Host::under(presets("round_robin"), 1, 3);
    let free = Constraints::default();
    for seed in 0..6 {
        let held = first_target(&host.decide(&OPEN, seed, None));
        let chosen = held.pair.expect("a decode").decode_position;
        let kept = host.decide_vetoed(&OPEN, (seed, Some(&held)), free, [None; 2], NONE);
        assert_eq!(host.picked(&kept).1, chosen as usize, "seed {seed}");
        let on_chosen = [chosen];
        for holds in [&[][..], &on_chosen[..]] {
            let vetoes: Vetoes<'_> = [[&[], &[]], [&on_chosen, holds]];
            let again = host.decide_vetoed(&OPEN, (seed, Some(&held)), free, [None; 2], vetoes);
            let mut seen = ([false; 1], [false; 3]);
            note(&mut seen, &again);
            assert!(!seen.1[chosen as usize], "seed {seed}: {again:?}");
        }
    }
}

#[test]
fn a_hold_keeps_its_place_out_where_the_rule_lifts_the_decodes_mask() {
    let host = Host::of(1, 3);
    let held = prefill_alone(worker_id(host.prefills[0].as_ref()));
    let all: &[u32] = &[0, 1, 2];
    let free = Constraints::default();
    let one_held: Vetoes<'_> = [[&[], &[]], [all, &[1]]];
    let mut seen = ([false; 1], [false; 3]);
    for seed in 0..32 {
        let again = host.decide_vetoed(&OPEN, (seed, Some(&held)), free, [None; 2], one_held);
        note(&mut seen, &again);
        assert_eq!(again.trace().lifted, LiftedVeto::Liveness, "seed {seed}");
    }
    assert_eq!(seen.1, [true, false, true]);
    let all_held: Vetoes<'_> = [[&[], &[]], [all, all]];
    let again = host.decide_vetoed(&OPEN, (1, Some(&held)), free, [None; 2], all_held);
    assert_eq!(shed_for(&again), (ShedReason::NoEndpoints, "healthy"));
}

/// A request mask describes one list, but a pair needs two. A zero subset hint fails first.
#[test]
fn a_pairs_request_that_states_a_mask_of_its_own_is_declined_under_the_places_name() {
    let host = Host::of(2, 2);
    let declined = (ShedReason::PolicyDeclined, "places");
    let held = prefill_alone(worker_id(host.prefills[0].as_ref()));
    let free = Constraints::default();
    let stated: [(&[u32], &[u32]); 3] = [(&[1], &[]), (&[1], &[1]), (&[], &[1])];
    for (stalled, holds) in stated {
        let own = Constraints {
            stalled,
            held: holds,
            ..free
        };
        let first = host.decide_vetoed(&OPEN, (1, None), own, [None; 2], NONE);
        assert_eq!(shed_for(&first), declined, "{stalled:?} {holds:?}");
        let again = host.decide_vetoed(&OPEN, (1, Some(&held)), own, [None; 2], NONE);
        assert_eq!(shed_for(&again), declined, "{stalled:?} {holds:?}");
        let hinted = Constraints {
            subset_hint: Some(0),
            ..own
        };
        let first = host.decide_vetoed(&OPEN, (1, None), hinted, [None; 2], NONE);
        assert_eq!(shed_for(&first), (ShedReason::NoEndpoints, SUBSET_HINT));
    }
    let first = host.decide_vetoed(&OPEN, (1, None), free, [None; 2], NONE);
    assert!(first.pick().is_some(), "{first:?}");
}

/// Stalled positions and their breaker bits at the last scope opening.
type Seen = Arc<Mutex<Vec<(u32, bool)>>>;

/// Plugins read the rows' own fields. For profiles exposing rows, the engine declines a mask
/// beside them. Each masked row must show `stalled`, plus `breaker_open` if held.
#[derive(Debug)]
struct Shown(Seen, Arc<AtomicU64>);

impl Filter for Shown {
    fn name(&self) -> &'static str {
        "shown-rows"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

impl DecisionScope for Shown {
    fn open(&self, _: &RequestFacts<'_>, rows: &[Candidate], _: &PoolFacts<'_>) {
        self.1.fetch_add(1, Ordering::Relaxed);
        let doubted = rows.iter().filter(|row| row.health.stalled);
        let bits = doubted.map(|row| (row.position, row.health.breaker_open));
        *self.0.lock() = bits.collect();
    }

    fn close(&self) {}
}

fn showing(side: &str) -> (Host, Seen) {
    let seen = Seen::default();
    let kept = Arc::clone(&seen);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("shown-rows", move || {
            Box::new(Shown(Arc::clone(&kept), Arc::default()))
        })
        .expect("a free filter name");
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = presets.expect("the pair presets");
    document.generation = 3;
    let profile = document.profiles.get_mut(side).expect("the side's profile");
    profile.filter.push("shown-rows".into());
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    let spec = spec.expect("a valid document");
    (Host::under((spec, Arc::default()), 2, 3), seen)
}

#[test]
fn a_decode_side_that_shows_its_rows_is_handed_its_mask_in_them() {
    let (host, seen) = showing("decode");
    let free = Constraints::default();
    let shown = || std::mem::take(&mut *seen.lock());
    let decodes: Vetoes<'_> = [[&[], &[]], [&[0, 2], &[2]]];
    let mut named_by = ([false; 2], [false; 3]);
    for seed in 0..8 {
        let first = host.decide_vetoed(&OPEN, (seed, None), free, [None; 2], decodes);
        note(&mut named_by, &first);
        assert_eq!(shown(), [(0, false), (2, true)], "seed {seed}");
    }
    assert_eq!(named_by, ([true; 2], [false, true, false]));
    // The prefill mask stays separate because that profile does not expose its rows.
    let prefills: Vetoes<'_> = [[&[0], &[]], [&[], &[]]];
    let mut named_by = ([false; 2], [false; 3]);
    for seed in 0..8 {
        let first = host.decide_vetoed(&OPEN, (seed, None), free, [None; 2], prefills);
        note(&mut named_by, &first);
        assert_eq!(shown(), [], "seed {seed}");
    }
    assert!(!named_by.0[0] && named_by.0[1]);
    let held = prefill_alone(worker_id(host.prefills[1].as_ref()));
    let again = host.decide_vetoed(&OPEN, (1, Some(&held)), free, [None; 2], decodes);
    let mut named_by = ([false; 2], [false; 3]);
    note(&mut named_by, &again);
    assert_eq!(named_by, ([false, true], [false, true, false]));
    assert_eq!(shown(), [(0, false), (2, true)]);
}

/// The later decode skips the prefill scope because the prefill already ran.
#[test]
fn a_prefill_side_that_shows_its_rows_is_handed_its_mask_in_them() {
    let (host, seen) = showing("prefill");
    let free = Constraints::default();
    let shown = || std::mem::take(&mut *seen.lock());
    for (holds, bits) in [(&[][..], [(0, false)]), (&[0][..], [(0, true)])] {
        let prefills: Vetoes<'_> = [[&[0], holds], [&[], &[]]];
        let mut named_by = ([false; 2], [false; 3]);
        for seed in 0..8 {
            let first = host.decide_vetoed(&OPEN, (seed, None), free, [None; 2], prefills);
            note(&mut named_by, &first);
            assert_eq!(shown(), bits, "seed {seed}");
        }
        assert_eq!(named_by, ([false, true], [true; 3]));
    }
    let decodes: Vetoes<'_> = [[&[], &[]], [&[1], &[]]];
    let mut named_by = ([false; 2], [false; 3]);
    for seed in 0..8 {
        let first = host.decide_vetoed(&OPEN, (seed, None), free, [None; 2], decodes);
        note(&mut named_by, &first);
        assert_eq!(shown(), [], "seed {seed}");
    }
    assert_eq!(named_by, ([true; 2], [true, false, true]));
    let held = prefill_alone(worker_id(host.prefills[0].as_ref()));
    let masked: Vetoes<'_> = [[&[0], &[0]], [&[], &[]]];
    let again = host.decide_vetoed(&OPEN, (1, Some(&held)), free, [None; 2], masked);
    assert_eq!(host.picked(&again).0, 0);
    assert_eq!(shown(), []);
}

/// Only the canary profile on `side` exposes its rows.
fn showing_under_a_canary(side: &str) -> (Host, Seen, Arc<AtomicU64>) {
    let (seen, opened) = (Seen::default(), Arc::<AtomicU64>::default());
    let (kept, counted) = (Arc::clone(&seen), Arc::clone(&opened));
    let mut catalog = StageRegistry::builtin().following_first_decisions();
    catalog
        .filter("shown-rows", move || {
            Box::new(Shown(Arc::clone(&kept), Arc::clone(&counted)))
        })
        .expect("a free filter name");
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = presets.expect("the pair presets");
    document.generation = 3;
    document.view.headers.insert(0, "x-canary".to_owned());
    let mut next = document.profiles[side].clone();
    next.filter.push("shown-rows".into());
    document.profiles.insert("zz-next".to_owned(), next);
    let canary = serde_json::json!({
        "profile": { side: "zz-next" },
        "header": { "name": "x-canary" },
    });
    document.bindings[0].canary = serde_json::from_value(canary).ok();
    assert!(document.bindings[0].canary.is_some(), "{side}");
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    let spec = spec.expect("a valid document");
    (Host::under((spec, Arc::default()), 2, 3), seen, opened)
}

/// The binding must account for the canary's need to see rows. Only the deciding profile opens
/// its scope. The later decode follows the first target's canary choice.
fn handed_its_mask_under_a_canary(side: &str, bits: &[(u32, bool)]) {
    let carried = [Header {
        name: 0,
        value: "on",
    }];
    let free = Constraints::default();
    let vetoes: Vetoes<'_> = [[&[0], &[]], [&[0, 2], &[2]]];
    let (host, seen, opened) = showing_under_a_canary(side);
    let said = || {
        (
            opened.swap(0, Ordering::Relaxed),
            std::mem::take(&mut *seen.lock()),
        )
    };
    let mut named_by = ([false; 2], [false; 3]);
    for seed in 0..8 {
        let taken = RequestFacts {
            seed,
            headers: &carried,
            ..facts()
        };
        let first = host.decide_stated(&OPEN, (taken, None), free, [None; 2], vetoes);
        note(&mut named_by, &first);
        assert_eq!(said(), (1, bits.to_vec()), "seed {seed}");
        let left = host.decide_vetoed(&OPEN, (seed, None), free, [None; 2], vetoes);
        note(&mut named_by, &left);
        assert_eq!(said(), (0, vec![]), "seed {seed}: its own");
    }
    assert_eq!(named_by, ([false, true], [false, true, false]));
    let taken = RequestFacts {
        seed: 1,
        headers: &carried,
        ..facts()
    };
    let first = host.decide_stated(&OPEN, (taken, None), free, [None; 2], vetoes);
    assert_eq!(host.picked(&first), (1, 1));
    assert_eq!(said(), (1, bits.to_vec()));
    let held = first_target(&first);
    let again = host.decide_stated(&OPEN, (taken, Some(&held)), free, [None; 2], vetoes);
    assert_eq!(host.picked(&again), (1, 1));
    let decode = side == "decode";
    let shown = if decode { bits.to_vec() } else { vec![] };
    assert_eq!(said(), (u64::from(decode), shown));
    let first = host.decide_vetoed(&OPEN, (1, None), free, [None; 2], vetoes);
    let held = first_target(&first);
    let again = host.decide_vetoed(&OPEN, (1, Some(&held)), free, [None; 2], vetoes);
    assert_eq!(host.picked(&again), (1, 1), "its own");
    assert_eq!(said(), (0, vec![]), "its own");
}

#[test]
fn a_prefill_side_whose_canarys_profile_shows_its_rows_is_handed_its_mask_in_them() {
    handed_its_mask_under_a_canary("prefill", &[(0, false)]);
}

#[test]
fn a_decode_side_whose_canarys_profile_shows_its_rows_is_handed_its_mask_in_them() {
    handed_its_mask_under_a_canary("decode", &[(0, false), (2, true)]);
}

/// Other tests can bump the process-wide publication word, so retry calls that overlap a move.
fn while_the_word_stands<T>(mut round: impl FnMut() -> T) -> T {
    use smg_worker::runtime::published_word;

    for _ in 0..100_000 {
        let word = published_word();
        let answer = round();
        if published_word() == word {
            return answer;
        }
    }
    panic!("published_word never stood still");
}

#[test]
fn an_all_overloaded_decode_pair_refuses_without_writing_worker_records() {
    use crate::engine::{decision::Survivors, records::RECORDS_WRITTEN};

    #[derive(Debug, Default)]
    struct CountingGates {
        prefill: AtomicU64,
        decode: AtomicU64,
    }

    impl PairAdmission for CountingGates {
        fn has_capacity(&self, _: usize) -> bool {
            self.prefill.fetch_add(1, Ordering::Relaxed);
            true
        }

        fn has_room(&self, _: usize) -> bool {
            self.decode.fetch_add(1, Ordering::Relaxed);
            true
        }
    }

    let mut document = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    document.generation = 3;
    document.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;
    let spec = AppliedSpec::validate(&document).expect("valid spec");
    let host = Host::under((spec, Arc::default()), 16, 16);
    for worker in host.decodes.iter() {
        worker.set_overloaded(true);
    }

    let (fast, written, over, asked) = while_the_word_stands(|| {
        let gates = CountingGates::default();
        RECORDS_WRITTEN.with(|written| written.set(0));
        let fast = host.decide(&gates, 7, None);
        let written = RECORDS_WRITTEN.with(Cell::get);
        let over = shed_over();
        let asked = (
            gates.prefill.load(Ordering::Relaxed),
            gates.decode.load(Ordering::Relaxed),
        );
        (fast, written, over, asked)
    });

    // Compare against the whole pass (forced by explicit places covering both lists).
    let all: Vec<u32> = (0..16).collect();
    let whole = host.decide_vetoed(
        &OPEN,
        (7, None),
        Constraints::default(),
        [Some(&all), Some(&all)],
        NONE,
    );
    let whole_over = shed_over();

    assert_eq!(fast, whole, "fast refusal must match the whole pass");
    assert_eq!(over, whole_over);
    assert_eq!(over, Some(ShedOver::Decodes));
    assert_eq!(shed_for(&fast), (ShedReason::Saturated, "not-overloaded"));
    assert_eq!(fast.trace().survivors, Survivors::counted(0));
    assert_eq!(written, 0, "all-overloaded refusal must write zero records");
    assert_eq!(
        asked,
        (0, 0),
        "all-overloaded refusal must query zero admission gates"
    );
}

fn shedding_pair_spec(prefill: &str, decode: &str) -> AppliedSpec {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("presets");
    document.generation = 3;
    document.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;
    AppliedSpec::validate(&document).expect("valid spec")
}

#[test]
fn pair_overloaded_refusal_matches_whole_pass_across_edge_cases() {
    use smg_worker::{health::circuit_breaker::CircuitBreakerConfig, runtime::StallReason};

    use crate::engine::{in_process::request::PlaceRequest, records::RECORDS_WRITTEN};

    let compare = |host: &Host, seed: u64, expect_zero_writes: bool| {
        let (fast, written, fast_over) = while_the_word_stands(|| {
            RECORDS_WRITTEN.with(|written| written.set(0));
            let fast = host.decide(&OPEN, seed, None);
            let written = RECORDS_WRITTEN.with(Cell::get);
            let fast_over = shed_over();
            (fast, written, fast_over)
        });

        let prefills: Vec<u32> = (0..host.prefills.len() as u32).collect();
        let decodes: Vec<u32> = (0..host.decodes.len() as u32).collect();
        let whole = host.decide_vetoed(
            &OPEN,
            (seed, None),
            Constraints::default(),
            [Some(&prefills), Some(&decodes)],
            NONE,
        );
        let whole_over = shed_over();

        assert_eq!(fast, whole, "fast path must match whole pass");
        assert_eq!(fast_over, whole_over, "shed_over must match whole pass");
        if expect_zero_writes {
            assert_eq!(written, 0, "expected O(1) refusal with zero record writes");
        }
        (fast, fast_over)
    };

    // 1. Recovery: clearing overload on one decode immediately places again.
    let host = Host::under(
        (
            shedding_pair_spec("power_of_two", "power_of_two"),
            Arc::default(),
        ),
        8,
        8,
    );
    for w in host.decodes.iter() {
        w.set_overloaded(true);
    }
    let (shed, over) = compare(&host, 11, true);
    assert_eq!(shed_for(&shed), (ShedReason::Saturated, "not-overloaded"));
    assert_eq!(over, Some(ShedOver::Decodes));
    host.decodes[3].set_overloaded(false);
    let picked = host.decide(&OPEN, 11, None);
    assert_eq!(host.picked(&picked).1, 3, "recovered decode must be picked");

    // 2. Mixed NotReady + Overloaded decodes, and mixed NotReady + Available prefills.
    host.decodes[3].set_overloaded(true);
    host.decodes[0].set_status(WorkerStatus::NotReady);
    host.prefills[0].set_status(WorkerStatus::NotReady);
    let (shed, over) = compare(&host, 12, true);
    assert_eq!(shed_for(&shed), (ShedReason::Saturated, "not-overloaded"));
    assert_eq!(over, Some(ShedOver::Decodes));

    // 3. All prefills NotReady beside all decodes Overloaded must shed Prefill/NoEndpoints.
    for w in host.prefills.iter() {
        w.set_status(WorkerStatus::NotReady);
    }
    let (shed, _) = compare(&host, 13, false);
    assert_eq!(shed_for(&shed), (ShedReason::NoEndpoints, "healthy"));
    assert_eq!(
        match shed {
            Decision::Shed(s) => s.side,
            _ => None,
        },
        Some(PairSide::Prefill)
    );

    // 4. All prefills Overloaded sheds Prefill/Saturated in O(1), whether decodes are open or over.
    for w in host.prefills.iter() {
        w.set_status(WorkerStatus::Ready);
        w.set_overloaded(true);
    }
    let (shed, over) = compare(&host, 14, true);
    assert_eq!(shed_for(&shed), (ShedReason::Saturated, "not-overloaded"));
    assert_eq!(over, Some(ShedOver::Prefills));
    for w in host.decodes.iter() {
        w.set_status(WorkerStatus::Ready);
        w.set_overloaded(false);
    }
    let (shed, over) = compare(&host, 15, true);
    assert_eq!(shed_for(&shed), (ShedReason::Saturated, "not-overloaded"));
    assert_eq!(over, Some(ShedOver::Prefills));

    // 5. All decodes overloaded with all breakers tripped must shed NoEndpoints/healthy.
    let breaker = CircuitBreakerConfig {
        failure_threshold: 1,
        timeout_duration: Duration::from_secs(3600),
        ..CircuitBreakerConfig::default()
    };
    let make_breaker_worker = |url: &str, wt: WorkerType| -> Arc<dyn Worker> {
        let w = <BasicWorkerBuilder>::from_spec(WorkerSpec {
            worker_type: wt,
            ..WorkerSpec::new(url.to_owned())
        })
        .health_config(no_health_check())
        .circuit_breaker_config(breaker.clone())
        .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    let prefills: Arc<[Arc<dyn Worker>]> = (0..8)
        .map(|i| make_breaker_worker(&format!("http://p-{i}:8000"), WorkerType::Prefill))
        .collect();
    let decodes: Arc<[Arc<dyn Worker>]> = (0..8)
        .map(|i| make_breaker_worker(&format!("http://d-{i}:8000"), WorkerType::Decode))
        .collect();
    let cb_host = Host::over(
        (
            shedding_pair_spec("power_of_two", "power_of_two"),
            Arc::default(),
        ),
        Arc::clone(&prefills),
        Arc::clone(&decodes),
    );
    for w in decodes.iter() {
        w.set_overloaded(true);
    }
    // Prime standing cache while all decodes are Ready+Overloaded, then trip every breaker.
    let (shed, _) = compare(&cb_host, 16, true);
    assert_eq!(shed_for(&shed), (ShedReason::Saturated, "not-overloaded"));
    for w in decodes.iter().skip(1) {
        w.record_circuit_breaker_outcome(false);
    }
    // One ready overloaded decode remains with closed breaker -> still Saturated in O(1).
    let (shed, _) = compare(&cb_host, 17, true);
    assert_eq!(shed_for(&shed), (ShedReason::Saturated, "not-overloaded"));
    // Last breaker trips -> no ready decode can execute -> NoEndpoints/healthy.
    decodes[0].record_circuit_breaker_outcome(false);
    let (shed, _) = compare(&cb_host, 18, false);
    assert_eq!(shed_for(&shed), (ShedReason::NoEndpoints, "healthy"));

    // 6. One stalled (non-overloaded) decode among overloaded decodes must steer via liveness.
    let host = Host::under(
        (
            shedding_pair_spec("power_of_two", "power_of_two"),
            Arc::default(),
        ),
        8,
        8,
    );
    for w in host.decodes.iter().skip(1) {
        w.set_overloaded(true);
    }
    host.decodes[0].set_stall(Some(StallReason::Unreachable));
    let picked = host.decide(&OPEN, 19, None);
    assert_eq!(host.picked(&picked).1, 0);
    assert_eq!(picked.trace().lifted, LiftedVeto::Liveness);

    // 7. One breaker-open (non-overloaded) decode with zero timeout must be read and picked.
    let zero_cb = CircuitBreakerConfig {
        failure_threshold: 1,
        timeout_duration: Duration::ZERO,
        ..CircuitBreakerConfig::default()
    };
    let decodes_arc: Arc<[Arc<dyn Worker>]> = (0..8)
        .map(|i| {
            let w = <BasicWorkerBuilder>::from_spec(WorkerSpec {
                worker_type: WorkerType::Decode,
                ..WorkerSpec::new(format!("http://dz-{i}:8000"))
            })
            .health_config(no_health_check())
            .circuit_breaker_config(zero_cb.clone())
            .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w) as Arc<dyn Worker>
        })
        .collect();
    for w in decodes_arc.iter().skip(1) {
        w.set_overloaded(true);
    }
    decodes_arc[0].record_circuit_breaker_outcome(false);
    let zero_host = Host::over(
        (
            shedding_pair_spec("power_of_two", "power_of_two"),
            Arc::default(),
        ),
        Arc::clone(&prefills),
        decodes_arc,
    );
    let picked = zero_host.decide(&OPEN, 20, None);
    assert_eq!(zero_host.picked(&picked).1, 0);

    // 8. Profile without `healthy` filter must NOT shed when a NotReady decode exists.
    let mut no_healthy = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    no_healthy.generation = 3;
    no_healthy
        .profiles
        .get_mut("decode")
        .expect("decode profile")
        .filter
        .retain(|stage| stage.name() != "healthy");
    no_healthy.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;
    let spec = AppliedSpec::validate(&no_healthy).expect("valid spec");
    let host = Host::under((spec, Arc::default()), 8, 8);
    for w in host.decodes.iter().skip(1) {
        w.set_overloaded(true);
    }
    host.decodes[0].set_status(WorkerStatus::NotReady);
    let picked = host.decide(&OPEN, 21, None);
    assert_eq!(
        host.picked(&picked).1,
        0,
        "profile without healthy picks NotReady decode"
    );

    // 9. Explicit `overload_lifted` constraint must bypass the fast refusal and pick.
    let host = Host::under(
        (
            shedding_pair_spec("power_of_two", "power_of_two"),
            Arc::default(),
        ),
        8,
        8,
    );
    for w in host.decodes.iter() {
        w.set_overloaded(true);
    }
    let lifted = Constraints {
        overload_lifted: true,
        ..Constraints::default()
    };
    let picked = host.decide_vetoed(&OPEN, (22, None), lifted, [None; 2], NONE);
    assert!(picked.pick().is_some(), "overload_lifted must pick");

    // 10. Non-drawn pair preset (`round_robin`) and small pool (< WRITTEN_PAIR_FROM) use O(1) refusal.
    let rr_host = Host::under(
        (
            shedding_pair_spec("round_robin", "round_robin"),
            Arc::default(),
        ),
        2,
        2,
    );
    for w in rr_host.decodes.iter() {
        w.set_overloaded(true);
    }
    let (shed, over) = compare(&rr_host, 23, true);
    assert_eq!(shed_for(&shed), (ShedReason::Saturated, "not-overloaded"));
    assert_eq!(over, Some(ShedOver::Decodes));

    // 11. `InProcess::place` entry point refuses in O(1) without writing records.
    let engine: &'static InProcess = Box::leak(Box::new(host.engine));
    let classes = every(8, 8);
    let lists = PairLists::of(host.lists[0].lent(), host.lists[1].lent(), &classes, &OPEN);
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists));
    let (placed, written) = while_the_word_stands(|| {
        RECORDS_WRITTEN.with(|written| written.set(0));
        let placed = engine.place(&request);
        let written = RECORDS_WRITTEN.with(Cell::get);
        (placed, written)
    });
    assert_eq!(written, 0);
    assert!(
        matches!(
            placed,
            Err(crate::engine::Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                side: Some(PairSide::Decode),
                ..
            })
        ),
        "place must return Saturated/not-overloaded/Decode, got {placed:?}"
    );
}
