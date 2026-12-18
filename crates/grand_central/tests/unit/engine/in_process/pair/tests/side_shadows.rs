//! The cases of a pair's shadows by side, each pair decided through the engine's own entry over
//! the host's two lists of worker objects.
//!
//! The classic router asks each side's one policy for a pair's pick
//! (`model_gateway/src/routers/common/placement.rs`) and runs no second one beside it. So a side's
//! count is the engine's own answer in every case here, and the pair a request is given is the
//! one the same document gives with no shadow named.

use std::{collections::BTreeMap, sync::atomic::AtomicU64};

use super::*;
use crate::{
    document::spec::{Assignment, ShadowSpec},
    engine::{
        decision::{LiftedVeto, ShadowKind},
        explain::shadow::{ShadowSide, Shadowed, SHADOW_FLOOR},
        framework::DecisionScope,
        in_process::{
            made::Made,
            request::PlaceRequest,
            with_shadow::tests::{Heard, Rule, Takes},
        },
    },
    policies::consistent_hashing::{Head, LentRing},
};

/// The names of a case's pickers on a pair's two sides: the live one's,
/// then its shadow's.
const SIDE_PICKERS: [(&str, &str); 2] = [
    ("takes-prefill", "takes-prefill-next"),
    ("takes-decode", "takes-decode-next"),
];

/// What a case reads of its sides' shadows: the decisions that asked each
/// side's shadow picker, the prefill's then the decode's, and the lease
/// issues every picker heard.
#[derive(Default)]
pub(super) struct Seen {
    asked: [Arc<AtomicU64>; 2],
    heard: Heard,
}

impl Seen {
    /// How many decisions asked each side's shadow.
    pub(super) fn asks(&self) -> [u64; 2] {
        self.asked
            .each_ref()
            .map(|asked| asked.load(Ordering::Relaxed))
    }
}

/// A host of `prefills` prefills and `decodes` decodes that pair each with
/// each, under the stock pair document with a case's picker on each side
/// and no filter: `live[0]` picks the prefill and `live[1]` the decode.
/// Each side `next` names is shadowed by a profile of the same stages
/// under that side's own picker. `edit` has the document before it is
/// applied.
pub(super) fn shadowing(
    (prefills, decodes): (usize, usize),
    live: [Rule; 2],
    next: [Option<Rule>; 2],
    edit: impl FnOnce(&mut PolicySpec),
) -> (Host, Seen) {
    let seen = Seen::default();
    let picker = |name: &'static str, rule: Rule, asked: &Arc<AtomicU64>| {
        let (asked, heard) = (Arc::clone(asked), Arc::clone(&seen.heard));
        move || -> Box<dyn Picker> {
            Box::new(Takes {
                name,
                rule,
                asked: Arc::clone(&asked),
                named: Arc::default(),
                heard: Arc::clone(&heard),
            })
        }
    };
    let mut catalog = StageRegistry::builtin();
    let document = PolicySpec::pair_presets("least_load", "least_load");
    let mut document = document.expect("the pair presets");
    document.generation = 3;
    let mut sides = BTreeMap::new();
    for (at, side) in ["prefill", "decode"].into_iter().enumerate() {
        let (own, shadow) = SIDE_PICKERS[at];
        let added = catalog.picker(own, picker(own, live[at], &Arc::default()));
        added.expect("a free name");
        let profile = document.profiles.get_mut(side);
        let profile = profile.expect("the side's profile");
        profile.filter.clear();
        profile.pick = own.into();
        let Some(rule) = next[at] else { continue };
        let added = catalog.picker(shadow, picker(shadow, rule, &seen.asked[at]));
        added.expect("a free name");
        let mut twin = profile.clone();
        twin.pick = shadow.into();
        let name = format!("{side}-next");
        document.profiles.insert(name.clone(), twin);
        sides.insert(side.to_owned(), name);
    }
    if !sides.is_empty() {
        document.bindings[0].shadow = Some(ShadowSpec::Sides(sides));
    }
    edit(&mut document);
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    let spec = spec.expect("a valid document");
    (Host::under((spec, Arc::default()), prefills, decodes), seen)
}

/// [`shadowing`] over two prefills and two decodes.
fn bed(live: [Rule; 2], next: [Option<Rule>; 2]) -> (Host, Seen) {
    shadowing((2, 2), live, next, |_| {})
}

/// A host of `prefills` and `decodes` workers under the stock pair of
/// `live`, the prefills' policy then the decodes', each side `next` names
/// shadowed by that stock policy's own profile.
fn stock(live: [&str; 2], next: [Option<&str>; 2], (prefills, decodes): (usize, usize)) -> Host {
    let document = PolicySpec::pair_presets(live[0], live[1]);
    let mut document = document.expect("the pair presets");
    let mut sides = BTreeMap::new();
    for (side, next) in ["prefill", "decode"].into_iter().zip(next) {
        let Some(next) = next else { continue };
        let preset = PolicySpec::preset(next).expect("a built-in preset");
        let profile = preset.profiles.into_values().next();
        let name = format!("{side}-next");
        let profile = profile.expect("the preset's profile");
        document.profiles.insert(name.clone(), profile);
        sides.insert(side.to_owned(), name);
    }
    document.bindings[0].shadow = Some(ShadowSpec::Sides(sides));
    host_of(document, prefills, decodes)
}

/// The engine's counts of the shadows of each side of the first binding's pairs, the prefill's
/// then the decode's: agreed, another target, another outcome, skipped
/// ([`InProcess::shadow_counts`]); a side that names no shadow has no count. A decode decided
/// again counts apart ([`again_kinds`]), and the singles' table counts in no case here.
pub(super) fn side_kinds(host: &Host) -> [[u64; 4]; 2] {
    side_kinds_of(host, 0)
}

/// [`side_kinds`] of the pairs of the binding at `binding`, the one
/// binding of the document that names a shadow: a host is told no count
/// of another.
fn side_kinds_of(host: &Host, binding: u32) -> [[u64; 4]; 2] {
    let mut kinds = [[0; 4]; 2];
    let _ = host.engine.shadow_counts(|count| {
        let side = match count.side {
            ShadowSide::Prefill => PairSide::Prefill,
            ShadowSide::Decode => PairSide::Decode,
            ShadowSide::DecodeAgain => return,
            other => return assert_eq!(count.count, 0, "{other:?} counts none"),
        };
        assert_eq!(count.binding, binding, "the one binding's");
        kinds[side.index()][count.kind.index()] = count.count;
    });
    kinds
}

/// The engine's counts of the decode's shadow beside the first binding's
/// decodes decided again, as a host is told them: agreed, another target,
/// another outcome, skipped.
pub(super) fn again_kinds(host: &Host) -> [u64; 4] {
    again_kinds_of(host, 0)
}

/// [`again_kinds`] of the binding at `binding`, as [`side_kinds_of`].
fn again_kinds_of(host: &Host, binding: u32) -> [u64; 4] {
    let mut kinds = [0; 4];
    let _ = host.engine.shadow_counts(|count| {
        if count.side == ShadowSide::DecodeAgain {
            assert_eq!(count.binding, binding, "the one binding's");
            kinds[count.kind.index()] = count.count;
        }
    });
    kinds
}

/// The decode of `first` asked again through the entry that issues it, a
/// millisecond behind `now`: `first` is the pair `asks` leased at `now`
/// for a request that sends its decode later, and `held` the target the
/// pair holds.
pub(super) fn decode_again(
    host: &Host,
    asks: &Asks<'_>,
    (first, held): (&DecideOutcome, &Target),
    now: Instant,
) -> DecideOutcome {
    let lease = first.lease.as_ref().expect("the pair's lease").lease;
    let held = HeldDecision {
        decision: &first.decision,
        lease: &lease,
        index: 0,
        target: held,
        decode: HeldDecode {
            session: first.decode_session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: true,
        },
    };
    let call = now + Duration::from_millis(1);
    let engine = &host.engine;
    let again = engine.decide_decode_under(GatewayId::LOCAL, asks, &held, call);
    again.expect("a decision")
}

/// One pair asked of the host's engine through the entry that issues its
/// lease, for a request that states `budget_micros`.
fn asked(host: &Host, budget_micros: u32) -> DecideOutcome {
    let classes = every(host.prefills.len(), host.decodes.len() as u32);
    let mut asks = host.asks(&classes, false);
    asks.0.facts.budget_micros = budget_micros;
    leased(host, &asks, Instant::now())
}

/// [`asked`] for a request that states no budget.
fn paired(host: &Host) -> DecideOutcome {
    asked(host, 0)
}

/// The floor of a shadow's budget, in the microseconds a request states.
fn floor() -> u32 {
    u32::try_from(SHADOW_FLOOR.as_micros()).expect("a floor in microseconds")
}

/// One pair decided over the host's lists for a request that states
/// `facts`, by the lists' decision lent room for its sides' shadows: the
/// decision, and what each side's shadow said beside it.
fn said_beside(host: &Host, facts: RequestFacts<'_>) -> (Decision, SidesSaid) {
    said_behind(host, facts, None)
}

/// [`said_beside`] behind `held`, the target a pair's first decision
/// holds: with one, the decode decided again.
fn said_behind(
    host: &Host,
    facts: RequestFacts<'_>,
    held: Option<&Target>,
) -> (Decision, SidesSaid) {
    let classes = every(host.prefills.len(), host.decodes.len() as u32);
    let Asks(mut request, lists, _) = host.asks(&classes, false);
    request.facts = facts;
    let own = host.engine.loaded();
    let sides = (own.members_of(lists.prefill), own.members_of(lists.decode));
    let (mut said, now): (SidesSaid, _) = ([None; 2], Instant::now());
    let lends: Lends<'_> = &|_| None;
    let (counted, room) = (SessionCountedUnder::default, Some((&mut said, lends)));
    let mut decision = undecided();
    lists.decide_sides::<false>(
        own,
        sides,
        None,
        now,
        &mut request,
        (held, None),
        |_| None,
        overlap::no_list,
        |_| true,
        counted,
        room,
        false,
        false,
        NoStep,
        &mut decision,
    );
    (decision, said)
}

/// A pair's binding that names a shadow for the decode side alone compares the decode and not
/// the prefill: one count moves, the decode side's, and none moves with the singles' shadows.
#[test]
fn a_pairs_decode_shadow_alone_is_compared_and_counted_by_its_side() {
    let (plain, _) = bed([Rule::Place(0); 2], [None; 2]);
    let live = plain.picked(&paired(&plain).decision);
    assert_eq!(side_kinds(&plain), [[0; 4]; 2]);
    let (host, seen) = bed([Rule::Place(0); 2], [None, Some(Rule::Place(1))]);
    let decided = paired(&host);
    assert!(decided.lease.is_some());
    assert_eq!(host.picked(&decided.decision), live, "the live pair");
    assert_eq!(side_kinds(&host), [[0; 4], [0, 1, 0, 0]]);
    assert_eq!(seen.asks(), [0, 1]);
    // A side that names no shadow has none to skip under a short budget.
    assert!(asked(&host, floor() - 1).lease.is_some());
    assert_eq!(side_kinds(&host), [[0; 4], [0, 1, 0, 1]]);
    // A host is told no count of the prefill side or of single requests,
    // and neither table holds one.
    let document = host.engine.in_force();
    let tables = document.shadow_tables().get();
    let held = |side, kind| tables.expect("the tables").of(0, side, kind);
    for side in [ShadowSide::Single, ShadowSide::Prefill] {
        let counts = ShadowKind::ALL.map(|kind| held(side, kind).load(Ordering::Relaxed));
        assert_eq!(counts, [0; 4], "{side:?}");
    }
}

/// The decode asked again asks the decode side's shadow once more, over the held prefill's
/// partners, and counts it apart: the first decision's counts stand; the prefill's is not asked.
#[test]
fn a_decode_decided_again_counts_its_decode_shadow_apart() {
    let next = [Some(Rule::Place(0)), Some(Rule::Place(1))];
    let (host, seen) = bed([Rule::Place(0); 2], next);
    let classes = every(2, 2);
    let asks = host.asks(&classes, true);
    let now = Instant::now();
    let first = leased(&host, &asks, now);
    let counted = side_kinds(&host);
    assert_eq!(counted, [[1, 0, 0, 0], [0, 1, 0, 0]]);
    assert_eq!((again_kinds(&host), seen.asks()), ([0; 4], [1, 1]));

    let held = target_at(&first.decision, 0);
    let again = decode_again(&host, &asks, (&first, &held), now);
    let pair = first.lease.as_ref().expect("the pair's lease").lease.id;
    let side = again.lease.as_ref().expect("the call issues the decode");
    assert_eq!(side.lease.id, pair, "under the pair's own lease");
    assert_eq!(host.picked(&again.decision), host.picked(&first.decision));
    assert_eq!((side_kinds(&host), seen.asks()), (counted, [1, 2]));
    assert_eq!(again_kinds(&host), [0, 1, 0, 0]);

    let (same, seen) = bed([Rule::Place(0); 2], [None, Some(Rule::Place(0))]);
    let asks = same.asks(&classes, true);
    let first = leased(&same, &asks, now);
    let held = target_at(&first.decision, 0);
    let _ = decode_again(&same, &asks, (&first, &held), now);
    assert_eq!((again_kinds(&same), seen.asks()), ([1, 0, 0, 0], [0, 2]));
    assert_eq!(side_kinds(&same), [[0; 4], [1, 0, 0, 0]]);

    let (other, seen) = bed([Rule::Place(0); 2], [Some(Rule::Place(0)), None]);
    let asks = other.asks(&classes, true);
    let first = leased(&other, &asks, now);
    let held = target_at(&first.decision, 0);
    let _ = decode_again(&other, &asks, (&first, &held), now);
    assert_eq!((again_kinds(&other), seen.asks()), ([0; 4], [1, 0]));
    // A host is told no count of a side that names no shadow, and the
    // table of the decodes decided again holds none.
    let document = other.engine.in_force();
    let tables = document.shadow_tables().get().expect("the tables");
    let again = ShadowSide::DecodeAgain;
    let counts = ShadowKind::ALL.map(|kind| tables.of(0, again, kind).load(Ordering::Relaxed));
    assert_eq!(counts, [0; 4]);
}

/// A decode call with less than the floor of its budget keeps it for its answer: the decode's
/// shadow is not asked and is counted as skipped. At the floor it is asked.
#[test]
fn a_decode_call_under_the_floor_skips_its_shadow() {
    let (host, seen) = bed([Rule::Place(0); 2], [None, Some(Rule::Place(1))]);
    let classes = every(2, 2);
    let mut asks = host.asks(&classes, true);
    let now = Instant::now();
    let first = leased(&host, &asks, now);
    let held = target_at(&first.decision, 0);
    assert_eq!(seen.asks(), [0, 1]);

    asks.0.facts.budget_micros = floor() - 1;
    let short = decode_again(&host, &asks, (&first, &held), now);
    assert!(short.lease.is_some(), "the call issues the decode");
    assert_eq!((again_kinds(&host), seen.asks()), ([0, 0, 0, 1], [0, 1]));

    asks.0.facts.budget_micros = floor();
    let first = leased(&host, &asks, now);
    let held = target_at(&first.decision, 0);
    let _ = decode_again(&host, &asks, (&first, &held), now);
    assert_eq!((again_kinds(&host), seen.asks()), ([0, 1, 0, 1], [0, 3]));
}

/// A decode call that picks no decode under its profile's name has no live decode to set a shadow
/// beside: the shadow is not asked, counted as skipped. One refused before the profile counts none.
#[test]
fn a_decode_call_that_picks_no_decode_counts_its_shadow_as_skipped() {
    let (host, seen) = bed([Rule::Place(0); 2], [None, Some(Rule::Place(1))]);
    let classes = every(2, 2);
    let mut asks = host.asks(&classes, true);
    let now = Instant::now();
    let first = leased(&host, &asks, now);
    let held = target_at(&first.decision, 0);
    let gone = Target {
        id: WorkerId(u64::MAX),
        ..held
    };
    let left = decode_again(&host, &asks, (&first, &gone), now);
    let prefill_gone = (ShedReason::NoEndpoints, "prefill-gone");
    assert_eq!(shed_for(&left.decision), prefill_gone);
    assert!(left.lease.is_none());
    assert_eq!((again_kinds(&host), seen.asks()), ([0, 0, 0, 1], [0, 1]));

    asks.0.constraints.subset_hint = Some(1);
    let refused = decode_again(&host, &asks, (&first, &held), now);
    let hint = (ShedReason::PolicyDeclined, SUBSET_HINT);
    assert_eq!(shed_for(&refused.decision), hint);
    assert_eq!(again_kinds(&host), [0, 0, 0, 1], "none counted");
}

/// A decode's shadow that picks no decode beside a call that picks one was asked: its answer is
/// another outcome, not skipped, at the first decision and at the decode decided again.
#[test]
fn a_later_decodes_shadow_that_picks_no_decode_is_another_outcome() {
    let (host, seen) = bed([Rule::Place(0); 2], [None, Some(Rule::Nobody)]);
    let classes = every(2, 2);
    let asks = host.asks(&classes, true);
    let now = Instant::now();
    let first = leased(&host, &asks, now);
    assert_eq!(side_kinds(&host), [[0; 4], [0, 0, 1, 0]]);
    let held = target_at(&first.decision, 0);
    let again = decode_again(&host, &asks, (&first, &held), now);
    assert!(again.lease.is_some(), "the call issues the decode");
    assert_eq!(host.picked(&again.decision), host.picked(&first.decision));
    assert_eq!((again_kinds(&host), seen.asks()), ([0, 0, 1, 0], [0, 2]));
    assert_eq!(side_kinds(&host), [[0; 4], [0, 0, 1, 0]]);
}

/// A later decode's shadow that panics costs its call nothing: the call issues the decode its live
/// profile takes, the fault is counted with the engine's and the side counts nothing.
#[test]
fn a_later_decodes_shadow_that_panics_costs_its_call_nothing() {
    let (host, seen) = bed([Rule::Place(0); 2], [None, Some(Rule::Panics)]);
    let classes = every(2, 2);
    let asks = host.asks(&classes, true);
    let now = Instant::now();
    let first = leased(&host, &asks, now);
    assert_eq!(host.engine.faults(), 1, "beside the first decision");
    let held = target_at(&first.decision, 0);
    let again = decode_again(&host, &asks, (&first, &held), now);
    assert!(again.lease.is_some(), "the call issues the decode");
    assert_eq!(host.picked(&again.decision), host.picked(&first.decision));
    assert_eq!((host.engine.faults(), host.engine.unheard()), (2, 0));
    assert_eq!((again_kinds(&host), seen.asks()), ([0; 4], [0, 2]));
}

/// With both sides named each is compared with its own live worker, one count a side: a shadow
/// under its live side's own rule agrees, a decline is another outcome, another row another target.
#[test]
fn a_pair_with_both_sides_named_counts_one_a_side() {
    let next = [Some(Rule::Place(0)), Some(Rule::Place(1))];
    let (host, seen) = bed([Rule::Place(0); 2], next);
    paired(&host);
    assert_eq!(side_kinds(&host), [[1, 0, 0, 0], [0, 1, 0, 0]]);
    assert_eq!(seen.asks(), [1, 1]);
    let next = [Some(Rule::Nobody), Some(Rule::Place(0))];
    let (host, _) = bed([Rule::Place(0); 2], next);
    paired(&host);
    assert_eq!(side_kinds(&host), [[0, 0, 1, 0], [1, 0, 0, 0]]);
    let live = [Rule::Place(0), Rule::Place(1)];
    let (host, _) = bed(live, [Some(Rule::Place(1)); 2]);
    assert_eq!(host.picked(&paired(&host).decision), (0, 1));
    assert_eq!(side_kinds(&host), [[0, 1, 0, 0], [1, 0, 0, 0]]);
}

/// What a side's shadow said names its binding, its kind and the worker it
/// took: the room a decision is lent holds one word a side.
#[test]
fn what_a_sides_shadow_said_names_its_binding_its_kind_and_its_worker() {
    let (host, seen) = bed([Rule::Place(0); 2], [Some(Rule::Place(1)); 2]);
    let (decision, said) = said_beside(&host, keyed());
    assert_eq!(host.picked(&decision), (0, 0));
    let took = |worker: &Arc<dyn Worker>| {
        Some(Shadowed {
            binding: 0,
            kind: ShadowKind::OtherTarget,
            first: Some(worker_id(worker.as_ref())),
        })
    };
    assert_eq!(said, [took(&host.prefills[1]), took(&host.decodes[1])]);
    assert_eq!(seen.asks(), [1, 1]);
    // The decision counts nothing: its entry does.
    assert_eq!(side_kinds(&host), [[0; 4]; 2]);
}

/// A pair's binding that stands second in its document counts under its own position, at the first
/// decision and the decode decided again; a host is told no count of another binding.
#[test]
fn a_pairs_binding_behind_another_counts_under_its_own_position() {
    let next = [Some(Rule::Place(1)); 2];
    let (host, seen) = shadowing((2, 2), [Rule::Place(0); 2], next, |document| {
        // Another model's binding ahead of the pair's: no request here
        // states that model.
        let mut ahead = document.bindings[0].clone();
        ahead.matcher.model = "another-model".to_owned();
        ahead.shadow = None;
        document.bindings.insert(0, ahead);
    });
    let (decision, said) = said_beside(&host, keyed());
    assert_eq!(host.picked(&decision), (0, 0));
    let named = said.map(|said| said.map(|said| said.binding));
    assert_eq!(named, [Some(1); 2]);

    let classes = every(2, 2);
    let (asks, now) = (host.asks(&classes, true), Instant::now());
    let first = leased(&host, &asks, now);
    assert_eq!(side_kinds_of(&host, 1), [[0, 1, 0, 0]; 2]);
    let held = target_at(&first.decision, 0);
    let _ = decode_again(&host, &asks, (&first, &held), now);
    assert_eq!(again_kinds_of(&host, 1), [0, 1, 0, 0]);
    assert_eq!(seen.asks(), [2, 3]);
}

/// A shadowed pair issues what the live pair alone does: one lease a side, each on the live pair's
/// worker, and none on a worker a shadow took. A side claims no session pin, live or as a shadow.
#[test]
fn a_shadowed_pair_issues_the_live_pairs_leases_alone_and_claims_no_pin() {
    let (host, seen) = bed([Rule::Place(0); 2], [Some(Rule::Place(1)); 2]);
    let decided = paired(&host);
    let (prefill, decode) = host.picked(&decided.decision);
    assert_eq!((prefill, decode), (0, 0));
    assert_eq!(side_kinds(&host), [[0, 1, 0, 0]; 2]);
    let live = [
        worker_id(host.prefills[prefill].as_ref()),
        worker_id(host.decodes[decode].as_ref()),
    ];
    let heard = std::mem::take(&mut *seen.heard.lock());
    let booked = |name| heard.iter().filter(move |word| word.0 == name);
    for (own, shadow) in SIDE_PICKERS {
        for name in [own, shadow] {
            let booked: Vec<_> = booked(name).map(|word| word.1).collect();
            assert_eq!(booked, live, "what {name} heard issued");
        }
    }
    assert_eq!(host.engine.spec().engine().sessions().len(), 0);
}

/// A pair with less than the floor of its budget keeps it for its answer: no side's shadow is
/// asked and each named side is counted as skipped. At the floor both are asked.
#[test]
fn a_pairs_budget_under_the_floor_skips_each_named_side() {
    let (host, seen) = bed([Rule::Place(0); 2], [Some(Rule::Place(1)); 2]);
    let short = asked(&host, floor() - 1);
    assert!(short.lease.is_some());
    assert_eq!(side_kinds(&host), [[0, 0, 0, 1]; 2]);
    assert_eq!(seen.asks(), [0, 0]);
    let held = asked(&host, floor());
    assert!(held.lease.is_some());
    assert_eq!(side_kinds(&host), [[0, 1, 0, 1]; 2]);
    assert_eq!(seen.asks(), [1, 1]);
}

/// A side's shadow that panics costs its pair nothing: the pair and its lease are the live
/// profiles', the fault is counted with the engine's, that side counts nothing, the other is asked.
#[test]
fn a_sides_shadow_that_panics_costs_its_pair_nothing_and_counts_a_fault() {
    let next = [Some(Rule::Panics), Some(Rule::Place(1))];
    let (host, seen) = bed([Rule::Place(0); 2], next);
    let decided = paired(&host);
    assert!(decided.lease.is_some());
    let live = host.picked(&decided.decision);
    assert_eq!(live, (0, 0));
    assert_eq!((host.engine.faults(), host.engine.unheard()), (1, 0));
    assert_eq!(side_kinds(&host), [[0; 4], [0, 1, 0, 0]]);
    assert_eq!(seen.asks(), [1, 1], "the side behind a fault is asked");
    assert_eq!(host.picked(&paired(&host).decision), live);
    assert_eq!(host.engine.faults(), 2);
    assert_eq!(side_kinds(&host), [[0; 4], [0, 2, 0, 0]]);
}

/// What a side's shadow said is counted whatever the pair's issue does: a stage that panics at
/// that issue counts as an unheard word, not a fault, and the pair keeps its lease.
#[test]
fn a_pair_whose_issue_panics_counts_its_sides() {
    let live = [Rule::IssuePanics, Rule::Place(0)];
    let (host, seen) = shadowing((2, 2), live, [None, Some(Rule::Place(1))], |_| {});
    let decided = paired(&host);
    assert!(decided.lease.is_some(), "the pair stands");
    assert_eq!((host.engine.faults(), host.engine.unheard()), (0, 1));
    assert_eq!(seen.asks(), [0, 1]);
    assert_eq!(side_kinds(&host), [[0; 4], [0, 1, 0, 0]]);
}

/// A pair its profiles shed has no live side to set a shadow beside: no side is asked and each
/// named side is counted as skipped. A request refused ahead of those profiles has no shadow.
#[test]
fn a_pair_its_profiles_shed_counts_each_named_side_as_skipped() {
    let next = [Some(Rule::Place(1)); 2];
    let (host, seen) = bed([Rule::Nobody, Rule::Place(0)], next);
    let decided = paired(&host);
    assert!(matches!(decided.decision, Decision::Shed(_)));
    assert!(decided.lease.is_none());
    assert_eq!(seen.asks(), [0, 0]);
    assert_eq!(side_kinds(&host), [[0, 0, 0, 1]; 2]);

    let classes = every(2, 2);
    let mut hinted = host.asks(&classes, false);
    hinted.0.constraints.subset_hint = Some(1);
    let refused = leased(&host, &hinted, Instant::now());
    let hint = (ShedReason::PolicyDeclined, SUBSET_HINT);
    assert_eq!(shed_for(&refused.decision), hint);
    assert_eq!(side_kinds(&host), [[0, 0, 0, 1]; 2], "none counted");

    // A list with no worker is the profiles' to shed too.
    let (alone, seen) = shadowing((2, 0), [Rule::Place(0); 2], next, |_| {});
    assert!(matches!(paired(&alone).decision, Decision::Shed(_)));
    assert_eq!(seen.asks(), [0, 0]);
    assert_eq!(side_kinds(&alone), [[0, 0, 0, 1]; 2]);
}

/// An entry that lends its decision no room asks no side's shadow: the entry that issues no
/// lease and the lists' own decision. The decode asked again through its guard asks the decode's.
#[test]
fn an_entry_that_lends_no_room_asks_no_sides_shadow() {
    let (host, seen) = bed([Rule::Place(0); 2], [Some(Rule::Place(1)); 2]);
    let classes = every(2, 2);
    let (asks, now) = (host.asks(&classes, true), Instant::now());
    let unleased = host.engine.decide_without_lease(&asks, now);
    let (decision, said) = unleased.expect("a decision");
    assert!(decision.pick().is_some());
    assert_eq!(said, None);
    assert!(host.decide(&OPEN, 11, None).pick().is_some());
    assert_eq!(seen.asks(), [0, 0]);

    let guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now);
    let mut guard = guard.expect("a decision");
    assert_eq!(seen.asks(), [1, 1]);
    let held = worker_id(host.prefills[0].as_ref());
    assert!(host.decide(&OPEN, 11, Some(held)).pick().is_some());
    assert_eq!(seen.asks(), [1, 1]);
    guard.dispatched(now);
    let again = *guard.decide_decode_under(&asks, now).expect("a decision");
    assert!(again.pick().is_some());
    assert_eq!(seen.asks(), [1, 2]);
    assert_eq!(side_kinds(&host), [[0, 1, 0, 0]; 2]);
    assert_eq!(again_kinds(&host), [0, 1, 0, 0]);
}

/// The entry that issues no lease asks a pair's sides where it is lent room for their words, and
/// counts none itself: its caller counts the two. A caller that holds no word counts none.
#[test]
fn the_entry_that_issues_no_lease_asks_its_sides_shadows_where_it_is_lent_room() {
    let (host, seen) = bed([Rule::Place(0); 2], [Some(Rule::Place(1)); 2]);
    let classes = every(2, 2);
    let (asks, now) = (host.asks(&classes, true), Instant::now());
    let mut said = [None; 2];
    let room = Some(&mut said);
    let lent = host.engine.decide_without_lease_beside(&asks, now, room);
    let (decision, single) = lent.expect("a decision");
    assert!(decision.pick().is_some());
    assert_eq!(single, None);
    assert_eq!(seen.asks(), [1, 1]);
    let kinds = said.map(|said| said.map(|said| said.kind));
    assert_eq!(kinds, [Some(ShadowKind::OtherTarget); 2]);
    assert_eq!(side_kinds(&host), [[0; 4]; 2], "none counted yet");

    host.engine.count_sides(said, false);
    assert_eq!(side_kinds(&host), [[0, 1, 0, 0]; 2]);
    host.engine.count_sides([None; 2], false);
    assert_eq!(side_kinds(&host), [[0, 1, 0, 0]; 2]);
    assert_eq!(again_kinds(&host), [0; 4]);
}

/// The entry that decides a decode again with no lease asks the decode side's shadow where it is
/// lent room for the word and counts none itself: its caller counts it. Lent none, it asks none.
#[test]
fn the_entry_that_decides_a_decode_again_asks_its_shadow_where_it_is_lent_room() {
    let (host, seen) = bed([Rule::Place(0); 2], [Some(Rule::Place(1)); 2]);
    let classes = every(2, 2);
    let (asks, now) = (host.asks(&classes, true), Instant::now());
    let first = host.engine.decide_without_lease(&asks, now);
    let held = target_at(&first.expect("a decision").0, 0);
    let unlent = host.engine.decide_decode_without_lease(&asks, &held, now);
    assert!(unlent.expect("a decision").pick().is_some());
    assert_eq!(seen.asks(), [0, 0]);

    let mut said = [None; 2];
    let room = Some(&mut said);
    let engine = &host.engine;
    let lent = engine.decide_decode_without_lease_beside(&asks, &held, now, room);
    assert!(lent.expect("a decision").pick().is_some());
    assert_eq!(seen.asks(), [0, 1]);
    let kinds = said.map(|said| said.map(|said| said.kind));
    assert_eq!(kinds, [None, Some(ShadowKind::OtherTarget)]);
    assert_eq!(again_kinds(&host), [0; 4], "none counted yet");

    engine.count_sides(said, true);
    assert_eq!(again_kinds(&host), [0, 1, 0, 0]);
    assert_eq!(side_kinds(&host), [[0; 4]; 2]);
}

/// A side's shadow profile that would be handed another column than its live side's pool carries is
/// not asked but counted as skipped (the decode's too, beside its decode decided again).
#[test]
fn a_sides_shadow_of_another_column_is_skipped_and_counted() {
    let next = [Some(Rule::Place(1)); 2];
    let (host, seen) = shadowing((2, 2), [Rule::Place(0); 2], next, |document| {
        let aware = PolicySpec::preset("cache_aware").expect("a built-in preset");
        let aware = aware.profiles.into_values().next();
        let shadow = document.profiles.get_mut("decode-next");
        shadow.expect("the decode's shadow").score = aware.expect("the preset's profile").score;
    });
    paired(&host);
    assert_eq!(side_kinds(&host), [[0, 1, 0, 0], [0, 0, 0, 1]]);
    assert_eq!(seen.asks(), [1, 0]);

    let classes = every(2, 2);
    let asks = host.asks(&classes, true);
    let now = Instant::now();
    let first = leased(&host, &asks, now);
    let held = target_at(&first.decision, 0);
    let again = decode_again(&host, &asks, (&first, &held), now);
    assert!(again.lease.is_some(), "the call issues the decode");
    assert_eq!((again_kinds(&host), seen.asks()), ([0, 0, 0, 1], [2, 0]));
}

/// Beside a pair whose decode side the binding's all-vetoed rule steered, the decode's shadow is
/// put to that rule as its live side is, and compared with it. The prefill's shadow is asked too.
#[test]
fn a_decode_shadow_beside_a_decode_the_rule_steered_is_put_to_the_rule() {
    let next = [Some(Rule::Place(1)); 2];
    let (host, seen) = shadowing((2, 2), [Rule::Place(0); 2], next, |document| {
        let stock = PolicySpec::pair_presets("least_load", "least_load");
        let stock = stock.expect("the pair presets").profiles.remove("decode");
        let filter = stock.expect("the decode's profile").filter;
        for name in ["decode", "decode-next"] {
            let profile = document.profiles.get_mut(name);
            profile
                .expect("a decode profile")
                .filter
                .clone_from(&filter);
        }
    });
    for decode in host.decodes.iter() {
        decode.set_overloaded(true);
    }
    let decided = paired(&host);
    let live = decided.decision.pick().expect("a pair");
    assert_eq!(live.trace.lifted, LiftedVeto::Overload);
    assert_eq!(side_kinds(&host), [[0, 1, 0, 0], [0, 1, 0, 0]]);
    assert_eq!(seen.asks(), [1, 1]);
}

/// Beside a pair the pair's default made, each side's shadow follows the default as its live side
/// does and is compared, not counted as skipped: each shadow's picker is asked.
#[test]
fn a_sides_shadow_beside_the_pairs_default_is_compared() {
    let next = [Some(Rule::Place(1)); 2];
    let (host, seen) = shadowing((2, 2), [Rule::Place(0); 2], next, |document| {
        for name in ["prefill", "prefill-next"] {
            let profile = document.profiles.get_mut(name);
            let profile = profile.expect("a prefill profile");
            profile.filter = ["healthy", "not-overloaded"]
                .into_iter()
                .map(Into::into)
                .collect();
        }
    });
    for prefill in host.prefills.iter() {
        prefill.set_overloaded(true);
    }
    let decided = paired(&host);
    let live = decided.decision.pick().expect("a pair");
    assert_eq!(live.trace.lifted, LiftedVeto::Overload);
    let kinds = side_kinds(&host);
    for side in kinds {
        let (said, skipped) = (side.iter().sum::<u64>(), side[3]);
        assert_eq!((said, skipped), (1, 0), "{kinds:?}");
    }
    assert_eq!(seen.asks(), [1, 1]);
}

/// A sessions rule on the pair's binding, with no cap, that leaves a new
/// session to each side's profile.
pub(super) fn sticky(document: &mut PolicySpec) {
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    let mut rule = manual.rule(0).cloned().expect("its rule");
    (rule.assignment, rule.inflight_cap) = (Assignment::Delegate, u16::MAX);
    document.set_rule(0, Some(rule));
}

/// Beside a side its binding's sessions rule placed, the side's shadow is put to the rule too, from
/// what its live side read of the key. A shadow that follows a pin asks its picker nothing.
#[test]
fn a_keyed_pair_under_a_sessions_rule_counts_each_side_by_its_shadows_word() {
    let next = [Some(Rule::Place(1)); 2];
    let (host, seen) = shadowing((2, 2), [Rule::Place(0); 2], next, sticky);
    assert_eq!(host.picked(&paired(&host).decision), (0, 0));
    assert_eq!(side_kinds(&host), [[0, 1, 0, 0]; 2], "no pin to follow");
    assert_eq!(seen.asks(), [1, 1], "each shadow's own picker places");
    assert_eq!(host.picked(&paired(&host).decision), (0, 0));
    assert_eq!(side_kinds(&host), [[1, 1, 0, 0]; 2], "the key's pins");
    assert_eq!(seen.asks(), [1, 1], "a pin is followed with no picker");

    let classes = every(2, 2);
    let (asks, now) = (host.asks(&classes, true), Instant::now());
    let first = leased(&host, &asks, now);
    let held = target_at(&first.decision, 0);
    let again = decode_again(&host, &asks, (&first, &held), now);
    assert!(again.lease.is_some(), "the call issues the decode");
    assert_eq!((again_kinds(&host), seen.asks()), ([1, 0, 0, 0], [1, 1]));
}

/// A request with no key under a sessions rule is placed by its sides' profiles, as under no rule:
/// both sides' shadows are asked and compared, the decode's beside its decode decided again too.
#[test]
fn a_pair_with_no_key_under_a_sessions_rule_asks_both_shadows() {
    let next = [Some(Rule::Place(1)); 2];
    let (host, seen) = shadowing((2, 2), [Rule::Place(0); 2], next, sticky);
    let classes = every(2, 2);
    let mut asks = host.asks(&classes, false);
    asks.0.facts.session_key = Identity::NONE;
    leased(&host, &asks, Instant::now());
    assert_eq!(seen.asks(), [1, 1]);
    assert_eq!(side_kinds(&host), [[0, 1, 0, 0]; 2]);

    let mut later = host.asks(&classes, true);
    later.0.facts.session_key = Identity::NONE;
    let now = Instant::now();
    let first = leased(&host, &later, now);
    let held = target_at(&first.decision, 0);
    let _ = decode_again(&host, &later, (&first, &held), now);
    assert_eq!((again_kinds(&host), seen.asks()), ([0, 1, 0, 0], [2, 3]));
}

/// A side's shadow is held to the places its host states for that side, as its live side is: each
/// shadow takes the first row it is shown, the one place its side may take.
#[test]
fn a_sides_shadow_is_held_to_the_places_of_its_side() {
    let next = [Some(Rule::Place(0)); 2];
    let (host, seen) = shadowing((3, 3), [Rule::Place(0); 2], next, |_| {});
    let classes = every(3, 3);
    let mut asks = host.asks(&classes, false);
    asks.1.prefill_places = Some(&[1]);
    asks.1.decode_places = Some(&[2]);
    let decided = leased(&host, &asks, Instant::now());
    assert_eq!(host.picked(&decided.decision), (1, 2));
    assert_eq!(seen.asks(), [1, 1]);
    assert_eq!(side_kinds(&host), [[1, 0, 0, 0]; 2]);
}

/// The decode's shadow beside a decode decided again is held to the places its host states for the
/// decodes, as the call's live decode is: it takes the first row it is shown.
#[test]
fn a_later_decodes_shadow_is_held_to_the_places_of_its_side() {
    let next = [None, Some(Rule::Place(0))];
    let (host, seen) = shadowing((3, 3), [Rule::Place(0); 2], next, |_| {});
    let classes = every(3, 3);
    let mut asks = host.asks(&classes, true);
    asks.1.decode_places = Some(&[2]);
    let now = Instant::now();
    let first = leased(&host, &asks, now);
    let held = target_at(&first.decision, 0);
    let again = decode_again(&host, &asks, (&first, &held), now);
    assert_eq!(host.picked(&again.decision), (0, 2));
    assert_eq!((again_kinds(&host), seen.asks()), ([1, 0, 0, 0], [0, 2]));
}

/// A side that states no place and no mask is stated no constraints of its own by the pass: its
/// shadow reads the request's with no place and no mask ([`Beside::unstated`]; see [`Beside::of`]).
#[test]
fn a_side_that_states_nothing_is_shadowed_under_no_place_and_no_mask() {
    let cx = Constraints {
        places: Some(&[1]),
        stalled: &[0],
        held: &[0],
        counted_on_decode: true,
        ..Constraints::default()
    };
    let none: &[u32] = &[];
    for read in [Beside::unstated(&cx), unvetoed(None).of(&cx)] {
        assert_eq!((read.places, read.stalled, read.held), (None, none, none));
        assert!(read.counted_on_decode, "what the request states else");
    }
}

/// A side's shadow writes nothing to the records of sent prefixes: under `cache_aware` on both
/// sides a prompt goes back to the pair it was sent to at every draw, never to a shadow's workers.
#[test]
fn a_sides_shadow_writes_nothing_to_the_records_of_sent_prefixes() {
    let host = stock(["cache_aware"; 2], [Some("round_robin"); 2], (4, 4));
    let classes = every(4, 4);
    let sent = prompt(&host, 1_000);
    let placed = |seed: u64| {
        let mut asks = host.asks(&classes, false);
        asks.0.facts = RequestFacts { seed, ..facts() };
        sent.write_to(&mut asks.0.facts);
        host.picked(&leased(&host, &asks, Instant::now()).decision)
    };
    let first = placed(1);
    for seed in 2..34 {
        assert_eq!(placed(seed), first, "seed {seed}");
    }
    let kinds = side_kinds(&host);
    for side in kinds {
        assert_eq!((side.iter().sum::<u64>(), side[3]), (33, 0), "{kinds:?}");
        assert!(side[1] > 16, "a rotation takes other workers: {kinds:?}");
    }
}

/// A side's shadow turns no rotation of its live side: under round robin on both sides, each
/// shadowed by a round robin of its own, the pairs are those the document gives with no shadow.
#[test]
fn a_sides_shadow_turns_no_rotation_of_its_live_side() {
    let plain = host_under("round_robin", "round_robin");
    let host = stock(["round_robin"; 2], [Some("round_robin"); 2], (4, 4));
    let turns = |host: &Host| -> Vec<(usize, usize)> {
        (0..12)
            .map(|_| host.picked(&paired(host).decision))
            .collect()
    };
    let (shadowed, unshadowed) = (turns(&host), turns(&plain));
    assert_eq!(shadowed, unshadowed);
    let prefills: BTreeSet<usize> = shadowed.iter().map(|pair| pair.0).collect();
    assert_eq!(prefills.len(), 4, "every prefill takes its turn");
    let kinds = side_kinds(&host);
    for side in kinds {
        assert_eq!((side.iter().sum::<u64>(), side[3]), (12, 0), "{kinds:?}");
    }
}

/// A rotation's shadow takes no second turn at a decode decided again: the live call keeps the
/// decode the first decision named, and the shadow is handed it the same way, so it agrees.
#[test]
fn a_rotations_shadow_takes_no_second_turn_at_a_decode_decided_again() {
    let host = stock(["round_robin"; 2], [None, Some("round_robin")], (1, 4));
    let classes = every(1, 4);
    let asks = host.asks(&classes, true);
    let now = Instant::now();
    let mut decodes = BTreeSet::new();
    for _ in 0..8 {
        let first = leased(&host, &asks, now);
        let held = target_at(&first.decision, 0);
        let again = decode_again(&host, &asks, (&first, &held), now);
        let pair = host.picked(&first.decision);
        assert_eq!(host.picked(&again.decision), pair, "the first decode");
        decodes.insert(pair.1);
    }
    assert_eq!(decodes.len(), 4, "every decode takes its turn");
    assert_eq!(side_kinds(&host), [[0; 4], [8, 0, 0, 0]]);
    assert_eq!(again_kinds(&host), [8, 0, 0, 0]);
}

/// A shadow keeps the pair's first decode by its own profile's word, never its live side's: a
/// load-scoring shadow beside round robin decodes is handed none and decides afresh.
#[test]
fn a_shadow_that_scores_decides_afresh_beside_a_rotations_kept_decode() {
    let host = stock(["round_robin"; 2], [None, Some("least_load")], (4, 4));
    let classes = every(4, 4);
    let now = Instant::now();
    for seed in 0..4 {
        let sent = host.asks_by(&classes, (seed, true), None);
        let first = leased(&host, &sent, now);
        let kept = host.picked(&first.decision).1;
        // In the call's reports the empty queue is another decode's.
        let idle = (kept + 1) % 4;
        let call = host.asks_by(&classes, (seed, true), Some(queues(0, idle)));
        let held = target_at(&first.decision, 0);
        let again = decode_again(&host, &call, (&first, &held), now);
        assert_eq!(host.picked(&again.decision).1, kept, "the first decode");
    }
    assert_eq!(again_kinds(&host), [0, 4, 0, 0]);
}

/// The ring a pair's caller lends, of both lists' workers, and the facts
/// of a keyed request that stands at `position` of it.
fn on_ring<'a>(ring: &'a InOrder, position: &'a [u64; 1]) -> RequestFacts<'a> {
    RequestFacts {
        ring: Some(ring),
        ring_positions: position,
        ..keyed()
    }
}

/// The model's one ring over three prefills and three decodes.
fn model_ring() -> InOrder {
    let address = |at: &str| format!("grpc://{at}:9000");
    let model = "decode-1 prefill-2 decode-0 prefill-0 prefill-1 decode-2";
    InOrder(model.split(' ').map(address).collect())
}

/// What the shadow of `side` took at each of six places a request states
/// on the lent ring, beside the row its live side took there.
fn taken_on_ring(host: &Host, side: PairSide) -> Vec<(usize, Option<WorkerId>)> {
    let ring = model_ring();
    let taken = |position: u64| {
        let position = [position];
        let (decision, said) = said_beside(host, on_ring(&ring, &position));
        let live = host.picked(&decision);
        let shadow = said[side.index()].expect("the side's shadow");
        assert_ne!(shadow.kind, ShadowKind::Skipped, "the shadow ran");
        let live = match side {
            PairSide::Prefill => live.0,
            PairSide::Decode => live.1,
        };
        (live, shadow.first)
    };
    (0..6).map(taken).collect()
}

/// A side's shadow that reads a ring by the place both live sides state is lent the ring its
/// request lends: a plain-ring decode shadow beside the plain ring takes its live side's decode.
#[test]
fn a_sides_shadow_of_the_live_sides_ring_form_places_on_the_lent_ring() {
    let plain = "consistent_hashing";
    let host = stock([plain; 2], [None, Some(plain)], (3, 3));
    let taken = taken_on_ring(&host, PairSide::Decode);
    let lives: BTreeSet<usize> = taken.iter().map(|taken| taken.0).collect();
    assert!(
        lives.len() > 1,
        "the live decode follows the place: {taken:?}"
    );
    for (live, shadow) in taken {
        let live = worker_id(host.decodes[live].as_ref());
        assert_eq!(shadow, Some(live));
    }
}

/// A side's shadow that reads a ring by another place than its live side states is lent none and
/// places on its own ring: it takes one decode whatever place the request states.
#[test]
fn a_sides_shadow_of_another_ring_form_places_on_its_own_ring() {
    let plain = "consistent_hashing";
    let host = stock([plain; 2], [None, Some("prefix_hash")], (3, 3));
    let taken = taken_on_ring(&host, PairSide::Decode);
    let lives: BTreeSet<usize> = taken.iter().map(|taken| taken.0).collect();
    assert!(
        lives.len() > 1,
        "the live decode follows the place: {taken:?}"
    );
    let shadows: BTreeSet<Option<WorkerId>> = taken.iter().map(|taken| taken.1).collect();
    assert_eq!(shadows.len(), 1, "the shadow reads no place: {taken:?}");
}

/// Where a pair is lent one list of places for its two sides, a side's shadow is held to the
/// rule against both live sides: a prefix-form shadow is apart from the place either side states.
#[test]
fn a_sides_shadow_apart_from_either_live_side_is_lent_no_ring() {
    let (plain, form) = ("consistent_hashing", Some("prefix_hash"));
    let beds = [
        (PairSide::Prefill, ["least_load", plain], [form, None]),
        (PairSide::Decode, [plain, "least_load"], [None, form]),
        (PairSide::Prefill, [plain, "least_load"], [form, None]),
        (PairSide::Decode, ["least_load", plain], [None, form]),
    ];
    for (side, live, next) in beds {
        let host = stock(live, next, (3, 3));
        let taken = taken_on_ring(&host, side);
        let shadows: BTreeSet<Option<WorkerId>> = taken.iter().map(|taken| taken.1).collect();
        assert_eq!(shadows.len(), 1, "{side:?} reads no place: {taken:?}");
    }
}

/// The model's ring ([`model_ring`]) as a lender that answers the place it
/// is set at, for every key's text and for every head: a case moves its
/// request along the ring while the request's key stands.
#[derive(Debug)]
struct SetAt {
    ring: InOrder,
    at: AtomicU64,
}

impl LentRing for SetAt {
    fn position(&self, _: &str) -> u64 {
        self.at.load(Ordering::Relaxed)
    }

    fn head_position(&self, _: Head<'_>) -> Option<u64> {
        Some(self.at.load(Ordering::Relaxed))
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        self.ring.walk(position, take);
    }
}

/// [`taken_on_ring`] for the request the one call makes of what its caller states ([`Made`]): one
/// routing value in a header, and the model's ring lent ([`SetAt`]). The places a side reads are
/// those the call's own statement holds, and no case's. What the decode side's shadow took at each
/// of six places the lender answers, beside the row the live prefill took there.
fn taken_by_the_call(host: &Host) -> Vec<(usize, Option<WorkerId>)> {
    let ring = SetAt {
        ring: model_ring(),
        at: AtomicU64::new(0),
    };
    let classes = every(host.prefills.len(), host.decodes.len() as u32);
    let Asks(_, lists, _) = host.asks(&classes, false);
    let headers = [("x-smg-routing-key", "conv-1")];
    let stated = PlaceRequest {
        headers: &headers,
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists))
    };
    let own = host.engine.loaded();
    let sides = (own.members_of(lists.prefill), own.members_of(lists.decode));
    let taken = |place: u64| {
        ring.at.store(place, Ordering::Relaxed);
        // Made anew at each place: a making keeps what the lender answered.
        let made = Made::new(&host.engine, &stated, &[]);
        let mut request = made.make(host.engine.standing_spec());
        let (mut said, now): (SidesSaid, _) = ([None; 2], Instant::now());
        let lends: Lends<'_> = &|_| None;
        let (counted, room) = (SessionCountedUnder::default, Some((&mut said, lends)));
        let mut decision = undecided();
        lists.decide_sides::<false>(
            own,
            sides,
            None,
            now,
            &mut request,
            (None, None),
            |_| None,
            overlap::no_list,
            |_| true,
            counted,
            room,
            false,
            false,
            NoStep,
            &mut decision,
        );
        let shadow = said[PairSide::Decode.index()].expect("the decode's shadow");
        assert_ne!(shadow.kind, ShadowKind::Skipped, "the shadow ran");
        (host.picked(&decision).0, shadow.first)
    };
    (0..6).map(taken).collect()
}

/// What the two cases of the call's one list hold: a decode shadow under `next`, which reads a ring
/// by another word than `live` does, takes one decode whatever place the lender answers.
fn the_calls_one_list_holds_a_decode_shadow_to_both_sides(live: &str, next: &str) {
    let host = stock([live, "least_load"], [None, Some(next)], (3, 3));
    let taken = taken_by_the_call(&host);
    let lives: BTreeSet<usize> = taken.iter().map(|taken| taken.0).collect();
    assert!(
        lives.len() > 1,
        "the live prefill follows the place: {taken:?}"
    );
    let shadows: BTreeSet<Option<WorkerId>> = taken.iter().map(|taken| taken.1).collect();
    assert_eq!(shadows.len(), 1, "the shadow reads no place: {taken:?}");
}

/// The one call states a pair's one place for both sides and none of the decode side's own
/// ([`RequestFacts::decode_ring_positions`]): a prefix-form decode shadow is lent no ring.
#[test]
fn the_call_states_a_keys_one_place_for_both_sides_of_a_pair() {
    the_calls_one_list_holds_a_decode_shadow_to_both_sides("consistent_hashing", "prefix_hash");
}

/// The twin under the prefix form ahead of a decode side that reads no ring: the call states the
/// routing value as the request's one head, and a plain-ring decode shadow is lent no ring.
#[test]
fn the_call_states_a_requests_heads_once_for_both_sides_of_a_pair() {
    the_calls_one_list_holds_a_decode_shadow_to_both_sides("prefix_hash", "consistent_hashing");
}

/// The decode's shadow beside a decode decided again is lent the request's ring by the rule of a
/// side's at the first decision. The prefill's place holds no word: it ran already.
#[test]
fn a_later_decodes_shadow_is_lent_the_ring_by_the_rule_of_a_sides() {
    let plain = "consistent_hashing";
    let ring = model_ring();
    for (next, follows) in [(plain, true), ("prefix_hash", false)] {
        let host = stock([plain; 2], [None, Some(next)], (3, 3));
        let taken = |position: u64| {
            let position = [position];
            let facts = on_ring(&ring, &position);
            let (first, _) = said_beside(&host, facts);
            let held = target_at(&first, 0);
            let (again, said) = said_behind(&host, facts, Some(&held));
            assert_eq!(said[PairSide::Prefill.index()], None);
            let shadow = said[PairSide::Decode.index()].expect("the decode's shadow");
            assert_ne!(shadow.kind, ShadowKind::Skipped, "the shadow ran");
            (host.picked(&again).1, shadow.first)
        };
        let taken: Vec<_> = (0..6).map(taken).collect();
        let lives: BTreeSet<usize> = taken.iter().map(|taken| taken.0).collect();
        assert!(
            lives.len() > 1,
            "the live decode follows the place: {taken:?}"
        );
        if follows {
            for (live, shadow) in taken {
                let live = worker_id(host.decodes[live].as_ref());
                assert_eq!(shadow, Some(live), "{next}");
            }
        } else {
            let shadows: BTreeSet<_> = taken.iter().map(|taken| taken.1).collect();
            assert_eq!(shadows.len(), 1, "{next} reads no place: {taken:?}");
        }
    }
}

/// The facts of a keyed request of a pair whose two sides are stated their
/// own places on the lent ring: the prefill side stands at `places[0]` of
/// it, the decode side at `places[1]`.
fn on_ring_apart<'a>(ring: &'a InOrder, places: &'a [[u64; 1]; 2]) -> RequestFacts<'a> {
    RequestFacts {
        ring: Some(ring),
        ring_positions: &places[0],
        decode_ring_positions: Some(&places[1]),
        ..keyed()
    }
}

/// [`taken_on_ring`] for a pair whose two sides are stated their own
/// places: the decode side at each of six places of the lent ring, and the
/// prefill side three places further along.
fn taken_apart(host: &Host, side: PairSide) -> Vec<(usize, Option<WorkerId>)> {
    let ring = model_ring();
    let taken = |place: u64| {
        let places = [[(place + 3) % 6], [place]];
        let (decision, said) = said_beside(host, on_ring_apart(&ring, &places));
        let live = host.picked(&decision);
        let shadow = said[side.index()].expect("the side's shadow");
        assert_ne!(shadow.kind, ShadowKind::Skipped, "the shadow ran");
        let live = match side {
            PairSide::Prefill => live.0,
            PairSide::Decode => live.1,
        };
        (live, shadow.first)
    };
    (0..6).map(taken).collect()
}

/// Where each side of a pair is stated its own places on the lent ring, a side's shadow is held to
/// the rule against its own live side alone: one reading the ring as the other side does gets none.
#[test]
fn a_sides_shadow_is_held_to_its_own_sides_word_where_each_side_states_its_own() {
    let (plain, form) = ("consistent_hashing", "prefix_hash");
    // The side, its shadow, and whether that shadow reads the ring as the
    // side's own live profile does.
    let beds = [
        (PairSide::Decode, [None, Some(form)], true),
        (PairSide::Decode, [None, Some(plain)], false),
        (PairSide::Prefill, [Some(plain), None], true),
        (PairSide::Prefill, [Some(form), None], false),
    ];
    for (side, next, as_its_own) in beds {
        let host = stock([plain, form], next, (3, 3));
        let taken = taken_apart(&host, side);
        let lives: BTreeSet<usize> = taken.iter().map(|taken| taken.0).collect();
        assert!(
            lives.len() > 1,
            "{side:?}: the live side follows its place: {taken:?}"
        );
        if as_its_own {
            let list = match side {
                PairSide::Prefill => &host.prefills,
                PairSide::Decode => &host.decodes,
            };
            for (live, shadow) in taken {
                let live = worker_id(list[live].as_ref());
                assert_eq!(shadow, Some(live), "{side:?}");
            }
        } else {
            let shadows: BTreeSet<Option<WorkerId>> = taken.iter().map(|taken| taken.1).collect();
            assert_eq!(shadows.len(), 1, "{side:?} reads no place: {taken:?}");
        }
    }
}

/// The decode's shadow beside a decode decided again follows the same rule where each side is
/// stated its own places: held against the decode's own live profile alone.
#[test]
fn a_later_decodes_shadow_is_held_to_the_decodes_word_where_each_side_states_its_own() {
    let (plain, form) = ("consistent_hashing", "prefix_hash");
    let ring = model_ring();
    for (next, follows) in [(form, true), (plain, false)] {
        let host = stock([plain, form], [None, Some(next)], (3, 3));
        let taken = |place: u64| {
            let places = [[(place + 3) % 6], [place]];
            let facts = on_ring_apart(&ring, &places);
            let (first, _) = said_beside(&host, facts);
            let held = target_at(&first, 0);
            let (again, said) = said_behind(&host, facts, Some(&held));
            let shadow = said[PairSide::Decode.index()].expect("the decode's shadow");
            assert_ne!(shadow.kind, ShadowKind::Skipped, "the shadow ran");
            (host.picked(&again).1, shadow.first)
        };
        let taken: Vec<_> = (0..6).map(taken).collect();
        let lives: BTreeSet<usize> = taken.iter().map(|taken| taken.0).collect();
        assert!(
            lives.len() > 1,
            "the live decode follows its place: {taken:?}"
        );
        if follows {
            for (live, shadow) in taken {
                let live = worker_id(host.decodes[live].as_ref());
                assert_eq!(shadow, Some(live), "{next}");
            }
        } else {
            let shadows: BTreeSet<_> = taken.iter().map(|taken| taken.1).collect();
            assert_eq!(shadows.len(), 1, "{next} reads no place: {taken:?}");
        }
    }
}

/// What each open of a case's scope was handed: how many rows it was
/// shown, the request's budget, and the places whose own stalled bit was
/// set.
type SideOpens = Arc<Mutex<Vec<(usize, u32, Vec<u32>)>>>;

/// A filter of a host's own build that opens a scope over its side's rows,
/// as a plugin's stage does. It keeps every row and keeps what each open
/// was handed. Its name says its frame: `shown` and `shown-slow` state a
/// millisecond, and `shown-wide` ten seconds. The open of `shown-slow`
/// takes five milliseconds on the clock.
#[derive(Debug)]
struct ShownSide {
    name: &'static str,
    opens: SideOpens,
}

impl DecisionScope for ShownSide {
    fn open(&self, facts: &RequestFacts<'_>, rows: &[Candidate], _: &PoolFacts<'_>) {
        if self.name == "shown-slow" {
            thread::sleep(Duration::from_millis(5));
        }
        let stalled = rows.iter().filter(|row| row.health.stalled);
        let stalled = stalled.map(|row| row.position).collect();
        let handed = (rows.len(), facts.budget_micros, stalled);
        self.opens.lock().push(handed);
    }

    fn close(&self) {}

    fn frame_micros(&self) -> u32 {
        if self.name == "shown-wide" {
            10_000_000
        } else {
            1_000
        }
    }
}

impl Filter for ShownSide {
    fn name(&self) -> &'static str {
        self.name
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

/// A host of two prefills and three decodes under the stock pair of
/// `preset` on each side. Each side's shadow is its side's own profile
/// with the scope stages `next` names for it, the prefill's then the
/// decode's: a side with none names no shadow. With it, what the scopes
/// were handed.
fn showing_sides(preset: &str, next: [&[&str]; 2]) -> (Host, SideOpens) {
    showing_sides_over(preset, [&[], &[]], next)
}

/// [`showing_sides`] whose live sides hold the scope stages of `live` too,
/// the prefill's then the decode's. A side's shadow holds none of them.
fn showing_sides_over(preset: &str, live: [&[&str]; 2], next: [&[&str]; 2]) -> (Host, SideOpens) {
    let opens = SideOpens::default();
    let mut catalog = StageRegistry::builtin();
    for name in ["shown", "shown-slow", "shown-wide"] {
        let kept = Arc::clone(&opens);
        let added = catalog.filter(name, move || {
            Box::new(ShownSide {
                name,
                opens: Arc::clone(&kept),
            })
        });
        added.expect("a free name");
    }
    let document = PolicySpec::pair_presets(preset, preset);
    let mut document = document.expect("the pair presets");
    document.generation = 3;
    let mut sides = BTreeMap::new();
    for (side, stages) in ["prefill", "decode"].into_iter().zip(next) {
        if stages.is_empty() {
            continue;
        }
        let profile = document.profiles.get(side);
        let mut twin = profile.expect("the side's profile").clone();
        for &stage in stages {
            twin.filter.push(stage.into());
        }
        let name = format!("{side}-next");
        document.profiles.insert(name.clone(), twin);
        sides.insert(side.to_owned(), name);
    }
    if !sides.is_empty() {
        document.bindings[0].shadow = Some(ShadowSpec::Sides(sides));
    }
    for (side, stages) in ["prefill", "decode"].into_iter().zip(live) {
        let profile = document.profiles.get_mut(side);
        let profile = profile.expect("the side's profile");
        for &stage in stages {
            profile.filter.push(stage.into());
        }
    }
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    let spec = spec.unwrap_or_else(|refused| panic!("{preset}: {refused}"));
    (Host::under((spec, Arc::default()), 2, 3), opens)
}

/// One pair asked of the host's engine through the entry that issues its
/// lease, drawing by `seed`, under the vetoes its host states beside its
/// two lists: for the prefills and then for the decodes, the places masked
/// and those of them a hold stands on.
fn asked_under(host: &Host, seed: u64, vetoes: [[&[u32]; 2]; 2]) -> DecideOutcome {
    let classes = every(host.prefills.len(), host.decodes.len() as u32);
    let mut asks = host.asks_by(&classes, (seed, false), None);
    let [[prefill_stalled, prefill_held], [decode_stalled, decode_held]] = vetoes;
    asks.1.prefill_stalled = prefill_stalled;
    asks.1.prefill_held = prefill_held;
    asks.1.decode_stalled = decode_stalled;
    asks.1.decode_held = decode_held;
    leased(host, &asks, Instant::now())
}

/// A side's shadow profile may hold a stage that shows its rows to a plugin: the engine opens that
/// side's scope once a pair, behind the live decision, handed what the request has left.
#[test]
fn a_sides_shadow_that_shows_its_rows_is_asked_once_a_pair_under_its_own_scope() {
    let (host, opens) = showing_sides("least_load", [&["shown"], &["shown"]]);
    let (plain, _) = showing_sides("least_load", [&[], &[]]);
    for turn in 0..8 {
        let pair = host.picked(&paired(&host).decision);
        let alone = plain.picked(&paired(&plain).decision);
        assert_eq!(pair, alone, "turn {turn}");
    }
    let handed = std::mem::take(&mut *opens.lock());
    assert_eq!(handed.len(), 16, "one open a side a pair");
    for pair in handed.chunks(2) {
        let [(2, prefill_left, _), (3, decode_left, _)] = pair else {
            panic!("the prefills' scope, then the decodes': {pair:?}");
        };
        assert!(*prefill_left > u32::MAX / 2, "no budget stated: {pair:?}");
        assert!(
            decode_left <= prefill_left,
            "behind the prefill's: {pair:?}"
        );
    }
    let said = side_kinds(&host);
    for side in said {
        assert_eq!((side.iter().sum::<u64>(), side[3]), (8, 0), "{said:?}");
    }
    assert_eq!(side_kinds(&plain), [[0; 4]; 2]);
}

/// Each side's shadow is held to its own frames by what the request has left when the side is
/// asked: a budget holding the prefill's frame and not the decode's counts the decode's as skipped.
#[test]
fn a_budget_that_holds_the_prefills_frames_alone_skips_the_decodes_shadow() {
    // The prefill's frame is a millisecond, and the decode's ten seconds.
    let (host, opens) = showing_sides("least_load", [&["shown"], &["shown-wide"]]);
    let handed = || std::mem::take(&mut *opens.lock());
    let five_seconds = 5_000_000;
    assert!(asked(&host, five_seconds).decision.pick().is_some());
    let prefills = handed();
    assert_eq!(prefills.len(), 1, "the prefill's scope alone: {prefills:?}");
    assert_eq!(prefills[0].0, 2, "over the prefills");
    assert!(prefills[0].1 <= five_seconds - floor(), "{prefills:?}");
    let said = side_kinds(&host);
    let prefill = (said[0].iter().sum::<u64>(), said[0][3]);
    assert_eq!(prefill, (1, 0), "the prefill's is compared: {said:?}");
    assert_eq!(said[1], [0, 0, 0, 1], "the decode's is skipped");

    assert!(asked(&host, 60_000_000).decision.pick().is_some());
    assert_eq!(handed().len(), 2, "both frames are left");
    assert_eq!(side_kinds(&host).map(|side| side[3]), [0, 1]);

    assert!(asked(&host, floor() + 999).decision.pick().is_some());
    assert!(handed().is_empty(), "neither frame is left");
    assert_eq!(side_kinds(&host).map(|side| side[3]), [1, 2]);
}

/// A side's shadow that shows its rows is stated what the request has left when the side is asked,
/// on the engine's clock: each scope behind another is handed that much less.
#[test]
fn a_sides_shadow_that_shows_its_rows_is_stated_what_the_request_has_left() {
    let slow: &[&str] = &["shown-slow"];
    let (host, opens) = showing_sides_over("least_load", [&[], slow], [slow, &["shown"]]);
    let handed = || std::mem::take(&mut *opens.lock());
    let wide = 60_000_000;
    let classes = every(2, 3);
    let mut asks = host.asks(&classes, true);
    asks.0.facts.budget_micros = wide;
    let now = Instant::now();
    let first = leased(&host, &asks, now);
    let beside = handed();
    let [(3, live, _), (2, prefill_left, _), (3, decode_left, _)] = &beside[..] else {
        panic!("the live decodes' scope, then each side's shadow: {beside:?}");
    };
    assert_eq!(*live, wide, "the live side reads the budget as stated");
    assert!(prefill_left + 5_000 <= wide - floor(), "{beside:?}");
    assert!(decode_left + 5_000 <= *prefill_left, "{beside:?}");

    let held = target_at(&first.decision, 0);
    let _ = decode_again(&host, &asks, (&first, &held), now);
    let again = handed();
    let [(3, _, _), (3, later_left, _)] = &again[..] else {
        panic!("the live decodes' scope, then the decode's shadow: {again:?}");
    };
    assert!(later_left + 5_000 <= wide - floor(), "{again:?}");
}

/// A standing veto its host states beside a side's list is written into that side's rows where the
/// shadow shows them: the shadow is asked under the veto, and its stage reads the bits in the rows.
#[test]
fn a_veto_beside_a_side_whose_shadow_shows_its_rows_is_written_into_them() {
    use crate::document::spec::PRESETS;
    // The first prefill is masked, and the first decode under a hold: one
    // prefill and two decodes are left.
    let vetoes: [[&[u32]; 2]; 2] = [[&[0], &[]], [&[0], &[0]]];
    for preset in PRESETS {
        let (host, opens) = showing_sides(preset, [&["shown"], &["shown"]]);
        let (plain, _) = showing_sides(preset, [&[], &[]]);
        for seed in 0..16 {
            let pair = host.picked(&asked_under(&host, seed, vetoes).decision);
            assert!(
                pair.0 == 1 && pair.1 != 0,
                "{preset}, seed {seed}: {pair:?}"
            );
            let alone = plain.picked(&asked_under(&plain, seed, vetoes).decision);
            assert_eq!(pair, alone, "{preset}, seed {seed}");
        }
        let handed = std::mem::take(&mut *opens.lock());
        let said = side_kinds(&host);
        let asked = said.map(|side| side.iter().sum::<u64>() - side[3]);
        assert_eq!(
            handed.len() as u64,
            asked[0] + asked[1],
            "{preset}: {said:?}"
        );
        // No preset leaves both sides unasked: under `manual` the picker's assignment places each
        // side's shadow too, under its own scope.
        assert!(asked[0] + asked[1] > 0, "{preset}: {said:?}");
        if preset == "manual" {
            assert_eq!(asked, [16, 16], "{preset}: {said:?}");
        }
        for (rows, _, stalled) in &handed {
            assert!([2, 3].contains(rows), "{preset}");
            assert_eq!(stalled, &[0], "{preset}: the veto is in the rows");
        }
    }
}

/// The decode asked again asks a decode's shadow that shows its rows once more, under its own scope
/// over the decodes, where the call has the frame left; with less beside the floor it skips it.
#[test]
fn a_decode_decided_again_asks_a_shadow_that_shows_its_rows_where_its_frame_is_left() {
    let (host, opens) = showing_sides("least_load", [&[], &["shown"]]);
    let handed = || std::mem::take(&mut *opens.lock());
    let classes = every(2, 3);
    let mut asks = host.asks(&classes, true);
    let now = Instant::now();
    let first = leased(&host, &asks, now);
    let held = target_at(&first.decision, 0);
    assert_eq!(handed().len(), 1, "the pair's decode side");
    let again = decode_again(&host, &asks, (&first, &held), now);
    assert!(again.decision.pick().is_some());
    let shown = handed();
    assert_eq!(shown.len(), 1, "the call's decode side: {shown:?}");
    assert_eq!(shown[0].0, 3, "over the decodes");
    let said = again_kinds(&host);
    assert_eq!((said.iter().sum::<u64>(), said[3]), (1, 0), "{said:?}");

    asks.0.facts.budget_micros = floor() + 999;
    let first = leased(&host, &asks, now);
    let held = target_at(&first.decision, 0);
    let short = decode_again(&host, &asks, (&first, &held), now);
    assert!(short.decision.pick().is_some());
    assert!(handed().is_empty(), "the frame is not left");
    assert_eq!(again_kinds(&host)[3], 1);
}
