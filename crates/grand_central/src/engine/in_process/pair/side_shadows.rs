//! A pair's shadows by side: what its shadows say beside a pair's
//! decision, left in the room its entry lent, and the count of it.
//!
//! [`ask_sides`] asks them right behind the decision, a first decision's
//! ([`side_shadows`]) and a decode's decided again ([`later_shadow`]),
//! and [`count_sides`] counts what they said. The pair's pass comes here
//! only behind the scratch's word that the decision's binding names a
//! side's shadow.
//!
//! This module is a child of the pair's because it reads private items of
//! that module as they stand: [`Beside`] and its word for a side that
//! states nothing, and [`first_decode`].

use super::{first_decode, under_canary, Beside, Held};
use crate::engine::{
    decision::{Decision, PairSide, Pick, ShadowKind},
    explain::shadow::{budget_left, ShadowSide, Shadowed, SHADOW_FLOOR},
    framework::{PairPools, Scratch, ShadowRows},
    in_process::{with_shadow, Loaded},
    records::with_shadow::{left_behind, Lends},
    view::{Constraints, PoolFacts, RequestFacts, WorkerId},
};
// `Engine`, `InProcess`, `decided` and the pair's two decisions are named
// only by doc links of this module.
#[cfg(doc)]
use crate::engine::{
    framework::Engine,
    in_process::{
        pair::{decide_decode_records, decide_records, decided},
        InProcess,
    },
};

/// What each side's shadow said beside a pair's first decision, the
/// prefill's then the decode's ([`side_shadows`]): `None` for a side that
/// was due none, and for one whose shadow panicked. Beside a decode
/// decided again the decode's place holds its shadow's word
/// ([`later_shadow`]) and the prefill's holds none. The room an entry
/// lends its decision for those words: an entry that counts no side's
/// shadow lends none, and its decision asks none.
pub(in crate::engine::in_process) type SidesSaid = [Option<Shadowed>; 2];

/// The room an entry lends its decision for its sides' shadows
/// ([`SidesSaid`]), with what the request lends a side's shadow profile
/// alone ([`RequestMaker::shadow_ring`](crate::engine::RequestMaker::shadow_ring)).
/// A side's shadow asks it inside its run, under its catch, so a lender
/// that panics is the shadow's fault, and behind the run's filters, so a
/// shadow whose set they emptied asks nothing ([`Engine::shadow_side`]).
/// A shadow profile one of whose filters declares the ring need asks
/// ahead of them.
pub(in crate::engine::in_process) type Room<'s, 'l> = (&'s mut SidesSaid, Lends<'l>);

/// Asks each side's shadow beside `live`, a pair's decision by `own`
/// over the records of its two lists, and leaves in `said` what it said.
/// Beside a first decision ([`decide_records`]) that is the prefill's
/// word and the decode's ([`side_shadows`]). Beside the decode decided
/// again behind `held` ([`decide_decode_records`]) it is the decode's
/// alone, in the decode's place ([`later_shadow`]): the prefill ran
/// already. The shadows run on the scratch as that decision left it,
/// ahead of anything else that writes it.
///
/// The pair's pass asks here right behind its decision, where the
/// decision stands and is read by reference, and only behind the
/// scratch's word that the binding the decision ran under names a side's
/// shadow ([`Scratch::sides_shadowed`]). A pair of any other binding
/// never comes.
///
/// `sides` are the request's constraints and each side's own as the pass
/// stated them ahead of the decision, the prefills' then the decodes',
/// and none where the decision read the request's for both: a side's
/// shadow then reads the request's with no place and no mask
/// ([`Beside::unstated`]). Everything the decision read comes by
/// reference, the pools too: the pass keeps nothing through its decision
/// for a shadow that is not asked.
///
/// Out of line: the path of every such pair, and of a decision lent no
/// room, holds one call of it and no part.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the live decision read, the pair it is decided again behind, and the room its shadows' words are left in"
)]
pub(super) fn ask_sides(
    own: Loaded<'_, '_>,
    request: (&RequestFacts<'_>, Lends<'_>),
    (cx, stated): (&Constraints<'_>, Option<[&Constraints<'_>; 2]>),
    (pool, pools): (&PoolFacts<'_>, &PairPools<'_>),
    held: Option<Held<'_>>,
    live: &Decision,
    scratch: &mut Scratch,
    said: &mut SidesSaid,
) {
    match held {
        None => {
            let sides = || match stated {
                Some([prefills, decodes]) => [*prefills, *decodes],
                None => [Beside::unstated(cx); 2],
            };
            *said = side_shadows(own, request, sides, pool, *pools, live, scratch);
        }
        Some(held) => {
            let side = (cx, stated.map(|[_, decodes]| decodes));
            let later = later_shadow(own, request, side, pool, *pools, (held, live), scratch);
            said[PairSide::Decode.index()] = later;
        }
    }
}

/// What each side's shadow said beside `live`, a pair's first decision
/// over the records of its two lists ([`decide_records`]), which read the
/// request's constraints with each side's places and mask (`sides`).
///
/// A side's shadow is due where the pair's binding names one for it that
/// is free to run ([`Engine::shadows_side`]) and a profile made the live
/// decision. A request refused ahead of the pair's profiles has no shadow,
/// as a single's has none: no profile decided it
/// ([`Trace::made_under`](crate::engine::decision::Trace::made_under)).
/// The binding is the one the pair's decision ran under: the one that
/// takes its model whole, and its request's own where a fact of the
/// request chooses among the model's pair bindings. That decision kept
/// the binding's place in the scratch, and the word is read there: no
/// binding is found again ([`Engine::shadow_found`]).
///
/// A side that is due is decided once more by its shadow profile
/// ([`Engine::shadow_side`]): over the records the live decision read and
/// the scratch it left, under that side's own places and mask. A shadow
/// profile that reads a ring where neither live side does is stated its
/// own place on the ring the request lends, asked of `lends` inside the
/// run, behind its filters or, where one of them declares the ring need,
/// ahead of them. The run writes the scratch and the shadow
/// profile's stages. It writes no record of sent prefixes, issues nothing
/// and tells no stage.
///
/// A side that is due and not asked is said as skipped
/// ([`ShadowKind::Skipped`]): beside a pair that was shed, under less than
/// [`SHADOW_FLOOR`] of the request's stated budget, and where the engine's
/// run says none. That run says none where the side's shadow profile would
/// be handed another column than the side's pool carries
/// ([`Engine::side_apart`]). Beside a side its binding's sessions rule or
/// its picker's assignment placed, the shadow's word is counted too: the
/// engine puts it to the same, or runs its profile
/// ([`Engine::shadow_side`]).
///
/// A prefill's shadow that would ask the pair's default says none too,
/// under a live decode profile with a hard filter that holds a scope or
/// reads more than a row ([`Engine::shadow_side`]).
///
/// A side's shadow that shows its rows to a plugin
/// ([`Engine::side_shown`]) is asked by its own word ([`shown`]), in the
/// place of the run of a side that holds no scope, which says none for
/// it. It is stated what the request has left when it is asked: behind
/// the live pair's decision for the prefill's, and behind that shadow too
/// for the decode's. The engine's run says none for a request that has not
/// that side's plugins' frames left beside the floor.
///
/// Beside a pair whose decode side the binding's all-vetoed rule steered,
/// the decode's shadow is put to that rule and compared. Beside a pair the
/// pair's default made, each side's shadow follows the default as its live
/// side does. Beside a pair a weighing prefill profile's lift alone placed,
/// each runs as beside any pair of the profiles. Both are compared.
/// So the kinds a side counts add up to the decisions its pair's profiles
/// made.
///
/// Each side's run stands under the engine's catch
/// ([`InProcess::caught`]): a shadow that panics costs its request
/// nothing, is counted with the engine's faults and says nothing, and the
/// other side is asked all the same.
///
/// `sides` gives each side's constraints as the live decision read them,
/// the prefill's then the decode's, and is asked only where a side's
/// shadow is due. A pair's first decision hands the two its pass stated
/// ahead of the decision ([`ask_sides`]). An encode request's first
/// decision hands the two its pass decided the pair under
/// ([`sides_under`]). Each entry gives a closure of its own, so each
/// holds this walk in line: one body called by both read 117 to 128
/// instructions more a pair's first decision with both sides' shadows
/// named.
fn side_shadows<'c>(
    own: Loaded<'_, '_>,
    (facts, lends): (&RequestFacts<'_>, Lends<'_>),
    sides: impl FnOnce() -> [Constraints<'c>; 2],
    pool: &PoolFacts<'_>,
    pools: PairPools<'_>,
    live: &Decision,
    scratch: &mut Scratch,
) -> SidesSaid {
    let engine = own.document.spec.engine();
    let made = live.trace().made_under();
    let word = made.and_then(|_| engine.shadow_found(scratch));
    let Some((at, ShadowRows::Sides)) = word else {
        return [None; 2];
    };
    // A pair its binding's canary decided asks no side's shadow, as a
    // single request does: a shadow's kinds answer against the binding's
    // own profiles. The canary is asked as the decision asked it.
    if engine.pair_canary_takes(at, facts) {
        return [None; 2];
    }
    let [prefill_cx, decode_cx] = sides();
    let left = budget_left(facts);
    PairSide::BOTH.map(|side| {
        if !engine.shadows_side(at, side) {
            return None;
        }
        let said = |kind, first| {
            Some(Shadowed {
                binding: at,
                kind,
                first,
            })
        };
        // A live pick and a budget over the floor: else the side is due
        // and not asked.
        let Some(pick) = live.pick().filter(|_| left >= SHADOW_FLOOR) else {
            return said(ShadowKind::Skipped, None);
        };
        // A side whose shadow shows its rows to a plugin is asked by its
        // own word, stated what the request has left: the decode's behind
        // the prefill's. It leaves here, ahead of the run below, which
        // would say none for it. This road takes copies of what it reads,
        // so that run keeps nothing for it.
        if engine.side_shown(at, side) {
            let (cx, decode_cx, scratch) = (prefill_cx, decode_cx, &mut *scratch);
            return shown(own, at, side, facts, pick, &mut move |left| {
                engine.shadow_side_as::<true>(
                    at, side, left, pool, pools, &cx, &decode_cx, pick, scratch, lends,
                )
            });
        }
        let ran = own.caught(|| {
            let (cx, decode_cx) = (&prefill_cx, &decode_cx);
            Ok(engine.shadow_side(
                at, side, facts, pool, pools, cx, decode_cx, pick, scratch, lends,
            ))
        });
        match ran {
            Ok(Some(shadow)) => {
                let (kind, first) = beside(side, pick, &shadow);
                said(kind, first)
            }
            // The engine's run says none for a profile of another column
            // and for a prefill's shadow that may not ask the default.
            Ok(None) => said(ShadowKind::Skipped, None),
            // The shadow panicked: counted where it was caught.
            Err(_) => None,
        }
    })
}

/// [`side_shadows`] for an entry that holds each side's constraints as
/// its live decision read them: an encode request's first decision
/// ([`super::super::encode::decided`]). Its pass decides the pair under
/// constraints it narrows itself, the prefills of a class with an open
/// encoder and the decodes that take images, and keeps its word of them
/// in its own buffers. The entry asks here right behind the pass, on the
/// scratch the pair's decision left, which no later line of the pass
/// writes: `sides` are the prefills' and the decodes' of that decision
/// (`Scratch::beside_encode_pair`), and a side's shadow reads the rows
/// its live side read. `live` is the pass's answer: the pair's pick, or
/// the shed of a request turned away behind it, beside which a side that
/// is due is said as skipped.
pub(in crate::engine::in_process) fn sides_under(
    own: Loaded<'_, '_>,
    request: (&RequestFacts<'_>, Lends<'_>),
    sides: (&Constraints<'_>, &Constraints<'_>),
    pool: &PoolFacts<'_>,
    pools: PairPools<'_>,
    live: &Decision,
    scratch: &mut Scratch,
) -> SidesSaid {
    let sides = || [*sides.0, *sides.1];
    side_shadows(own, request, sides, pool, pools, live, scratch)
}

/// What a side's shadow that shows its rows to a plugin said beside the
/// live `pick` ([`Engine::side_shown`]). `run` asks the side by its own
/// word ([`Engine::shadow_side_as`], [`Engine::shadow_decode_later_as`]),
/// stated what the request has left by now ([`left_behind`]): the request
/// waits for the plugin's answer. One clock read for a side of this kind,
/// and none for any other.
///
/// The run stands under the engine's catch, as the run of a side that
/// holds no scope ([`side_shadows`]). A run that says none is said as
/// skipped: so over a mask beside the side's rows, and for a request that
/// has not the side's plugins' frames left beside the floor.
///
/// Cold and out of line. A pair whose side shadows hold no plugin stage
/// asks one test a side for it, ahead of that side's run, and that run
/// keeps nothing for this road.
#[cold]
#[inline(never)]
fn shown<'f>(
    own: Loaded<'_, '_>,
    at: u32,
    side: PairSide,
    facts: &RequestFacts<'f>,
    pick: &Pick,
    run: &mut dyn FnMut(&RequestFacts<'f>) -> Option<Decision>,
) -> Option<Shadowed> {
    let behind = left_behind(&own.clock, facts.now_micros, facts);
    let (kind, first) = match own.caught(|| Ok(run(&behind))) {
        Ok(Some(shadow)) => beside(side, pick, &shadow),
        Ok(None) => (ShadowKind::Skipped, None),
        // The shadow panicked: counted where it was caught.
        Err(_) => return None,
    };
    Some(Shadowed {
        binding: at,
        kind,
        first,
    })
}

/// How `shadow`, the decision of a side's shadow, stands beside the live
/// `pick` of its pair, and the worker the shadow took. A pair's first
/// target names its prefill, with the decode beside it, at a first
/// decision and at a decode decided again: a side is compared by its own
/// row of that target.
fn beside(side: PairSide, pick: &Pick, shadow: &Decision) -> (ShadowKind, Option<WorkerId>) {
    let first = shadow.pick().and_then(|pick| pick.targets.first());
    let taken = pick.targets.first().and_then(|target| match side {
        PairSide::Prefill => Some(target.position),
        PairSide::Decode => target.pair.map(|pair| pair.decode_position),
    });
    let kind = match first {
        Some(first) if Some(first.position) == taken => ShadowKind::Agreed,
        Some(_) => ShadowKind::OtherTarget,
        None => ShadowKind::OtherOutcome,
    };
    (kind, first.map(|first| first.id))
}

/// What the decode side's shadow said beside the decode decided again,
/// `again`: the target the pair holds and the live decision behind its
/// prefill ([`decide_decode_records`]), which read the request's
/// constraints with the decode list's places and mask. They come as the
/// pass stated them ahead of the call, beside the request's own, and as
/// none where the call read the request's ([`ask_sides`]).
///
/// The shadow is due where the pair's binding names one for its decode
/// side that is free to run ([`Engine::shadows_side`]) and the call was
/// decided under the decode profile's name
/// ([`Trace::made_under`](crate::engine::decision::Trace::made_under)): a
/// call refused ahead of it has no shadow. The binding is the one the
/// call ran under: where a fact of the request chooses among the model's
/// pair bindings, the one the call's own request takes, and the first of
/// them where none takes it. The call kept that binding's place in the
/// scratch, and the word is read there ([`Engine::shadow_found`]).
///
/// A shadow that is due is asked once ([`Engine::shadow_decode_later`]):
/// over the partners of the held prefill the live call read, under the
/// decode list's places and mask, on the call's own draw sequence. It is
/// handed the decode the pair's first decision named, as the live call is
/// ([`first_decode`]): a shadow whose picker takes turns keeps that decode
/// and takes no turn, as its live side takes none. One that reads a ring
/// where neither live side does is stated its own place on the ring the
/// request lends, as beside a first decision ([`side_shadows`]). It is
/// said as skipped ([`ShadowKind::Skipped`]) beside a call that picked no
/// decode, under less than [`SHADOW_FLOOR`] of the request's stated
/// budget, and where the engine's run says none, as a side's is beside a
/// pair's first decision ([`side_shadows`]). One that shows its rows to a
/// plugin is stated what the request has left behind the live call, as a
/// side's is there. The run stands under the engine's catch
/// ([`InProcess::caught`]): a shadow that panics costs its call nothing
/// and is counted with the engine's faults.
fn later_shadow(
    own: Loaded<'_, '_>,
    (facts, lends): (&RequestFacts<'_>, Lends<'_>),
    (cx, stated): (&Constraints<'_>, Option<&Constraints<'_>>),
    pool: &PoolFacts<'_>,
    pools: PairPools<'_>,
    (held, live): (Held<'_>, &Decision),
    scratch: &mut Scratch,
) -> Option<Shadowed> {
    let engine = own.document.spec.engine();
    let made = live.trace().made_under();
    let word = made.and_then(|_| engine.shadow_found(scratch));
    let Some((at, ShadowRows::Sides)) = word else {
        return None;
    };
    // A decode its binding's canary decided is due no shadow, as its pair's
    // first decision was due none ([`side_shadows`]). The live call's rule
    // is read again, and the canary is asked nothing: the pair it holds
    // says whether it is its canary's, and the spec in force whether the
    // binding names one now ([`Engine::decode_again`]).
    let canarys = under_canary(held) && engine.pair_names_a_canary(at);
    if !engine.shadows_side(at, PairSide::Decode) || canarys {
        return None;
    }
    let said = |kind, first| {
        Some(Shadowed {
            binding: at,
            kind,
            first,
        })
    };
    let Some(pick) = live.pick().filter(|_| budget_left(facts) >= SHADOW_FLOOR) else {
        return said(ShadowKind::Skipped, None);
    };
    // The constraints of the live call: the decodes' own as the pass
    // stated them, and else the request's with no place and no mask. The
    // run states the decode phase itself, where it takes the decodes'
    // side of the pools.
    let decode_cx = stated.map_or_else(|| Beside::unstated(cx), |decodes| *decodes);
    let first = first_decode(held);
    // A shadow that shows its rows to a plugin is asked by its own word,
    // stated what the request has left behind the live call. It leaves
    // here with copies of what it reads, ahead of the run below, as a
    // side's does beside a first decision ([`side_shadows`]).
    if engine.side_shown(at, PairSide::Decode) {
        let (cx, prefill, scratch) = (decode_cx, held.id, &mut *scratch);
        return shown(own, at, PairSide::Decode, facts, pick, &mut move |left| {
            engine.shadow_decode_later_as::<true>(
                at, left, pool, pools, prefill, first, &cx, scratch, lends,
            )
        });
    }
    let ran = own.caught(|| {
        let cx = &decode_cx;
        Ok(engine.shadow_decode_later(at, facts, pool, pools, held.id, first, cx, scratch, lends))
    });
    match ran {
        Ok(Some(shadow)) => {
            let (kind, first) = beside(PairSide::Decode, pick, &shadow);
            said(kind, first)
        }
        Ok(None) => said(ShadowKind::Skipped, None),
        // The shadow panicked: counted where it was caught.
        Err(_) => None,
    }
}

/// What each shadow said beside a pair's decision by `own` ([`decided`]),
/// counted in its own table ([`with_shadow::count`]): a first decision's
/// under its side, and the decode decided `again` apart from the decode
/// its pair named first ([`ShadowSide::DecodeAgain`]).
///
/// A room that holds no word is counted nowhere, by one test in line: a
/// pair whose binding names no side's shadow leaves here, under a
/// document that names one for another binding. The count is out of line
/// ([`count_said`]): the path of a document that names no shadow holds
/// no part of it. The room is read where its entry holds it: handed
/// over as a value, it was copied for the test.
#[inline]
pub(in crate::engine::in_process) fn count_sides(
    own: Loaded<'_, '_>,
    said: &SidesSaid,
    again: bool,
) {
    if said.iter().any(Option::is_some) {
        count_said(own, said, again);
    }
}

/// [`count_sides`] for a room that holds a word, read where it stands.
#[inline(never)]
fn count_said(own: Loaded<'_, '_>, said: &SidesSaid, again: bool) {
    for (side, said) in PairSide::BOTH.into_iter().zip(said) {
        if let Some(said) = *said {
            let asked = if again {
                ShadowSide::DecodeAgain
            } else {
                ShadowSide::of_pair(side)
            };
            with_shadow::count(own, said, asked);
        }
    }
}
