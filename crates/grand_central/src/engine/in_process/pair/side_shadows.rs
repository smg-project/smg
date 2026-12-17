//! Compare both sides' shadows on the first decision and only the decode's on a later call.
//!
//! Require [`Room`] and a true [`Scratch::sides_shadowed`]. A refusal before any profile ran
//! has no shadow and may leave a stale binding in scratch. Check the trace before reusing
//! the live binding from [`Engine::shadow_found`], even when request facts choose it.
//!
//! Only decisions by the binding's own profiles qualify. Canary decisions have no shadows.
//! A runnable shadow ([`Engine::shadows_side`]) then counts as [`ShadowKind::Skipped`] for
//! no live pick, a stated budget below [`SHADOW_FLOOR`], or an engine run returning `None`.
//! Shadows may write scratch and their own stages, but record no sent prefixes, issue no
//! leases and send no stage notifications.

use super::{first_decode, under_canary, Beside, Held};
use crate::engine::{
    decision::{Decision, PairSide, Pick, ShadowKind},
    explain::shadow::{budget_left, ShadowSide, Shadowed, SHADOW_FLOOR},
    framework::{PairPools, Scratch, ShadowRows},
    in_process::{with_shadow, Loaded},
    records::with_shadow::{left_behind, Lends},
    view::{Constraints, PoolFacts, RequestFacts, WorkerId},
};
#[cfg(doc)]
use crate::engine::{
    framework::Engine,
    in_process::{
        pair::{decide_decode_records, decide_records, decided},
        InProcess,
    },
};

/// Prefill then decode. `None` means no shadow was due or its run panicked. Each side has
/// its own [`InProcess::caught`] so a panic counts as an engine fault without failing the
/// request or preventing the other side's run.
pub(in crate::engine::in_process) type SidesSaid = [Option<Shadowed>; 2];

/// Entries that count no side shadows lend no room and ask none. When neither live side
/// reads a ring, a shadow that needs one can ask for its own place via
/// [`RequestMaker::shadow_ring`](crate::engine::RequestMaker::shadow_ring).
/// Ask inside the catch so a lender panic counts as a shadow fault. Ask before filtering
/// if a filter declares the need or the run uses a session rule or assignment. Otherwise
/// ask only after filtering and only if rows survive.
pub(in crate::engine::in_process) type Room<'s, 'l> = (&'s mut SidesSaid, Lends<'l>);

/// Call immediately after [`decide_records`] or [`decide_decode_records`], before any other
/// scratch write. Borrow the live decision's inputs so the pass need not retain them for
/// shadows it may never ask. Pass each side's original places and mask in prefill, decode
/// order. When both sides used the request's constraints, pass `None` for `stated` so
/// [`Beside::unstated`] clears places and masks.
///
/// With `held`, the prefill already ran. Leave its slot empty in `said` since only the
/// decode slot receives the result of [`later_shadow`].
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

/// Separate closures in [`ask_sides`] and [`sides_under`] allow inlining and defer copying
/// the live constraints (prefill then decode) until the binding and canary checks pass.
/// Session rules, picker assignments, all-vetoed steering, the pair default and a weighing
/// prefill's lift still allow comparison. See [`Engine::shadow_side_as`] for when a shadow
/// follows the live rule or runs its own profile.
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
    // Repeat the live decision's canary test on the same facts.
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
        let Some(pick) = live.pick().filter(|_| left >= SHADOW_FLOOR) else {
            return said(ShadowKind::Skipped, None);
        };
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
            // A column mismatch skips the shadow. So does needing the pair default for
            // a prefill shadow when a live decode hard filter holds a scope or isn't row-wise.
            Ok(None) => said(ShadowKind::Skipped, None),
            Err(_) => None,
        }
    })
}

/// Call immediately after the encode pass with the scratch and constraints from
/// [`Scratch::beside_encode_pair`]. This keeps [`side_shadows`] on the live rows, including
/// any restrictions to prefill classes with an open encoder and decodes that take images.
/// Pass the final decision as `live` so a shed after the pair's pick skips each due shadow.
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

/// The ordinary run returns `None` for shadows that show rows to a plugin. The request
/// waits for the plugin, so read the clock once per such side to give the scoped run the
/// budget left after the live decision and any preceding prefill shadow. Skip the whole
/// shadow if the rows carry a stalled mask or the plugin frames plus [`SHADOW_FLOOR`]
/// exceed that budget.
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
        Err(_) => return None,
    };
    Some(Shadowed {
        binding: at,
        kind,
        first,
    })
}

/// Even on a later decode, the live pair's first target names the prefill and carries the
/// decode alongside it. Compare the shadow's first target with its own side's position.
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

/// When request facts select among the model's pair bindings and none matches this call,
/// the live decode falls back to the first of them. [`Engine::shadow_decode_later_as`]
/// uses the same partners of the held prefill and the live call's draw sequence. Supply
/// [`first_decode`] so a rotation can keep that decode without taking another turn when
/// the shadow's own profile and filters allow it.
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
    // Match [`Engine::decode_again`]. The held pair and current binding decide whether
    // this is still a canary call, without asking the canary again.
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
    // The run sets the decode phase when it reads the decode pool.
    let decode_cx = stated.map_or_else(|| Beside::unstated(cx), |decodes| *decodes);
    let first = first_decode(held);
    let prefill = (held.id, held.position);
    if engine.side_shown(at, PairSide::Decode) {
        let (cx, scratch) = (decode_cx, &mut *scratch);
        return shown(own, at, PairSide::Decode, facts, pick, &mut move |left| {
            engine.shadow_decode_later_as::<true>(
                at, left, pool, pools, prefill, first, &cx, scratch, lends,
            )
        });
    }
    let ran = own.caught(|| {
        let cx = &decode_cx;
        Ok(engine.shadow_decode_later(at, facts, pool, pools, prefill, first, cx, scratch, lends))
    });
    match ran {
        Ok(Some(shadow)) => {
            let (kind, first) = beside(PairSide::Decode, pick, &shadow);
            said(kind, first)
        }
        Ok(None) => said(ShadowKind::Skipped, None),
        Err(_) => None,
    }
}

/// Use `again = false` for a first decision ([`decided`]) and `true` for a later decode
/// so [`with_shadow::count`] counts them separately. Borrow `said` to avoid copying it
/// just to check for empty slots when only another binding names a shadow.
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
