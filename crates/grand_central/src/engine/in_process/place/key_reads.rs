use std::cell::Cell;

use super::{PlaceRequest, SessionVerdict};
use crate::{
    engine::{
        decision::Decision,
        framework::PAIR_CANARIES,
        in_process::{InProcess, Loaded},
        sticky_sessions::DecodeVerdict,
    },
    tracking::{placement::KeyReads, DecisionGuard, KeyRead},
};

#[inline(always)]
pub(super) fn key_verdicts(decision: &Decision) -> Option<(Option<u16>, bool)> {
    let pick = decision.pick()?;
    let first = (pick.session_verdict != SessionVerdict::None).then_some(pick.trace.profile);
    let decode = pick.targets.first().and_then(|target| target.pair);
    let decode = decode.is_some_and(|pair| pair.decode_verdict != DecodeVerdict::NONE);
    Some((first, decode))
}

/// Read the maker's cell after the walk so [`key_read_into`] sees the source kind from the last
/// derivation; the maker keeps none when no sessions rule can override a picker.
#[inline(always)]
pub(super) fn states_key_read(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    held: &mut DecisionGuard<&'static InProcess>,
    from: &Cell<KeyRead>,
) {
    let from = from.get();
    if from != KeyRead::NONE {
        key_read_into(engine, request.model, held, from);
    }
}

/// Record the source kind only for an override of the profile's own picker; a picker that leaves
/// placement to the rule has no override.
#[inline(never)]
fn key_read_into(
    engine: Loaded<'_, '_>,
    model: &str,
    held: &mut DecisionGuard<&'static InProcess>,
    from: KeyRead,
) {
    let Some((first, decode)) = key_verdicts(held.decision()) else {
        return;
    };
    let framework = engine.document.spec.engine();
    let first = first.is_some_and(|position| !framework.placed_by_rule(position));
    let first = if first { from } else { KeyRead::NONE };
    if decode {
        return decode_key_read_into(engine, model, held, from, first);
    }
    held.set_key_read(KeyReads::of([first, KeyRead::NONE]));
}

/// Looks the profile up as `pair::decode_label_under` does, canary included. Where it finds none,
/// decode stays unset: the request-based lookup after the walk can record the source when it
/// labels the side.
#[inline(never)]
pub(super) fn decode_key_read_into(
    engine: Loaded<'_, '_>,
    model: &str,
    held: &mut DecisionGuard<&'static InProcess>,
    from: KeyRead,
    first: KeyRead,
) {
    let framework = engine.document.spec.engine();
    let named = framework.seat_flags() & PAIR_CANARIES != 0;
    let pair = || held.decision().pick()?.targets.first()?.pair;
    let canary = named && pair().is_some_and(|pair| pair.decode_placing.under_canary());
    let position = if canary {
        framework.canary_decode(model)
    } else {
        framework.decode_profile_of(model)
    };
    let overrides = position.is_some_and(|position| !framework.placed_by_rule(position));
    let decode = if overrides { from } else { KeyRead::NONE };
    held.set_key_read(KeyReads::of([first, decode]));
}
