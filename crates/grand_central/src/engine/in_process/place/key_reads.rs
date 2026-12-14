//! What a decision says of a request's routing key: the verdicts its pick
//! carries ([`key_verdicts`]), and the kind of the key's source that a
//! placement's guard states for each side ([`states_key_read`]).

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

/// The two verdicts of a routing key that `decision` carries, and `None`
/// where it placed nobody. The first is the profile of the pick where the
/// pick's own verdict, its first side's, is one of the key. The second
/// says whether the pair of the pick's first target carries one for the
/// decode side.
#[inline(always)]
pub(super) fn key_verdicts(decision: &Decision) -> Option<(Option<u16>, bool)> {
    let pick = decision.pick()?;
    let first = (pick.session_verdict != SessionVerdict::None).then_some(pick.trace.profile);
    let decode = pick.targets.first().and_then(|target| target.pair);
    let decode = decode.is_some_and(|pair| pair.decode_verdict != DecodeVerdict::NONE);
    Some((first, decode))
}

/// States what the placement of a pair or of an encode request states of
/// its request's routing key ([`Placement::key_read`]) into the guard its
/// walk made for it ([`Placement::taken`]): where the last making derived
/// the key from a source, the kind of that source for each side whose
/// decision carries a verdict of the key under a picker of the profile's
/// own ([`key_read_into`]).
///
/// `from` is the maker's own cell, read here and not ahead of the walk: a
/// request with no key pays one test of it, and its ask carries nothing
/// across the walk for the word. A keyed request pays that one test too
/// under a document no sessions rule of which can override a picker: its
/// making kept no source.
///
/// A single request's walk states nothing here: its guard is told the
/// cell's kind beside its profile's word
/// ([`DecisionGuard::tell_key_from`]), and its placement reads the
/// decision's verdict where it is asked.
///
/// [`Placement::key_read`]: super::Placement::key_read
/// [`Placement::taken`]: super::Placement::taken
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

/// [`states_key_read`] of a request whose key came `from` a source: the
/// word of the decision `held` holds, written into it. A side states
/// `from` where its decision carries a verdict of the key
/// ([`key_verdicts`]), so its sessions rule read it, and the side's picker
/// picks by itself, so the rule stands over it as an override
/// ([`Engine::placed_by_rule`](crate::engine::Engine::placed_by_rule) says
/// which pickers leave the placement to the rule). A decision that placed
/// nobody is stated nothing: its guard was made with no word.
///
/// Out of line: a request with no key holds nothing of it. A pair's
/// decode side is judged one call further out
/// ([`decode_key_read_into`]), so a request whose decode side carries no
/// verdict saves no register for that side's lookup.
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

/// [`key_read_into`] of a pair whose decode side carries a verdict of the
/// key: that side is judged under the profile that ran it, and both
/// sides' words are written, `first` as its caller judged it. The profile
/// is the one the model's lookup answers, the lookup that labels the side
/// first ([`pair::decode_label_under`]): the one the binding of `model`
/// names for the side
/// ([`Engine::decode_profile_of`](crate::engine::Engine::decode_profile_of)),
/// and the canary's for a pair the binding's canary decided
/// ([`Engine::canary_decode`](crate::engine::Engine::canary_decode)): one
/// test under a spec no pair binding of which names a canary.
///
/// Where that lookup answers none, a request's facts choose among the
/// model's pair bindings, and the walk borrows what a lookup by the
/// request reads. The side states nothing here then: the call states its
/// word behind the walk, where it labels the side by the request.
///
/// [`pair::decode_label_under`]: super::pair::decode_label_under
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
