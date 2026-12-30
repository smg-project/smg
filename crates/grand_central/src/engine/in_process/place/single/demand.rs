//! No stage after the filter reads the demand, so [`held_to_demand`] can ask with the demand
//! cleared over the same places, and rotation takes the same turn on that subset.

use super::{ask, single};
use crate::{
    engine::{
        demands::Demands,
        framework::{AloneAsks, OwnPicker},
        in_process::{
            call::Call,
            lists::LentList,
            place::placed_under,
            request::{plain_of, PlaceRequest},
            unplaced::Unplaced,
            AloneWord, Loaded, PoolMembers,
        },
    },
    tracking::Placement,
};

/// A retry is never plain, even when its runtime matches the entire list.
#[inline(never)]
pub(super) fn demanding<'a, 'l>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'l>>,
    call: &mut Call<'l>,
) -> Result<Placement<'a>, Unplaced> {
    let first = request.attempt == 0 && request.tried.is_empty();
    let runtime = Demands {
        runtime: request.demands.runtime,
        ..Demands::default()
    };
    if !first {
        return single(engine, request, list, call);
    }
    if list_meets(engine, list, runtime) {
        return met(engine, request, list, call);
    }
    unmet(engine, request, list, call)
}

/// `false` need not mean a worker failed: it also covers a missing list or records the decision
/// must build.
#[inline(always)]
fn list_meets(engine: Loaded<'static, '_>, list: Option<LentList<'_>>, demands: Demands) -> bool {
    let records = list.and_then(|lent| engine.members_kept(lent));
    let records = records.and_then(|members| members.records.get());
    records.is_some_and(|records| records.all_meet(demands))
}

/// A partial match alone cannot justify clearing the demand; only a list meeting the whole demand
/// may.
#[inline(never)]
fn met<'a, 'l>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'l>>,
    call: &mut Call<'l>,
) -> Result<Placement<'a>, Unplaced> {
    let undemanding = || PlaceRequest {
        demands: Demands::default(),
        made: request.made.clone(),
        ..*request
    };
    if !list_meets(engine, list, request.demands) {
        return unmet(engine, request, list, call);
    }
    if plain_of(&undemanding(), &[], None).is_none() {
        return single(engine, request, list, call);
    }
    placed_under(engine, &undemanding())
}

/// A gateway list serves one model, so its first cached answer can rule out a rotation pick without
/// comparing names; a possible pick still needs the model check in [`held_to_demand`].
#[inline(never)]
fn unmet<'a, 'l>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'l>>,
    call: &mut Call<'l>,
) -> Result<Placement<'a>, Unplaced> {
    let spec = engine.document.spec.engine();
    if !spec.turns_a_set() || engine.document.spec.names_key_source() {
        return single(engine, request, list, call);
    }
    let kept = list.and_then(|lent| engine.members_kept(lent));
    if let Some(word) = kept.and_then(|members| members.alone_of_first()) {
        let follows = match word {
            Some((profile, AloneAsks::Nothing)) => {
                spec.own_picker(profile.0) == Some(OwnPicker::Turns)
            }
            _ => false,
        };
        if !follows {
            return single(engine, request, list, call);
        }
    }
    held_to_demand(engine, request, list, call)
}

/// Start any budget before the hold, which consumes no ask.
#[inline(never)]
fn held_to_demand<'a, 'l>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'l>>,
    call: &mut Call<'l>,
) -> Result<Placement<'a>, Unplaced> {
    debug_assert!(call.admitted.is_none(), "a call's first ask");
    let Some(lent) = list else {
        return single(engine, request, list, call);
    };
    let Some(members) = engine.members_kept(lent) else {
        return single(engine, request, list, call);
    };
    let word = match members.alone_kept(request.model) {
        Some(word) => word,
        None => word_asked(engine, members, request.model)?,
    };
    let Some((profile, AloneAsks::Nothing)) = word else {
        return single(engine, request, list, call);
    };
    let spec = engine.document.spec.engine();
    if spec.own_picker(profile.0) != Some(OwnPicker::Turns) {
        return single(engine, request, list, call);
    }
    let undemanding = PlaceRequest {
        demands: Demands::default(),
        made: request.made.clone(),
        ..*request
    };
    let records = members.records.get();
    let (Some(records), Some(_)) = (records, plain_of(&undemanding, &[], None)) else {
        return single(engine, request, list, call);
    };
    call.begin(request);
    let (failed, places) = records.held_to(request.demands);
    let Some(places) = places.filter(|_| failed.is_some()) else {
        return single(engine, request, list, call);
    };
    call.admitted = Some(places);
    call.held_by_rotation = true;
    ask::<false, false>(engine, &undemanding, list, call)
}

#[cold]
#[inline(never)]
fn word_asked(
    engine: Loaded<'static, '_>,
    members: &PoolMembers,
    model: &str,
) -> Result<Option<AloneWord>, Unplaced> {
    let spec = &engine.document.spec;
    let word = engine.caught(|| Ok(members.alone(spec, model)));
    word.map_err(Unplaced::Refused)
}
