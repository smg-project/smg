//! Scan each stated worker once in list order, even if unready. That distinguishes a
//! rule refusing everyone from a decision whose readiness filter leaves nobody.
//! `stated` gives ascending, unique places or `None` for the whole list. Places beyond
//! the end may come from an older list and name no worker.

use std::sync::Arc;

use smg_worker::identity::basic::Worker;

use super::{admitted, shed_under_admits, taken_by_none, Call, PlaceRequest, Unplaced};
use crate::engine::in_process::{lists::LentList, Loaded};

/// Restrict later asks to accepted places, one list at a time. For encode requests
/// with or without items, only the pair's lists participate. With a rule and no held
/// places, scan once per list here. Hold no decision so a panic leaves no lease.
/// A first decision with no sendable target or a single request's saturation shed
/// can leave two asks. See [`super::pair::goes_to_the_rule`] for pair sheds and waits.
/// Reuse places from [`hold_ahead`]. If it accepted everyone and a decision named a
/// worker, this scan asks the rule again.
///
/// # Errors
///
/// An empty result sheds under `admits` with `NoEndpoints`, ending a single request.
/// [`super::pair::again`] may keep the first shed or ask once more over the prefills.
#[cold]
#[inline(never)]
pub(super) fn hold_to_rule<P: From<Vec<u32>>>(
    request: &PlaceRequest<'_>,
    list: Option<LentList<'_>>,
    stated: Option<&[u32]>,
    held: &mut Option<P>,
) -> Result<(), Unplaced> {
    if held.is_some() || request.admits.is_none() {
        return Ok(());
    }
    let workers = list.map_or(&[][..], |list| &list.workers[..]);
    let takes = |worker: &Arc<dyn Worker>| admitted(request, worker.as_ref());
    let places: Vec<u32> = match stated {
        None => (0..)
            .zip(workers)
            .filter_map(|(place, worker)| takes(worker).then_some(place))
            .collect(),
        Some(stated) => stated
            .iter()
            .copied()
            .filter(|&place| workers.get(place as usize).is_some_and(takes))
            .collect(),
    };
    if places.is_empty() {
        return Err(shed_under_admits());
    }
    *held = Some(places.into());
    Ok(())
}

/// Hold up to three asks to the rule for a turn-taking picker or a scorer ordering
/// by its rows. Pass `rotation` from `Engine::turns_for` or `Engine::turns_by`. Only
/// the crate's own rotation sets it. If all workers pass, the request takes the
/// list's turn and the rule still checks the pick. An empty list goes to a decision.
///
/// # Errors
///
/// If the rule takes nobody on a nonempty list, [`super::taken_by_none`] can return
/// the rule's shed or a fault reading records. If no worker meets the hard demand,
/// the decision handles the refusal instead.
#[inline(always)]
pub(super) fn hold_ahead(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    call: &mut Call,
    rotation: bool,
) -> Result<(), Unplaced> {
    let Some(places) = taken_ahead(request, list, None) else {
        return Ok(());
    };
    if places.is_empty() {
        return taken_by_none(engine, request, list);
    }
    call.admitted = Some(places.into());
    call.held_by_rotation = rotation;
    Ok(())
}

/// For a single request or either side of a pair, `None` means no place was refused
/// and no allocation was needed. This includes an empty selection of places to test.
/// Otherwise reserve once for all but the first refusal. `Some` with no places means
/// none passed. An out-of-range place counts as refused without asking the rule.
#[inline(always)]
pub(super) fn taken_ahead(
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    stated: Option<&[u32]>,
) -> Option<Vec<u32>> {
    let takes = |worker: &Arc<dyn Worker>| admitted(request, worker.as_ref());
    let Some(stated) = stated else {
        let mut asked = (0..).zip(&list.workers[..]);
        let (refused, _) = asked.by_ref().find(|(_, worker)| !takes(worker))?;
        let mut places = Vec::with_capacity(list.workers.len() - 1);
        places.extend(0..refused);
        places.extend(asked.filter_map(|(place, worker)| takes(worker).then_some(place)));
        return Some(places);
    };
    let takes = |place: &&u32| list.workers.get(**place as usize).is_some_and(takes);
    let mut asked = stated.iter();
    let refused = asked.by_ref().position(|place| !takes(&place))?;
    let mut places = Vec::with_capacity(stated.len() - 1);
    places.extend(stated.iter().take(refused));
    places.extend(asked.filter(takes));
    Some(places)
}
