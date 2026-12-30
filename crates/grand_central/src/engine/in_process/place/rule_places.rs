//! Scan each stated worker even if unready, to tell a rule refusing everyone from a readiness
//! filter leaving nobody. Places past the end may come from an older list.

use std::sync::Arc;

use smg_worker::identity::basic::Worker;

use super::{admitted, shed_under_admits, taken_by_none, Call, PlaceRequest, Unplaced};
use crate::engine::in_process::{lists::LentList, Loaded};

/// Hold no decision here, so a panic leaves no lease.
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

/// `None` means no place was refused and nothing was allocated; `Some` with no places means none
/// passed. An out-of-range place counts as refused without asking the rule.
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
