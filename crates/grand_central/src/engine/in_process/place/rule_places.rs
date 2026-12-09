//! The places of a list that a route's rule takes: a call's later asks are
//! held to them ([`hold_to_rule`]), and a call held ahead of its first ask
//! keeps them there ([`hold_ahead`], [`taken_ahead`]).

use std::sync::Arc;

use smg_worker::identity::basic::Worker;

use super::{admitted, shed_under_admits, taken_by_none, Call, PlaceRequest, Unplaced};
use crate::engine::in_process::{lists::LentList, Loaded};

/// Holds the later asks of a call to the workers of `list` its route's
/// rule takes: a single request's one list, or one of a pair's two, a
/// list at a time. An encode request's pair is a pair here, with the items
/// the request carries or with none, and its encoders' list never comes
/// here. The rule is asked of every worker of `list`, ready or not, in the
/// list's order, among the places its caller states for the list
/// (`stated`, and every place for `None`). The places it takes are kept in
/// `held`, ascending, each once: a single request's in its call
/// ([`Call::admitted`]), and each of a pair's two beside the asks that are
/// lent them ([`pair`]). It is asked of a list once a call, while the call
/// holds no decision: behind the call's first decision none of whose
/// targets can be sent to, whether it refused them or they were not ready,
/// and behind a pair's or an encode request's first decision that sheds
/// the request: as saturated, or with no endpoint or for a wait where the
/// pair's own test sends it to the rule ([`pair::goes_to_the_rule`]). A
/// request that
/// states no rule keeps no places: its later asks are made over its lists
/// whole. A rule that panics here leaves no lease behind. Out of line: a
/// request whose first decision takes a target runs none of it. A single
/// request under a picker that takes turns, or under a scorer that orders
/// by its rows, is held ahead of its first
/// ask ([`hold_ahead`]): where that hold kept places, this one finds them
/// and asks nothing. Where it kept none and a decision named a worker,
/// the rule took every worker then, and this hold asks it of the list a
/// second time.
///
/// A worker that is not ready is asked too. A rule that takes no worker
/// is so told from a rule whose workers are not ready: the first is the
/// rule's own answer, and the second is the decision's, by the filter
/// that left nobody.
///
/// Here the rule's workers are found behind the call's first ask that
/// takes no target, so the two asks the call has left are made among
/// them ([`ASKS`]). A call held ahead of its first ask makes all three
/// among them ([`hold_ahead`]).
///
/// # Errors
///
/// The shed of a request whose rule takes no worker of the list
/// ([`ShedReason::NoEndpoints`], under `admits`): a single request is
/// asked no further decision. A pair's routine answers its first
/// decision's shed in its place where that shed stands, or the shed of
/// one decision more over the rule's prefills ([`pair::again`]).
///
/// [`ASKS`]: crate::engine::in_process::call::ASKS
/// [`pair`]: super::pair
/// [`pair::goes_to_the_rule`]: super::pair::goes_to_the_rule
/// [`ShedReason::NoEndpoints`]: super::ShedReason::NoEndpoints
/// [`pair::again`]: super::pair::again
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
        // A place past the list's end names no worker: the caller's
        // places may be those of an older list.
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

/// [`hold_to_rule`] ahead of a single request's first ask (`ruled`):
/// the places of `list` whose worker the request's rule takes, kept in
/// `call` where the rule refuses a worker of the list. The rule is asked
/// of every worker, ready or not, in the list's order, each once. A rule
/// that takes every worker keeps no places and allocates nothing: its
/// request takes its list's turn, as one with no rule does, and the rule
/// is asked of its pick. A rule that refuses a worker and takes another
/// has its places kept in a list of their own, sized once for the list
/// less the worker refused and filled as the rule answers. `rotation` is
/// the answer of [`turns_for`](crate::engine::Engine::turns_for) or
/// [`turns_by`](crate::engine::Engine::turns_by): whether the crate's own
/// rotation holds the request, and no other picker's word or a scorer's.
/// The call is marked with it ([`Call::held_by_rotation`]). A list of no
/// worker has none to refuse: its request goes on to a decision.
///
/// Built into each of its two callers. `ruled` runs the scan as its own
/// lines, entered from the model's answer alone, and the hold of a
/// request that answers for itself runs a copy of them
/// (`hold_by_request`).
///
/// # Errors
///
/// What [`taken_by_none`] answers for a request whose rule takes no
/// worker of a list that holds one: its shed under the rule's name, or a
/// fault of the read of the list's records.
///
/// [`taken_by_none`]: super::taken_by_none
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

/// The places of `list` whose worker `request`'s rule takes, where the
/// rule refuses a worker: the one read of a list ahead of a call's first
/// ask, for a single request ([`hold_ahead`]) and for each of a pair's two
/// lists ([`pair::Ahead`]). The rule is asked among the places `stated`
/// for the list, in their order, and of every place for `None`: of each
/// worker once, ready or not. `None` where it refuses none of them:
/// nothing is allocated, and the list stands as it is lent. The places it
/// takes are else kept in a list of their own, sized once for the places
/// asked less the one refused and filled as the rule answers, and a list
/// of no place says a rule that takes none. A stated place past the
/// list's end names no worker: the rule is not asked of it, and it is no
/// place the rule takes, as behind a first decision ([`hold_to_rule`]).
///
/// Inlined into each caller: a single request's hold then runs the scan
/// as its own lines, with no stated place to test.
///
/// [`pair::Ahead`]: super::pair::Ahead
#[inline(always)]
pub(super) fn taken_ahead(
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    stated: Option<&[u32]>,
) -> Option<Vec<u32>> {
    let takes = |worker: &Arc<dyn Worker>| admitted(request, worker.as_ref());
    let Some(stated) = stated else {
        let workers = &list.workers[..];
        // The first worker the rule refuses: every place ahead of it is
        // one the rule took. The walk counts no place: the refused one is
        // where it stopped.
        let refused = workers.iter().position(|worker| !takes(worker))?;
        // One worker is refused: the list less that one holds every place
        // the rule can take, so no place kept grows it.
        let mut places = Vec::with_capacity(workers.len() - 1);
        let behind = workers.get(refused + 1..).unwrap_or_default();
        let refused = refused as u32;
        places.extend(0..refused);
        let behind = (refused + 1..).zip(behind);
        places.extend(behind.filter_map(|(place, worker)| takes(worker).then_some(place)));
        return Some(places);
    };
    let takes = |place: &&u32| list.workers.get(**place as usize).is_some_and(takes);
    let mut asked = stated.iter();
    let refused = asked.by_ref().position(|place| !takes(&place))?;
    // The same bound over the places stated: one of them is refused.
    let mut places = Vec::with_capacity(stated.len() - 1);
    places.extend(stated.iter().take(refused));
    places.extend(asked.filter(takes));
    Some(places)
}
