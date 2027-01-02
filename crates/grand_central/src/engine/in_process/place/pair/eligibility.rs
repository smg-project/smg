use std::borrow::Cow;

use crate::engine::{
    decision::PairSide,
    framework::ShedOver,
    in_process::{
        lists::LentList,
        made::ready_by,
        place::taken_ahead,
        request::{PlaceRequest, RuleCell},
        unplaced::Unplaced,
        Loaded,
    },
    view::Role,
    Demands, PairLists, WorkerLists,
};

/// The caller's class is the sole test.
fn pairs(lists: &PairLists<'_>, place: u32) -> bool {
    let classes = lists.classes.prefills();
    classes.get(place as usize).is_some_and(|&class| class != 0)
}

/// An empty decode list gives every prefill class zero when classes were numbered for these lists;
/// it is checked explicitly in case the host used another list.
pub(super) fn nothing_pairs(lists: &PairLists<'_>) -> bool {
    let mut prefills = (0..).take(lists.prefill.workers.len());
    lists.decode.workers.is_empty() || !prefills.any(|place| pairs(lists, place))
}

/// `taken` must follow list order.
pub(super) fn ruled<'a>(
    lists: &'a PairLists<'_>,
    taken: &'a [u32],
) -> impl Iterator<Item = u32> + 'a {
    taken
        .iter()
        .copied()
        .filter(move |&place| pairs(lists, place))
}

/// With three lists a hard demand makes the pair's pools partial, and the gateway's encode filter
/// can leave a different set, so the pair cannot judge a shed from the demand alone.
pub(super) fn demands_alone(request: &PlaceRequest<'_>) -> Demands {
    if demanding_alone(request) {
        request.demands
    } else {
        Demands::default()
    }
}

#[inline]
pub(super) fn demanding_alone(request: &PlaceRequest<'_>) -> bool {
    !request.demands.is_none() && matches!(request.lists, WorkerLists::Pair(_))
}

/// Only records already built for the current spec are used; a missing entry or missing records
/// give `false` even for a role with no demands.
#[inline(never)]
pub(super) fn both_meet(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'_>,
) -> bool {
    both_meet_here(engine, request, lists)
}

#[inline(always)]
pub(super) fn both_meet_here(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'_>,
) -> bool {
    let demands = request.demands;
    let meets = |list: LentList<'_>, role: Role| {
        let members = engine.members_kept(list);
        let records = members.and_then(|members| members.records.get());
        records.is_some_and(|records| {
            let demands = demands.held_by(role);
            demands.is_none() || records.all_meet(demands)
        })
    };
    meets(lists.prefill, Role::Prefill) && meets(lists.decode, Role::Decode)
}

pub(super) fn holds_both(cell: &RuleCell) -> bool {
    cell.prefills.get().is_some() && cell.decodes.get().is_some()
}

pub(in crate::engine::in_process::place) fn meeting<'m>(
    engine: Loaded<'static, '_>,
    demands: Demands,
    lists: &PairLists<'m>,
    kept: &'m mut [Vec<u32>; 2],
) -> Result<[Option<&'m [u32]>; 2], Unplaced> {
    let mut stated = [lists.prefill_places, lists.decode_places];
    if demands.is_none() {
        return Ok(stated);
    }
    let spec = &engine.document.spec;
    let narrowed = {
        let [prefills, decodes] = &mut *kept;
        let judged = [
            (lists.prefill, Role::Prefill, stated[0], prefills),
            (lists.decode, Role::Decode, stated[1], decodes),
        ];
        engine
            .caught(|| {
                Ok(judged.map(|(list, role, among, kept)| {
                    let records = engine.members_of(list).records(spec, &engine.clock);
                    let demands = demands.held_by(role);
                    if demands.is_none() || records.all_meet(demands) {
                        return false;
                    }
                    kept.reserve(among.map_or_else(|| records.fixed().len(), <[u32]>::len));
                    records.meeting(demands, among, kept).is_some()
                }))
            })
            .map_err(Unplaced::Refused)?
    };
    let kept: &'m [Vec<u32>; 2] = kept;
    for (side, narrowed) in narrowed.into_iter().enumerate() {
        if narrowed {
            stated[side] = Some(&kept[side]);
        }
    }
    Ok(stated)
}

/// A cached rule must depend only on worker construction: its sorted result over the places it
/// was asked of (the whole list, or the stated places of a `decode_places_kept` request) cut by
/// `among`, a subset of those places, must agree with [`taken_ahead`] on that subset.
pub(super) fn cut_by<'a>(
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    taken: Option<&'a [u32]>,
    among: Option<&[u32]>,
) -> Option<Cow<'a, [u32]>> {
    let cut = match (taken, among) {
        (None, _) => None,
        (Some(taken), None) => Some(Cow::Borrowed(taken)),
        (Some(taken), Some(among)) => {
            let takes = |place: &u32| taken.binary_search(place).is_ok();
            let kept: Vec<u32> = among.iter().copied().filter(takes).collect();
            (kept.len() != among.len()).then_some(Cow::Owned(kept))
        }
    };
    debug_assert!(
        cut.as_deref() == taken_ahead(request, list, among).as_deref(),
        "a cell's word cut by a demand is the rule's among the workers that meet it"
    );
    cut
}

#[cold]
#[inline(never)]
pub(super) fn stands(lists: &PairLists<'_>, taken: &[u32], word: ShedOver) -> Option<PairSide> {
    let stated = |places: &[u32], place: u32| places.binary_search(&place).is_ok();
    let (mut one_ready, mut all_over) = (false, true);
    for place in ruled(lists, taken) {
        let Some(worker) = lists.prefill.workers.get(place as usize) else {
            continue;
        };
        let state = worker.routing_state();
        if !ready_by(state) || stated(lists.prefill_held, place) {
            continue;
        }
        one_ready = true;
        if !state.overloaded {
            if !state.stalled && !stated(lists.prefill_stalled, place) {
                return (word == ShedOver::Decodes).then_some(PairSide::Decode);
            }
            all_over = false;
        }
    }
    (one_ready && all_over).then_some(PairSide::Prefill)
}
