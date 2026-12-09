//! A pair's classes say which prefills pair with a decode. The request's
//! demands and rule narrow its lists. Behind a rule that takes no decode,
//! the prefills help decide which side a shed as saturated stands for.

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

/// Whether the prefill at `place` of `lists` pairs with a decode, by the
/// class its caller hands for it: the one test of it. The gateway's own
/// pair selection holds no prefill that pairs with no decode
/// (`PdPairIndex::build` in
/// `model_gateway/src/routers/common/pair_index.rs`).
fn pairs(lists: &PairLists<'_>, place: u32) -> bool {
    let classes = lists.classes.prefills();
    classes.get(place as usize).is_some_and(|&class| class != 0)
}

/// Whether no prefill of `lists` pairs with a decode of them ([`pairs`]):
/// a prefill list that holds no worker, a decode list that holds none,
/// or lists whose classes pair nowhere. No decision can pair there,
/// whatever a rule takes. The gateway's own pair selection asks these
/// three of its lists whole, in this order, ahead of any judgment its
/// filter narrows, and refuses for the prefill's role, for the decode's
/// and for the decode's (`pair_pass` in
/// `model_gateway/src/routers/common/placement.rs`): the side a pair's
/// decision names over such lists
/// ([`Shed::side`](crate::engine::decision::Shed::side)).
///
/// Classes numbered for the lists lent give every prefill the class of
/// one that pairs with nobody where the decode list holds no worker
/// ([`PartnerClasses::number`](crate::engine::PartnerClasses::number)),
/// so the test of the prefills says the same there. The test of the decode
/// list holds for a host whose classes were numbered for another list.
pub(super) fn nothing_pairs(lists: &PairLists<'_>) -> bool {
    let mut prefills = (0..).take(lists.prefill.workers.len());
    lists.decode.workers.is_empty() || !prefills.any(|place| pairs(lists, place))
}

/// The prefills a rule takes that pair with a decode ([`pairs`]), of the
/// prefills at the places `taken`, in the list's order. A rule that takes
/// only prefills which pair with no decode takes none of that selection's
/// prefills. The call answers such a rule as one that takes no prefill
/// behind a shed over the prefills ([`again`]), and reads no such prefill
/// for a shed that stands ([`stands`]).
///
/// [`again`]: super::again
pub(super) fn ruled<'a>(
    lists: &'a PairLists<'_>,
    taken: &'a [u32],
) -> impl Iterator<Item = u32> + 'a {
    taken
        .iter()
        .copied()
        .filter(move |&place| pairs(lists, place))
}

/// The hard demands that hold a call for `request` to the workers that
/// meet them, and to no part of a list: those of a pair's own request, one
/// that hands a pair's two lists. Its decision asks its one question among
/// the workers that meet the demand: the pair's door says no part behind
/// it. The gateway's own pair selection judges those very workers,
/// narrowed by its filter, where one of the list is on the request's wire
/// (`admitted_pool` in `model_gateway/src/routers/common/placement.rs`).
///
/// A pair's own request carries no item, so its door holds each side to
/// the request's demands whole, the media's part too
/// ([`Demands::held_by`]): these are the demands its sides are held to.
///
/// None for a request that hands three lists, with an item or with none:
/// it is decided at the encode door, which hands its pair a part behind a
/// hard demand (`PairPools::part`). That selection judges an encode
/// request under its encode filter, another list than the workers that
/// meet the demand, so the question asked among those workers would not
/// be its own. Its call acts as it did before a pair's decision asked its
/// question, until the engine is told which workers that filter leaves
/// out (`docs/design-hosts.md`, the answer of a pair that stands open).
///
/// The one saying of it for a call: the test of a shed that goes to the
/// rule ([`goes_to_the_rule`]) and the routine behind an ask ([`again`])
/// read it, and the hold ahead of a first ask reads its test
/// ([`demanding_alone`]).
///
/// [`goes_to_the_rule`]: super::goes_to_the_rule
/// [`again`]: super::again
pub(super) fn demands_alone(request: &PlaceRequest<'_>) -> Demands {
    if demanding_alone(request) {
        request.demands
    } else {
        Demands::default()
    }
}

/// Whether [`demands_alone`] states something for `request`: it states a
/// hard demand and hands a pair's two lists. The hold ahead of a first
/// ask reads the test as it is ([`Ahead::of`], [`kept_held`]): one read of
/// the request's demands, and of its lists only where it states one, so
/// a request that states nothing pays that one read.
///
/// [`Ahead::of`]: super::Ahead::of
/// [`kept_held`]: super::kept_held
#[inline]
pub(super) fn demanding_alone(request: &PlaceRequest<'_>) -> bool {
    !request.demands.is_none() && matches!(request.lists, WorkerLists::Pair(_))
}

/// Whether every worker of both of a pair's lists meets what its role is
/// held to of `request`'s demands, by each list's own entry
/// ([`PoolRecords::all_meet`](crate::engine::records::PoolRecords::all_meet)).
/// The demands then narrow neither list, whatever places are stated for
/// it: [`meeting`] would keep each list's places as they are stated. A
/// list whose role is held to no part of the demands meets them.
///
/// Each list's records are read where they stand: the value its cell took
/// first, under the engine's document, with its records made. Nothing is
/// made here, so the test refuses no list lent wrong and stands under no
/// catch. `false` where the records of either list do not stand yet, as
/// where an entry fails the demands: [`meeting`] then reads both lists,
/// makes what is not made, and walks.
///
/// Out of line: the hold of a request that states no demand runs none of
/// it, and keeps the lines it had.
#[inline(never)]
pub(super) fn both_meet(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'_>,
) -> bool {
    both_meet_here(engine, request, lists)
}

/// [`both_meet`] in its caller's own lines: one read of each list's cell
/// and one judgement of its entry. A caller that stands out of line
/// itself takes it so ([`kept_met`]), and asks the two lists behind no
/// call.
///
/// [`kept_met`]: super::kept_met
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

/// Whether `cell` holds the rule's word of each of its two lists: a
/// request that reads such a cell asks the rule of neither list.
pub(super) fn holds_both(cell: &RuleCell) -> bool {
    cell.prefills.get().is_some() && cell.decodes.get().is_some()
}

/// The places of each of a pair's two lists whose worker meets what its
/// role is held to of `demands`, among the places `lists` state for it:
/// the one test of the workers a hard demand leaves a call. Where
/// `demands` state nothing no record is read, and each list keeps the
/// places stated for it. A list whose role is held to no part of the
/// demands keeps them too, and so does one whose every worker meets them.
/// The value of such a list is read all the same, so a list lent wrong is
/// refused where this read makes its value. Its records are not walked
/// where its role is held to no part, nor where the list's own entry
/// meets the demands
/// ([`PoolRecords::all_meet`](crate::engine::records::PoolRecords::all_meet)):
/// a demand every worker meets is judged once a list. The places a demand
/// narrows are written into `kept`, a list a side.
///
/// A request's decision holds each side to these workers at its own door.
/// A call reads them where it asks the route's rule of a pair's own
/// request ([`again`], [`Ahead::of`]), and where it counts the workers a
/// request names ([`target::pair`](crate::engine::in_process::place::target::pair)): the rule is
/// asked among the workers that meet the demand, and a number counts no
/// other.
///
/// The reads may be the lists' first, and so the fill of their cells: they
/// stand under the engine's catch, as a decision's do.
///
/// # Errors
///
/// The refusal of a list lent wrong, as a decision reports it.
///
/// [`again`]: super::again
/// [`Ahead::of`]: super::Ahead::of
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
                    // No part of the demands is the role's, or every
                    // worker of the list meets them by the list's own
                    // entry: no row is judged, and nothing is grown.
                    if demands.is_none() || records.all_meet(demands) {
                        return false;
                    }
                    // Grown once, to the places judged: the walk writes
                    // each that meets the demands.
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

/// The rule's word among the places `among` of `list`, made of a cell's
/// word of the list whole (`taken`: the places the rule takes where it
/// refuses a worker, [`kept_ahead`]): what [`taken_ahead`] answers where
/// the rule is asked among those places. `None` where the rule refuses
/// none of them. A cell is lent with a rule that answers of a worker's
/// construction alone, so the two are one word, and a build with debug
/// assertions holds them together: it asks the rule among the places again.
///
/// [`kept_ahead`]: super::kept_ahead
pub(super) fn cut_by(
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    taken: Option<&[u32]>,
    among: Option<&[u32]>,
) -> Option<Vec<u32>> {
    let cut = match (taken, among) {
        (None, _) => None,
        (Some(taken), None) => Some(taken.to_vec()),
        (Some(taken), Some(among)) => {
            let takes = |place: &u32| taken.binary_search(place).is_ok();
            let kept: Vec<u32> = among.iter().copied().filter(takes).collect();
            (kept.len() != among.len()).then_some(kept)
        }
    };
    debug_assert!(
        cut == taken_ahead(request, list, among),
        "a cell's word cut by a demand is the rule's among the workers that meet it"
    );
    cut
}

/// The side a first decision's shed as saturated stands for behind a rule
/// that takes the prefills at the places `taken` and no decode, the
/// decision having said the list `word` ([`again`]): the list the gateway's
/// own pair selection answers its overload shed over there. `None` where
/// that selection answers no overload shed, and the shed does not stand.
///
/// The rule's prefills here are the ones that pair with a decode
/// ([`ruled`]). Where it takes none of those, a shed made over the
/// decodes does not stand: that selection judges the prefill list whole,
/// which the decision did not shed over. A shed made over the prefills
/// is not asked of this test behind such a rule: the routine answers it
/// first, and it stands.
///
/// The rule's prefills are read in the list's order, each once and
/// none behind the first that can take the request, with the host's
/// vetoes beside the list. One is ready where it can be sent to ([`ready_by`])
/// and no hold of its host stands on it. One can take the request where
/// it is ready, under its thresholds and under no liveness doubt.
///
/// Where one of them can take the request, that selection judges the
/// decode list, whole behind a rule that takes no decode
/// (`model_gateway/src/routers/common/placement.rs:2909-2936`, `:1831-1852`):
/// the shed stands where the decision said the decodes. Where none can,
/// it judges the rule's prefills (`:2866-2884`): the shed stands where one
/// of them is ready and every ready one is over its thresholds, whichever
/// list the decision said, and it stands for the prefill side: that
/// selection names the prefill's role there. A ready prefill under a doubt
/// is one of that
/// count: under its thresholds it keeps the rule's prefills from being
/// wholly over theirs, and over them it does not
/// (`model_gateway/src/routers/common/overload.rs:58-74`).
///
/// [`again`]: super::again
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
            // This one can take the request: no prefill behind it is read.
            if !state.stalled && !stated(lists.prefill_stalled, place) {
                return (word == ShedOver::Decodes).then_some(PairSide::Decode);
            }
            all_over = false;
        }
    }
    (one_ready && all_over).then_some(PairSide::Prefill)
}
