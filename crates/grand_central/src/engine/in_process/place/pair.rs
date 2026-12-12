//! A pair's request placed: a decision over its caller's two lists, and the first of its
//! targets both of whose workers can be sent to ([`sendable`]). A target names a prefill and
//! a decode by their places ([`PairLists`]); one with a side that cannot be sent to is passed
//! over whole ([`super::walk`]), and where none holds the call decides again ([`place`]). An
//! encode request's pair goes through the same routines, over two of its three lists.
//!
//! - Behind a first decision none of whose targets holds, or whose shed or wait goes to the
//!   rule ([`goes_to_the_rule`]), a rule the request states is asked of the two lists, the
//!   prefills first, and the later decisions are held to the workers it takes on each
//!   ([`again`]). Not behind a shed over the encoders, nor behind the shed of a call held to
//!   its rule's workers of both lists: those stand. A pair held to the two workers it names
//!   is asked no second time.
//! - Where a profile that may decide a side holds the pair, the rule is asked of both lists
//!   ahead of the first decision too ([`Ahead`]): the request's turn of a list it narrows goes
//!   among the workers it takes, and a scorer that orders the side by its rows is handed them.
//! - A pair's own request that states a hard demand is held as one that states none, its rule
//!   asked among the workers that meet the demand ([`meeting`]). An encode request that states
//!   one is held to the part of each list its encode door hands it ([`demands_alone`]).
//!
//! Which workers pair is the caller's word, the classes its lists carry
//! ([`PartnerClasses`](crate::engine::PartnerClasses)): a decision names no pair across them,
//! and this walk tests no pair again.

use std::{
    cell::Cell,
    sync::{Arc, OnceLock},
    time::Instant,
};

pub(super) use self::eligibility::meeting;
use self::eligibility::{
    both_meet, both_meet_here, cut_by, demanding_alone, demands_alone, holds_both, nothing_pairs,
    ruled, stands,
};
use super::{
    decide, hold_to_rule, key_verdicts, raise, ready, sendable, states_key_read, taken_ahead,
    walk_naming_side, Call, Made, PlaceRequest, Sent, Sides, Unplaced,
};
use crate::{
    engine::{
        decision::{PairSide, ShedReason, Target},
        decision_engine::{DecideOutcome, DecisionRefused},
        framework::{ShedOver, PAIR_CANARIES},
        in_process::{
            lists::LentList,
            pair::{shed_over, Turnless},
            request::{RuleCell, Taken},
            InProcess, Loaded,
        },
        prefills_full,
        view::WorkerId,
        Demands, EncodeLists, PairLists, WorkerLists,
    },
    tracking::{placement::KeyReads, DecisionGuard, Encoders, KeyRead, Placement},
};

mod eligibility;

/// The label of the profile that picked a pair's decode side, an encode
/// request's under the `epd` plan too: that of the binding its model resolves
/// to ([`Engine::decode_profile_of`](crate::engine::framework::Engine::decode_profile_of)),
/// else of the binding `request` takes by its facts ([`decode_asked`]),
/// and the empty label where no binding matches.
#[inline(always)]
fn decode_label<'r, 'a>(
    engine: Loaded<'a, '_>,
    request: &'r PlaceRequest<'a>,
    call: &'r Call,
    from: &Cell<KeyRead>,
    placement: &mut Placement<'_>,
) -> &'static str {
    let own = engine.document.spec.engine();
    let position = own.decode_profile_of(request.model);
    let position =
        position.or_else(|| decode_asked(engine, request, call, from, placement.lease_mut()));
    position.map_or("", |position| engine.label_at(position))
}

/// [`decode_label`]'s lookup where the model's first binding answers none:
/// the decode profile of the binding `request` takes by `call`'s own facts
/// ([`Made::asked`]). A match by estimated uncached tokens reads the call's
/// one count, a ticket's or not, so the label names the binding that decided
/// the pair. States the side's word on the routing key ([`decode_key_read_by`]).
#[cold]
#[inline(never)]
fn decode_asked<'r, 'a>(
    engine: Loaded<'a, '_>,
    request: &'r PlaceRequest<'a>,
    call: &'r Call,
    from: &Cell<KeyRead>,
    held: Option<&mut DecisionGuard<&'static InProcess>>,
) -> Option<u16> {
    let spec = &engine.document.spec;
    let asked = Made::asked(engine, request, call);
    let ran = spec.engine().decode_profile_by(&asked.matched(spec));
    decode_key_read_by(engine, ran, from, held);
    ran
}

/// [`decode_key_read_into`](super::key_reads::decode_key_read_into) for a
/// decode side whose profile the request alone names (`ran`): the kind of the
/// key's source, off the maker's own cell `from`, where the decision carries a
/// verdict of the decode's key ([`key_verdicts`]) and that profile's picker
/// picks by itself ([`Engine::placed_by_rule`](crate::engine::Engine::placed_by_rule)).
fn decode_key_read_by(
    engine: Loaded<'_, '_>,
    ran: Option<u16>,
    from: &Cell<KeyRead>,
    held: Option<&mut DecisionGuard<&'static InProcess>>,
) {
    let (from, Some(held)) = (from.get(), held) else {
        return;
    };
    let read = key_verdicts(held.decision()).is_some_and(|(_, decode)| decode);
    let own = engine.document.spec.engine();
    let overrides = ran.is_some_and(|at| !own.placed_by_rule(at));
    if from != KeyRead::NONE && read && overrides {
        let [first, _] = held.stated_key_read().sides();
        held.set_key_read(KeyReads::of([first, from]));
    }
}

/// The label of the profile that ran a pair's decode side (an encode request's too): for a
/// pair the binding's canary decided (`canary`, [`under_canary`]) the canary's decode profile
/// ([`Engine::canary_decode`](crate::engine::framework::Engine::canary_decode)),
/// else [`decode_label`]'s. The lookups by the request's facts ([`canary_label`],
/// [`decode_asked`]) run only where the model's lookup answers none: under a spec two pair
/// bindings of which name a decode profile each for one request (their canaries', for a pair
/// the canary decided), or where no pair binding names the model. Those lookups alone state
/// the side's word on the routing key; the walk stated it where the model's lookup answers.
#[inline(always)]
pub(super) fn decode_label_under<'r, 'a>(
    engine: Loaded<'a, '_>,
    request: &'r PlaceRequest<'a>,
    call: &'r Call,
    canary: bool,
    from: &Cell<KeyRead>,
    placement: &mut Placement<'_>,
) -> &'static str {
    let spec = engine.document.spec.engine();
    let named = canary.then(|| spec.canary_decode(request.model)).flatten();
    match named {
        Some(at) => engine.label_at(at),
        None if canary => canary_label(engine, request, call, from, placement.lease_mut()),
        None => decode_label(engine, request, call, from, placement),
    }
}

/// [`decode_label_under`]'s lookup by the request for a pair the canary
/// decided: the canary's decode profile of the binding `request` takes,
/// found as [`decode_asked`] finds it; where no pair binding takes it, the
/// model's own decode profile, then the one of the binding it takes. States
/// the side's word on the routing key under that profile ([`decode_key_read_by`]).
#[cold]
#[inline(never)]
fn canary_label<'r, 'a>(
    engine: Loaded<'a, '_>,
    request: &'r PlaceRequest<'a>,
    call: &'r Call,
    from: &Cell<KeyRead>,
    held: Option<&mut DecisionGuard<&'static InProcess>>,
) -> &'static str {
    let spec = &engine.document.spec;
    let own = spec.engine();
    let asked = Made::asked(engine, request, call);
    let facts = asked.matched(spec);
    let ran = own.canary_decode_by(&facts);
    let ran = ran.or_else(|| own.decode_profile_of(request.model));
    let ran = ran.or_else(|| own.decode_profile_by(&facts));
    decode_key_read_by(engine, ran, from, held);
    ran.map_or("", |at| engine.label_at(at))
}

/// Whether the binding's canary decided the pairs of the decision `first`,
/// a pair's or an encode request's: one decision makes a pick's pairs, so
/// the first target's pair says it
/// ([`DecodePlacing::under_canary`](crate::engine::DecodePlacing::under_canary)).
#[inline(never)]
pub(super) fn under_canary(first: Option<&DecideOutcome>) -> bool {
    let pair = first.and_then(|first| first.decision.pick()?.targets.first()?.pair);
    pair.is_some_and(|pair| pair.decode_placing.under_canary())
}

/// Whether each side of a pair over `lists` may be decided inside a token
/// tree its host lends ([`Made::side_trees`]), by the word its list's cell
/// took first under the decision's spec ([`Loaded::members_of`],
/// [`holds_a_tree`](super::super::overlap::PoolAffinity::holds_a_tree)); a cell with none
/// answers no. A word never goes down, so the decision behind a yes asks for the trees.
fn side_trees(engine: Loaded<'_, '_>, lists: &PairLists<'_>) -> bool {
    let spec = &engine.document.spec;
    if spec.reads_no_block() || !spec.hashes_named_alone() {
        return false;
    }
    let number = engine.document.applied;
    let holds = |lent: LentList<'_>| {
        let members = lent.cell.first_under(number);
        members.is_some_and(|members| members.affinity().holds_a_tree())
    };
    holds(lists.prefill) && holds(lists.decode)
}

/// One ask of `call` for a pair over `lists`, the caller's two lists with their pair classes:
/// one decision lent `lent` that leaves out the workers the call missed so far
/// ([`Call::missed`]), and the first of its targets both of whose workers can be sent to
/// ([`sides`]). `lent` is the request's own lists, or those with each side's places beside
/// it: the rule's workers ([`again`]), a named worker's ([`target::pair`](super::target::pair)),
/// or every place ([`EveryPlace`]). `None` where no target holds: each side that could not be
/// sent to joins the missed workers by its own id, never the pair whole. `RULE` says whether
/// the request may state a rule. Under `TURNLESS`, the first ask for a request nobody can take
/// ([`asks_turnless`]), the sides the crate's own rotation picks take no turn for its one
/// decision ([`Turnless`]); the stages that hear its issue, and the walk behind it, which asks
/// the route's rule, run under no such word.
///
/// # Errors
///
/// - The budget's shed ([`Call::left`]): no rule is asked behind it. Behind the rule it
///   stands in place of a first shed as saturated or wait, and the call does not wait.
/// - The decision's shed, queue or refusal.
/// - A shed at the prefill admission limit ([`prefills_full`]) is [`Unplaced::PrefillsFull`]:
///   the caller waits for room, behind the rule first where [`goes_to_the_rule`] says so.
/// - Also [`Unplaced::PrefillsFull`] where the pair's default takes a prefill at that limit
///   under a profile that lists it as a hard filter.
/// - [`DecisionRefused::Faulted`] where the decision answers a place: no ask after it
///   would leave anything new out.
pub(super) fn ask<'a, const RULE: bool, const TURNLESS: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
) -> Result<Option<Placement<'a>>, Unplaced> {
    let mut made = Made {
        lists: lent,
        named_decode: call.named_decode,
        budget_micros: call.left(request)?,
        side_trees: side_trees(engine, lists),
        ..Made::asked(engine, request, call)
    };
    let mut whole = None;
    // Takes the word back where a panic leaves the decision ([`Turnless`]).
    let _word = TURNLESS.then(|| turnless_for(engine, request));
    // No one pick decides a pair's place: the decision is asked for none,
    // and the request's plain test is not made.
    let decided = decide(engine, &made, None, &mut whole);
    // The route's rule panicked inside the decision, at the question of
    // where the prompt goes: the panic is the caller's, as a single's is.
    if let Some(panic) = made.panicked.take() {
        raise(engine.object, panic, whole, decided);
    }
    let (alone, dated) = decided.map_err(Unplaced::Refused)?;
    let (key, kept) = (made.key(), [made.sent.get(), made.decodes.get()]);
    let named = engine.document.spec.engine().seat_flags() & PAIR_CANARIES != 0;
    let canary = named && under_canary(whole.as_ref().map(|(first, _)| first));
    // The maker's own cell, borrowed ahead of the call's own records: the
    // maker borrows the call.
    let from = &made.key_from;
    let states = |guard: &mut _| states_key_read(engine, request, guard, from);
    // Read where the decision wrote it: bound by value, the outcome was
    // copied out of its room once more.
    let (None, Some((decided, later))) = (alone, &whole) else {
        return Err(Unplaced::Refused(DecisionRefused::Faulted));
    };
    if prefills_full(&decided.decision) {
        return Err(Unplaced::PrefillsFull);
    }
    let now = dated.unwrap_or_else(Instant::now);
    let held = |target: &Target| sides::<RULE>(request, lists, target, &kept);
    let unsent = Some(&mut call.unsent);
    // A pair's pick is leased wherever a count of sends takes a dispatch:
    // its placement owes no send of its own.
    let no_send = |_| Encoders::default();
    let missed = &mut call.missed;
    let placement = walk_naming_side(
        engine, decided, *later, now, missed, unsent, no_send, states, held,
    )?;
    Ok(placement.map(|mut placement| {
        placement.routing_key = key;
        let label = decode_label_under(engine, request, call, canary, from, &mut placement);
        placement.decode_profile = Some(label);
        // The call's one count of estimated uncached tokens goes with the
        // pair's lease: its decode decided again states it and takes none.
        if engine.document.spec.engine().matches_by_estimate() {
            placement.keep_held_blocks(call.held_taken());
        }
        placement
    }))
}

/// The two workers of `target` in `lists` where `request` can be sent to
/// both ([`sendable`]), else the ids of the sides it cannot be sent to. A
/// worker the decision asked of is taken by its answer there (`kept`), read
/// no second time: the request goes to the pair its prompt was stored for.
pub(super) fn sides<const RULE: bool>(
    request: &PlaceRequest<'_>,
    lists: &PairLists<'_>,
    target: &Target,
    kept: &[Sent; 2],
) -> Result<Sides, [Option<WorkerId>; 2]> {
    let side = |list: LentList<'_>, place: u32, kept: &Sent| {
        let worker = list.workers.get(place as usize)?;
        let sends = kept.answer(place).unwrap_or_else(|| {
            if RULE {
                sendable(request, worker.as_ref())
            } else {
                ready(worker.as_ref())
            }
        });
        sends.then(|| Arc::clone(worker))
    };
    // A target with no decode side is no pair: it names nobody.
    let pair = target.pair.ok_or([None; 2])?;
    let prefill = side(lists.prefill, target.position, &kept[0]);
    let decode = side(lists.decode, pair.decode_position, &kept[1]);
    match (prefill, decode) {
        (Some(prefill), Some(decode)) => Ok((prefill, Some(decode))),
        (prefill, decode) => Err([
            prefill.is_none().then_some(target.id),
            decode.is_none().then_some(pair.decode_id),
        ]),
    }
}

/// The asks of one call for a pair over `lists` ([`asks`]), held ahead of the first
/// ([`held_first`]) where the request states a rule ([`PlaceRequest::admits`]) and a profile
/// holds a pair ([`Engine::some_hold_a_pair`](crate::engine::framework::Engine::some_hold_a_pair)).
/// A request with no rule is asked by the instance that asks none ([`sides`]).
///
/// # Errors
///
/// What an ask answers ([`asks`]), the refusal of a list lent wrong where the walk of a hard
/// demand reads it ([`meeting`]), and [`Unplaced::NoWorkers`] where no target of the call's
/// last ask holds.
pub(super) fn place<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if request.admits.is_some() {
        if engine.document.spec.engine().some_hold_a_pair() {
            if request.admits_kept.is_some() {
                return held_first::<true>(engine, request, lists, call);
            }
            return held_first::<false>(engine, request, lists, call);
        }
        return asks::<true, false>(engine, request, lists, &request.lists, call);
    }
    asks::<false, false>(engine, request, lists, &request.lists, call)
}

/// The asks of one call for a pair that states a route's rule ([`asks`]), behind the hold of
/// a profile that holds a pair ([`Ahead`], or under `LENT` the cell the request lends with its
/// rule, [`kept_held`]). Where the rule takes a worker of each list the call is marked
/// [`Named::ByRule`](super::Named), and an ask's shed or wait answers it.
///
/// # Invariants
///
/// - The hold is none of the call's asks ([`Call::again`]); its time is the request's
///   ([`Call::begin`]).
/// - The rule is asked of a target's two workers all the same, and its answer there decides.
/// - Where places are kept, every ask and [`again`] read the lists with them: the rule is
///   asked of the kept places alone, and no word of a list the decision counted is acted on.
#[inline(never)]
fn held_first<'a, const LENT: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if LENT {
        if let Some(kept) = kept_held(engine, request, lists, call) {
            if kept.takes_of_both {
                call.named = super::Named::ByRule;
            }
            return held_asks(
                engine,
                request,
                lists,
                kept.held.as_ref(),
                kept.nobody,
                call,
            );
        }
    }
    let ahead = if LENT {
        Ahead::apart(engine, request, lists, call)?
    } else {
        Ahead::of(engine, request, lists, call)?
    };
    if ahead.takes_of_both {
        call.named = super::Named::ByRule;
    }
    let held = ahead.held(lists);
    held_asks(engine, request, lists, held.as_ref(), ahead.nobody, call)
}

/// The asks of a held call ([`held_first`]): over `held`, the request's
/// lists with the places its hold kept, or over `lists` where it kept
/// none, by [`asks_turnless`] where `nobody`.
#[inline(always)]
fn held_asks<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    held: Option<&PairLists<'_>>,
    nobody: bool,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    let Some(held) = held else {
        if nobody {
            return asks_turnless(engine, request, lists, call);
        }
        return asks::<true, false>(engine, request, lists, &request.lists, call);
    };
    let lent = match request.lists {
        // Three lists with no item are decided as their pair, over the
        // three: the encoders' list is lent as it stands.
        WorkerLists::Encode(three) => WorkerLists::Encode(EncodeLists {
            pair: *held,
            ..three
        }),
        _ => WorkerLists::Pair(*held),
    };
    asks::<true, false>(engine, request, held, &lent, call)
}

/// The asks of one call for a pair nobody can take ([`Ahead::nobody`], or [`unnamed`]): a
/// first decision over the lists whole that takes no turn of a list ([`turnless_for`]), then
/// the rule asked of both, and [`again`]'s answer over the request's own lists. The first ask
/// is lent every place of both lists ([`EveryPlace`]), so under the `TURNLESS` word a side is
/// decided by its stages, never by its fold.
///
/// # Invariants
///
/// - Under the crate's own rotation, the first decision's pick of a side turns a rotation kept
///   for requests nobody can take, and steps none that placed requests turn.
/// - A later decision is held to the rule's workers and says no word. Behind a rule that takes
///   no decode it is lent none and picks nobody.
/// - Behind a rule whose prefills pair with no decode, a later decision turns a set no placed
///   request turns.
/// - Behind a named worker a later decision can place the request among the rule's workers
///   that stand over their thresholds, and takes a turn there.
/// - Behind a named worker alone, the first pick can hold where the fleet's state changed
///   between the count and the decision: the request is placed by it, with no turn taken.
#[inline(never)]
pub(super) fn asks_turnless<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    let every = EveryPlace::of(lists);
    let stated = every.stated(lists);
    let lent = match request.lists {
        WorkerLists::Encode(three) => WorkerLists::Encode(EncodeLists {
            pair: stated,
            ..three
        }),
        _ => WorkerLists::Pair(stated),
    };
    asks::<true, true>(engine, request, lists, &lent, call)
}

/// Every place of a pair's two lists, as the call of a request nobody can
/// take states them beside the lists ([`asks_turnless`]): each list's
/// places in its order, or the places its caller states for it.
pub(super) struct EveryPlace {
    prefills: Vec<u32>,
    decodes: Vec<u32>,
}

impl EveryPlace {
    /// The places of `lists`.
    pub(super) fn of(lists: &PairLists<'_>) -> Self {
        let every = |list: LentList<'_>, stated: Option<&[u32]>| -> Vec<u32> {
            stated.map_or_else(|| (0..).take(list.workers.len()).collect(), <[u32]>::to_vec)
        };
        Self {
            prefills: every(lists.prefill, lists.prefill_places),
            decodes: every(lists.decode, lists.decode_places),
        }
    }

    /// `lists` with those places beside each list.
    pub(super) fn stated<'w>(&'w self, lists: &PairLists<'w>) -> PairLists<'w> {
        PairLists {
            prefill_places: Some(&self.prefills),
            decode_places: Some(&self.decodes),
            ..*lists
        }
    }
}

/// The word that a decision's picks take no turn of a list, said for one
/// decision of `request` ([`Turnless`]): of the sides of its pair that
/// the crate's own rotation picks.
pub(super) fn turnless_for(engine: Loaded<'_, '_>, request: &PlaceRequest<'_>) -> Turnless {
    let spec = engine.document.spec.engine();
    Turnless::said(spec.pair_sides_turn_a_set(request.model))
}

/// The asks of one call for a pair that names its worker where no prefill is counted for it,
/// or none opens it: placed as one that names no worker, with no rule asked ahead, since its
/// count asked the rule of each worker it read. Where the rule alone left that count nobody
/// ([`nobody_named`]), so that no worker the rule takes that can be sent to pairs with
/// another, it is asked by [`asks_turnless`]; else its first ask is lent its own lists.
pub(super) fn unnamed<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    ruled_out: &dyn Fn() -> bool,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if nobody_named(engine, request, lists, ruled_out) {
        return asks_turnless(engine, request, lists, call);
    }
    asks::<true, false>(engine, request, lists, &request.lists, call)
}

/// Whether the first decision of a pair that left its hold takes no turn of a list
/// ([`unnamed`]). The request states a rule, a picker that may decide a side takes turns, and
/// a prefill of the lists pairs with a decode, as for the hold ahead ([`Ahead::of`]); and the
/// rule alone left the pair's count nobody: `ruled_out`, the same count asking no rule, still
/// counts a prefill. `ruled_out` is asked last: it reads the two lists' state once more.
/// Where it finds nobody too, the fleet's state left the pair its default: a pick of the
/// first decision may hold, and takes the turn a pair with no rule takes.
pub(super) fn nobody_named(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'_>,
    ruled_out: &dyn Fn() -> bool,
) -> bool {
    request.admits.is_some() && {
        let spec = engine.document.spec.engine();
        spec.pair_turns_for(request.model) && !nothing_pairs(lists) && ruled_out()
    }
}

/// What a route's rule takes of a pair's two lists (an encode request's
/// pair's too), asked ahead of the call's first ask where a profile that may
/// decide a side holds it ([`Engine::pair_held_for`](crate::engine::Engine::pair_held_for)):
/// one decision of a pair turns both lists. With no such profile the rule is
/// asked of a decision's targets, and of the two lists where none holds
/// ([`again`]). It is asked of the prefills, then the decodes, among the
/// places the caller states ([`taken_ahead`]), of each such worker once, ready or not.
///
/// # Invariants
///
/// - Where the rule refuses a worker of a list and takes another, the request's turn of that
///   list goes among the places it takes, by their own rotation, not the list's.
/// - Where it refuses no worker of a list, the request takes that list's turn, as with no rule.
/// - A list its host holds to no place has no worker to refuse or take; the first decision,
///   made among the workers the rule takes of the other list, places no pair.
/// - A pair's own request with a hard demand is asked among the workers that meet it
///   ([`Self::among`]): a rule asked of another would hold the call where its decision cannot.
/// - A list the demand left nobody counts as one the rule refuses none of. Where the rule takes
///   a worker of the other list, or both were left nobody, the first refusal answers with its side.
#[derive(Default)]
pub(super) struct Ahead {
    /// The places of the prefills the rule takes, where it refuses one.
    prefills: Option<Vec<u32>>,
    /// The places of the decodes the rule takes, where it refuses one.
    decodes: Option<Vec<u32>>,
    /// Whether the rule was asked of both lists here and takes a worker of each, which marks
    /// the call [`Named::ByRule`](super::Named); `false` where the host holds a list to no place.
    pub(super) takes_of_both: bool,
    /// Whether the rule takes no worker of a list, or no prefill that pairs with a decode
    /// ([`asks_turnless`]). A list its host holds to no place does not say it.
    pub(super) nobody: bool,
}

impl Ahead {
    /// Asks `request`'s rule of `lists` ahead of its call's first ask
    /// ([`Ahead`]). The rule's time is the request's: the budget's count
    /// starts ahead of the rule's first call ([`Call::begin`]). Where
    /// nothing is asked here, no clock is read. Its error is the refusal of a list lent wrong,
    /// where the walk of a hard demand reads it ([`meeting`]): refused once and counted once,
    /// as the decision would. A request with no demand is refused none here: such a list is
    /// its decision's to refuse.
    #[inline(always)]
    pub(super) fn of(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'_>,
        lists: &PairLists<'_>,
        call: &mut Call,
    ) -> Result<Self, Unplaced> {
        Self::either::<false>(engine, request, lists, call)
    }

    /// [`Self::of`] for a request that lends a cell, where [`kept_held`]
    /// read none, with its errors. One with a hard demand over lists whole
    /// comes here only where an entry fails it or a list's records do not
    /// stand yet ([`kept_met`]): the entries are not asked again, and it is
    /// held among the workers that meet the demand ([`Self::among`]).
    #[inline(never)]
    pub(super) fn apart(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'_>,
        lists: &PairLists<'_>,
        call: &mut Call,
    ) -> Result<Self, Unplaced> {
        Self::either::<true>(engine, request, lists, call)
    }

    /// The lines of [`Self::of`], and under `READ` of [`Self::apart`], for
    /// which the cell's reader already asked [`both_meet`] of a request
    /// over lists whole.
    #[inline(always)]
    fn either<const READ: bool>(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'_>,
        lists: &PairLists<'_>,
        call: &mut Call,
    ) -> Result<Self, Unplaced> {
        let spec = engine.document.spec.engine();
        if !spec.pair_held_for(request.model) || nothing_pairs(lists) {
            return Ok(Self::default());
        }
        if demanding_alone(request) {
            let sent_on = READ && lists.prefill_places.is_none() && lists.decode_places.is_none();
            if sent_on || !both_meet(engine, request, lists) {
                return Self::among(engine, request, lists, request.demands, call);
            }
        }
        call.begin(request);
        let prefills = taken_ahead(request, lists.prefill, lists.prefill_places);
        let decodes = || taken_ahead(request, lists.decode, lists.decode_places);
        Ok(Self::kept(lists, prefills, decodes))
    }

    /// [`Self::of`] for a pair's own request that states a hard demand
    /// (`demands`, [`demands_alone`]): the rule is asked among the workers
    /// that meet the demand ([`meeting`]). Where the request lends a cell
    /// and states no place, the rule's word is the cell's, cut by those workers
    /// ([`cut_by`]), and the rule is asked where the cell holds no word yet ([`kept_ahead`]).
    #[cold]
    #[inline(never)]
    fn among(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'_>,
        lists: &PairLists<'_>,
        demands: Demands,
        call: &mut Call,
    ) -> Result<Self, Unplaced> {
        let mut meets = [Vec::new(), Vec::new()];
        let whole = lists.prefill_places.is_none() && lists.decode_places.is_none();
        let cell = request.admits_kept.filter(|_| whole);
        // Unless the cell holds the rule's word of both lists the rule may be
        // asked, so the walk ahead of it is the request's time too. A cell whose
        // decodes are never asked costs each request one clock read here.
        if !cell.is_some_and(holds_both) {
            call.begin(request);
        }
        let among = meeting(engine, demands, lists, &mut meets)?;
        let prefills = match cell {
            Some(cell) => {
                let taken = kept_ahead(request, lists.prefill, &cell.prefills, call);
                cut_by(request, lists.prefill, taken, among[0])
            }
            None => taken_ahead(request, lists.prefill, among[0]),
        };
        let decodes = || match cell {
            Some(cell) => {
                let taken = kept_ahead(request, lists.decode, &cell.decodes, call);
                cut_by(request, lists.decode, taken, among[1])
            }
            None => taken_ahead(request, lists.decode, among[1]),
        };
        Ok(Self::kept(lists, prefills, decodes))
    }

    /// The hold over what the rule takes of each list ([`Self::of`]):
    /// `prefills`, and what `decodes` answers, each `None` where the rule
    /// refuses no worker of the list. The decodes are not asked behind
    /// prefills none of which pairs with a decode.
    #[inline(always)]
    fn kept(
        lists: &PairLists<'_>,
        prefills: Option<Vec<u32>>,
        decodes: impl FnOnce() -> Option<Vec<u32>>,
    ) -> Self {
        // Of the prefills it takes, none pairs with a decode: so it is
        // where it takes no prefill.
        let pairs_nowhere = |taken: &[u32]| ruled(lists, taken).next().is_none();
        let nobody = || Self {
            prefills: None,
            decodes: None,
            takes_of_both: false,
            nobody: true,
        };
        if prefills.as_deref().is_some_and(pairs_nowhere) {
            return nobody();
        }
        let decodes = decodes();
        if decodes.as_deref().is_some_and(<[u32]>::is_empty) {
            return nobody();
        }
        let no_place = |stated: Option<&[u32]>| stated.is_some_and(<[u32]>::is_empty);
        let held_to_none = no_place(lists.prefill_places) || no_place(lists.decode_places);
        Self {
            prefills,
            decodes,
            takes_of_both: !held_to_none,
            nobody: false,
        }
    }

    /// `lists` with the places kept here beside each list the rule
    /// narrowed, and a list it did not narrow as its caller lent it.
    /// `None` where no places are kept: the request's own lists stand.
    pub(super) fn held<'w>(&'w self, lists: &PairLists<'w>) -> Option<PairLists<'w>> {
        if self.prefills.is_none() && self.decodes.is_none() {
            return None;
        }
        Some(PairLists {
            prefill_places: self.prefills.as_deref().or(lists.prefill_places),
            decode_places: self.decodes.as_deref().or(lists.decode_places),
            ..*lists
        })
    }
}

/// What the hold of a request that lends a cell answers ([`kept_held`]),
/// as [`Ahead`] answers for one that lends none.
#[derive(Default)]
pub(super) struct Kept<'w> {
    /// [`Ahead::held`]'s lists, of the cell's places: `None` where the
    /// request's own lists stand.
    pub(super) held: Option<PairLists<'w>>,
    /// [`Ahead::takes_of_both`], by the cell's word of the two lists.
    pub(super) takes_of_both: bool,
    /// [`Ahead::nobody`], by the cell's word of the two lists.
    pub(super) nobody: bool,
}

/// The hold of a request that lends a cell with its rule
/// ([`PlaceRequest::admits_kept`]): what [`Ahead::of`] and [`Ahead::held`]
/// answer, read of the cell. `None` where it lends none, states a place of
/// either list (a cell keeps the rule's word of a list whole), or is a pair's
/// own with a hard demand a worker may fail ([`kept_met`], [`Ahead::apart`]).
#[inline(always)]
pub(super) fn kept_held<'w>(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'w>,
    lists: &PairLists<'w>,
    call: &mut Call,
) -> Option<Kept<'w>> {
    let cell = request.admits_kept?;
    let whole = lists.prefill_places.is_none() && lists.decode_places.is_none();
    if !whole {
        return None;
    }
    if demanding_alone(request) {
        return kept_met(engine, request, lists, cell, call);
    }
    Some(read_kept(engine, request, lists, cell, call))
}

/// [`kept_held`] for a pair's own request that states a hard demand, over
/// lists whole: the cell's reader where every worker of both lists meets
/// the demand, by the lists' own entries ([`both_meet`]). `None` where an
/// entry does not meet it, and where a list's records do not stand yet:
/// the hold then walks the lists and cuts the cell's word.
#[inline(never)]
fn kept_met<'w>(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'w>,
    cell: &'w RuleCell,
    call: &mut Call,
) -> Option<Kept<'w>> {
    if !both_meet_here(engine, request, lists) {
        return None;
    }
    Some(begun_kept(engine, request, lists, cell, call))
}

/// [`kept_met`] behind its test: [`read_kept`], with the budget's count
/// started as [`Ahead::among`] starts it.
#[inline(never)]
fn begun_kept<'w>(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'w>,
    cell: &'w RuleCell,
    call: &mut Call,
) -> Kept<'w> {
    // The two tests ahead of the rule, as the reader makes them: where one
    // of them answers the hold, nothing is asked and no clock is read.
    let spec = engine.document.spec.engine();
    if !holds_both(cell) && spec.pair_held_for(request.model) && !nothing_pairs(lists) {
        call.begin(request);
    }
    read_kept(engine, request, lists, cell, call)
}

/// [`Ahead::of`]'s tests, in its order, over the places `cell` keeps of
/// each list ([`kept_ahead`]), answered as [`Ahead`] answers them. A cell
/// is read where no place is stated, so no list is held to no place here:
/// a rule that passes the three tests takes a worker of each list.
#[inline(never)]
fn read_kept<'w>(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'w>,
    cell: &'w RuleCell,
    call: &mut Call,
) -> Kept<'w> {
    let spec = engine.document.spec.engine();
    if !spec.pair_held_for(request.model) || nothing_pairs(lists) {
        return Kept::default();
    }
    let nobody = || Kept {
        nobody: true,
        ..Kept::default()
    };
    let prefills = kept_ahead(request, lists.prefill, &cell.prefills, call);
    if prefills.is_some_and(|taken| ruled(lists, taken).next().is_none()) {
        return nobody();
    }
    let decodes = kept_ahead(request, lists.decode, &cell.decodes, call);
    if decodes.is_some_and(<[u32]>::is_empty) {
        return nobody();
    }
    let narrows = prefills.is_some() || decodes.is_some();
    Kept {
        held: narrows.then_some(PairLists {
            prefill_places: prefills,
            decode_places: decodes,
            ..*lists
        }),
        takes_of_both: true,
        nobody: false,
    }
}

/// [`taken_ahead`] over `list` whole, through `kept`, a list's side of the
/// cell its request lends ([`RuleCell`]): the rule is asked where the side
/// holds no word yet, the budget's count started first ([`Call::begin`]),
/// and its answer is kept there. The ask is made outside the cell, so two
/// requests that come at once both ask, and neither waits for the other.
fn kept_ahead<'c>(
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    kept: &'c OnceLock<Taken>,
    call: &mut Call,
) -> Option<&'c [u32]> {
    let taken = match kept.get() {
        Some(taken) => {
            debug_assert!(
                taken.as_deref() == taken_ahead(request, list, None).as_deref(),
                "a rule lent with a cell takes the places its cell keeps"
            );
            taken
        }
        None => {
            call.begin(request);
            let asked = taken_ahead(request, list, None).map(Vec::into_boxed_slice);
            kept.get_or_init(|| asked)
        }
    };
    taken.as_deref()
}

/// An ask lent `lent` ([`ask`]), and the asks behind it: where no target
/// holds, or the shed or wait goes to the rule ([`goes_to_the_rule`]),
/// [`again`] answers, and may ask again ([`Call::again`]). No ask follows
/// one held to the two workers its request names. `RULE` is each ask's, and
/// `TURNLESS` the first's ([`ask`]).
pub(super) fn asks<'a, const RULE: bool, const TURNLESS: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    let shed = match ask::<RULE, TURNLESS>(engine, request, lists, lent, call) {
        Ok(Some(placement)) => return Ok(placement),
        Ok(None) => None,
        Err(shed) if goes_to_the_rule(request, lists, call, &shed) => Some(shed),
        Err(unplaced) => return Err(unplaced),
    };
    let next = |lent: &WorkerLists<'_>, call: &mut Call| {
        asks::<RULE, false>(engine, request, lists, lent, call)
    };
    again(engine, request, lists, lent, call, shed, &next)
}

/// Whether what an ask of `call` answered in a placement's stead (`shed`)
/// goes to [`again`], which asks the rule the request states: one test for a
/// pair's asks and an encode request's, over the pair's two `lists`. A call
/// held ahead to its rule's workers keeps its shed there, and no wait goes there.
/// The shed with no endpoint of an encode request with a hard demand answers: its
/// decision was handed a part ([`demands_alone`]). A pair's own request with one goes
/// to the rule.
///
/// # Invariants
///
/// - A shed as saturated goes to the rule behind any ask: its decision judged the lists it
///   was lent, which a rule may narrow.
/// - A first ask's shed with no endpoint that names a side goes too, under a rule over lists a
///   prefill of which pairs: a decision among the rule's workers may pair where it did not.
/// - Behind a first ask's shed with no endpoint, workers the rule refuses kept the pair's default
///   from those it takes; among the rule's workers alone the default crosses a liveness doubt.
/// - A first ask's wait for a prefill's room ([`Unplaced::PrefillsFull`]) goes too, under a
///   rule over lists a prefill of which pairs, for a call [`Named::Neither`](super::Named).
/// - The wait answers a call held to a named worker or to its rule's workers, and a pair whose
///   named decode a ruled prefill opens: each asked the rule ahead and waits for a prefill it took.
#[inline(always)]
pub(super) fn goes_to_the_rule(
    request: &PlaceRequest<'_>,
    lists: &PairLists<'_>,
    call: &Call,
    shed: &Unplaced,
) -> bool {
    match shed {
        Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        } => true,
        Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            side: Some(_),
            ..
        } => {
            let whole = request.demands == demands_alone(request);
            whole && call.spent.get() == 0 && request.admits.is_some() && !nothing_pairs(lists)
        }
        Unplaced::PrefillsFull => {
            call.named == super::Named::Neither
                && call.spent.get() == 0
                && request.admits.is_some()
                && !nothing_pairs(lists)
        }
        _ => false,
    }
}

/// The reason of a decision's shed, and `None` for every other answer.
const fn reason_of(unplaced: &Unplaced) -> Option<ShedReason> {
    match unplaced {
        Unplaced::Shed { reason, .. } => Some(*reason),
        _ => None,
    }
}

/// `shed` naming `side`, and every other answer as it is.
const fn sided(shed: Unplaced, side: Option<PairSide>) -> Unplaced {
    match shed {
        Unplaced::Shed {
            reason,
            emptied_by,
            retry_after_secs,
            ..
        } => Unplaced::Shed {
            reason,
            emptied_by,
            retry_after_secs,
            side,
        },
        other => other,
    }
}

/// The call's routine behind an ask lent `lent` ([`asks`]) none of whose targets held, or whose
/// `shed` goes to the rule ([`goes_to_the_rule`]), for a pair or an encode request with items.
/// Behind the first ask it asks the rule of both `lists` ([`rule_of_both`]) and holds `next`, the
/// caller's own ask, to the workers it takes ([`Call::again`]). Places of the encoders alone, and
/// an encode pass that leaves a prefill or a decode out, hold no part of the pair's lists.
///
/// Behind a refused named prefill the gateway, asking the rule of every prefill it can pair,
/// judges the prefills left and can place the pair on one, by its fallback over a veto too; it
/// refuses for the decode's role where a prefill left is open and none pairs with an open decode,
/// unless that fallback finds a pair. This call sheds instead, as [`rule_of_both`] says.
///
/// # Errors
///
/// - A first shed as saturated over the encoders stands: no rule is asked ([`FirstShed::read`]).
/// - [`rule_of_both`] can shed or refuse, as can [`answer_of_decision_more`] with no decode lent.
/// - Behind a later ask, or under no rule, `shed` stands.
#[cold]
#[inline(never)]
pub(super) fn again<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
    shed: Option<Unplaced>,
    next: &dyn Fn(&WorkerLists<'_>, &mut Call) -> Result<Placement<'a>, Unplaced>,
) -> Result<Placement<'a>, Unplaced> {
    fn held<'w>(pair: PairLists<'w>, prefills: &'w [u32], decodes: &'w [u32]) -> PairLists<'w> {
        PairLists {
            prefill_places: Some(prefills),
            decode_places: Some(decodes),
            ..pair
        }
    }
    match call.named {
        super::Named::Both => return Err(shed.unwrap_or(Unplaced::NoWorkers)),
        super::Named::ByRule => {
            if let Some(shed) = shed {
                return Err(shed);
            }
        }
        super::Named::Neither | super::Named::Prefill => {}
    }
    let ruled = if call.spent.get() == 0 {
        let first = FirstShed::read(request, lists, call, shed)?;
        rule_of_both(engine, request, lists, &first)?
    } else {
        RuledPlaces::default()
    };
    if let (Some(shed), None) = (shed, &ruled.prefills) {
        return Err(shed);
    }
    let lent = match (request.lists, &ruled.prefills, &ruled.decodes) {
        (WorkerLists::Pair(pair), Some(prefills), Some(decodes)) => {
            WorkerLists::Pair(held(pair, prefills, decodes))
        }
        // An encode request's three lists: the pair's two with their
        // places, the encoders' as it stands. With no item they are
        // decided as their pair, and with items by the request's own ask.
        (WorkerLists::Encode(three), Some(prefills), Some(decodes)) => {
            WorkerLists::Encode(EncodeLists {
                pair: held(three.pair, prefills, decodes),
                ..three
            })
        }
        _ => *lent,
    };
    // The next ask's answer is returned as it is made: a placement is not moved once more.
    let Some(told) = ruled.unjudged else {
        return call.again(|call| next(&lent, call));
    };
    Err(answer_of_decision_more(
        call.again(|call| next(&lent, call)),
        told,
    ))
}

/// The first decision's shed as [`rule_of_both`] reads it, read ahead of the rule: a rule may
/// place a request on this thread, and that decision writes its own word of the list a shed
/// was over ([`shed_over`]).
#[derive(Clone, Copy)]
struct FirstShed {
    /// A shed as saturated over the prefills or the decodes, kept only for a request held to no
    /// part of a list: over a part, no word of the prefills or the decodes is acted on.
    over: Option<(Unplaced, ShedOver)>,
    /// A shed with no endpoint, its side dropped.
    no_endpoint: Option<Unplaced>,
    /// Whether the request is held to no part of a list: no places stated, no demand of a part.
    whole: bool,
    /// The hard demands the rule is asked among ([`demands_alone`]).
    demands: Demands,
    /// Whether the call names its prefill alone ([`Named::Prefill`](super::Named)).
    names_prefill: bool,
}

impl FirstShed {
    /// Reads `shed`, the answer of `call`'s first ask over `lists`.
    ///
    /// # Errors
    ///
    /// `shed` where it is saturated over the encoders: it stands, and no rule is asked.
    #[inline(always)]
    fn read(
        request: &PlaceRequest<'_>,
        lists: &PairLists<'_>,
        call: &Call,
        shed: Option<Unplaced>,
    ) -> Result<Self, Unplaced> {
        let saturated = |shed: &Unplaced| reason_of(shed) == Some(ShedReason::Saturated);
        let over = shed.filter(saturated);
        let over = over.and_then(|shed| Some((shed, shed_over()?)));
        if let Some((shed, ShedOver::Encoders)) = over {
            return Err(shed);
        }
        let demands = demands_alone(request);
        let whole = request.demands == demands
            && lists.prefill_places.is_none()
            && lists.decode_places.is_none();
        let no_endpoint = shed.filter(|shed| reason_of(shed) == Some(ShedReason::NoEndpoints));
        Ok(Self {
            over: over.filter(|_| whole),
            no_endpoint: no_endpoint.map(|shed| sided(shed, None)),
            whole,
            demands,
            names_prefill: call.named == super::Named::Prefill,
        })
    }

    /// The call's answer where the rule takes no worker of `side`'s list, `none` the rule's own
    /// shed: the first decision's shed with no endpoint, else `none`. Either stands under stated
    /// places too, since the rule narrowed the lists that decision judged; it names `side` for a
    /// pair that names its prefill alone.
    fn emptied(&self, none: Unplaced, side: PairSide) -> Unplaced {
        let side = self.names_prefill.then_some(side);
        sided(self.no_endpoint.unwrap_or(none), side)
    }
}

/// What [`rule_of_both`] found behind a call's first ask: none of it where the request states
/// no rule, or the rule is not asked.
#[derive(Default)]
struct RuledPlaces {
    /// The places of the prefills the rule takes.
    prefills: Option<Vec<u32>>,
    /// The places of the decodes the rule takes; none of them for one decision more.
    decodes: Option<Vec<u32>>,
    /// The answer kept for one decision more ([`answer_of_decision_more`]).
    unjudged: Option<Unplaced>,
}

/// Asks `request`'s rule of both `lists` ([`hold_to_rule`]) among the workers that meet a pair's
/// own hard demand ([`meeting`]), the prefills first: a saturated shed's standing reads the
/// prefills the rule took. Where it takes a prefill and no decode, a request held to no part of
/// a list is lent no decode for one decision more ([`answer_of_decision_more`]).
///
/// # Errors
///
/// - The refusal of a list lent wrong ([`meeting`]).
/// - The rule takes no prefill: a first shed as saturated over the prefills stands, else the
///   answer for an emptied list ([`FirstShed::emptied`]).
/// - Behind such a shed, the rule takes no prefill that pairs with a decode: the shed stands.
/// - The rule takes a prefill and no decode: a first shed as saturated stands where [`stands`]
///   names a side, for that side; else the answer for an emptied list, held to a part of a list.
///
/// # Invariants
///
/// - A standing saturated shed follows the gateway at the lines [`stands`] cites (main
///   `56773d28d`): the prefills whole where the rule takes none, else the side [`stands`] names.
/// - Over the lists as the decision counted them, a saturated shed stands in no case where the
///   gateway's selection answers that it has no worker.
/// - [`stands`] reads the rule's prefills afresh: one that is ready, under no hold, and came
///   under its thresholds since the decision keeps no shed over the prefills.
/// - The decision's count of each list is not read again: a decode, or a prefill the rule does
///   not take, whose state changes after the decision leaves the answer as it is.
/// - The gateway states no places. Where no worker of a list is on the request's wire, or its
///   filter takes none of an encode request's list, it judges the list whole; [`again`] does not.
#[inline(always)]
fn rule_of_both(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'_>,
    first: &FirstShed,
) -> Result<RuledPlaces, Unplaced> {
    let (mut prefills, mut decodes) = (None::<Vec<u32>>, None);
    let mut meets = [Vec::new(), Vec::new()];
    let among = if request.admits.is_some() {
        meeting(engine, first.demands, lists, &mut meets)?
    } else {
        [lists.prefill_places, lists.decode_places]
    };
    let over_prefills = match first.over {
        Some((shed, ShedOver::Prefills)) => Some(shed),
        _ => None,
    };
    let asked = hold_to_rule(request, Some(lists.prefill), among[0], &mut prefills);
    if let Err(none) = asked {
        return Err(over_prefills.unwrap_or_else(|| first.emptied(none, PairSide::Prefill)));
    }
    let taken = prefills.as_deref().unwrap_or_default();
    if let Some(shed) = over_prefills {
        if ruled(lists, taken).next().is_none() {
            return Err(shed);
        }
    }
    let mut unjudged = None;
    let asked = hold_to_rule(request, Some(lists.decode), among[1], &mut decodes);
    if let Err(none) = asked {
        let standing_shed = |(shed, word): (Unplaced, ShedOver)| {
            Some(sided(shed, Some(stands(lists, taken, word)?)))
        };
        if let Some(shed) = first.over.and_then(standing_shed) {
            return Err(shed);
        }
        let told = first.emptied(none, PairSide::Decode);
        // One decision more, for a request held to no part of a list:
        // the binding's word of such a list is a decision's to say.
        if !first.whole {
            return Err(told);
        }
        unjudged = Some(told);
        decodes = Some(Vec::new());
    }
    Ok(RuledPlaces {
        prefills,
        decodes,
        unjudged,
    })
}

/// The call's answer behind the one decision more of [`rule_of_both`], `judged`, made over the
/// rule's prefills with no decode lent: its refusal, or its shed as saturated not over the
/// encoders; else `told`. A wait leaves `told`: the request waits for no prefill whose decodes
/// the rule refuses.
fn answer_of_decision_more(judged: Result<Placement<'_>, Unplaced>, told: Unplaced) -> Unplaced {
    match judged {
        // A decision that panics is answered as refused.
        Err(refused @ Unplaced::Refused(_)) => refused,
        Err(judged)
            if reason_of(&judged) == Some(ShedReason::Saturated)
                && shed_over() != Some(ShedOver::Encoders) =>
        {
            judged
        }
        // No decode was lent, so no pair is placed; were one, its guard
        // ends the pick's lease as it is dropped here.
        Err(_) | Ok(_) => told,
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/in_process/place/pair/tests.rs"]
mod tests;
