//! A pair's request placed: one decision over its caller's two lists, taking the first target both
//! of whose workers can be sent to.

use std::{
    borrow::Cow,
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
        decision::{PairSide, Pick, ShedReason, Target},
        decision_engine::{DecideOutcome, DecisionRefused},
        framework::{KeptTurn, LeftTurn, Lent, ShedOver, PAIR_CANARIES},
        in_process::{
            lists::LentList,
            pair::pair_turns,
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

#[inline(never)]
pub(super) fn under_canary(first: Option<&DecideOutcome>) -> bool {
    let pair = first.and_then(|first| first.decision.pick()?.targets.first()?.pair);
    pair.is_some_and(|pair| pair.decode_placing.under_canary())
}

/// A word never goes down, so the decision behind a yes asks for the trees.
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

trait AskOutcome<'a>: Sized {
    fn placed(placement: Placement<'a>) -> Self;
    fn unplaced(err: Unplaced) -> Self;
    fn shed_or_miss<const RULE: bool>(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        lent: &WorkerLists<'_>,
        call: &mut Call,
        shed: Option<Unplaced>,
    ) -> Self;
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards local-overflow placement context without boxing on the hot path"
    )]
    fn local_overflow<const RULE: bool>(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        lent: &WorkerLists<'_>,
        decided: &DecideOutcome,
        timed: (bool, Instant, PairSide),
        kept: (Option<&'a str>, Sent, &Cell<KeyRead>),
        call: &mut Call,
    ) -> Self;
}

impl<'a> AskOutcome<'a> for Result<Placement<'a>, Unplaced> {
    #[inline(always)]
    fn placed(placement: Placement<'a>) -> Self {
        Ok(placement)
    }

    #[inline(always)]
    fn unplaced(err: Unplaced) -> Self {
        Err(err)
    }

    #[inline(always)]
    fn shed_or_miss<const RULE: bool>(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        lent: &WorkerLists<'_>,
        call: &mut Call,
        shed: Option<Unplaced>,
    ) -> Self {
        if let Some(err) = &shed {
            if !goes_to_the_rule(request, lists, call, err) {
                return Err(shed.unwrap_or(Unplaced::PrefillsFull));
            }
        }
        let next = |lent: &WorkerLists<'_>, call: &mut Call| {
            asks::<RULE, false>(engine, request, lists, lent, call)
        };
        again(engine, request, lists, lent, call, shed, &next)
    }

    #[inline(always)]
    fn local_overflow<const RULE: bool>(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        lent: &WorkerLists<'_>,
        decided: &DecideOutcome,
        timed: (bool, Instant, PairSide),
        kept: (Option<&'a str>, Sent, &Cell<KeyRead>),
        call: &mut Call,
    ) -> Self {
        finish_local_overflow::<RULE>(engine, request, lists, lent, decided, timed, kept, call)
    }
}

#[cfg(test)]
impl<'a> AskOutcome<'a> for Result<Option<Placement<'a>>, Unplaced> {
    #[inline(always)]
    fn placed(placement: Placement<'a>) -> Self {
        Ok(Some(placement))
    }

    #[inline(always)]
    fn unplaced(err: Unplaced) -> Self {
        Err(err)
    }

    #[inline(always)]
    fn shed_or_miss<const RULE: bool>(
        _engine: Loaded<'static, '_>,
        _request: &PlaceRequest<'a>,
        _lists: &PairLists<'_>,
        _lent: &WorkerLists<'_>,
        _call: &mut Call,
        shed: Option<Unplaced>,
    ) -> Self {
        match shed {
            None => Ok(None),
            Some(err) => Err(err),
        }
    }

    #[inline(always)]
    fn local_overflow<const RULE: bool>(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        _lent: &WorkerLists<'_>,
        decided: &DecideOutcome,
        timed: (bool, Instant, PairSide),
        kept: (Option<&'a str>, Sent, &Cell<KeyRead>),
        call: &mut Call,
    ) -> Self {
        take_local_overflow::<RULE>(engine, request, lists, decided, timed, kept, call)
    }
}

#[inline(always)]
fn ask_once<'a, const RULE: bool, const TURNLESS: bool, O: AskOutcome<'a>>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
) -> O {
    let budget_micros = match call.left(request) {
        Ok(budget) => budget,
        Err(err) => return O::unplaced(err),
    };
    let mut made = Made {
        lists: lent,
        named_decode: call.named_decode.get(),
        budget_micros,
        side_trees: side_trees(engine, lists),
        turnless: turnless_for::<TURNLESS>(engine, request),
        ..Made::asked(engine, request, call)
    };
    let mut whole = None;
    let decided = decide(engine, &made, None, &mut whole);
    if let Some(panic) = made.panicked.take() {
        raise(engine.object, panic, whole, decided);
    }
    let (alone, dated) = match decided {
        Ok(parts) => parts,
        Err(err) => return O::unplaced(Unplaced::Refused(err)),
    };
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
        return O::unplaced(Unplaced::Refused(DecisionRefused::Faulted));
    };
    if prefills_full(&decided.decision) {
        return O::shed_or_miss::<RULE>(
            engine,
            request,
            lists,
            lent,
            call,
            Some(Unplaced::PrefillsFull),
        );
    }
    let now = dated.unwrap_or_else(Instant::now);
    if engine.document.spec.has_pd_overflow() {
        if let Some(side) = decided.decision.pick().and_then(Pick::local_side) {
            return O::local_overflow::<RULE>(
                engine,
                request,
                lists,
                lent,
                decided,
                (*later, now, side),
                (key, kept[side as usize], from),
                call,
            );
        }
    }
    let held = |target: &Target| sides::<RULE>(request, lists, target, &kept);
    let unsent = Some((&mut call.unsent, RULE.then(pair_turns).flatten()));
    // A pair's pick is leased wherever a count of sends takes a dispatch:
    // its placement owes no send of its own.
    let no_send = |_| Encoders::default();
    let missed = &mut call.missed;
    let shed = match walk_naming_side(
        engine, decided, *later, now, missed, unsent, no_send, states, held,
    ) {
        Ok(Some(mut placement)) => {
            request.note_lifted(decided.decision.trace().lifted);
            placement.routing_key = key;
            let label = decode_label_under(engine, request, call, canary, from, &mut placement);
            placement.decode_profile = Some(label);
            // The call's one count of estimated uncached tokens goes with the
            // pair's lease: its decode decided again states it and takes none.
            if engine.document.spec.engine().matches_by_estimate() {
                placement.keep_held_tokens(call.held_tokens_taken());
            }
            return O::placed(placement);
        }
        Ok(None) => None,
        Err(err) => Some(err),
    };
    O::shed_or_miss::<RULE>(engine, request, lists, lent, call, shed)
}

/// `None` where no target holds: each side that could not be sent to joins the missed workers by
/// its own id, never the pair whole.
#[cfg(test)]
pub(super) fn ask<'a, const RULE: bool, const TURNLESS: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
) -> Result<Option<Placement<'a>>, Unplaced> {
    ask_once::<RULE, TURNLESS, Result<Option<Placement<'a>>, Unplaced>>(
        engine, request, lists, lent, call,
    )
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "handles local-overflow placement and retry out of the hot pair path"
)]
fn finish_local_overflow<'a, const RULE: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    lent: &WorkerLists<'_>,
    decided: &DecideOutcome,
    (later, now, side): (bool, Instant, PairSide),
    (key, kept, from): (Option<&'a str>, Sent, &Cell<KeyRead>),
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    let shed = match take_local_overflow::<RULE>(
        engine,
        request,
        lists,
        decided,
        (later, now, side),
        (key, kept, from),
        call,
    ) {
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

#[cold]
#[inline(never)]
fn take_local_overflow<'a, const RULE: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    decided: &DecideOutcome,
    (later, now, side): (bool, Instant, PairSide),
    (key, kept, from): (Option<&'a str>, Sent, &Cell<KeyRead>),
    call: &mut Call,
) -> Result<Option<Placement<'a>>, Unplaced> {
    let states = |guard: &mut _| states_key_read(engine, request, guard, from);
    let held = |target: &Target| local_side_worker(request, lists, side, target, &kept);
    let unsent = Some((&mut call.unsent, RULE.then(pair_turns).flatten()));
    let no_send = |_| Encoders::default();
    let missed = &mut call.missed;
    let Some(mut placement) = walk_naming_side(
        engine, decided, later, now, missed, unsent, no_send, states, held,
    )?
    else {
        return Ok(None);
    };
    request.note_lifted(decided.decision.trace().lifted);
    placement.routing_key = key;
    if engine.document.spec.engine().matches_by_estimate() {
        placement.keep_held_tokens(call.held_tokens_taken());
    }
    Ok(Some(placement))
}

#[cold]
#[inline(never)]
fn local_side_worker(
    request: &PlaceRequest<'_>,
    lists: &PairLists<'_>,
    side: PairSide,
    target: &Target,
    kept: &Sent,
) -> Result<Sides, [Option<WorkerId>; 2]> {
    let list = match side {
        PairSide::Prefill => lists.prefill,
        PairSide::Decode => lists.decode,
    };
    let worker = list
        .workers
        .get(target.position as usize)
        .and_then(|worker| {
            let sends = kept.answer(target.position).unwrap_or_else(|| {
                match request.local_overflow.and_then(|ov| ov.admits) {
                    Some(admits) => ready(worker.as_ref()) && admits(worker.as_ref()),
                    None => sendable(request, worker.as_ref()),
                }
            });
            sends.then(|| Arc::clone(worker))
        });
    match worker {
        Some(worker) => Ok((worker, None)),
        None => match side {
            PairSide::Prefill => Err([Some(target.id), None]),
            PairSide::Decode => Err([None, Some(target.id)]),
        },
    }
}

/// A worker the decision asked of is taken by its answer there (`kept`), read no second time: the
/// request goes to the pair its prompt was stored for.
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
        WorkerLists::Encode(three) => WorkerLists::Encode(EncodeLists {
            pair: *held,
            ..three
        }),
        _ => WorkerLists::Pair(*held),
    };
    asks::<true, false>(engine, request, held, &lent, call)
}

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

pub(super) struct EveryPlace {
    prefills: Vec<u32>,
    decodes: Vec<u32>,
}

impl EveryPlace {
    pub(super) fn of(lists: &PairLists<'_>) -> Self {
        let every = |list: LentList<'_>, stated: Option<&[u32]>| -> Vec<u32> {
            stated.map_or_else(|| (0..).take(list.workers.len()).collect(), <[u32]>::to_vec)
        };
        Self {
            prefills: every(lists.prefill, lists.prefill_places),
            decodes: every(lists.decode, lists.decode_places),
        }
    }

    pub(super) fn stated<'w>(&'w self, lists: &PairLists<'w>) -> PairLists<'w> {
        PairLists {
            prefill_places: Some(&self.prefills),
            decode_places: Some(&self.decodes),
            ..*lists
        }
    }
}

#[inline(always)]
pub(super) fn turnless_for<const TURNLESS: bool>(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
) -> [bool; 2] {
    if TURNLESS {
        engine
            .document
            .spec
            .engine()
            .pair_sides_turn_a_set(request.model)
    } else {
        [false; 2]
    }
}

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

/// `ruled_out` is asked last: it reads the two lists' state once more.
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

#[derive(Default)]
pub(super) struct Ahead<'a> {
    prefills: Option<Cow<'a, [u32]>>,
    decodes: Option<Cow<'a, [u32]>>,
    pub(super) takes_of_both: bool,
    pub(super) nobody: bool,
}

impl<'a> Ahead<'a> {
    #[inline(always)]
    pub(super) fn of(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        call: &mut Call,
    ) -> Result<Self, Unplaced> {
        Self::either::<false>(engine, request, lists, call)
    }

    #[inline(never)]
    pub(super) fn apart(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        call: &mut Call,
    ) -> Result<Self, Unplaced> {
        Self::either::<true>(engine, request, lists, call)
    }

    #[inline(always)]
    fn either<const READ: bool>(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        call: &mut Call,
    ) -> Result<Self, Unplaced> {
        let spec = engine.document.spec.engine();
        if !spec.pair_held_for(request.model) || nothing_pairs(lists) {
            return Ok(Self::default());
        }
        if demanding_alone(request) {
            let sent_on = READ && keeps_cell(request, lists);
            if sent_on || !both_meet(engine, request, lists) {
                return Self::among(engine, request, lists, request.demands, call);
            }
        }
        call.begin(request);
        let prefills = taken_ahead(request, lists.prefill, lists.prefill_places).map(Cow::Owned);
        let decodes = || taken_ahead(request, lists.decode, lists.decode_places).map(Cow::Owned);
        Ok(Self::kept(lists, prefills, decodes))
    }

    #[cold]
    #[inline(never)]
    fn among(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        demands: Demands,
        call: &mut Call,
    ) -> Result<Self, Unplaced> {
        let mut meets = [Vec::new(), Vec::new()];
        let cell = request.admits_kept.filter(|_| keeps_cell(request, lists));
        // Unless the cell holds the rule's word of both lists the rule may be asked, so the walk
        // ahead of it is the request's time too.
        if !cell.is_some_and(holds_both) {
            call.begin(request);
        }
        let among = meeting(engine, demands, lists, &mut meets)?;
        let prefills = match cell {
            Some(cell) => {
                let taken = kept_ahead(request, (lists.prefill, None), &cell.prefills, call);
                cut_by(request, lists.prefill, taken, among[0])
            }
            None => taken_ahead(request, lists.prefill, among[0]).map(Cow::Owned),
        };
        let decodes = || match cell {
            Some(cell) => {
                let list = (lists.decode, lists.decode_places);
                let taken = kept_ahead(request, list, &cell.decodes, call);
                let cut =
                    among[1].filter(|&a| lists.decode_places.is_none_or(|s| !std::ptr::eq(s, a)));
                match cut {
                    Some(a) => cut_by(request, lists.decode, taken, Some(a)),
                    None => taken.map(Cow::Borrowed),
                }
            }
            None => taken_ahead(request, lists.decode, among[1]).map(Cow::Owned),
        };
        Ok(Self::kept(lists, prefills, decodes))
    }

    #[inline(always)]
    fn kept(
        lists: &PairLists<'_>,
        prefills: Option<Cow<'a, [u32]>>,
        decodes: impl FnOnce() -> Option<Cow<'a, [u32]>>,
    ) -> Self {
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

#[inline(always)]
const fn keeps_cell(request: &PlaceRequest<'_>, lists: &PairLists<'_>) -> bool {
    lists.prefill_places.is_none() && (lists.decode_places.is_none() || request.decode_places_kept)
}

#[derive(Default)]
pub(super) struct Kept<'w> {
    pub(super) held: Option<PairLists<'w>>,
    pub(super) takes_of_both: bool,
    pub(super) nobody: bool,
}

#[inline(always)]
pub(super) fn kept_held<'w>(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'w>,
    lists: &PairLists<'w>,
    call: &mut Call,
) -> Option<Kept<'w>> {
    let cell = request.admits_kept?;
    if !keeps_cell(request, lists) {
        return None;
    }
    if demanding_alone(request) {
        return kept_met(engine, request, lists, cell, call);
    }
    Some(read_kept(engine, request, lists, cell, call))
}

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

#[inline(never)]
fn begun_kept<'w>(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'w>,
    cell: &'w RuleCell,
    call: &mut Call,
) -> Kept<'w> {
    let spec = engine.document.spec.engine();
    if !holds_both(cell) && spec.pair_held_for(request.model) && !nothing_pairs(lists) {
        call.begin(request);
    }
    read_kept(engine, request, lists, cell, call)
}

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
    let prefills = kept_ahead(request, (lists.prefill, None), &cell.prefills, call);
    if prefills.is_some_and(|taken| ruled(lists, taken).next().is_none()) {
        return nobody();
    }
    let list = (lists.decode, lists.decode_places);
    let decodes = kept_ahead(request, list, &cell.decodes, call);
    if decodes.is_some_and(<[u32]>::is_empty) {
        return nobody();
    }
    let held_to_none = lists.decode_places.is_some_and(<[u32]>::is_empty);
    let narrows = prefills.is_some() || decodes.is_some();
    Kept {
        held: narrows.then_some(PairLists {
            prefill_places: prefills,
            decode_places: decodes.or(lists.decode_places),
            ..*lists
        }),
        takes_of_both: !held_to_none,
        nobody: false,
    }
}

/// The ask is made outside the cell, so two requests that come at once both ask, and neither waits
/// for the other.
fn kept_ahead<'c>(
    request: &PlaceRequest<'_>,
    (list, stated): (LentList<'_>, Option<&[u32]>),
    kept: &'c OnceLock<Taken>,
    call: &mut Call,
) -> Option<&'c [u32]> {
    let taken = match kept.get() {
        Some(taken) => {
            debug_assert!(
                taken.as_deref() == taken_ahead(request, list, stated).as_deref(),
                "a rule lent with a cell takes the places its cell keeps"
            );
            taken
        }
        None => {
            call.begin(request);
            let asked = taken_ahead(request, list, stated).map(Vec::into_boxed_slice);
            kept.get_or_init(|| asked)
        }
    };
    taken.as_deref()
}

pub(super) fn asks<'a, const RULE: bool, const TURNLESS: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    ask_once::<RULE, TURNLESS, Result<Placement<'a>, Unplaced>>(engine, request, lists, lent, call)
}

fn kept_of(lost: Option<LeftTurn>, lists: &PairLists<'_>) -> Option<KeptTurn> {
    let (prefill, place, profile, key) = match lost? {
        LeftTurn::Prefill(place, o) => (true, place, o.profile, o.set_key),
        LeftTurn::Decode((pf, place), o) => {
            let class = *lists.classes.prefills().get(pf as usize)?;
            let key = lists.classes.partner_id(class, o.among_first);
            (false, place, o.profile, key)
        }
    };
    (key != 0).then_some(KeptTurn {
        prefill,
        place,
        profile,
        key,
    })
}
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

const fn reason_of(unplaced: &Unplaced) -> Option<ShedReason> {
    match unplaced {
        Unplaced::Shed { reason, .. } => Some(*reason),
        _ => None,
    }
}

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
    let lost = Lent::left().filter(|_| shed.is_none());
    match call.named {
        super::Named::Both => return Err(shed.unwrap_or(Unplaced::NoWorkers)),
        super::Named::ByRule => {
            if let Some(shed) = shed {
                return Err(shed);
            }
        }
        super::Named::Neither | super::Named::Prefill => {}
    }
    let (mut prefills, mut decodes, mut unjudged, mut shed_block) =
        (None::<Vec<u32>>, None, None, None);
    if call.spent.get() == 0 {
        let demands = demands_alone(request);
        let whole = request.demands == demands
            && lists.prefill_places.is_none()
            && lists.decode_places.is_none();
        let over = call.shed_over.get();
        let first = FirstShed::read(shed, whole, call.named == super::Named::Prefill, over)?;
        let mut meets = [Vec::new(), Vec::new()];
        let among = if request.admits.is_some() {
            meeting(engine, demands, lists, &mut meets)?
        } else {
            [lists.prefill_places, lists.decode_places]
        };
        let asked = hold_to_rule(request, Some(lists.prefill), among[0], &mut prefills);
        let taken = prefills.as_deref().unwrap_or_default();
        first.prefills(asked, || ruled(lists, taken).next().is_some())?;
        if let Err(none) = hold_to_rule(request, Some(lists.decode), among[1], &mut decodes) {
            unjudged = Some(first.no_decode(none, |over| stands(lists, taken, over))?);
            decodes = Some(Vec::new());
        }
        shed_block = first.block;
    }
    if let (Some(shed), None) = (shed, &prefills) {
        super::super::refusal::restore_overload_block(shed_block);
        return Err(shed);
    }
    let lent = match (request.lists, &prefills, &decodes) {
        (WorkerLists::Pair(pair), Some(prefills), Some(decodes)) => {
            WorkerLists::Pair(held(pair, prefills, decodes))
        }
        (WorkerLists::Encode(three), Some(prefills), Some(decodes)) => {
            WorkerLists::Encode(EncodeLists {
                pair: held(three.pair, prefills, decodes),
                ..three
            })
        }
        _ => *lent,
    };
    let kept = kept_of(lost, lists).filter(|_| unjudged.is_none());
    let _lent = Lent::turn(kept, &call.missed);
    // The next ask's answer is returned as it is made: a placement is not moved once more.
    let Some(told) = unjudged else {
        return call.again(|call| next(&lent, call));
    };
    let error = call.again(|call| next(&lent, call)).err();
    Err(answer_of_decision_more(error, told, call.shed_over.get()))
}

/// Captures the first ask's `shed_over` ahead of the rule and retry asks on this call.
struct FirstShed {
    over: Option<(Unplaced, ShedOver)>,
    block: Option<super::super::refusal::RefusalBlock>,
    no_endpoint: Option<Unplaced>,
    whole: bool,
    names_prefill: bool,
}

impl FirstShed {
    #[inline(always)]
    fn read(
        shed: Option<Unplaced>,
        whole: bool,
        names_prefill: bool,
        shed_over: Option<ShedOver>,
    ) -> Result<Self, Unplaced> {
        let saturated = |shed: &Unplaced| reason_of(shed) == Some(ShedReason::Saturated);
        let over = shed.filter(saturated);
        let over = over.and_then(|shed| Some((shed, shed_over?)));
        if let Some((shed, ShedOver::Encoders)) = over {
            return Err(shed);
        }
        let block = shed
            .as_ref()
            .filter(|s| saturated(s))
            .and_then(|_| super::super::refusal::take_overload_block());
        let no_endpoint = shed.filter(|shed| reason_of(shed) == Some(ShedReason::NoEndpoints));
        Ok(Self {
            over: over.filter(|_| whole),
            block,
            no_endpoint: no_endpoint.map(|shed| sided(shed, None)),
            whole,
            names_prefill,
        })
    }

    fn emptied(&self, none: Unplaced, side: PairSide) -> Unplaced {
        let side = self.names_prefill.then_some(side);
        sided(self.no_endpoint.unwrap_or(none), side)
    }

    fn prefills(
        &self,
        asked: Result<(), Unplaced>,
        pairs: impl FnOnce() -> bool,
    ) -> Result<(), Unplaced> {
        if let Some((shed, ShedOver::Prefills)) = self.over {
            if asked.is_err() || !pairs() {
                super::super::refusal::restore_overload_block(self.block.clone());
                return Err(shed);
            }
        }
        asked.map_err(|none| self.emptied(none, PairSide::Prefill))
    }

    fn no_decode(
        &self,
        none: Unplaced,
        standing: impl FnOnce(ShedOver) -> Option<PairSide>,
    ) -> Result<Unplaced, Unplaced> {
        if let Some((shed, over)) = self.over {
            if let Some(side) = standing(over) {
                super::super::refusal::restore_overload_block(self.block.clone());
                return Err(sided(shed, Some(side)));
            }
        }
        let told = self.emptied(none, PairSide::Decode);
        if self.whole {
            Ok(told)
        } else {
            Err(told)
        }
    }
}

fn answer_of_decision_more(
    judged: Option<Unplaced>,
    told: Unplaced,
    shed_over: Option<ShedOver>,
) -> Unplaced {
    match judged {
        Some(refused @ Unplaced::Refused(_)) => refused,
        Some(judged)
            if reason_of(&judged) == Some(ShedReason::Saturated)
                && shed_over != Some(ShedOver::Encoders) =>
        {
            judged
        }
        Some(_) | None => {
            let _ = super::super::refusal::take_overload_block();
            told
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/in_process/place/pair/tests.rs"]
mod tests;
