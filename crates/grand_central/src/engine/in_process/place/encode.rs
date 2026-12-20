//! An encode request placed: one decision over its caller's three lists picks each item's one
//! encoder and the pair ([`Loaded::decide_encode_into`]), and the walk takes the first target both
//! of whose workers can be sent to, as a pair's ([`sides`]). The targets share one prefill, to
//! which each item's encoder hands.
//!
//! - Each encoder is read once ([`ready`]), in the walk or in the decision. The decision asks its
//!   maker of each encoder it placed before it writes where the prompt went
//!   ([`RequestMaker::sends_to_encoder`]) and records no pair behind one that cannot be sent to;
//!   the walk takes the answer given there.
//! - Where an encoder or every target cannot be sent to, no target is taken: the decision is given
//!   up by name, the encoder and each side that cannot be sent to join the workers the call's next
//!   decision leaves out, and the call decides again, three decisions at most ([`asks`]).
//! - A rule the request states is asked of the pair's two lists, of no encoder, and no item is
//!   held to its places. It is asked once behind a first decision that takes no target or whose
//!   shed or wait goes to the rule ([`pair::goes_to_the_rule`]), later decisions then held to the
//!   workers it takes on each list ([`pair::again`]). Where a profile that may decide a side of the
//!   pair holds it, it is asked ahead of the first decision too, every decision then held to the
//!   workers it takes on a list it refuses a worker of ([`held_first`]). A shed made for the
//!   encoders stands.
//! - Three lists with no item stated are placed as their pair ([`super::pair`]).
//! - Under a document that names a target source, a request that names its worker has its pair
//!   held to that worker on each side that reads the number ([`super::target::encode`]). A pair
//!   held on both sides is asked again behind an encoder alone, held as it was, with no rule asked.
//!
//! [`RequestMaker::sends_to_encoder`]: crate::engine::decision_engine::RequestMaker::sends_to_encoder

use std::{
    cell::{Cell, OnceCell, RefCell},
    mem,
    sync::Arc,
    time::Instant,
};

use super::{
    pair::{self, decode_label_under, sides, under_canary},
    raise, ready, states_key_read, walk_naming_side, Call, Made, PlaceRequest, Unplaced,
};
use crate::{
    engine::{
        decision_engine::DecisionRefused,
        framework::{EncodeItems, EncodePlaced, Lent, PAIR_CANARIES},
        in_process::{made::Answered, Loaded},
        prefills_full, EncodeLists, PairLists, WorkerLists,
    },
    tracking::{Encoders, Placement},
};

thread_local! {
    /// Where a thread's encode decisions put each item's encoder. Kept, so that beside its
    /// lease's guard a placement allocates for the encoders it names alone.
    pub(super) static PLACED: RefCell<EncodePlaced> = RefCell::new(EncodePlaced::new());

    /// The room for an ask's answers ([`Answered`]): a decision's first answer takes it
    /// ([`room`]) and the ask puts it back ([`Kept`]), so an answer that fits it allocates none.
    static ANSWERS: Cell<Vec<(u32, bool)>> = const { Cell::new(Vec::new()) };
}

/// The thread's room with no answer in it, for the first answer of one
/// ask's decision ([`ANSWERS`]). An ask made while its thread ends finds
/// the room gone and takes a list of its own.
pub(super) fn room() -> Vec<(u32, bool)> {
    let mut room = ANSWERS.try_with(Cell::take).unwrap_or_default();
    room.clear();
    room
}

/// What one ask's decision was answered on its encoders. Let go on any
/// road of the ask, it puts a list that holds room back for the thread's
/// next decision. A decision that was answered on no encoder holds none.
struct Kept(Answered);

impl Drop for Kept {
    fn drop(&mut self) {
        if self.0 .0.capacity() != 0 {
            let room = mem::take(&mut self.0 .0);
            let _ = ANSWERS.try_with(|kept| kept.set(room));
        }
    }
}

/// One ask of `call` for an encode request over its caller's three `lists` with its `items`: one
/// decision lent `lent` that leaves out the workers the call missed so far ([`Call::missed`]),
/// each item's encoder, and the first target both of whose workers can be sent to. `lent` is the
/// request's own lists, or those with each side's places of the pair beside it ([`pair::again`]);
/// the walk reads `lists`, as a place names the same worker in both. The placement names the
/// routing value, the decode side's profile label (the canary's for a pair its binding's canary
/// took, [`decode_label_under`]) and each item's encoder. `None` where an item's encoder cannot be
/// sent to, or no target holds: the decision is given up by name, and each worker that could not
/// be sent to (encoder, prefill, decode) joins the missed workers by its own id. `RULE` and
/// `TURNLESS` are as for a pair ([`pair::ask`], [`asks_turnless`]); with no `RULE` each side of a
/// target is read by its state alone ([`sides`]).
///
/// # Errors
///
/// - The budget's shed ([`Call::left`]), as for a pair ([`pair::ask`]): under `budget`, on no
///   side, with no decision made; behind an ask given up for an encoder alone too (one call).
/// - The decision's shed, its queue or its refusal; [`Unplaced::PrefillsFull`] as for a pair.
/// - Behind a call's first ask that answers [`Unplaced::PrefillsFull`], a rule the request
///   states is asked before the call waits, where it names no worker ([`pair::goes_to_the_rule`]).
pub(super) fn ask<'a, const RULE: bool, const TURNLESS: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
) -> Result<Option<Placement<'a>>, Unplaced> {
    PLACED.with(|placed| match placed.try_borrow_mut() {
        Ok(mut placed) => {
            asked::<RULE, TURNLESS>(engine, request, lists, items, lent, call, &mut placed)
        }
        // A stage placed a request from inside a decision of this thread:
        // that request's encoders take a list of their own.
        Err(_) => asked::<RULE, TURNLESS>(
            engine,
            request,
            lists,
            items,
            lent,
            call,
            &mut EncodePlaced::new(),
        ),
    })
}

/// [`ask`], with `placed` to take each item's encoder.
fn asked<'a, const RULE: bool, const TURNLESS: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
    placed: &mut EncodePlaced,
) -> Result<Option<Placement<'a>>, Unplaced> {
    // One budget a call, as a pair's ask counts it ([`pair::ask`]): an
    // ask behind one given up for an encoder alone is an ask of the same
    // call, and is given what that call has left.
    let mut made = Made {
        lists: lent,
        // The number of a request named on its decode side alone, which
        // each decision of the call counts behind the prefill it picks.
        named_decode: call.named_decode,
        budget_micros: call.left(request)?,
        ..Made::asked(engine, request, call)
    };
    let dated = Cell::new(None);
    let clock = || {
        let now = Instant::now();
        dated.set(Some(now));
        now
    };
    // The word stands for this one decision, which takes it back with the
    // thread's buffers, as a pair's does ([`pair::ask`]): the walk behind
    // it runs under none.
    let _word = TURNLESS.then(|| pair::turnless_for(engine, request));
    // The answer's room is this ask's own, as a pair's is ([`pair::ask`]): the decision writes it
    // there and the walk reads it there. Handed back as a value, it was copied whole at each of
    // its three moves to this ask: 27 to 29 instructions more a request, counted with Callgrind.
    let mut whole = None;
    let decided = engine.decide_encode_into(&made, items, placed, clock, Some(&made), &mut whole);
    // What the decision was answered on the encoders it asked of. Taken
    // here, so that every road of this ask puts back the room that its
    // first answer took ([`Kept`]).
    let answered = Kept(made.encoders.take());
    // The route's rule panicked inside the decision, at the question of
    // where the prompt goes: the panic is the caller's, as a pair's is.
    if let Some(panic) = made.panicked.take() {
        // An encode decision is whole: no place answers it.
        let alone = decided.map(|()| (None, dated.get()));
        raise(engine.object, panic, whole, alone);
    }
    // The word on the request's key is stated where the walk makes the placement's guard,
    // off the maker's own cell ([`states_key_read`]), borrowed here ahead of the call's list
    // of misses, which the maker borrows.
    let from = &made.key_from;
    let states = |guard: &mut _| states_key_read(engine, request, guard, from);
    decided.map_err(Unplaced::Refused)?;
    // A decision that was made wrote its answer.
    let Some((decided, later)) = &whole else {
        return Err(Unplaced::Refused(DecisionRefused::Faulted));
    };
    let (key, kept) = (made.key(), [made.sent.get(), made.decodes.get()]);
    // One test under a spec no pair binding of which names a canary. Under
    // any other the decision says whether the canary took its pair.
    let named = engine.document.spec.engine().seat_flags() & PAIR_CANARIES != 0;
    let canary = named && under_canary(Some(decided));
    if prefills_full(&decided.decision) {
        return Err(Unplaced::PrefillsFull);
    }
    let now = dated.get().unwrap_or_else(Instant::now);
    // Each item's encoder, and the id of each one that cannot be sent to.
    // A decision that placed nothing names none. An encoder the decision
    // asked of is taken by the answer it was given there, and read no more.
    let encoders = || {
        let mut workers = Vec::with_capacity(placed.encoders().len());
        let mut down = Vec::new();
        for encoder in placed.encoders() {
            let worker = lists.encoders.workers.get(encoder.position as usize);
            let held = answered.0.answer(encoder.position);
            match worker.filter(|worker| held.unwrap_or_else(|| ready(worker.as_ref()))) {
                Some(worker) => workers.push(Arc::clone(worker)),
                None => down.push(encoder.id),
            }
        }
        (workers, down)
    };
    // The other encoders are read once, at the walk's first target, so under its catch: a leased
    // decision is given up as a panic passes. Behind one that cannot be sent to, no target is
    // taken: the walk notes each target's sides that cannot be sent to, and gives the decision up.
    let read = OnceCell::new();
    // Whether a target's two sides could be sent to and an encoder could
    // not: the call's word of an ask given up for an encoder alone.
    let past_encoder = Cell::new(false);
    // An encode request's pick is always leased: no send is owed apart.
    let (missed, no_send) = (&mut call.missed, |_| Encoders::default());
    // The call names no side for a request with items: the walk's word of one is dropped.
    let mut taken = walk_naming_side(
        engine,
        decided,
        *later,
        now,
        missed,
        Some(&mut None),
        no_send,
        states,
        |target| {
            let (_, down) = read.get_or_init(&encoders);
            let sides = sides::<RULE>(request, &lists.pair, target, &kept)?;
            if down.is_empty() {
                Ok(sides)
            } else {
                past_encoder.set(true);
                Err([None; 2])
            }
        },
    );
    call.past_encoder = past_encoder.get();
    let Ok(walked) = &mut taken else {
        return taken;
    };
    let (workers, down) = read.into_inner().unwrap_or_default();
    for id in down {
        if !call.missed.contains(&id) {
            call.missed.push(id);
        }
    }
    // The placement is finished where the walk wrote it: every hand of a
    // placement is a copy.
    if let Some(placement) = walked {
        request.note_lifted(decided.decision.trace().lifted);
        placement.routing_key = key;
        // The lookups by the request state the decode side's word on the
        // key too, off the same cell, as a pair's do ([`pair::ask`]).
        let label = decode_label_under(engine, request, call, canary, from, placement);
        placement.decode_profile = Some(label);
        // A decision that placed no item names no encoder, and allocates
        // nothing for one.
        if !workers.is_empty() {
            placement.encoders = Encoders::named(workers, placed.one());
        }
        // Under a spec a binding of which matches by a request's estimated uncached tokens,
        // the call's one count goes with the pair's lease, as a pair's does ([`pair::ask`]):
        // the decode decided again states it.
        if engine.document.spec.engine().matches_by_estimate() {
            placement.keep_held_blocks(call.held_taken());
        }
    }
    taken
}

/// The asks of one call for an encode request over `lists` ([`asks`]),
/// behind one test of whether the request states a route's rule
/// ([`PlaceRequest::admits`]), as a pair's stand ([`pair::place`]). The
/// first ask of a request that states none is lent the request's own
/// lists, by the instance that asks no rule. One that states a rule opens
/// its call out of line ([`held_first`]), under a document one of whose
/// profiles holds a pair
/// ([`Engine::some_hold_a_pair`](crate::engine::framework::Engine::some_hold_a_pair)).
/// Under any other no call is held ahead, and the request is asked at
/// once by the instance that asks its rule.
///
/// # Errors
///
/// What an ask answers, and [`Unplaced::NoWorkers`] where the call's last
/// ask takes no placement. A rule that takes no worker of one of the
/// pair's two lists sheds the request with no endpoint, under `admits`
/// ([`super::hold_to_rule`]), leaves it its first decision's shed, or
/// sheds it by one decision more over the rule's prefills
/// ([`pair::again`]).
pub(super) fn place<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if request.admits.is_some() {
        // Under a document none of whose profiles holds a pair no call is
        // held ahead: one read of the build's mark, and the asks at once.
        if engine.document.spec.engine().some_hold_a_pair() {
            // A request that lends a cell with its rule has an instance of
            // its own: one that lends none runs the lines it ran.
            if request.admits_kept.is_some() {
                return held_first::<true>(engine, request, lists, items, call);
            }
            return held_first::<false>(engine, request, lists, items, call);
        }
        return asks::<true, false>(engine, request, lists, items, &request.lists, call);
    }
    asks::<false, false>(engine, request, lists, items, &request.lists, call)
}

/// [`asks`] for a request that states a route's rule, behind its pair's hold of a profile that
/// holds a pair ([`pair::Ahead`]; its time is the request's), or under `LENT`, where
/// [`pair::kept_held`] answers, the places and word of the cell it lends with its rule (filled by
/// a request that asked the rule there, on its own time). A rule taking a worker of each of the
/// pair's lists marks the call held to them: an ask's shed or wait answers it ([`pair::again`]).
// Out of line: a request with no rule runs none of it.
#[inline(never)]
fn held_first<'a, const LENT: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if LENT {
        if let Some(kept) = pair::kept_held(engine, request, &lists.pair, call) {
            if kept.takes_of_both {
                call.named = super::Named::ByRule;
            }
            return held_asks(engine, request, lists, items, kept.held, kept.nobody, call);
        }
    }
    // As a pair's own hold: laid into the instance of a request that lends
    // no cell, out of line for one that lends one.
    let ahead = if LENT {
        pair::Ahead::apart(engine, request, &lists.pair, call)?
    } else {
        pair::Ahead::of(engine, request, &lists.pair, call)?
    };
    if ahead.takes_of_both {
        call.named = super::Named::ByRule;
    }
    held_asks(
        engine,
        request,
        lists,
        items,
        ahead.held(&lists.pair),
        ahead.nobody,
        call,
    )
}

/// The asks of a held call ([`held_first`]), each lent the three lists with the places its hold
/// kept beside the pair's two and the encoders' list as it stands, so an encode pass, where one is
/// laid (as for any request, `EncodeItems::lays_a_pass`), is laid within the rule's places; over
/// `lists` where it kept none. Where that is because nobody the rule takes can be paired
/// (`nobody`), the call's first decision takes no turn of a list of the pair ([`asks_turnless`]).
#[inline(always)]
fn held_asks<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    pair: Option<PairLists<'_>>,
    nobody: bool,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    let Some(pair) = pair else {
        if nobody {
            return asks_turnless(engine, request, lists, items, call);
        }
        return asks::<true, false>(engine, request, lists, items, &request.lists, call);
    };
    let held = EncodeLists { pair, ..*lists };
    let lent = WorkerLists::Encode(held);
    asks::<true, false>(engine, request, &held, items, &lent, call)
}

/// The asks of one call for an encode request nobody can take (out of line: a request somebody
/// can take runs none of it), as for its pair ([`pair::asks_turnless`]): the first decision is
/// lent every place of the pair's two lists stated and the encoders' list as it stands, and its
/// picks take no turn of a list of the pair ([`ask`], `TURNLESS`); an item's encoder is picked as
/// ever. A decision behind the first is held to the rule's places and says no word ([`asks`]).
#[inline(never)]
fn asks_turnless<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    let every = pair::EveryPlace::of(&lists.pair);
    let stated = EncodeLists {
        pair: every.stated(&lists.pair),
        ..*lists
    };
    let lent = WorkerLists::Encode(stated);
    asks::<true, true>(engine, request, lists, items, &lent, call)
}

/// The asks of one call for an encode request that names its worker where
/// no prefill is counted for its pair: the pair leaves its hold, as a
/// pair's own does ([`pair::unnamed`]). By the same test, the first
/// decision of a request whose rule alone left that count nobody
/// (`ruled_out`) takes no turn of a list of its pair
/// ([`pair::nobody_named`], [`asks_turnless`]).
pub(super) fn unnamed<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    ruled_out: &dyn Fn() -> bool,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if pair::nobody_named(engine, request, &lists.pair, ruled_out) {
        return asks_turnless(engine, request, lists, items, call);
    }
    asks::<true, false>(engine, request, lists, items, &request.lists, call)
}

/// An ask ([`ask`]) and the asks of the call behind it: where one takes no placement the next
/// answers in its place, three a call at most ([`Call::again`]). Behind the first, the pair's
/// routine ([`pair::again`]) asks a rule the request states of the pair's two lists and lends the
/// later asks the three lists with each side's places beside it, whatever kept the ask from a
/// placement, a side of the pair or an encoder; a shed or wait goes there by the pair's own test
/// ([`pair::goes_to_the_rule`]). A shed made for the encoders stands, and no rule is asked behind
/// it: a saturated one by the decision's word of the list it shed over
/// ([`ShedOver`](crate::engine::framework::ShedOver)), whatever profiles the request's sides are
/// decided under; one with no endpoint because it names no side. A pair held to the two workers
/// the request names ([`super::target::encode`]) is asked no second time for a shed or behind a
/// side that could not be sent to, but is asked again, lent the same, behind an ask given up for
/// an encoder alone ([`Call::past_encoder`]). `RULE` is each ask's and `TURNLESS` the first's.
pub(super) fn asks<'a, const RULE: bool, const TURNLESS: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    let shed = match ask::<RULE, TURNLESS>(engine, request, lists, items, lent, call) {
        Ok(Some(placement)) => return Ok(placement),
        Ok(None) => None,
        Err(shed) if pair::goes_to_the_rule(request, &lists.pair, call, &shed) => Some(shed),
        Err(unplaced) => return Err(unplaced),
    };
    // An ask behind the first says no word: it is held to the rule's
    // places, or to the two workers the request names.
    let next = |lent: &WorkerLists<'_>, call: &mut Call| {
        asks::<RULE, false>(engine, request, lists, items, lent, call)
    };
    // An item's encoder is no part of a pair a request names on both sides: behind an ask given
    // up for one alone the call asks again, held as it was. It says no word at any ask: a request
    // that says one names no worker, or left its hold ahead of its first ask.
    if call.named == super::Named::Both && shed.is_none() && call.past_encoder {
        return call.again(|call| next(lent, call));
    }
    if TURNLESS {
        Lent::leave(None);
    }
    pair::again(engine, request, &lists.pair, lent, call, shed, &next)
}

/// The `items` a request states, as its call lends them: with the ring
/// the request states ([`PlaceRequest::ring`]), whatever their caller
/// wrote into them ([`EncodeItems::ring`]). A caller of the placing call
/// states its ring once. The encode profile's word alone says whether
/// that ring is asked for an item, so a request whose own profile reads
/// no ring lends its items one.
pub(super) fn ringed<'r>(request: &PlaceRequest<'r>, items: EncodeItems<'r>) -> EncodeItems<'r> {
    EncodeItems {
        ring: request.ring,
        ..items
    }
}

/// A request that hands an encode request's three lists: placed with the
/// items it carries ([`place`]), and as its pair where it states none.
/// Out of line: a request with other lists runs none of it. Its items are
/// lent the ring the request states ([`ringed`]).
///
/// # Errors
///
/// What the call for its items or for its pair answers.
#[inline(never)]
pub(super) fn three<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
) -> Result<Placement<'a>, Unplaced> {
    three_in(engine, request, lists, &mut Call::default())
}

/// [`three`] in `call`, for a caller that holds the request's call: the
/// placing of a request that names its profile states there the count its
/// name's lookup took ([`super::overriding`]). Laid into both of its
/// callers.
#[inline(always)]
pub(super) fn three_in<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    match request.encode {
        Some(items) => {
            let items = ringed(request, items);
            place(engine, request, lists, items, call)
        }
        // No item stated: placed as their pair, whose road asks its two lists alone. Under a
        // document a load limit of which reads the encoders' pool, their list is asked its word
        // first.
        None if engine.document.load_limits_encoders => {
            asked_then_paired(engine, request, lists, call)
        }
        None => pair::place(engine, request, &lists.pair, call),
    }
}

/// Three lists with no item under a document a load limit of which reads the encoders' pool: where
/// the pair's prefills' list says the load limits of the request's model may read that pool, the
/// encoders' list is asked its word ([`super::super::admitted::encoders_asked`]), then the lists
/// are placed as their pair. Out of line: inline, Callgrind counted 8 instructions more in
/// [`three`] a request with an item under a document that turns no admission on.
#[inline(never)]
fn asked_then_paired<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if engine.members_of(lists.pair.prefill).may_gate_encoders() {
        let encoders = engine.members_of(lists.encoders);
        super::super::admitted::encoders_asked(engine, encoders, request.model);
    }
    pair::place(engine, request, &lists.pair, call)
}
