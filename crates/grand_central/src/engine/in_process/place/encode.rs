//! An encode request placed: a decision over its caller's three lists, each
//! item's encoder, and the first of its pair's targets both of whose
//! workers can be sent to. Where an encoder or every target cannot be sent
//! to, the call decides again ([`place`]), three decisions at most. Behind
//! the first of them, and behind a first decision that sheds the request
//! as saturated over a list of its pair, a rule the request states is
//! asked of the pair's two lists once, and the call's later decisions are
//! held to the workers it takes on each, as a pair's are and by the
//! pair's own routine ([`pair::again`]). The rule is asked behind a shed
//! with no endpoint for a side of its pair too, where the request states
//! no hard demand and a prefill of the lists pairs with a decode. The
//! rule is asked of no encoder there either, and no item is
//! held to places of the rule's. So a shed made for the encoders stands,
//! and no rule is asked behind it.
//! One as saturated is told by the decision's word of the list it shed
//! over, which the routine reads. One with no endpoint names no side of
//! the pair, and such a shed goes to no rule
//! ([`pair::goes_to_the_rule`]).
//!
//! Where a picker that may decide a side of its pair takes turns, the
//! rule is asked of the pair's two lists ahead of the first decision, as
//! a pair's is ([`pair::Ahead`]), with an item or with none. Every
//! decision of the call is then held to the workers the rule takes on a
//! list it refuses a worker of ([`held_first`]), and the pass is laid
//! within them.
//!
//! The engine's entry for an encode request decides the pair and each
//! item's encoder in one call ([`Loaded::decide_encode_into`]). The
//! targets of its pick share one prefill, and an item's encoder hands to
//! that prefill. So the pair's targets are walked as a pair's are
//! ([`sides`]), and the encoders stand beside whichever is taken.
//!
//! An item has one encoder and no second. Each is read once, by the one
//! read a single request's worker gets ([`ready`]), inside the walk or
//! inside the decision: what
//! is read of a host's worker under a lease stands under the walk's catch.
//! The route's own rule is
//! asked of the pair's two workers and of no encoder. Where an encoder
//! cannot be sent to, no target is taken: the decision is given up by
//! name, and the encoder joins the workers the call's next decision leaves
//! out, with each side of the pair that cannot be sent to either.
//!
//! The decision reads an encoder where it writes where the prompt went: it
//! asks its maker of each encoder it placed ahead of that write
//! ([`RequestMaker::sends_to_encoder`]), and records no pair behind one
//! that cannot be sent to. The walk takes the answer given there.
//!
//! Three lists with no item stated are placed as their pair
//! ([`super::pair`]), and name no encoder.
//!
//! Under a document that names a target source, a request that names its
//! worker has its pair held to that worker on each side that reads the
//! number ([`super::target::encode`]): its asks are these, lent the three
//! lists with the pair held to the places its number reached. A pair held
//! on both sides is asked again behind an encoder alone, held as it was,
//! and no rule is asked of a list there.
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
    raise, ready, states_key_read, walk, Call, Made, PlaceRequest, Unplaced,
};
use crate::{
    engine::{
        decision_engine::DecisionRefused,
        framework::{EncodeItems, EncodePlaced, PAIR_CANARIES},
        in_process::{made::Answered, Loaded},
        prefills_full, EncodeLists, PairLists, WorkerLists,
    },
    tracking::{Encoders, Placement},
};

thread_local! {
    /// Where a thread's encode decisions put each item's encoder. Its room
    /// is kept: beside its lease's guard, a placement allocates for the
    /// encoders it names alone.
    pub(super) static PLACED: RefCell<EncodePlaced> = RefCell::new(EncodePlaced::new());

    /// The room of what an ask's decision is answered on its encoders
    /// ([`Answered`]). The first answer of a decision takes it ([`room`])
    /// and the ask puts it back ([`Kept`]): a decision that is answered
    /// allocates no list once the room has grown to the most encoders one
    /// decision of the thread asked of. A decision that is answered on no
    /// encoder takes no room.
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

/// One ask of `call` for an encode request over `lists`, the three lists
/// its caller handed, with the `items` it carries: one decision told to
/// leave out the workers the call missed so far ([`Call::missed`]), each
/// item's encoder, and the first of the pair's targets both of whose
/// workers can be sent to. The decision is lent `lent`: the request's own
/// lists, or those lists with each side's places of the pair beside it
/// ([`pair::again`]). The walk reads the caller's own lists: a place names
/// the same worker in both.
///
/// The placement names the request's routing value, the profile of its
/// decode side by its label, and each item's encoder. For a pair its
/// binding's canary took, the label is the canary's profile of the decode
/// side, as a pair's is ([`decode_label_under`]). Under a spec a binding
/// of which matches by a request's estimated uncached tokens, the
/// placement keeps the call's one count for its decode decided again, as
/// a pair's does.
///
/// `None` where an item's encoder cannot be sent to, or no target of the
/// pair holds. The decision is then given up by name, and each worker that
/// could not be sent to joins the call's missed workers by its own id: an
/// encoder's, a prefill's or a decode's. The pair's sides are read behind
/// an encoder that cannot be sent to as well, so one ask notes them all.
///
/// # Errors
///
/// The shed of a request none of whose budget is left when this ask is
/// due ([`Call::left`]), as for a pair ([`pair::ask`]): under `budget`, on
/// no side, with no decision made. It answers the call behind an ask
/// given up for an encoder alone too, which is an ask of the same call.
///
/// The decision's shed, its queue or its refusal. Where the prefill
/// side's filters leave its run nobody and a prefill with an open
/// partner stands but for the caller's admission limit, the answer is
/// [`Unplaced::PrefillsFull`], as for a pair. So it is where the pair's
/// default takes a prefill at that limit, under a profile that lists it
/// as a hard filter. Behind a call's first ask that answers so, a rule
/// the request states is asked before the call waits, where the request
/// names no worker ([`pair::goes_to_the_rule`]). The budget's shed
/// answers the ask behind that rule where none is left, as for a pair.
///
/// `RULE` says whether the request may state a rule, as a pair's ask is
/// told ([`pair::ask`]): the instance that asks none reads each side of a
/// target by its state alone ([`sides`]). `TURNLESS` says whether the
/// ask's picks take no turn of a list of its pair, as a pair's ask is
/// told too: the instance of the first ask of a call for a request nobody
/// can take ([`asks_turnless`]) says so for its one decision.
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
    // The answer's room is this ask's own, as a pair's is ([`pair::ask`]):
    // the decision writes it there, and the walk reads it there. Handed
    // back as a value, the answer was copied whole at each of its three
    // moves to this ask: 27 to 29 instructions more a request than a
    // decision that answered a value, counted with Callgrind.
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
    // The word on the request's key is stated where the walk makes the
    // placement's guard, off the maker's own cell ([`states_key_read`]).
    // The cell is borrowed here, ahead of the call's list of misses: the
    // maker borrows that list.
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
    // The other encoders are read once, at the walk's first target, so
    // under its catch: a leased decision is given up as a panic passes.
    // Behind an encoder that cannot be sent to no target is taken: the walk
    // reads each target's sides all the same, notes the ones that cannot be
    // sent to, and gives the decision up.
    let read = OnceCell::new();
    // Whether a target's two sides could be sent to and an encoder could
    // not: the call's word of an ask given up for an encoder alone.
    let past_encoder = Cell::new(false);
    // An encode request's pick is always leased: no send is owed apart.
    let (missed, no_send) = (&mut call.missed, |_| Encoders::default());
    let mut taken = walk(
        engine,
        decided,
        *later,
        now,
        missed,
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
        // Under a spec a binding of which matches by a request's estimated
        // uncached tokens, the call's one count goes with the pair's lease,
        // as a pair's does ([`pair::ask`]): the decode decided again states
        // it. A request under any other spec pays this one test of the
        // spec's byte.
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
/// pickers takes turns
/// ([`Engine::some_take_turns`](crate::engine::framework::Engine::some_take_turns)).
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
        // Under a document none of whose pickers takes turns no call is
        // held ahead: one read of the build's mark, and the asks at once.
        if engine.document.spec.engine().some_take_turns() {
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

/// The asks of one call for an encode request that states a route's
/// rule: [`asks`], behind the hold of a picker that takes turns, which is
/// its pair's ([`pair::Ahead`]). The rule is asked of the pair's two lists
/// and of no encoder, for a request the encode pass is laid for as for any
/// other (`EncodeItems::lays_a_pass`, the pass's own test). Where the hold
/// kept places of a list, every ask of the call is lent the three lists
/// with those places beside that list of the pair, and the encoders' list
/// as it stands: the pass is laid within the rule's places. Where the rule
/// takes a worker of each of the pair's lists, the call is marked held to
/// them, and an ask's shed or wait answers it, as a pair's does
/// ([`pair::again`]). Where the hold found that nobody the rule takes can
/// be paired ([`pair::Ahead::nobody`]), the call's first decision takes no
/// turn of a list of the pair ([`asks_turnless`]). The hold's time is the
/// request's, as a pair's is ([`pair::Ahead::of`]). Out of line: a request
/// with no rule runs none of it.
///
/// Under `LENT` the request lends a cell with its rule: it is held to the
/// places the cell keeps of the pair's two lists, and marked by the cell's
/// word of them ([`pair::kept_held`]). Where that word is that nobody the
/// rule takes can be paired, its first decision takes no turn of a list
/// of the pair, as with no cell. The request that fills the cell asks the
/// rule there, and that time is its own, as the hold's is. A request that
/// lends none has the other instance, which holds no line of the cell's.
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

/// The asks of a held call ([`held_first`]): over the three lists with
/// the places its hold kept beside the pair's two, or over `lists` as
/// they stand where it kept none. Where it kept none because nobody the
/// rule takes can be paired (`nobody`), the call's first decision takes
/// no turn of a list of the pair ([`asks_turnless`]). Laid into each of
/// its sites.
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

/// The asks of one call for an encode request nobody can take: a pair's
/// stand for its pair ([`pair::asks_turnless`]), with the items it
/// carries. The call's first decision is lent the three lists with every
/// place of the pair's two stated, and the encoders' list as it stands.
/// It is made by the instance that says its picks take no turn of a list
/// of the pair ([`ask`], `TURNLESS`). The word is the pair's sides' alone:
/// an item's encoder is picked as ever. A decision behind the first is
/// held to the rule's places and says no word ([`asks`]). Out of line: a
/// request somebody can take runs none of it.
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

/// An ask of a call for an encode request over `lists`, lent `lent`
/// ([`ask`]), and the asks of the call behind it: where an ask takes no
/// placement, the call's next ask answers in its place, three asks a call
/// at most ([`Call::again`]). Behind the call's first ask a rule the
/// request states is asked of the pair's two lists, and the later asks are
/// lent the three lists with each side's places of the pair beside it: the
/// pair's own routine does both ([`pair::again`]), whatever kept the ask
/// from a placement, a side of the pair or an encoder. An ask that sheds
/// the request or says the wait goes there too, by the pair's own test
/// ([`pair::goes_to_the_rule`]). A shed as saturated made over a list of
/// its pair judged the overload over the lists it was lent, which a rule
/// may narrow. One made over the encoders stands there, and no rule is
/// asked behind it. The routine tells the two by the decision's own word
/// of the list it shed over
/// ([`ShedOver`](crate::engine::framework::ShedOver)), whatever profiles
/// the request's sides are decided under. A first ask's shed with no
/// endpoint goes there under a rule where it names a side of the pair
/// and a prefill of the pair's lists pairs with a decode, for a request
/// that states no hard demand. One that states a hard demand keeps such
/// a shed, as it did before a pair's decision asked its one question.
/// One made for the encoders names no side.
///
/// The call of a request that names its worker asks so too, lent the
/// three lists with its pair held to the places its number reached
/// ([`super::target::encode`]). A pair held to the two workers the request
/// names is asked no second time for a shed, nor behind a side that could
/// not be sent to, as a pair's own call is not ([`pair::again`]). Behind
/// an ask given up for an encoder alone ([`Call::past_encoder`]) it is
/// asked again, lent what that ask was: an item's encoder is no part of
/// the name, and the next decision is told the one that could not be sent
/// to.
///
/// `RULE` is each ask's, and `TURNLESS` the first's ([`ask`]): a request
/// that may state a rule is asked by the instance that asks it, and one
/// nobody can take by the instance whose picks take no turn of a list of
/// its pair, at the first ask of its call ([`asks_turnless`]). The asks
/// behind it are held to the rule's places and say no word, as a pair's
/// do ([`pair::asks`]).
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
    // The pair a request names on both sides is the call's one pair, and
    // an item's encoder is no part of that name: behind an ask given up
    // for an encoder alone the call asks again, held as it was. Such a
    // call says no word at any ask: a request that says one names no
    // worker, or left its hold ahead of its first ask.
    if call.named == super::Named::Both && shed.is_none() && call.past_encoder {
        return call.again(|call| next(lent, call));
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
        // No item stated: the three lists are placed as their pair. Under
        // a document a load limit of which reads the encoders' pool, their list
        // is asked its word first: the pair's road asks its two lists
        // alone.
        None if engine.document.load_limits_encoders => {
            asked_then_paired(engine, request, lists, call)
        }
        None => pair::place(engine, request, &lists.pair, call),
    }
}

/// Three lists with no item under a document a load limit of which reads the
/// encoders' pool: the encoders' list is asked its word
/// ([`admitted::encoders_asked`](super::super::admitted::encoders_asked)),
/// and the lists are then placed as their pair. The list is asked where
/// the load limits of the request's own model may read that pool, as its
/// prefills' list says. Out of line: with the ask in its own body,
/// [`three`] paid 8 instructions more a request with an item under a
/// document that turns no admission on, counted with Callgrind. A
/// document with no such load limit now pays one test of its own word on the
/// road of three lists with no item, and nothing on the other.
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
