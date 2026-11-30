//! An encode request placed: a decision over its caller's three lists, each
//! item's encoder, and the first of its pair's targets both of whose
//! workers can be sent to. Where an encoder or every target cannot be sent
//! to, the call decides again ([`place`]), three decisions at most. Behind
//! the first of them, and behind a first decision that sheds the request
//! as saturated over a list of its pair, a rule the request states is
//! asked of the pair's two lists once, and the call's later decisions are
//! held to the workers it takes on each, as a pair's are and by the
//! pair's own routine ([`pair::again`]). A request the encode pass is not
//! laid for states no item and holds its decode to no images. Its rule is
//! asked behind a shed with no endpoint for a side of its pair too, where
//! it states no hard demand and a prefill of the lists pairs with a
//! decode. The rule is asked of no encoder there either, and no item is
//! held to places of the rule's. So a shed made for the encoders stands,
//! and no rule is asked behind it.
//! One as saturated is told by the decision's word of the list it shed
//! over, which the routine reads. One with no endpoint names no side of
//! the pair, and such a shed goes to no rule
//! ([`pair::goes_to_the_rule`]).
//!
//! The engine's entry for an encode request decides the pair and each
//! item's encoder in one call ([`Loaded::decide_encode_at`]). The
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
    sync::Arc,
    time::Instant,
};

use super::{
    pair::{self, decode_label, sides},
    raise, ready, walk, Call, Made, PlaceRequest, Unplaced,
};
use crate::{
    engine::{
        framework::{EncodeItems, EncodePlaced},
        in_process::Loaded,
        prefills_full, EncodeLists, WorkerLists,
    },
    tracking::{Encoders, Placement},
};

thread_local! {
    /// Where a thread's encode decisions put each item's encoder. Its room
    /// is kept: beside its lease's guard, a placement allocates for the
    /// encoders it names alone.
    pub(super) static PLACED: RefCell<EncodePlaced> = RefCell::new(EncodePlaced::new());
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
/// decode side by its label, and each item's encoder.
///
/// `None` where an item's encoder cannot be sent to, or no target of the
/// pair holds. The decision is then given up by name, and each worker that
/// could not be sent to joins the call's missed workers by its own id: an
/// encoder's, a prefill's or a decode's. The pair's sides are read behind
/// an encoder that cannot be sent to as well, so one ask notes them all.
///
/// # Errors
///
/// The decision's shed, its queue or its refusal. Where the prefill
/// side's filters leave its run nobody and a prefill with an open
/// partner stands but for the caller's admission limit, the answer is
/// [`Unplaced::PrefillsFull`], as for a pair. So it is where the pair's
/// default takes a prefill at that limit, under a profile that lists it
/// as a hard filter. Behind a call's first ask that answers so, a rule
/// the request states is asked before the call waits, where the request
/// names no worker and the encode pass is not laid for it
/// ([`pair::goes_to_the_rule`]).
pub(super) fn ask<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
) -> Result<Option<Placement<'a>>, Unplaced> {
    PLACED.with(|placed| match placed.try_borrow_mut() {
        Ok(mut placed) => asked(engine, request, lists, items, lent, call, &mut placed),
        // A stage placed a request from inside a decision of this thread:
        // that request's encoders take a list of their own.
        Err(_) => asked(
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
fn asked<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
    placed: &mut EncodePlaced,
) -> Result<Option<Placement<'a>>, Unplaced> {
    let mut made = Made {
        lists: lent,
        ..Made::asked(engine, request, call)
    };
    let dated = Cell::new(None);
    let clock = || {
        let now = Instant::now();
        dated.set(Some(now));
        now
    };
    let decided = engine.decide_encode_at(&made, items, placed, clock);
    // The route's rule panicked inside the decision, at the question of
    // where the prompt goes: the panic is the caller's, as a pair's is.
    if let Some(panic) = made.panicked.take() {
        // An encode decision is whole: no place answers it.
        raise(engine.object, panic, decided.ok(), Ok((None, dated.get())));
    }
    let (decided, later) = decided.map_err(Unplaced::Refused)?;
    let (key, kept) = (made.key(), [made.sent.get(), made.decodes.get()]);
    // What the decision was answered on the encoders it asked of.
    let answered = made.encoders.take();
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
            let held = answered.answer(encoder.position);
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
    let mut taken = walk(engine, decided, later, now, &mut call.missed, |target| {
        let (_, down) = read.get_or_init(&encoders);
        let sides = sides(request, &lists.pair, target, &kept)?;
        if down.is_empty() {
            Ok(sides)
        } else {
            past_encoder.set(true);
            Err([None; 2])
        }
    });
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
        placement.decode_profile = Some(decode_label(engine, request.model));
        // A decision that placed no item names no encoder, and allocates
        // nothing for one.
        if !workers.is_empty() {
            placement.encoders = Encoders::named(workers, placed.one());
        }
    }
    taken
}

/// The asks of one call for an encode request over `lists` ([`asks`]): the
/// first is lent the request's own lists.
///
/// # Errors
///
/// What an ask answers, and [`Unplaced::NoWorkers`] where the call's last
/// ask takes no placement. A rule that takes no worker of one of the
/// pair's two lists sheds the request with no endpoint, under `admits`
/// ([`super::hold_to_rule`]), leaves it its first decision's shed, or,
/// where no pass is laid for it, sheds it by one decision more over the
/// rule's prefills ([`pair::again`]).
pub(super) fn place<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    asks(engine, request, lists, items, &request.lists, call)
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
/// that states no hard demand and that the pass is not laid for: one
/// with no item whose decode is held to no images, which is its pair's
/// alone. One the pass is laid for keeps such a shed, as it did before a
/// pair's decision asked its one question, and so does one that states a
/// hard demand. One made for the encoders names no side.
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
pub(super) fn asks<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    let shed = match ask(engine, request, lists, items, lent, call) {
        Ok(Some(placement)) => return Ok(placement),
        Ok(None) => None,
        Err(shed) if pair::goes_to_the_rule(request, &lists.pair, call, &shed) => Some(shed),
        Err(unplaced) => return Err(unplaced),
    };
    let next =
        |lent: &WorkerLists<'_>, call: &mut Call| asks(engine, request, lists, items, lent, call);
    // The pair a request names on both sides is the call's one pair, and
    // an item's encoder is no part of that name: behind an ask given up
    // for an encoder alone the call asks again, held as it was.
    if call.named == super::Named::Both && shed.is_none() && call.past_encoder {
        return call.again(|call| next(lent, call));
    }
    pair::again(request, &lists.pair, lent, call, shed, &next)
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
    match request.encode {
        Some(items) => {
            let items = ringed(request, items);
            place(engine, request, lists, items, &mut Call::default())
        }
        // No item stated: the three lists are placed as their pair.
        None => pair::place(engine, request, &lists.pair, &mut Call::default()),
    }
}
