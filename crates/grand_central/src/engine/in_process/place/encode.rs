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
        in_process::{made::Answered, pair::pair_turns, Loaded},
        prefills_full, EncodeLists, PairLists, WorkerLists,
    },
    tracking::{Encoders, Placement},
};

thread_local! {
    pub(super) static PLACED: RefCell<EncodePlaced> = RefCell::new(EncodePlaced::new());

    static ANSWERS: Cell<Vec<(u32, bool)>> = const { Cell::new(Vec::new()) };
}

pub(super) fn room() -> Vec<(u32, bool)> {
    let mut room = ANSWERS.try_with(Cell::take).unwrap_or_default();
    room.clear();
    room
}

/// What one ask's decision was answered on its encoders. Let go on any road of the ask, it puts a
/// list that holds room back for the thread's next decision.
struct Kept(Answered);

impl Drop for Kept {
    fn drop(&mut self) {
        if self.0 .0.capacity() != 0 {
            let room = mem::take(&mut self.0 .0);
            let _ = ANSWERS.try_with(|kept| kept.set(room));
        }
    }
}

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
        // A stage placed this request from inside a decision of this thread: its encoders take a
        // list of their own.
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

fn asked<'a, const RULE: bool, const TURNLESS: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
    placed: &mut EncodePlaced,
) -> Result<Option<Placement<'a>>, Unplaced> {
    // One budget a call: an ask behind one given up for an encoder alone gets what is left.
    let mut made = Made {
        lists: lent,
        named_decode: call.named_decode,
        budget_micros: call.left(request)?,
        turnless: pair::turnless_for::<TURNLESS>(engine, request),
        ..Made::asked(engine, request, call)
    };
    let dated = Cell::new(None);
    let clock = || {
        let now = Instant::now();
        dated.set(Some(now));
        now
    };
    let mut whole = None;
    let decided = engine.decide_encode_into(&made, items, placed, clock, Some(&made), &mut whole);
    let answered = Kept(made.encoders.take());
    // A panic of the route's rule at the question of where the prompt goes is the caller's.
    if let Some(panic) = made.panicked.take() {
        let alone = decided.map(|()| (None, dated.get()));
        raise(engine.object, panic, whole, alone);
    }
    let from = &made.key_from;
    let states = |guard: &mut _| states_key_read(engine, request, guard, from);
    decided.map_err(Unplaced::Refused)?;
    let Some((decided, later)) = &whole else {
        return Err(Unplaced::Refused(DecisionRefused::Faulted));
    };
    let (key, kept) = (made.key(), [made.sent.get(), made.decodes.get()]);
    let named = engine.document.spec.engine().seat_flags() & PAIR_CANARIES != 0;
    let canary = named && under_canary(Some(decided));
    if prefills_full(&decided.decision) {
        return Err(Unplaced::PrefillsFull);
    }
    let now = dated.get().unwrap_or_else(Instant::now);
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
    // decision is given up as a panic passes.
    let read = OnceCell::new();
    let past_encoder = Cell::new(false);
    // An encode request's pick is always leased: no send is owed apart.
    let (missed, no_send) = (&mut call.missed, |_| Encoders::default());
    let mut taken = walk_naming_side(
        engine,
        decided,
        *later,
        now,
        missed,
        Some((&mut None, RULE.then(pair_turns).flatten())),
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
    if let Some(placement) = walked {
        request.note_lifted(decided.decision.trace().lifted);
        placement.routing_key = key;
        let label = decode_label_under(engine, request, call, canary, from, placement);
        placement.decode_profile = Some(label);
        if !workers.is_empty() {
            placement.encoders.set_workers(workers, placed.one());
        }
        if engine.document.spec.engine().matches_by_estimate() {
            placement.keep_held_tokens(call.held_tokens_taken());
        }
    }
    taken
}

pub(super) fn place<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    items: EncodeItems<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if request.admits.is_some() {
        if engine.document.spec.engine().some_hold_a_pair() {
            if request.admits_kept.is_some() {
                return held_first::<true>(engine, request, lists, items, call);
            }
            return held_first::<false>(engine, request, lists, items, call);
        }
        return asks::<true, false>(engine, request, lists, items, &request.lists, call);
    }
    asks::<false, false>(engine, request, lists, items, &request.lists, call)
}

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
    let next = |lent: &WorkerLists<'_>, call: &mut Call| {
        asks::<RULE, false>(engine, request, lists, items, lent, call)
    };
    if call.named == super::Named::Both && shed.is_none() && call.past_encoder {
        let _ = Lent::left();
        return call.again(|call| next(lent, call));
    }
    pair::again(engine, request, &lists.pair, lent, call, shed, &next)
}

pub(super) fn ringed<'r>(request: &PlaceRequest<'r>, items: EncodeItems<'r>) -> EncodeItems<'r> {
    EncodeItems {
        ring: request.ring,
        ..items
    }
}

#[inline(never)]
pub(super) fn three<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
) -> Result<Placement<'a>, Unplaced> {
    three_in(engine, request, lists, &mut Call::default())
}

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
        None if engine.document.load_limits_encoders => {
            asked_then_paired(engine, request, lists, call)
        }
        None => pair::place(engine, request, &lists.pair, call),
    }
}

#[inline(never)]
fn asked_then_paired<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    engine
        .caught(|| {
            let prefill = engine.members_of(lists.pair.prefill);
            if prefill.may_gate_encoders() {
                let decode = engine.members_of(lists.pair.decode);
                let encoders = engine.members_of(lists.encoders);
                super::super::admitted::encoders_asked(
                    engine,
                    &[prefill, decode, encoders],
                    request.model,
                );
            }
            Ok(())
        })
        .map_err(Unplaced::Refused)?;
    pair::place(engine, request, &lists.pair, call)
}
