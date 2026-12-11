//! What is said of a lease on file, told to the stages that issued it.
//!
//! A dispatch, a completion or a release reaches the stages that stood
//! when the lease was issued, on the lease's record as the store found it:
//! the generation's own, or the ones a later generation kept of them
//! ([`issuing`]). The generation asked is the one in force at the word
//! ([`told`]). Whoever applies the report calls [`told`]: a decider, a
//! session, the gateways' sweep.

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    time::Instant,
};

use crate::{
    engine::{
        decision::{Decision, Pair, Target},
        decision_engine::HeldDecision,
        decision_slot::DecisionSlot,
        framework::{
            admission::{booked::Key, Admitted},
            release, Engine, Issuing, Stood,
        },
        in_process::sent_no_byte,
        lease_events::{self, Hearers},
        view::WorkerId,
    },
    store::{DecodeSide, LeaseState, MemoryStore, Sides, StoreSnapshot},
    tracking::lease::{Dispatch, Lease, LeaseId, Said, Side},
};

/// Tells the engine what was said of a lease: one function of the record
/// found on file and the report, whoever calls it. `true` where a stage's
/// call panicked and was held, for the first of a streak: its host may
/// write a line for that one.
///
/// **The generation a word is told by** is the one in force at the word:
/// the generation of the store's standing world. The caller loads `world`
/// for this word, or once for the words it tells in a row, so a
/// generation may start behind that load. One atomic load a word says
/// whether `world` still holds the generation in force on the store's
/// engine (`Loaded::still_in_force`). Where it does, the word is told by
/// `world`, and nothing is loaded. Where a generation started since, the
/// store's standing world is loaded for this word and the word is told
/// by it. Between the engine's turn of an apply and the publication of
/// that apply's world, the standing world still holds the generation
/// before: a word said there is told by it. No lease of the new
/// generation exists by then, for a decision reads its generation off a
/// published world.
///
/// The word reads the generation off a world and never off the engine's
/// own cell. A reader's hold of a world is never the last one: the store's
/// writer keeps a replaced world its reader still holds. So no telling
/// frees a replaced generation's stages on its own thread, however many
/// generations start while it runs. A hold of the engine's cell has no
/// such keeper.
///
/// The stages told are the ones of the lease's own generation, where that
/// generation is in force. Under a later generation they are what that
/// generation kept of the stages that stood at the issue ([`issuing`]): a
/// stage built since never saw the issue and hears nothing of it, but by
/// the part of it that hears on for what outlived a stage that stood, as
/// a plugin outlives its stage. A lease
/// of a generation above the one in force tells no stage: no stage of
/// this replica booked it. A dispatch also enters the counts of sends of
/// the generation in force, whichever generation issued the lease: a
/// send is the host's, whatever document decided it
/// ([`Engine::dispatched_sent`](crate::engine::Engine::dispatched_sent)).
/// A pair's decode entered them where its issue was told, under the
/// generation then in force
/// ([`Engine::decode_issued`](crate::engine::Engine::decode_issued)): its
/// dispatch enters none. That issue is its first with its prefill, a
/// decode call's, or the one a late dispatch tells again.
/// A count that does not know the rank
/// the report names enters it only where `listed` says the worker
/// stands at that rank. A served controller answers by its replica's
/// worker objects, the lists its decisions read, so a late report
/// enters no rank behind a removal. A rank a count knows takes the send
/// unasked: a removal forgets the worker's ranks, and a stale rank of a
/// listed worker may take a late send that no row reads.
/// A dispatch is told on the target its report names by index,
/// as the record holds the pick, and the lease told names that index:
/// the record was read before the door wrote it. A report that names no
/// target of the pick tells nothing. A pair's decode side that stood
/// chosen is told its issue first: no call issued it, and it goes out as
/// the first pick's, dated by the read of the dispatch's frame on the
/// store's clock. A lease its dispatch filed again, behind the end its
/// deadline gave it, is told each side's issue again first, by that date
/// ([`issued_again`]).
///
/// A lease's words are told by the rule a host that holds its decisions
/// tells them by ([`lease_events::single`], [`lease_events::pair`]), over
/// the lease as the file lends it ([`Sides::with_held_single`],
/// [`Sides::with_held_pair`]). A pair's lease is told by side: a dispatch
/// on the side its frame names, with that side's lease and on that side's
/// worker, and an end once a side the lease held live, the frame's side
/// or with none every side. A release that names no side over two live
/// sides is told as one word: the session table hears those two sides
/// ahead of any stage.
///
/// So the dispatch of a request its sessions rule keeps from the profile
/// is told to the session table alone, where the key's pin moves: a
/// single request's by its record's word ([`LeaseRecord::untold`]), and
/// each side's of a pair by that side's own, the decode side's being
/// [`DecodeSide::untold`]. No count of sends takes it, under whichever
/// generation is in force, and no stage hears it. Its end and its
/// release are told as any lease's.
///
/// Its caller is whoever applies the report, under the turn of the leases'
/// file: what it calls is bounded and takes no door of the leases. It
/// enters as the decider whose file the lease is on, on whichever thread
/// applies.
///
/// A stage's call that panics is held here, whoever applies: a decider
/// inside a decision, at the give-up of its own answer too, as it takes
/// up or leaves its work or behind the give-up of an answer its stream
/// refused, a session, the gateways' sweep, a host's own thread. The
/// lease's event stands on file as
/// applied and the fault is counted on the store
/// ([`MemoryStore::lifecycle_faults`]). It costs no request its decision
/// and ends no thread. No call of that telling behind the one that
/// panicked is made. Where one release ends two live sides of a pair and
/// the call was of the prefill's end, no stage hears the decode's.
///
/// [`LeaseRecord::untold`]: crate::store::LeaseRecord::untold
/// [`DecodeSide::untold`]: crate::store::DecodeSide::untold
pub(crate) fn told(
    store: &MemoryStore,
    world: &StoreSnapshot,
    found: &Sides,
    said: Said,
    by: Option<DecisionSlot>,
    listed: impl Fn(WorkerId, u16) -> bool,
) -> bool {
    // The lease's own decider acts while its event is told, whichever
    // thread applies the report.
    let _acting = by.map(DecisionSlot::enter);
    // By the generation in force at the word: the caller's world where
    // it holds that generation still, and the standing world otherwise.
    let word = || {
        if world.front().still_in_force() {
            tell(world, found, said, &listed);
        } else {
            store.with_snapshot(|standing| tell(standing, found, said, &listed));
        }
    };
    let told = catch_unwind(AssertUnwindSafe(word));
    let Err(payload) = told else {
        store.call_returned();
        return false;
    };
    // A payload's own drop can panic: the engine's helper frees it under a
    // catch of its own.
    release(payload);
    store.call_faulted()
}

/// The engine that hears a lease's words under `world`, read off the
/// world's own hold of its generation (`Loaded::hearing`). For a lease of
/// the world's own generation it is that generation's engine. For a lease
/// of an earlier one it is what the world's generation kept of the stages
/// that stood when the lease was issued, over the session table, which is
/// the store's engine's for every generation: the lease's claim was made
/// in it. A stage the generation built new heard no issue of the lease
/// and hears nothing of it, no dispatch, no end, and no issue of a side a
/// call decides later. One part of such a stage hears on: the part that
/// forwards to what outlived a stage that stood. Nobody hears a lease of
/// a generation above the world's. On one replica none is on file: a run
/// loads its world behind every issue on its file, and the store's
/// generations only rise.
#[inline]
pub(crate) fn issuing<'a>(world: &'a StoreSnapshot, lease: &Lease) -> Option<Stood<'a>> {
    world.front().hearing(lease.generation)
}

/// What [`told`] tells, under its catch, by the generation `world` holds.
/// A lease's words go by the
/// engine's one rule over the lease as the file lends it: a single's by
/// [`lease_events::single`] over [`Sides::with_held_single`], and a pair's
/// by [`lease_events::pair`] over [`Sides::with_held_pair`], a side at a
/// time, or in one word where a release ends two live sides. This
/// function says which engines hear, and by which clock the
/// issue of a decode side sent with no call is dated: the store's own, at
/// the read of the dispatch's frame.
///
/// It says one rule of the counts of sends beside: a release that finds
/// a side dispatched ends that side's send ([`end_released`]): the
/// record's own side, and a pair's decode that its sessions rule keeps
/// from the profile. No guard says such a release, so the engine's rule
/// ends no send at one. A file meets it where a gateway is let go or
/// lists a lease no more, and in a gateway's own frame. The side's
/// dispatch entered the counts, and no completion follows: the counts in
/// force are told that send's end ahead of the rule's word, and an
/// admission's load limit lets the request go at its worker's next restate. A
/// dispatch that named no target of the pick entered no count, and its
/// release ends no send. A release reads each side's state for it, as the
/// file found it ahead of the word, and the end is told out of line: a
/// dispatch and an end pay one test of the word, and read no state.
///
/// It says one rule of the stages' books beside: a dispatch on a side that
/// stood released as abandoned is a lease filed again
/// ([`Sides::filed_again_by`]), and the issue of each side its deadline's
/// end took is told again ahead of it ([`issued_again`]). The stages heard
/// those sides released at the deadline, so the dispatch and the end that
/// follow would stand in their books with no issue under them. The
/// dispatch itself goes by the rule above, over the lease as its file
/// holds it again. The case is read first and told out of line
/// ([`tell_again`]): a dispatch reads the state of the side it names for
/// it, and no other word reads one.
///
/// It answers one question of the rule beside: whether the side that a
/// completion names was dispatched ([`Hearers::dispatched`]), by that
/// side's state as the file found it ahead of the word. The file lends
/// the end of a side that stands issued too ([`Sides::with_held_pair`]),
/// and a count that takes a side at its dispatch holds no send of that
/// one. Neither does a count hold a send of a side whose dispatch named
/// no target of its pick ([`PickRecord::untaken`], by that side's own
/// record): the file marked the side dispatched and told nothing of the
/// dispatch, so the answer is no there too. The rule asks under a
/// document whose admission states a load limit: under any other, no
/// completion reads a state.
///
/// Two parts of a word are no stage's. A booking on an admission's load limits
/// ends behind the word ([`Unbooks`]). Under a document that states a
/// limit of tokens, the limits take the end and the release of a single's
/// lease ([`Settles`]): a good end trues the request's charge up. They
/// take a pair's words too, by the pair's rule ([`Settles::end_pair`]):
/// the good end of its decode trues the pair's charge up.
///
/// A third part is no stage's either, under a document whose admission may
/// put a placed request out: a booked lease's word moves what its
/// controller keeps of the lease for an arrival ([`OutWord`]). Every word
/// of a single's lease does, and three words of a pair's ([`moves_out`]).
///
/// [`PickRecord::untaken`]: crate::store::PickRecord
fn tell(world: &StoreSnapshot, found: &Sides, said: Said, listed: &impl Fn(WorkerId, u16) -> bool) {
    if let Some(at) = found.filed_again_by(said) {
        return tell_again(world, found, said, at, listed);
    }
    let hearers = Hearers {
        issuing: issuing(world, &found.record.lease),
        sends: world.spec().engine(),
        listed,
        // A side stands dispatched with no send where its dispatch named
        // no target of its pick: no count took that one. Each side's own
        // record keeps the word.
        dispatched: |side| {
            let untaken = match side {
                Side::Decode => found.decode.is_some_and(|decode| decode.picked.untaken()),
                Side::Single | Side::Prefill | Side::Encode => found.record.picked.untaken(),
            };
            !untaken && found.side(side).is_none_or(|(_, state)| !state.is_issued())
        },
    };
    // A request that booked its part on an admission's load limits: its booking
    // ends behind the word, at the drop of the value made below.
    let booked = found.record.picked.booked();
    let lease = found.record.lease.id;
    // A release behind a dispatch ends a send: the counts hear it first.
    // A release alone reads a state, each side's own, and the end is told
    // out of line.
    if matches!(said, Said::Released(..)) {
        let went = |state| matches!(state, LeaseState::Dispatched { .. });
        if went(found.record.state) || found.decode.is_some_and(|decode| went(decode.state)) {
            end_released(world, found, &said);
        }
    }
    if found.decode.is_none() {
        // A single's end and its release are the limits' too, under a
        // document that states a limit of tokens: what they keep of the
        // request's charge ends behind the word, at the same drop. So the
        // value is made for such a word whether or not its request booked.
        let settles = Settles::of(hearers.sends, said);
        let pools = if booked { lease_events::FIRST_POOL } else { 0 };
        let ends = booked || settles.is_some();
        // A request that an arrival may put out stands booked. Under a
        // document that states that right, a booked lease's word moves
        // what its controller keeps of it for an arrival, at the scope's
        // end. The value is made first, so it drops behind the word and
        // behind the booking's end.
        let outs = booked && hearers.sends.puts_out();
        let _out = outs.then(|| OutWord(world, found, said));
        let _ends = ends.then(|| Unbooks(world, lease, pools, settles));
        found.with_held_single(said, |held| lease_events::single(&hearers, held, said));
        return;
    }
    // A pair's words are the limits' too, under a document that states a
    // limit of tokens: the word of the pair's charge moves and ends behind
    // them, at the same drop ([`PairEnds`]). One test of the document
    // stands on the road of a lease that keeps neither a booking nor a
    // word, and the drop reads the rest out of line.
    let trues = hearers.sends.admitted().is_some_and(|on| on.trues_up());
    // A booked pair's word moves what its controller keeps of the lease
    // for an arrival too, as a single's does, by a value made first.
    let outs = booked && hearers.sends.puts_out();
    let _out = outs.then(|| OutWord(world, found, said));
    let _ends = (booked || trues).then(|| PairEnds(world, found, said));
    let micros = |at| world.micros(at);
    found.with_held_pair(said, |held, said| {
        lease_events::pair(&hearers, held, said, micros);
    });
}

/// Ends, at its drop, the booking of a lease whose request booked its
/// part on an admission's load limits ([`PickRecord::booked`]), on the pools it
/// names. A controller keeps that booking under the lease's number from
/// the filing on. The teller makes this value ahead of a word of such a
/// lease ([`tell`]), so the booking ends behind the word. A part that
/// comes off a worker there may give that worker room again: an order of
/// tickets that is owed a wake is woken behind the end
/// (`Loaded::wake_owed_orders`).
///
/// A single's lease ends its one pool at every word. A dispatch entered
/// the request in the count of sends by then, a release gave it up, and
/// an end leaves no booking behind it. A pair's lease ends the pools its
/// word names ([`ended_by`]). The dispatch of a side its sessions rule
/// keeps from the profile is counted inside the word, by the admissions'
/// own count: the side's part ends behind that count, at this drop.
/// Ahead of that word such a decode that was issued ends its part at its
/// own end or release, or at a release that names no side. Its decider's
/// take-back of the issue ends it too, past this value
/// (`decision_slots::take_back`). A stage's call that unwinds the telling
/// ends the booking all the same.
///
/// The engine in force is asked. A lease of an earlier document keeps no
/// booking there: that document's load limits went with it, and a later
/// document's never held the part.
///
/// The limits' part of a single's end or release rides the same value
/// ([`Settles`]), under a document that states a limit of tokens: the
/// word of the request's charge ends at this drop too, behind the
/// booking. The teller makes the value for such a word whether or not
/// the request booked, and a value made for the limits alone names no
/// pool. So one value's test stands on the road of a lease that keeps
/// neither.
///
/// A pair's lease has a value of its own ([`PairEnds`]).
///
/// [`PickRecord::booked`]: crate::store::PickRecord
struct Unbooks<'a>(&'a StoreSnapshot, LeaseId, u8, Option<Settles<'a>>);

impl Drop for Unbooks<'_> {
    /// Cold and out of line: a lease whose request booked nothing, and
    /// whose document trues nothing up, makes no such value.
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        let (world, lease, pools, settles) = (self.0, self.1, self.2, self.3);
        let key = Key::Lease(lease.0);
        // A value made for the limits alone names no pool: its lease
        // keeps no booking to end.
        if pools != 0 || settles.is_none() {
            if let Some(admitted) = world.spec().engine().admitted() {
                admitted.unbook(key, pools);
                // A part that came off a worker may give it room again.
                world.front().wake_owed_orders();
            }
        }
        if let Some(settles) = settles {
            settles.end(world, key);
        }
    }
}

/// Moves what a controller keeps of a lease for an arrival that may put
/// its request out (`can_preempt`). The teller makes it ahead of
/// [`Unbooks`], and ahead of [`PairEnds`] for a pair's lease: for a word
/// of a booked lease under a document whose admission states that right.
/// It is a value by itself: a word of any other lease makes none, and
/// pays the test of that.
///
/// The word of the lease's send lists the lease: a controller names the
/// request whose send it heard last. Its end or its release takes it off
/// the list. Where an arrival named the lease and it ends with no byte
/// sent, the request was put out: it is counted there, and its room goes
/// to the order of tickets.
///
/// The word is read at the value's drop (`Loaded::lease_said`): behind the
/// word, which told the counts the end of a send, and behind the booking's
/// end. The end of a send moves no load limit's use until its worker is
/// restated. So the room of a request put out goes on once the workers
/// that the lease's sides stood on are restated ([`stood_on`]), by the
/// sums as they stand then.
///
/// A pair's lease is one request's, heard a side at a time: it is told
/// the words that move it, and no other ([`moves_out`]).
///
/// The engine in force is asked, as for a booking. A lease of an earlier
/// document stands on no list there.
struct OutWord<'a>(&'a StoreSnapshot, &'a Sides, Said);

impl Drop for OutWord<'_> {
    /// Cold and out of line, as [`Unbooks`]' is.
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        let (world, found, said) = (self.0, self.1, self.2);
        if !moves_out(found, said) {
            return;
        }
        let record = &found.record;
        let lease = (record.gateway, record.lease.id.0);
        let sent = |dispatch| sent_on_file(found, said, dispatch);
        world
            .front()
            .lease_said(lease, &said, || stood_on(found), sent);
    }
}

/// What the counts hold of the side that `dispatch`, the word `said`, sends
/// of the lease `found`: that side as they take it, and the tokens of its
/// prompt that its worker holds ([`lease_events::held_at_send`]), or
/// `None` where they hold nothing of it behind the word. Read off the
/// file as the word was told: a single's send is
/// [`lease_events::SINGLE_SEND`]'s, and the file lends no
/// dispatch whose index names no target of its pick. A decode its stages
/// heard issued was counted at that issue, which such a dispatch leaves.
fn sent_on_file(found: &Sides, said: Said, dispatch: Dispatch) -> (Side, Option<u32>) {
    let index = dispatch.target_index;
    let Some(decode) = found.decode else {
        let single = lease_events::SINGLE_SEND;
        let of = |held: &HeldDecision<'_>| lease_events::held_at_send(held, single, index);
        return (single, found.with_held_single(said, of));
    };
    let side = dispatch.side;
    let mut held = None;
    found.with_held_pair(said, |lent, _| {
        held = Some(lease_events::held_at_send(lent, side, index));
    });
    let issued = side == Side::Decode && decode.state.is_issued() && !decode.untold;
    (side, held.or_else(|| issued.then_some(0)))
}

/// The workers that the sides of the lease `found` stand on, as one
/// target: a single's worker, or a pair's prefill with its decode. Each is
/// the worker that its side books as the file found it ahead of the word:
/// the one a dispatch took, or the pick's first where none was sent. The
/// end of a lease that was put out restates them, and no other
/// ([`OutWord`]). A decode that stands chosen was sent nothing, and its
/// restate reads what stood.
fn stood_on(found: &Sides) -> Target {
    let record = &found.record;
    let own = record.target_at(record.lease.target_index);
    let (id, dp_rank) = own.unwrap_or((record.target, 0));
    let pair = found.decode.map(|decode| {
        let stands = decode.target_at(decode.target_index);
        let (decode_id, decode_dp_rank) = stands.unwrap_or((decode.target, 0));
        Pair {
            decode_id,
            decode_dp_rank,
            ..Pair::default()
        }
    });
    Target {
        id,
        dp_rank,
        pair,
        ..Target::default()
    }
}

/// Whether `said` moves what a controller keeps of the lease `found` for
/// an arrival ([`OutWord`]). Every word of a single's lease does. A pair
/// is one request under one lease, and three of its words do:
///
/// - **A dispatch**, of either side: the first one told lists the lease.
///   The word that an encode request's items went out is told to nobody,
///   so such a request is listed at its prefill's send, as a pair is.
/// - **A completion of the decode that is no giving-up**: any completion
///   of that side but one of the class cancelled with no time to a first
///   token. A byte went, or the side failed by itself. Nobody puts the
///   request out from there, so the lease leaves the list, and a try
///   that named it is lost. A host may end the prefill behind that end
///   by a completion of the class cancelled: it finds no lease listed.
/// - **The pair's last word**: no side flies behind it. A release that
///   names no side is one. So is a word of one side where the other does
///   not fly, as the file reads the sides: a decode that stands chosen
///   leaves with its prefill. The lease leaves the list there, and the
///   word says whether a named pair was put out.
///
/// A word of one side beside a side in flight moves nothing: the request
/// runs on. `found` is the lease as its file found it ahead of the word.
fn moves_out(found: &Sides, said: Said) -> bool {
    let Some(decode) = found.decode else {
        return true;
    };
    let side = match said {
        Said::Dispatched(..) => return true,
        Said::Completed(outcome) if outcome.side == Side::Decode && !sent_no_byte(&said) => {
            return true;
        }
        Said::Completed(outcome) => Some(outcome.side),
        Said::Released(side, _) => side,
    };
    match side {
        None => true,
        Some(Side::Prefill) => !decode.state.is_live(),
        Some(Side::Decode) => !found.record.state.is_live(),
        Some(Side::Single | Side::Encode) => false,
    }
}

/// [`Unbooks`] for a word of a pair's lease. At its drop the lease's
/// booking ends on the pools that the word names ([`ended_by`]), and
/// then the word of the pair's charge moves or ends by the pair's own
/// rule ([`Settles::of_pair`], [`Settles::end_pair`]). Both read the
/// decode side as the file found it ahead of the word.
///
/// The teller makes it where the pair's request booked a part or its
/// document states a limit of tokens, by one test of the document: a
/// lease that keeps neither makes no such value. It holds what the
/// teller was handed and its drop reads the rest, so a word of a pair
/// pays for neither part on the teller's own road.
struct PairEnds<'a>(&'a StoreSnapshot, &'a Sides, Said);

impl Drop for PairEnds<'_> {
    /// Cold and out of line, as [`Unbooks`]' is.
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        let (world, found, said) = (self.0, self.1, self.2);
        let key = Key::Lease(found.record.lease.id.0);
        let engine = world.spec().engine();
        let decode = found.decode.as_ref();
        if found.record.picked.booked() {
            if let Some(admitted) = engine.admitted() {
                admitted.unbook(key, ended_by(said, decode));
                // A part that came off a worker may give it room again.
                world.front().wake_owed_orders();
            }
        }
        if let Some(settles) = Settles::of_pair(engine, said, decode) {
            settles.end_pair(world, key);
        }
    }
}

/// The limits' part of an end or a release of a single's lease, under a
/// document that states a limit of tokens: the word of the request's
/// charge, which a controller keeps under the lease's number from the
/// filing on ([`Admitted::charged`]), ends behind the word. The teller
/// hands it to the value that ends the lease's booking ([`Unbooks`]), so
/// one drop takes both parts, and a stage's call that unwinds the telling
/// ends the word all the same.
///
/// A good end trues the limits up by the counts that its frame states,
/// at a read of the engine's clock
/// ([`Admitted::settled_under`]). An end that failed and a release end
/// the word untrued, and the request keeps its charge
/// ([`Admitted::given_up_under`]). A dispatch has no such part: the word
/// stands until the lease's end or its release.
///
/// The engine in force is asked, as for a booking. A lease of an earlier
/// document keeps no word there, so its end trues nothing up: that
/// document's words went with it. A lease that its dispatch files again
/// behind its deadline's end is not trued up either: the release that
/// its deadline gave it took the word.
///
/// A pair's lease keeps one word for its request, under the same number,
/// and each word of the lease is the limits' by the pair's own rule
/// ([`Self::end_pair`]): the decode's end trues the charge up, and the
/// prefill's last word ends the word of a pair whose decode never went.
///
/// A document that states no limit of tokens has no such part. Each word
/// of a lease that booked nothing pays the test of that under it
/// ([`Admitted::trues_up`]): one test where the document turns no
/// admission on, and two where one is on.
#[derive(Clone, Copy)]
struct Settles<'a> {
    /// What the engine in force keeps of its admissions.
    admitted: &'a Admitted,
    /// The word told, as it was said to the file: an end or a release,
    /// and of a pair's lease the dispatch of a decode that stood chosen.
    said: Said,
}

impl<'a> Settles<'a> {
    /// The limits' part of `said`, a word of a single's lease, where
    /// `engine` is the engine in force. `None` for a dispatch, and under
    /// a document that states no limit of tokens.
    #[inline]
    fn of(engine: &'a Engine, said: Said) -> Option<Self> {
        // The document's word first: under a document that turns no
        // admission on, a word of any kind pays this one test.
        let admitted: &Admitted = engine.admitted().filter(|on| on.trues_up())?;
        if matches!(said, Said::Dispatched(..)) {
            return None;
        }
        Some(Self { admitted, said })
    }

    /// The limits' part of `said`, a word of a pair's lease, where
    /// `engine` is the engine in force and `decode` the lease's decode
    /// side as the file found it ahead of the word. `None` under a
    /// document that states no limit of tokens, and for a dispatch that
    /// moves no word: the prefill's, and that of a decode that was issued.
    /// The dispatch of a decode that stood chosen says that the side went
    /// with no decode call, and is the limits' too, where it names a
    /// target of the side's pick. One that names none sends nothing: the
    /// file leaves the side chosen, and the word stays with it.
    #[inline]
    fn of_pair(engine: &'a Engine, said: Said, decode: Option<&DecodeSide>) -> Option<Self> {
        // The document's word first, as for a single's lease.
        let admitted: &Admitted = engine.admitted().filter(|on| on.trues_up())?;
        if let Said::Dispatched(dispatch, _) = said {
            // The file's own test of a chosen decode's dispatch.
            let went = decode.is_some_and(|side| {
                side.state.is_chosen() && side.target_at(dispatch.target_index).is_some()
            });
            if dispatch.side != Side::Decode || !went {
                return None;
            }
        }
        Some(Self { admitted, said })
    }

    /// Ends the word kept under `key`, the number of a single's lease, by
    /// the word told. `world` lends the engine's clock for a true-up.
    fn end(self, world: &StoreSnapshot, key: Key) {
        match self.said {
            Said::Completed(outcome) => {
                let clock = || world.front().clock().micros(Instant::now());
                self.admitted.settled_under(key, &outcome, clock);
            }
            Said::Released(..) => {
                // A controller's word holds no estimate: nothing moves.
                self.admitted.given_up_under(key);
            }
            Said::Dispatched(..) => {}
        }
    }

    /// [`Self::end`] for a word of a pair's lease, by the rule that a host
    /// which holds its decisions keeps (`InProcess::told_settling`), over
    /// the word as it was said to the file:
    ///
    /// - **The decode's end** trues the limits up: that side states the
    ///   request's tokens ([`Admitted::settled_under`]).
    /// - **The prefill's last word**, its end or a release that names it,
    ///   ends the word of a pair whose decode never went: one that still
    ///   stood chosen ([`Admitted::never_went_under`]). A decode that went
    ///   keeps the word for its own end.
    /// - **A release of the decode alone** ends the word untrued, unless a
    ///   decode call issued the side: the word then stands with a decode
    ///   that is chosen again ([`Admitted::decode_given_up_under`]).
    /// - **A release that names no side** gives the pair up whole, and the
    ///   request keeps its charge ([`Admitted::given_up_under`]).
    /// - **The dispatch of a decode that stood chosen** puts the word with
    ///   those of the requests that are out ([`Admitted::went`]).
    ///
    /// A word on a side that a pair's lease does not hold ends nothing.
    fn end_pair(self, world: &StoreSnapshot, key: Key) {
        let admitted = self.admitted;
        match self.said {
            Said::Dispatched(..) => admitted.went(key),
            Said::Completed(outcome) => match outcome.side {
                Side::Prefill => admitted.never_went_under(key),
                Side::Decode => {
                    let clock = || world.front().clock().micros(Instant::now());
                    admitted.settled_under(key, &outcome, clock);
                }
                Side::Single | Side::Encode => {}
            },
            Said::Released(Some(Side::Prefill), _) => admitted.never_went_under(key),
            Said::Released(Some(Side::Decode), _) => admitted.decode_given_up_under(key),
            Said::Released(Some(Side::Single | Side::Encode), _) => {}
            Said::Released(None, _) => {
                admitted.given_up_under(key);
            }
        }
    }
}

/// The pools on which a pair's booking ends behind `said`, a word of its
/// lease. A dispatch ends its own side's part: a count of sends took the
/// send, or the admissions' own count did, of a side its sessions rule
/// keeps from the profile. An end or a release of the decode's side ends
/// the decodes' part.
///
/// An end or a release of the prefill's side ends both parts, and so does
/// a release that names no side. A decode that stood chosen leaves with
/// its prefill, and one whose stages heard its issue ended its part at
/// that issue. One part stays behind a word of the prefill's side: the
/// decodes' part of a side that was issued, that its sessions rule keeps
/// from the profile, and that still waits for its dispatch. No count took
/// that side at its issue, so its part books on to its own dispatch, or
/// to its own end or release. `decode` is that side as the file found it
/// ahead of the word: its state, and the word it was filed under
/// ([`DecodeSide::untold`]). A word of a side that a pair does not hold
/// ends none.
fn ended_by(said: Said, decode: Option<&DecodeSide>) -> u8 {
    const BOTH: u8 = lease_events::FIRST_POOL | lease_events::DECODE_POOL;
    let side = match said {
        Said::Dispatched(dispatch, _) => {
            return match dispatch.side {
                Side::Prefill => lease_events::FIRST_POOL,
                Side::Decode => lease_events::DECODE_POOL,
                Side::Single | Side::Encode => 0,
            };
        }
        Said::Completed(outcome) => Some(outcome.side),
        Said::Released(side, _) => side,
    };
    match side {
        None => BOTH,
        Some(Side::Prefill) => {
            let waits = decode.is_some_and(|side| side.untold && side.state.is_issued());
            if waits {
                lease_events::FIRST_POOL
            } else {
                BOTH
            }
        }
        Some(Side::Decode) => lease_events::DECODE_POOL,
        Some(Side::Single | Side::Encode) => 0,
    }
}

/// Ends the send of each side that `said`, a release, ends behind its
/// dispatch: a single's send, a pair's prefill's, and the send of a
/// pair's decode that its sessions rule keeps from the profile. Its
/// caller read that a side stood dispatched, as the file found it ahead
/// of the word ([`tell`]), and each side's own state is read again here:
/// a release that finds a side still waiting is said in the place of its
/// dispatch, and ends no send of that side. A decode its stages heard of
/// is none of this function's: the engine's rule ends the send of a
/// decode that was issued at any release. The admissions' own count took
/// a kept decode at its dispatch, and no completion follows a release:
/// that count is told the send's end here.
///
/// The counts in force are told that end on the worker the side went to
/// ([`lease_events::released_send_ended`]). The lease is lent for it as
/// the rule's word of that release is lent it, a single's whole and a
/// pair's by side, each call's word naming its side. A release that names
/// no side over two live sides is lent once, under that word, and ends
/// each side's send from the one call. An engine whose counts hear no end
/// of a send is told nothing, and its lease is not lent.
///
/// A side whose dispatch named no target of its pick stands dispatched
/// too, and no count took its send: the teller was lent nothing of that
/// dispatch. Each side's own record says so ([`PickRecord::untaken`]),
/// and no end is told behind it: an end there would take the send of
/// another request off its worker's load limit.
///
/// Cold and out of line: a lease in flight ends by its completion.
///
/// [`PickRecord::untaken`]: crate::store::PickRecord
#[cold]
#[inline(never)]
fn end_released(world: &StoreSnapshot, found: &Sides, said: &Said) {
    let sends = world.spec().engine();
    if !sends.ends_sends() {
        return;
    }
    let said = *said;
    let went = |state| matches!(state, LeaseState::Dispatched { .. });
    // A dispatch that named no target of the pick entered no count.
    let own = went(found.record.state) && !found.record.picked.untaken();
    let Some(decode) = found.decode else {
        if own {
            found.with_held_single(said, |held| {
                lease_events::released_send_ended(sends, held, Side::Single);
            });
        }
        return;
    };
    // A kept decode alone: the rule ends a decode its stages heard of.
    let kept = decode.untold && went(decode.state) && !decode.picked.untaken();
    if !own && !kept {
        return;
    }
    // A release of a pair ends the send of each side it names, and of
    // both where it names none: the file lends it a side at a time, or
    // once under the word that names none where both sides are live.
    found.with_held_pair(said, |held, said| {
        if own && matches!(said, Said::Released(None | Some(Side::Prefill), _)) {
            lease_events::released_send_ended(sends, held, Side::Prefill);
        }
        if kept && matches!(said, Said::Released(None | Some(Side::Decode), _)) {
            lease_events::released_send_ended(sends, held, Side::Decode);
        }
    });
}

/// [`tell`] for the dispatch `said` that filed its lease again
/// ([`Sides::filed_again_by`]), read at `at`. The issue of each side its
/// deadline's end took is told first ([`issued_again`]). The dispatch then
/// goes by [`tell`]'s own rule, over the lease as its file holds it again:
/// no side of that lease stands released as abandoned, so the rule comes
/// here once for a dispatch.
///
/// Cold and out of line: a dispatch that found its lease on file never
/// comes here.
#[cold]
#[inline(never)]
fn tell_again(
    world: &StoreSnapshot,
    found: &Sides,
    said: Said,
    at: Instant,
    listed: &impl Fn(WorkerId, u16) -> bool,
) {
    let engine = issuing(world, &found.record.lease);
    let again = issued_again(world, engine, found, at, listed);
    tell(world, &again, said, listed);
}

/// Tells the stages the issue of each side of a lease its dispatch filed
/// again, and answers the lease as its file holds it ahead of that
/// dispatch ([`Sides::issued_again`]).
///
/// A lease past its dispatch deadline leaves its file, and its stages hear
/// each side released. The file remembers it for a while, and a dispatch
/// said late files it again: each side that waited stands issued once
/// more. Its stages hear that issue here, ahead of the dispatch, so every
/// dispatch and every end they hear follows an issue.
///
/// - **Who hears** is asked as at a decode call's later issue: `engine`,
///   what hears the lease's generation under the world ([`issuing`]), and
///   of its stages those the side's own word names
///   ([`lease_events::stages_hear`]). A side its sessions rule keeps from
///   the profile is told no issue, as at its first.
/// - **The date** is `at`, the read of the dispatch's frame, by the rule
///   of every later issue ([`issued_later`]).
/// - **The pick** is the file's ([`Sides::with_issues`]): the targets the
///   record keeps, under no trace.
/// - **The session table** hears no issue. The claim the first decision
///   made stands through the deadline's end, which takes none back, and
///   the dispatch settles it as any dispatch does.
/// - **The counts of sends** in force take a pair's decode at this issue,
///   as at its first
///   ([`Engine::decode_issued`](crate::engine::Engine::decode_issued)):
///   its dispatch enters none. They take it ahead of every stage here, so
///   a stage that unwinds leaves it counted. `listed` answers for a rank
///   a count does not know.
///
/// A count that still holds the side's first issue holds the decode twice,
/// until its worker's next report or the count's time limit.
///
/// A stage's call that unwinds here unwinds ahead of the dispatch's own
/// telling: no count of sends takes that dispatch, and the session table
/// hears none of it. The rule tells a dispatch to the counts and the table
/// ahead of its stages, so a stage that unwinds there leaves both written.
/// Either way the lease stands on file as dispatched, and the fault is
/// counted ([`told`]).
fn issued_again(
    world: &StoreSnapshot,
    engine: Option<Stood<'_>>,
    found: &Sides,
    at: Instant,
    listed: &impl Fn(WorkerId, u16) -> bool,
) -> Sides {
    let again = found.issued_again();
    // The counts first, whoever hears: a stage that unwinds below leaves
    // the decode counted, and its dispatch enters no count.
    again.with_issues(|lease, decision| {
        if lease.side != Side::Decode || !lease_events::stages_hear(decision, Side::Decode) {
            return;
        }
        if let Some(target) = lease_events::decode_target(decision) {
            let issued = Lease {
                issued_micros: world.micros(at),
                ..*lease
            };
            let counts = world.spec().engine();
            counts.decode_issued(&issued, &target, || listed(target.id, target.dp_rank));
        }
    });
    if let Some(engine) = engine {
        again.with_issues(|lease, decision| {
            if lease_events::stages_hear(decision, lease.side) {
                issued_later(world, engine, lease, decision, at);
            }
        });
    }
    again
}

/// Tells `engine`'s stages an issue the store files behind a lease's first
/// decision: of a pair's decode side a decode call files, and of each side
/// of a lease a late dispatch files again ([`issued_again`]).
///
/// One rule dates an issue: the instant the store files the side, on the
/// store's own clock. A side filed in its decision bears that decision's
/// instant. A side filed later is told under its lease dated at that
/// filing. A served controller files a side later for a pair whose frame
/// stated the later decode. At its decode call the issue is told here,
/// dated `at`, the decider's read at the call. At the dispatch that sends
/// the side with no call the engine's rule tells it
/// ([`lease_events::pair`]), dated by the read of that dispatch's frame on
/// the same clock ([`tell`]). A side filed again is told here too, dated
/// by the read of the dispatch's frame that filed it.
/// The lease on file keeps the instant of the pair's first decision for
/// its other words.
///
/// A stage that dates its bookings by its issues reads a date far behind
/// its newest as a clock that went back, and ends what it passed. So a
/// later issue bears neither the instant of that first decision nor the
/// date a gateway gives a dispatch.
///
/// Inline at each caller: a decode call tells its issue here at each
/// decision, whatever other caller tells one.
#[inline(always)]
pub(crate) fn issued_later(
    world: &StoreSnapshot,
    engine: Stood<'_>,
    lease: &Lease,
    decision: &Decision,
    at: Instant,
) {
    let issued = Lease {
        issued_micros: world.micros(at),
        ..*lease
    };
    engine.decision_issued(&issued, decision);
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/lease_words/tests.rs"]
mod tests;
