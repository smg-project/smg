//! A pair's request placed: a decision over its caller's two lists, and
//! the first of its targets both of whose workers can be sent to. Where no
//! target holds, the call decides again as a single request's does
//! ([`place`]).
//!
//! A pair's target names a prefill by its place in the prefill list and a
//! decode by its place in the decode list ([`PairLists`]). The targets are
//! walked as a single request's are ([`super::walk`]), over two workers a
//! target: each side is read once, by the one read a single request's
//! worker gets ([`sendable`]): ready, and admitted by the route's own
//! rule. A target one of whose sides cannot be sent to is passed over
//! whole, and the next is asked.
//!
//! Where no target of a call's first decision holds, or that decision
//! sheds the request, as saturated or with no endpoint over lists that
//! pair, or says the wait for a prefill's room, and the request
//! states a rule, the rule is asked of the two lists once, the prefills'
//! first, and the call's later decisions are held to the workers it takes
//! on each ([`again`]): they are lent the same two lists with each side's
//! places beside it ([`PairLists::prefill_places`],
//! [`PairLists::decode_places`]). A list the rule takes no worker of ends
//! the call there, but for the one decision more below: behind such
//! prefills the decodes are not asked. The
//! request is then shed by its first decision's shed, where that decision
//! shed it with no endpoint, or as saturated and that shed stands, and
//! else with no endpoint under the rule's name ([`again`]). One decision
//! more is made where no shed as saturated stands and the rule takes a
//! prefill and no decode: held to the rule's prefills alone, it may shed
//! the request as saturated, and that shed is then the call's answer.
//! An encode request that carries items is held by the same routine, over
//! the pair's two of its three lists ([`super::encode`]). A request that
//! hands three lists and states a hard demand is held so behind a shed of
//! its first decision only where that shed is as saturated, as it was
//! before a pair's decision asked its one question: its shed with no
//! endpoint answers the call. Its wait goes to the rule. It is not asked
//! that one decision more. A pair's own request that states a hard demand
//! is held as one that states none, and its rule is asked among the
//! workers that meet the demand ([`meeting`]).
//!
//! Where a picker that may decide a side of the pair takes turns, the rule
//! is asked of both lists ahead of the call's first decision ([`Ahead`]). A
//! list of which it refuses a worker and takes another is lent with the
//! rule's places from that decision on ([`held_first`]): the request's
//! turn of that list goes among them. The routine behind an ask then
//! reads lists held so, and asks the rule of the kept places alone. A
//! request held so is answered by a decision among the rule's workers.
//! For a pair's own request that states a hard demand the hold asks the
//! rule among the workers that meet the demand.
//!
//! Which workers pair is the caller's word: the classes its lists carry
//! ([`PartnerClasses`](crate::engine::PartnerClasses)). A decision names no
//! pair across them, and this walk tests no pair again.

use std::{
    cell::Cell,
    sync::{Arc, OnceLock},
    time::Instant,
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
            made::ready_by,
            pair::{shed_over, Turnless},
            request::{RuleCell, Taken},
            InProcess, Loaded,
        },
        prefills_full,
        view::{Role, WorkerId},
        Demands, EncodeLists, PairLists, WorkerLists,
    },
    tracking::{placement::KeyReads, DecisionGuard, Encoders, KeyRead, Placement},
};

/// The label of the profile that picked a pair's decode side under the
/// decision's document: the decode profile of the binding the model of
/// `request` resolves to, and that binding's one profile where it names no
/// other
/// ([`Engine::decode_profile_of`](crate::engine::framework::Engine::decode_profile_of)).
/// Where a request's facts choose among the model's pair bindings,
/// each may name a decode profile of its own: the label is that of the
/// binding `request` takes, found by the facts a binding's match reads
/// ([`decode_asked`]). It is looked up under a document two pair
/// bindings of which name a decode profile each for one request, and
/// under no other: a model that one binding answers for pays nothing for
/// it. An encode request's pair is labelled so too, under the `epd`
/// plan. The empty label where no binding matches.
///
/// `from` and `placement` go to that lookup alone, which states the
/// side's word on the request's routing key too ([`decode_key_read_by`]).
///
/// Drawn into its caller, with [`decode_label_under`]: the lookup by the
/// request stands out of line, so a pair's call holds the one lookup of
/// its model and nothing else of the label.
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

/// The profile that picked the decode side of the pair of `request`, by
/// position, where its model's first binding answers none
/// ([`Engine::decode_profile_of`](crate::engine::framework::Engine::decode_profile_of)):
/// the decode profile of the binding `request` takes, found by the facts
/// a binding's match reads ([`Made::matched`]). No request is made for
/// it. The side's word on the request's routing key is stated here too,
/// under that profile ([`decode_key_read_by`]): the walk left it to the
/// request.
///
/// The facts are stated as `call`'s own ([`Made::asked`]): under a
/// document a binding of which matches by a request's estimated uncached
/// tokens they state the call's one count, the one its decision was made
/// by, and take no estimate of their own. So the label names the binding
/// that decided the pair, whatever the index learned since that decision
/// and whether or not the count was a ticket's, which the decision took.
///
/// Cold and out of line: a pair whose model's first binding answers
/// never comes here, and its label stays one lookup of its model.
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

/// States the word of a pair's decode side on its request's routing key
/// ([`Placement::key_read`]) into the guard `held`, where the request
/// alone says which profile ran the side: the one at `ran`. The walk
/// stated none for such a side: its lookup of the model answered no
/// profile ([`super::decode_key_read_into`]). The side states the kind of
/// the key's source, off the maker's own cell `from`, where its decision
/// carries a verdict of the key ([`key_verdicts`]) and the profile's
/// picker picks by itself
/// ([`Engine::placed_by_rule`](crate::engine::Engine::placed_by_rule)).
/// The first side's word stands as the walk stated it. A placement that
/// holds no lease states none.
///
/// The two lookups by a request call it, so the word follows the side's
/// label: no call that a model's lookup answers comes here.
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

/// [`decode_label`] of a pair that says whether the binding's canary decided
/// it (`canary`: [`under_canary`]): for a pair it decided, the canary's
/// profile of the decode side
/// ([`Engine::canary_decode`](crate::engine::framework::Engine::canary_decode)).
/// Where a request's facts choose among the model's pair bindings, their
/// canaries may name a decode profile each: the label is that of the
/// canary of the binding `request` takes ([`canary_label`]). It is looked
/// up under a document two pair bindings of which name one each for one
/// request, and under no other. An encode request's pair is labelled by it
/// too.
///
/// The call says it behind its walk, of the placement the walk wrote.
/// `from`, the maker's own cell, and `placement` go to the lookups by the
/// request alone, which state the side's word on the request's routing
/// key too ([`decode_key_read_by`]): the walk stated that word where the
/// model's lookup answers, the one this label reads first
/// ([`super::decode_key_read_into`]).
///
/// The lookup of the model is drawn into the caller, and what it leaves
/// stands out of line: a canary's pair whose model's first binding answers
/// holds that one lookup and nothing else of the label.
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

/// The label of the profile that ran the decode side of the pair of
/// `request`, which its binding's canary decided, where its model's first
/// binding answers none
/// ([`Engine::canary_decode`](crate::engine::framework::Engine::canary_decode)):
/// the canary's decode profile of the binding `request` takes, found as
/// [`decode_asked`] finds that binding, by the facts of `call`'s own. No
/// request is made for it. Where no pair binding takes the request, the
/// label is [`decode_label`]'s: the model's own decode profile, and behind
/// it the one of the binding the request takes. The side's word on the
/// request's routing key is stated here too, under the profile the label
/// names ([`decode_key_read_by`]).
///
/// Cold and out of line, as [`decode_asked`] is: a pair whose model's
/// first binding answers never comes here.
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

/// Whether the binding's canary decided the pairs of the decision `first`:
/// one decision makes a pick's pairs, and each says so by its own word
/// ([`DecodePlacing::under_canary`](crate::engine::DecodePlacing::under_canary)).
/// Asked under a spec a pair binding of which names a canary, out of line,
/// of the decision where its call left it: a read of it once it is moved,
/// ahead of its issue, costs every pair a copy of it. An encode request's
/// decision is asked the same of its pair.
#[inline(never)]
pub(super) fn under_canary(first: Option<&DecideOutcome>) -> bool {
    let pair = first.and_then(|first| first.decision.pick()?.targets.first()?.pair);
    pair.is_some_and(|pair| pair.decode_placing.under_canary())
}

/// Whether each side of a pair over `lists` may be decided inside a token
/// tree its host lends, as the two lists' own words stand at this ask
/// ([`PoolAffinity::holds_a_tree`]): the pair's request is then made with
/// no block of its prompt hashed ([`Made::side_trees`]), since a side that
/// walks its tree reads none of the list. The words are read under a
/// document whose making may leave a list out: one that reads a block and
/// none of whose stages reads the list itself. Under any other no list's
/// word is read. The prefills' word is read first, and the decodes' behind
/// its yes: a pair whose host lends no tree pays the document's two words
/// and that one.
///
/// A word is read off the value its list's cell took first under the
/// decision's document, the one the pair's decision reads
/// ([`Loaded::members_of`]): a cell that holds none there answers no. A
/// word never goes down, so the decision behind a yes takes the road that
/// asks for the trees.
///
/// [`PoolAffinity::holds_a_tree`]: crate::engine::in_process::overlap::PoolAffinity::holds_a_tree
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

/// One ask of `call` for a pair over `lists`, the two lists its caller
/// handed with their pair classes: one decision told to leave out the
/// workers the call missed so far ([`Call::missed`]), and the first of its
/// targets both of whose workers can be sent to. The decision is lent
/// `lent`: the request's own lists, or those lists with each side's
/// places beside it, the workers a rule takes ([`again`]) or the worker a
/// request names ([`target::pair`](super::target::pair)).
///
/// The placement names the request's routing value, and the profile of its
/// decode side by its label ([`decode_label_under`]). It states that
/// value's source for each side whose sessions rule read it
/// ([`states_key_read`]), and the decode side's by its request where the
/// request alone says which profile ran the side ([`decode_key_read_by`]).
///
/// The request is made with no block of its prompt hashed where each of the
/// two lists says that its side may be decided inside a token tree
/// ([`side_trees`]).
///
/// `None` where no target holds. The decision is then given up by name,
/// and each side that could not be sent to joins the call's missed
/// workers by its own id: a prefill's or a decode's, never the pair as a
/// whole. The side that held stays a candidate of the next ask.
///
/// # Errors
///
/// The shed of a request none of whose budget is left when this ask is
/// due ([`Call::left`]): under `budget`, on no side, with no decision
/// made. It answers the call: it goes to no rule
/// ([`goes_to_the_rule`]). It answers so behind a first decision's shed
/// as saturated too, once the rule was asked: that shed does not stand
/// in its place, as none stands for a single request's call. Nor does a
/// first decision's wait for a prefill's room
/// ([`Unplaced::PrefillsFull`]), once the rule was asked: the call does
/// not wait. Behind a
/// rule that takes prefills and no decode, where one decision more is
/// held to those prefills alone ([`again`]), that decision is then not
/// made and the call answers the rule's own shed, as where that decision
/// sheds nothing.
///
/// The decision's shed, its queue or its refusal. Where the prefill
/// side's filters leave its run nobody and a prefill with an open
/// partner stands but for the caller's admission limit, the decision is
/// shed under the capacity filter's name ([`prefills_full`]): that is no
/// refusal, and the answer is [`Unplaced::PrefillsFull`], on which the
/// caller waits for room. So it is where the pair's default takes a
/// prefill at that limit, under a profile that lists it as a hard
/// filter. Behind the first ask of a pair that names no worker, where it
/// answers so, a rule the request states is asked before the call waits
/// ([`goes_to_the_rule`]). A place
/// answered for a pair is the engine's fault
/// ([`DecisionRefused::Faulted`]): no ask after it would leave anything
/// new out.
///
/// `RULE` says whether the request may state a rule, as a single
/// request's ask is told ([`super::single::ask`]): the instance that asks none
/// reads each side of a target by its state alone ([`sides`]).
///
/// `TURNLESS` says whether the ask's picks take no turn of a list: the
/// instance of the first ask of a call for a request nobody can take
/// ([`asks_turnless`]).
/// It says so to the thread's scratch for its one decision, of the sides
/// the crate's own rotation picks ([`Turnless`]). The decision takes the
/// word back with the thread's buffers, ahead of its issue, and a panic
/// that leaves it takes the word back here. The stages that hear the
/// issue and the walk behind it, which asks the route's rule, run under
/// no word: a request that either places on this thread takes the turn
/// any request takes. Every other instance holds nothing of it.
pub(super) fn ask<'a, const RULE: bool, const TURNLESS: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    lent: &WorkerLists<'_>,
    call: &mut Call,
) -> Result<Option<Placement<'a>>, Unplaced> {
    // One budget a call: this ask is given what the call has left of it,
    // by the count a single request's ask reads ([`Call::left`]). The
    // call's first ask is given all of it and keeps its instant, or what
    // a hold ahead of it left ([`Ahead::of`]), and a request that states
    // none reads no clock.
    let mut made = Made {
        lists: lent,
        named_decode: call.named_decode,
        budget_micros: call.left(request)?,
        side_trees: side_trees(engine, lists),
        ..Made::asked(engine, request, call)
    };
    let mut whole = None;
    // The decision takes the word back with the thread's buffers. This
    // value takes it back where a panic leaves the decision ahead of that.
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
    // One test under a spec no pair binding of which names a canary. Under
    // any other the decision is asked where the call left it.
    let named = engine.document.spec.engine().seat_flags() & PAIR_CANARIES != 0;
    let canary = named && under_canary(whole.as_ref().map(|(first, _)| first));
    // The word on the request's key is stated where the walk makes the
    // placement's guard, off the maker's own cell ([`states_key_read`]).
    // The cell is borrowed here, ahead of the call's own records: the
    // maker borrows the call.
    let from = &made.key_from;
    let states = |guard: &mut _| states_key_read(engine, request, guard, from);
    // A pair's decision is whole: no one pick decides a place of two lists.
    // It is read where the decision wrote it: bound by value, the outcome
    // was copied out of its room once more.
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
        // The lookups by the request state the decode side's word on the
        // key too, off the same cell ([`decode_key_read_by`]).
        let label = decode_label_under(engine, request, call, canary, from, &mut placement);
        placement.decode_profile = Some(label);
        // Under a spec a binding of which matches by a request's estimated
        // uncached tokens, the call's one count goes with the pair's lease:
        // its decode decided again states that count and takes none. A
        // pair under any other spec pays this one test of the spec's byte.
        if engine.document.spec.engine().matches_by_estimate() {
            placement.keep_held_blocks(call.held_taken());
        }
        placement
    }))
}

/// The two workers of `target` in `lists`, where `request` can be sent to
/// both ([`sendable`]): what a walk of a pair's targets asks of each
/// ([`super::walk`]), over a pair's two lists and over the pair's two of
/// an encode request's three. Else the ids of the sides it cannot be sent
/// to.
///
/// A worker the decision asked of is taken by the answer it was given
/// there (`kept`: the prefills', then the decodes'), and read no second
/// time: the request goes to the pair its prompt was stored for.
///
/// `RULE` says whether the request may state a rule ([`ask`]). The
/// instance for a request that states none reads a side by its state
/// alone ([`ready`]): such a request pays no test for a rule at a side.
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

/// The asks of one call for a pair over `lists` ([`asks`]), behind one
/// test of whether the request states a route's rule
/// ([`PlaceRequest::admits`]). A request that states none is asked by the
/// instance that asks no rule, its first ask lent the request's own
/// lists: this test stands in place of the two each target of its walk
/// ran, a side each ([`sides`]). One that states a rule opens its call out
/// of line ([`held_first`]), under a document one of whose pickers takes
/// turns
/// ([`Engine::some_take_turns`](crate::engine::framework::Engine::some_take_turns)).
/// Under any other no call is held ahead, and the request is asked at
/// once by the instance that asks its rule.
///
/// # Errors
///
/// What an ask answers, and [`Unplaced::NoWorkers`] where no target of the
/// call's last ask holds. A rule that takes no worker of one of the two
/// lists sheds the request with no endpoint, under `admits`
/// ([`hold_to_rule`]), leaves it its first decision's shed, or sheds it
/// by one decision more over the rule's prefills ([`again`]).
pub(super) fn place<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if request.admits.is_some() {
        // Under a document none of whose pickers takes turns no call is
        // held ahead: one read of the build's mark, and the asks at once.
        if engine.document.spec.engine().some_take_turns() {
            // A request that lends a cell with its rule has an instance of
            // its own: one that lends none runs the lines it ran.
            if request.admits_kept.is_some() {
                return held_first::<true>(engine, request, lists, call);
            }
            return held_first::<false>(engine, request, lists, call);
        }
        return asks::<true, false>(engine, request, lists, &request.lists, call);
    }
    asks::<false, false>(engine, request, lists, &request.lists, call)
}

/// The asks of one call for a pair that states a route's rule
/// ([`PlaceRequest::admits`]): [`asks`], behind the hold of a picker that
/// takes turns ([`Ahead`]). A pair held to the worker it names does not
/// come here: its asks are lent the places its name reached
/// ([`target::pair`](super::target::pair)). Nor does one that names its
/// worker where its number is not read: its count asked the rule.
///
/// Where the hold kept places of a list, every ask of the call is lent the
/// request's lists with those places beside that list
/// ([`PairLists::prefill_places`], [`PairLists::decode_places`]): the
/// first decision is made among the rule's workers, as the later ones
/// were before. The call's routine behind an ask reads the same lists
/// ([`again`]). So it asks the rule of the kept places alone, and acts on
/// no word of a list that decision counted: the decision was handed a
/// part. Where the hold kept none, the first ask is lent the request's own
/// lists. Where it found that nobody the rule takes can be paired
/// ([`Ahead::nobody`]), the call's first decision takes no turn of a list
/// ([`asks_turnless`]).
///
/// Where the rule takes a worker of each list ([`Ahead::takes_of_both`]),
/// the call's first decision judges the rule's workers alone, whether the
/// hold kept places or the rule refused no worker. The call is marked
/// held to them ([`Named::ByRule`](super::Named)), and an ask's shed or
/// wait then answers it: the routine behind an ask would ask the rule of
/// the same workers a second time and make one decision more among them,
/// which would answer the same ([`again`]). Behind an ask none of whose
/// targets holds, that routine goes on as before.
///
/// The hold is none of the call's asks ([`Call::again`]), and its time is
/// the request's: the count of the budget starts ahead of it
/// ([`Ahead::of`]). The rule is
/// asked of a target's two workers all the same, and its answer there
/// decides. Out of line: a pair with no rule runs none of it.
///
/// Under `LENT` the request lends a cell with its rule
/// ([`PlaceRequest::admits_kept`]): it is held to the places the cell
/// keeps of each list, where the cell is read ([`kept_held`]), and its
/// rule is asked of neither list ahead again while the cell stands. The
/// call is marked by the cell's word of the two lists, as one that lends
/// none is by the rule's ([`Kept::takes_of_both`]). Where that word is
/// that nobody the rule takes can be paired ([`Kept::nobody`]), its first
/// decision takes no turn of a list, as with no cell. The request that
/// fills the cell asks the rule as the hold does, and that time is its
/// own too: the count of its budget starts ahead of the rule's first call
/// there ([`kept_ahead`]). A pair's own request that states a hard demand
/// reads the cell so too where both lists' records stand and every worker
/// of both meets the demand ([`both_meet`]): the demand cuts no word of
/// it. Another such request is held by the hold itself, which cuts the
/// cell's word of each list by the workers that meet the demand
/// ([`Ahead::apart`]). A request that lends none has the other instance,
/// which holds no line of the cell's.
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
    // The hold's lines are laid into the instance of a request that lends
    // no cell, and stand out of line for one that lends one.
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
/// lists with the places its hold kept, or over `lists` as they stand
/// where it kept none. Where it kept none because nobody the rule takes
/// can be paired (`nobody`), the call's first decision takes no turn of a
/// list ([`asks_turnless`]). Laid into each of its sites, and lent the
/// held lists where they stand, so the instance of a request that lends
/// no cell holds the lines it held.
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

/// The asks of one call for a pair nobody can take: one whose rule takes
/// no worker of a list, or no prefill that pairs with a decode
/// ([`Ahead::nobody`]), and a ruled pair that names its worker where its
/// rule alone left no prefill to count ([`unnamed`]). The call goes on as it did
/// before: its first decision is made over the lists whole, the rule is
/// asked of both behind it, and the answer is that routine's ([`again`]),
/// which reads the request's own lists. But that first decision takes no
/// turn of a list: the gateway's own pair selection makes no decision over
/// lists its filter has not narrowed.
///
/// It is lent the lists with every place of both stated ([`EveryPlace`]):
/// under the word a side held to places is decided by its stages, and
/// never by its fold. And it is made by the instance that says so to the
/// thread's scratch ([`ask`], `TURNLESS`). Under the crate's own rotation
/// a side's pick then turns a rotation of such requests' own, and steps
/// no rotation a request that is placed turns. A host's own picker that
/// takes turns is asked for its pick over the workers its stages keep:
/// the turn it takes there is its own to say. No word is said of a side
/// that the binding's canary may decide by another picker
/// ([`turnless_for`]): that side takes the turn it took.
///
/// A decision behind the first is held to the rule's workers, and says no
/// word ([`asks`]). Behind a rule that takes no decode it is lent no
/// decode and picks nobody, and behind one whose prefills pair with no
/// decode it turns a set no placed request turns. Behind a named worker
/// it can place the request, among workers the rule takes that stand over
/// their thresholds: it then takes the turn that selection's own policy
/// takes for such a request.
///
/// The first decision's pick can hold behind a named worker alone, whose
/// count reads the fleet's state: where that state changed between the
/// count and the decision. The request is then placed by that pick, and
/// took no turn of a list.
/// Out of line: a request somebody can take runs none of it.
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
        // Three lists with no item are decided as their pair, over the
        // three: the encoders' list is lent as it stands.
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
/// the crate's own rotation picks. A pair's ask and an encode request's
/// say it so ([`ask`], [`super::encode::ask`]).
pub(super) fn turnless_for(engine: Loaded<'_, '_>, request: &PlaceRequest<'_>) -> Turnless {
    let spec = engine.document.spec.engine();
    Turnless::said(spec.pair_sides_turn_a_set(request.model))
}

/// The asks of one call for a pair that names its worker where no prefill
/// is counted for it, or none opens it: the pair leaves its hold, and is
/// placed as one that names no worker
/// ([`target::pair`](super::target::pair)). No rule is asked ahead of its
/// first ask ([`Ahead`]): its count asked the rule of each worker it read.
/// Where the rule alone left that count nobody (`ruled_out`), no worker
/// the rule takes that can be sent to pairs with another, and the call's
/// first decision, made over the lists whole, takes no turn of a list
/// ([`nobody_named`], [`asks_turnless`]). A decision behind it, held to
/// the rule's workers, places the pair where those stand over their
/// thresholds alone. Else its first ask is lent the request's own lists,
/// and the pair is placed as it was before: by the pair's default, or,
/// where no decode can be sent to, behind the prefill its own profile
/// picks, which takes its list's turn.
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

/// Whether the first decision of a pair that left its hold takes no turn
/// of a list ([`unnamed`]), over the pair's two `lists`, a pair's own or
/// an encode request's. The request states a rule, a picker that may
/// decide a side of its pair takes turns, and a prefill of the lists pairs
/// with a decode: the hold's own opening ([`Ahead::of`]). Under pickers
/// that keep no order no turn is taken, and over lists where nothing pairs
/// the first decision refuses the request ahead of any pick.
///
/// And the rule alone left the count nobody: `ruled_out` says whether the
/// same count, asking no rule, counts a prefill. It is asked behind the
/// three tests above, and reads the two lists' state once more. Where
/// that count finds nobody either, the fleet's state left the pair its
/// default, and a pick of the first decision may hold: such a request
/// takes the turn a pair with no rule takes.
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

/// What a route's rule takes of a pair's two lists, asked ahead of the
/// call's first ask: for a pair, and for an encode request over the
/// pair's two of its three lists ([`super::encode`]), that states a rule,
/// where a picker that may decide a side of its pair takes turns
/// ([`Engine::pair_turns_for`](crate::engine::Engine::pair_turns_for)):
/// either picker of a pair binding its model's requests can take, or of
/// that binding's canary. One decision of a pair turns both lists, so
/// either side's picker holds the two.
///
/// The rule is asked of the prefills, then of the decodes, among the
/// places the caller states for each ([`taken_ahead`]): of every such
/// worker once, ready or not. A list of which it refuses a worker and
/// takes another has the places it takes kept here, beside the call's
/// asks: the request's turn of that list goes among them, by their own
/// rotation, and it takes no turn of the list whole. A list of which it
/// refuses no worker keeps none and allocates nothing: the request takes
/// that list's turn, as a pair with no rule does. The gateway's own pair
/// selection narrows each side by the route's filter ahead of that side's
/// policy (the `admitted` test of `pair_pass` in
/// `model_gateway/src/routers/common/placement.rs`).
///
/// For a pair's own request that states a hard demand the rule is asked
/// among the workers that meet the demand ([`demands_alone`],
/// [`meeting`]), of the places the caller states: its decision is handed
/// those workers, and that selection narrows a list by a request's wire
/// and by its filter together. A rule asked of a worker the demand leaves
/// out would hold the call to a worker its decision cannot take. Where
/// such a request lends a cell, the cell's word of each list whole is cut
/// by those workers ([`cut_by`]). A fault of the walk that finds them
/// answers the call, as the decision behind the hold would answer it:
/// a list lent wrong is refused once, and counted once. A request that
/// states no demand runs no walk here, and such a list is its
/// decision's to refuse.
///
/// Where every worker of both lists meets the demand, by the lists' own
/// entries ([`both_meet`]), the demand leaves nobody out, and the request
/// is held as one that states none: by the same lines, and by its cell
/// where it lends one ([`kept_held`]). No list is walked for it. The
/// entries are read where the lists' records stand: nothing is made for
/// the test, and no fault can come of it. Lists whose records are not
/// made yet are walked as before, and so are lists an entry of which
/// fails the demand.
///
/// A list the demand left nobody is read here as one none of whose
/// workers the rule refuses. Such a call is held where the rule takes a
/// worker of the other list, or where the demand left both lists nobody,
/// and its first decision's refusal answers it with the side that
/// decision names. Under pickers that keep no order the rule is asked
/// behind that refusal, takes no worker of the list, and the refusal
/// stands with no side ([`again`]).
///
/// Where the rule takes no worker of a list, nothing is kept of either
/// list, and the decodes are not asked behind such prefills. So it is
/// where the prefills it takes pair with no decode ([`ruled`]): no
/// decision among its workers can pair. The hold says so
/// ([`Self::nobody`]). The call goes on as under a picker that keeps no
/// order: its first decision is made over the lists whole, the rule is
/// asked of both again behind it, and the answer is that routine's
/// ([`again`]). But that first decision takes no turn of a list
/// ([`asks_turnless`]): that selection asks no policy for such a request.
///
/// A list its host holds to no place, by an empty list of places beside
/// it, holds no worker for the rule to refuse and none for it to take.
/// What the rule takes of the other list is kept as for any pair, and the
/// first decision is made among those places. The call is not marked held
/// to the rule's workers ([`Self::takes_of_both`]): that decision places
/// no pair, and the routine behind it finds no worker of the list
/// ([`again`]). That selection states no places.
///
/// Nothing is asked here over lists none of whose prefills pairs with a
/// decode ([`nothing_pairs`]): no decision can pair there, whatever a rule
/// takes, and the call's first decision refuses the request with no rule
/// asked. Nor where no picker that may decide a side of the pair takes
/// turns: the rule is then asked of a decision's targets, and of the two
/// lists where no target holds ([`again`]).
#[derive(Default)]
pub(super) struct Ahead {
    /// The places of the prefills the rule takes, where it refuses one.
    prefills: Option<Vec<u32>>,
    /// The places of the decodes the rule takes, where it refuses one.
    decodes: Option<Vec<u32>>,
    /// Whether the rule was asked of both lists here and takes a worker
    /// of each: the call's first decision is then made among the rule's
    /// workers, the kept places of a list it narrows and every worker of
    /// a list it does not, and the hold marks the call held to them
    /// ([`Named::ByRule`](super::Named)). `false` wherever nothing was
    /// asked or nothing could be held, and where the host holds a list to
    /// no place: the rule takes no worker of such a list.
    pub(super) takes_of_both: bool,
    /// Whether the rule takes no worker of a list, or no prefill that pairs
    /// with a decode: nothing is kept, no decision among its workers can
    /// pair, and the call's first decision takes no turn of a list
    /// ([`asks_turnless`]). A list its host holds to no place does not
    /// say it: the rule is asked of no worker of such a list, and refuses
    /// none.
    pub(super) nobody: bool,
}

impl Ahead {
    /// Asks `request`'s rule of `lists` ahead of its call's first ask,
    /// where a picker that may decide a side of its pair takes turns.
    ///
    /// The time the rule takes here is the request's, as a single
    /// request's hold spends it: the count of `call`'s budget starts ahead
    /// of the rule's first call ([`Call::begin`]), and the call's first
    /// ask is given what the rule left ([`Call::left`]). Where nothing is
    /// asked here, no clock is read.
    ///
    /// # Errors
    ///
    /// The refusal of a list lent wrong, where the walk of a hard demand
    /// reads it ([`meeting`]): the call's answer, as its decision would
    /// answer it. A request that states no demand is refused none here.
    ///
    /// Laid into the instance of a request that lends no cell: one that
    /// states no demand is handed its hold as it was, with no result to
    /// open. The instance of a request that lends a cell calls it out of
    /// line ([`Self::apart`]).
    #[inline(always)]
    pub(super) fn of(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'_>,
        lists: &PairLists<'_>,
        call: &mut Call,
    ) -> Result<Self, Unplaced> {
        Self::either::<false>(engine, request, lists, call)
    }

    /// [`Self::of`], out of line, for the instance of a request that lends
    /// a cell: its hold reads the cell first ([`kept_held`]) and asks here
    /// only where no cell is read. The hold's lines then stand outside the
    /// lines a cell's reader runs.
    ///
    /// Over lists whole, that reader has asked the lists' entries of a
    /// request that states a hard demand, and sent it here: an entry does
    /// not meet the demand, or a list's records do not stand yet. They are
    /// not asked again: the request is held among the workers that meet
    /// its demand ([`Self::among`]).
    ///
    /// # Errors
    ///
    /// [`Self::of`]'s.
    #[inline(never)]
    pub(super) fn apart(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'_>,
        lists: &PairLists<'_>,
        call: &mut Call,
    ) -> Result<Self, Unplaced> {
        Self::either::<true>(engine, request, lists, call)
    }

    /// The lines of [`Self::of`], and of [`Self::apart`] under `READ`: the
    /// hold behind a cell's reader. A pair's own request that states a
    /// hard demand is held as one that states none where both lists'
    /// records stand and every worker of both meets the demand
    /// ([`both_meet`]), and among the workers that meet it else
    /// ([`Self::among`]). Under `READ` a request over lists whole was
    /// asked that by the reader, and is not asked it again. Laid into each
    /// of the two.
    #[inline(always)]
    fn either<const READ: bool>(
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'_>,
        lists: &PairLists<'_>,
        call: &mut Call,
    ) -> Result<Self, Unplaced> {
        let spec = engine.document.spec.engine();
        if !spec.pair_turns_for(request.model) || nothing_pairs(lists) {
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
    /// and its caller states no place, the rule's word is the cell's, cut
    /// by those workers ([`cut_by`]): the rule is asked of a list where
    /// the cell holds no word of it yet ([`kept_ahead`]). The count of the
    /// call's budget starts here, ahead of the walk, with no cell read and
    /// where the cell does not hold the rule's word of each list yet: the
    /// rule may then be asked on this call, and the walk ahead of it is
    /// the request's time too. So it is over a cell whose decodes are
    /// never asked, behind prefills none of which pairs with a decode:
    /// each such request reads one clock here. A request that reads the
    /// rule's word of both lists reads no clock for it. A fault of the
    /// walk answers the call. Out of line: a request that states no
    /// demand runs none of it, nor does one whose demand every worker of
    /// both lists meets by the lists' entries where their records stand
    /// ([`both_meet`]).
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
        // The rule is asked on this call with no cell read, and may be
        // where the cell does not hold its word of each list yet: the walk
        // ahead of such an ask is the request's time too, and the count
        // starts here. A cell that holds both words is read with no clock.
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
    /// prefills none of which pairs with a decode. Laid into each of its
    /// sites: a request that states no demand runs the lines it ran.
    #[inline(always)]
    fn kept(
        lists: &PairLists<'_>,
        prefills: Option<Vec<u32>>,
        decodes: impl FnOnce() -> Option<Vec<u32>>,
    ) -> Self {
        // Of the prefills it takes, none pairs with a decode: so it is
        // where it takes no prefill.
        let pairs_nowhere = |taken: &[u32]| ruled(lists, taken).next().is_none();
        // Nothing is kept, and the call's first decision takes no turn of a
        // list.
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
        // A list of no place: the rule refuses a decode and takes none.
        if decodes.as_deref().is_some_and(<[u32]>::is_empty) {
            return nobody();
        }
        // A list its host holds to no place: the rule refuses no worker of
        // it and takes none. What is kept of the other list stands, and
        // the call is not marked.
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
    /// [`Ahead::takes_of_both`], by the cell's word of the two lists: the
    /// hold marks such a call held to the rule's workers.
    pub(super) takes_of_both: bool,
    /// [`Ahead::nobody`], by the cell's word of the two lists: nobody the
    /// rule takes can be paired, nothing is held, and the call's first
    /// decision takes no turn of a list ([`asks_turnless`]).
    pub(super) nobody: bool,
}

/// The hold of a request that lends a cell with its rule
/// ([`PlaceRequest::admits_kept`]): what [`Ahead::of`] and
/// [`Ahead::held`] answer, with each list's places read of the cell.
/// `None` where no cell is read here: the request lends none, or its
/// caller states a place of either list, and a cell keeps the rule's word
/// of a list whole. Nor is one read here for a pair's own request that
/// states a hard demand ([`demands_alone`]) which a worker of its lists
/// may fail: the hold reads its cell, and cuts the cell's word by the
/// workers that meet the demand ([`Ahead::apart`]).
///
/// Where both lists' records stand and every worker of both meets such a
/// demand, the demand cuts no word of the cell, and the cell is read as
/// for a request that states none ([`kept_met`]).
///
/// Laid into each of its sites: a request that states no demand runs the
/// lines it ran, and the lines of one that states a demand stand apart.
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
///
/// Out of line: a request that states no demand runs none of it. The
/// entries are asked in this function's own lines ([`both_meet_here`]),
/// and what follows a yes is one function, called last ([`begun_kept`]).
/// With the test behind a call of its own and the cell's reader in this
/// function, a request whose demand a worker fails paid 24 instructions
/// more here, and one whose demand both lists meet 21, counted with
/// Callgrind.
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

/// [`kept_met`] behind its test: the cell's reader ([`read_kept`]), for a
/// request whose hard demand every worker of both lists meets.
///
/// The count of the budget starts where that hold starts it for such a
/// request ([`Ahead::among`]): where the rule may be asked here and the
/// cell does not hold its word of each list yet. Out of line: a request
/// whose demand a worker fails runs none of it.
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
    if !holds_both(cell) && spec.pair_turns_for(request.model) && !nothing_pairs(lists) {
        call.begin(request);
    }
    read_kept(engine, request, lists, cell, call)
}

/// [`Ahead::of`]'s tests, in its order, over the places `cell` keeps of
/// each list ([`kept_ahead`]), and the lists [`Ahead::held`] answers of
/// them: the rule is asked of a list where the cell holds no word of it
/// yet, and of neither list again while the cell stands. Where the kept
/// places leave no prefill that pairs with a decode, or no decode, the
/// answer says that nobody can be paired, as the hold's does
/// ([`Ahead::nobody`]). A cell is read where no place is stated, so no
/// list is held to no place here: a rule that passes the three tests
/// takes a worker of each list. Out of line: a request that lends no
/// cell runs none of it.
#[inline(never)]
fn read_kept<'w>(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'w>,
    cell: &'w RuleCell,
    call: &mut Call,
) -> Kept<'w> {
    let spec = engine.document.spec.engine();
    if !spec.pair_turns_for(request.model) || nothing_pairs(lists) {
        return Kept::default();
    }
    // Nothing is held, and the call's first decision takes no turn of a
    // list.
    let nobody = || Kept {
        nobody: true,
        ..Kept::default()
    };
    let prefills = kept_ahead(request, lists.prefill, &cell.prefills, call);
    // Of the prefills it takes, none pairs with a decode: so it is where
    // it takes no prefill.
    if prefills.is_some_and(|taken| ruled(lists, taken).next().is_none()) {
        return nobody();
    }
    let decodes = kept_ahead(request, lists.decode, &cell.decodes, call);
    // A list of no place: the rule refuses a decode and takes none.
    if decodes.is_some_and(<[u32]>::is_empty) {
        return nobody();
    }
    // Where the rule narrows neither list, the request's own lists stand.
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
/// cell its request lends ([`RuleCell`]): the rule is asked where the
/// side holds no word yet, and its answer is kept there. The ask is made
/// outside the cell, so two requests that come at once both ask, and
/// neither waits for the other.
///
/// The time the rule takes where it is asked is the request's, as a
/// hold's is with no cell ([`Ahead::of`]): the count of `call`'s budget
/// starts ahead of the ask ([`Call::begin`]). A request that reads a word
/// that stands spends none of its budget here, and no clock is read.
///
/// A build with debug assertions asks the rule again where a word
/// stands, and holds the word to the answer: a host whose rule turned
/// under its cell broke its promise.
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

/// An ask of a call for a pair over `lists`, lent `lent` ([`ask`]), and
/// the asks of the call behind it: where no target of an ask holds, the
/// call's next ask answers in its place ([`again`]), three asks a call at
/// most ([`Call::again`]), and no worker for the request behind the last.
/// An ask that sheds the request or says the wait goes there too, where a
/// rule may change its answer ([`goes_to_the_rule`]).
///
/// A pair held to the prefill its request names is asked so over its lists
/// with that prefill's place beside them
/// ([`target::pair`](super::target::pair)): a rule the request states is
/// then asked of that place alone. One held to the two workers it names
/// is the call's one decision: no ask follows it ([`again`]).
///
/// A pair held ahead of its first ask to the workers its rule takes is
/// asked so too, over its lists with the rule's places beside them
/// ([`held_first`]): the routine behind an ask then asks the rule of those
/// places alone, and acts on no word of a list that decision counted.
/// Where the rule takes a worker of each list, an ask's shed or wait
/// answers such a call as it is ([`again`]).
///
/// A pair nobody can take has its first ask made by the instance whose
/// picks take no turn of a list ([`asks_turnless`]): that ask's decision
/// is made over the lists whole. The asks behind it are held to the
/// rule's places, and are made by the instance that says no word. Where
/// one of them places the request, among workers the rule takes that
/// stand over their thresholds, its picks take the turn the gateway's own
/// pair selection takes there: that selection asks its prefill policy once
/// for a request whose admitted decodes stand over their thresholds alone
/// (`pair_pass` in `model_gateway/src/routers/common/placement.rs`).
///
/// `RULE` is each ask's, and `TURNLESS` the first's ([`ask`]): a request
/// that may state a rule is asked by the instance that asks it.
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
/// goes to the call's routine behind an ask ([`again`]), which asks the
/// rule the request states: the one test for a pair's asks and for an
/// encode request's, over the pair's two lists (`lists`).
///
/// For a call held ahead to the workers its rule takes of both lists
/// ([`Named::ByRule`](super::Named)), the routine returns a shed as it
/// is, and the wait goes there for no such call: what is said below of a
/// next decision is every other call's.
///
/// A shed as saturated goes there, behind whichever ask: the decision
/// judged the overload over the lists it was lent, which a rule may
/// narrow. So does the shed with no endpoint of a call's first ask, where
/// the request states a rule and the shed names a side of the pair: that
/// decision judged the lists whole, and a
/// decision among the rule's workers may pair where it did not. Workers
/// that stand in the whole lists, and that the rule refuses, keep the
/// pair's default from the workers the rule takes: among those alone the
/// default crosses a liveness doubt. The gateway's own pair selection
/// narrows its lists by the route's filter ahead of every judgment of a
/// worker (the `admitted` test of `pair_pass` in
/// `model_gateway/src/routers/common/placement.rs`). Under no rule, and
/// behind a later ask, a shed with no endpoint answers the call: the rule
/// narrows nothing there.
///
/// It answers the call too for a request that hands three lists and
/// states a hard demand ([`PlaceRequest::demands`]). Its first decision
/// is handed a part at the encode door (`PairPools::part`), the workers
/// that meet the demand, and asks no question of its shed. So such a
/// request's shed with no endpoint is answered as it was before the
/// question stood: it does not go to the rule. A pair's own request that
/// states a hard demand is held to no part ([`demands_alone`]): its
/// decision asked its question among the workers that meet the demand,
/// and its shed goes to the rule as one's that states none.
///
/// The wait for a prefill's room that a call's first ask says
/// ([`Unplaced::PrefillsFull`]) goes there too, for a pair that names no
/// worker, or that names its decode alone where no prefill the rule takes
/// opens the pair: its number is not read. It goes there where the
/// request states a rule and a prefill of the lists pairs with a decode:
/// the rule is asked before the call waits. Where it takes no worker of a
/// list the request is shed. Else the next decision, made among the
/// rule's workers, answers the call: the wait again where the rule's
/// prefills stand at their limit. A call none of whose budget is left
/// behind the rule's calls makes no such decision: the budget's shed
/// answers it ([`ask`]). A hard demand does not keep the wait:
/// the reason above is the shed with no endpoint's alone. An encode
/// request's wait goes there as its pair's does, with an item and with
/// none. That selection counts a prefill only while its filter takes it,
/// and reads the prefills' limit behind that (`eligible` and the limit's
/// test in `pair_pass`).
///
/// Three calls keep that wait, with no rule asked behind it. A call held
/// ahead to the workers its rule takes of both lists waits for a prefill
/// the rule took ahead of its first decision ([`held_first`]). A call held
/// to a worker its request names ([`super::Named`]) had the rule asked of
/// each available worker of both lists where its pair was counted, ahead
/// of its first decision ([`target::pair`](super::target::pair)): the
/// prefill it waits for is one the rule took there. A pair whose decode's
/// side alone reads the name, where a prefill the rule takes opens it, is
/// held to the rule's prefills ahead of its first ask, and its call then
/// stands one ask on: no ask of it is a first ask here.
///
/// A shed with no endpoint that names no side answers the call too: a
/// pair's refused ahead of both lists, and one an encode request's own
/// pass makes, for its encoders or for an item.
///
/// So does one made where no prefill of the lists pairs with a decode
/// ([`nothing_pairs`]), with its stage and its side: no rule changes
/// that, and no decision among a rule's workers could pair. The rule is
/// not asked behind it. That selection answers a list with no worker,
/// and lists where nothing pairs, whatever its filter takes: its tests
/// of the lists whole stand first in `pair_pass`.
///
/// Inlined into the two asks that read it. Out of line, an ask that
/// places a pair copies its placement once more on its way out.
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
        // The wait of a call's first ask, under a rule: the rule is asked
        // before the call waits. A call held to a worker its request
        // names had the rule asked where its pair was counted.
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
fn nothing_pairs(lists: &PairLists<'_>) -> bool {
    let mut prefills = (0..).take(lists.prefill.workers.len());
    lists.decode.workers.is_empty() || !prefills.any(|place| pairs(lists, place))
}

/// The prefills a rule takes that pair with a decode ([`pairs`]), of the
/// prefills at the places `taken`, in the list's order. A rule that takes
/// only prefills which pair with no decode takes none of that selection's
/// prefills. The call answers such a rule as one that takes no prefill
/// behind a shed over the prefills ([`again`]), and reads no such prefill
/// for a shed that stands ([`stands`]).
fn ruled<'a>(lists: &'a PairLists<'_>, taken: &'a [u32]) -> impl Iterator<Item = u32> + 'a {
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
fn demands_alone(request: &PlaceRequest<'_>) -> Demands {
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
#[inline]
fn demanding_alone(request: &PlaceRequest<'_>) -> bool {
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
fn both_meet(engine: Loaded<'_, '_>, request: &PlaceRequest<'_>, lists: &PairLists<'_>) -> bool {
    both_meet_here(engine, request, lists)
}

/// [`both_meet`] in its caller's own lines: one read of each list's cell
/// and one judgement of its entry. A caller that stands out of line
/// itself takes it so ([`kept_met`]), and asks the two lists behind no
/// call.
#[inline(always)]
fn both_meet_here(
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
fn holds_both(cell: &RuleCell) -> bool {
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
/// request names ([`target::pair`](super::target::pair)): the rule is
/// asked among the workers that meet the demand, and a number counts no
/// other.
///
/// The reads may be the lists' first, and so the fill of their cells: they
/// stand under the engine's catch, as a decision's do.
///
/// # Errors
///
/// The refusal of a list lent wrong, as a decision reports it.
pub(super) fn meeting<'m>(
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
fn cut_by(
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
#[cold]
#[inline(never)]
fn stands(lists: &PairLists<'_>, taken: &[u32], word: ShedOver) -> Option<PairSide> {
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

/// The call's next ask (`next`) behind one none of whose targets held, or
/// that shed the request (`shed`: as saturated, a first ask's shed with
/// no endpoint for a side under a rule, or the wait a first ask says under
/// one, [`goes_to_the_rule`]), which was lent
/// `lent` ([`asks`]). Behind the call's first ask, a rule the request
/// states is asked of the two lists first, while the call holds no
/// decision ([`hold_to_rule`]): of the prefills, then of the decodes,
/// among the places the caller states for each. It is asked whether it
/// refused a side of the first decision or the sides were not ready: a
/// side that is not ready is not asked of it, so a decision none of whose
/// sides is ready learns nothing of the rule.
///
/// A call held ahead of its first ask to the workers its rule takes of
/// both lists ([`Named::ByRule`](super::Named), written by the hold,
/// [`held_first`]) keeps an ask's shed: the routine returns it at once.
/// The rule was asked of both lists ahead of that call's first decision,
/// which judged the workers it takes and no other. Asked again it would
/// take the same workers, and a decision among them would answer the
/// same. Behind an ask of such a call none of whose targets holds, the
/// routine goes on as for any call.
///
/// The asks behind that one are lent the request's own lists with each
/// side's places set to the workers the rule takes
/// ([`PairLists::prefill_places`], [`PairLists::decode_places`]): the
/// lists stay the caller's, with their cells and their classes. The
/// places live here, beside those asks: a call keeps none of a pair's. A
/// request that states no rule keeps no places, and each of its asks is
/// lent its lists as they stand. Out of line: a pair whose first ask
/// takes a target runs none of it.
///
/// One routine for a pair and for an encode request that carries items
/// ([`super::encode`]): `lists` are the pair's two, of a pair's lists or
/// of an encode request's three, and `next` is the caller's own ask, which
/// this routine is handed and does not name. The rule is asked of the
/// pair's two lists and of no encoder, and the encoders' list is lent as
/// it stands. An encode request comes here too where an encoder could not
/// be sent to: its pair is then decided among the rule's workers as well.
/// A shed as saturated made over its encoders comes here and stands,
/// ahead of the rule: the rule is asked of no encoder, so it narrows
/// nothing that decision judged over. A shed with no endpoint made for
/// them answers the call ahead of this routine ([`goes_to_the_rule`]).
///
/// A decision judges the overload over the lists it is lent: a worker
/// under its thresholds that the rule refuses, and that no decision
/// names, keeps a list from being wholly over them, and the decision
/// sheds the request. Held to the rule's workers, the next decision
/// judges it over those alone. Under a document that sheds a list
/// wholly over its thresholds that decision sheds again, and its shed
/// stands. A shed stands where the rule is not asked here: behind a
/// later ask, and under no rule.
///
/// Where the rule takes no worker of a list, no decision can be made
/// among its workers. The first decision's shed as saturated is then the
/// call's answer in two cases, and in both that decision said a list: its
/// own word of the list it shed over ([`shed_over`]), which it says under
/// a document that sheds a list wholly over its thresholds, where the
/// gateway's own selection would read that list so too. A prefill that
/// pairs with no decode is no prefill of the rule's in either
/// ([`ruled`]). The rule takes no prefill, and the decision shed over the
/// prefills: the decodes are then not asked. Or the rule takes a prefill
/// and no decode, and its prefills let the shed stand ([`stands`]): one
/// of them can take the request and the decision shed over the decodes,
/// or none can, one is ready and every ready one is over its thresholds.
/// The shed that stands names the side of the list that selection
/// judges: the decision's own side, but the prefill side where none of
/// the rule's prefills can take the request, whichever list the decision
/// said. In every other case but the one below the request is shed with
/// no endpoint: by the first decision's own shed where that decision shed
/// it so, with no side, and else under `admits`, as it is behind a first
/// decision that picked, behind one that said no list and behind one that
/// said the wait. Either shed
/// takes the list's side for a pair held to its named prefill alone (the
/// last paragraph).
///
/// Where the rule takes a prefill and no decode and no shed as saturated
/// stands, one decision more is held to the rule's prefills, with no
/// decode lent: behind a first decision that picked, behind one that shed
/// the request with no endpoint, behind one that said the wait, and
/// behind a shed as saturated that does not stand.
/// Under a document that sheds a list wholly over its thresholds it may
/// shed the request as saturated over the rule's prefills that pair with
/// a decode, and that shed is the call's answer, for the prefill side. It
/// does where they are so and none of them stands under the prefill
/// side's hard filters, its limit set aside. Under a side that lists no
/// overload veto, one over its thresholds may stand, and the answer
/// stays as it was. Any other shed
/// of it leaves the answer as it was: under a document that steers no shed
/// of a pair is saturated, and the binding's word is a decision's to say.
/// An encode request's decision judges its encoders first: a shed as
/// saturated it makes over them leaves the answer too.
/// A wait it says leaves the answer too: the request waits for no prefill
/// whose decodes the rule refuses.
/// A refusal of it that is no shed is the call's answer, as behind any
/// ask: a decision that panics is answered as refused.
/// The gateway's own selection judges the rule's prefills first where
/// none of them can take the request, and answers its overload shed for
/// the prefill's role (`pair_pass` in
/// `model_gateway/src/routers/common/placement.rs`, where no prefill is
/// eligible). A request held to a part of a list is asked no such
/// decision. The rule is asked no more for that decision: it was asked of
/// both lists ahead of it.
///
/// Where no decision more answers, a first decision's shed with no
/// endpoint stands, under places its host states too: that decision judged
/// the lists it was handed
/// whole, and the gateway's own selection judges every worker of a list
/// on its wire where its filter takes none of them (`admitted_pool`).
/// The stage it names is the
/// decision's. It names no side, a pair held to its named prefill alone
/// apart: the rule narrowed
/// the lists that decision judged, and the caller judges the rule's
/// lists, as it does behind a shed under `admits`. One made where no
/// prefill of the lists pairs with a decode does not come here: it
/// answers the call with its side, and the rule is not asked behind it
/// ([`goes_to_the_rule`]). Nor does one of a request that hands three
/// lists and states a hard demand.
///
/// A request held to a part of a list keeps the shed under `admits` in
/// both cases: one whose host states places of the prefills or of the
/// decodes ([`PairLists::prefill_places`],
/// [`PairLists::decode_places`]), and one that hands three lists and
/// states a hard demand ([`PlaceRequest::demands`]), whose door hands its
/// pair a part. The places hand the decision the workers at them, so a
/// list the decision counted may be a part. The call acts on no word of
/// the prefills or the decodes for such a request: a word of the list
/// that stayed whole goes too, and so does one of a list whose places
/// name every worker. The gateway's own selection states no places.
///
/// A pair's own request that states a hard demand is held to no part
/// ([`demands_alone`]). Its decision counted the workers that meet the
/// demand. That selection holds such a need in its wire and its filter,
/// and judges those very workers where one of the list is on the
/// request's wire (`admitted_pool`). So the call acts on the decision's
/// word of a list, asks the rule among the workers that meet the demand
/// ([`meeting`]), and asks its one decision more. Where no worker of a
/// list is on the wire that selection judges the list whole, which no
/// decision of this call is handed: the two part there.
///
/// A shed made over the encoders stands for such a request as for any,
/// ahead of this test. Places of the encoders alone
/// ([`EncodeLists::encoders_places`]) hold an encode request to no part
/// of its pair's two lists, and nor does its encode pass. Where the pass
/// leaves a prefill or a decode out, it holds its pair's decision to the
/// workers it admits, as that decision's places, and the call acts on
/// the decision's word of a list: the gateway's own selection judges the
/// workers its filter takes. Where that filter takes none of a list it
/// judges the list whole, which the call does not.
///
/// The gateway's own pair selection answers its overload shed in both
/// cases, and over the lists as the decision counted them the shed stands
/// in no case where it answers that it has no worker. It judges one list:
/// the prefills where no prefill the rule takes can take the request, and
/// else the decodes. It judges that list over the rule's workers of it, and
/// whole where the rule takes none of it
/// (`model_gateway/src/routers/common/placement.rs:2866-2884`, `:2909-2936`
/// and `:1831-1852`, on main `56773d28d`). A worker that is not ready is no
/// part of a list's overload there, and one under a liveness doubt is
/// (`model_gateway/src/routers/common/overload.rs:58-74`).
///
/// One read behind the rule is fresh, in the second case: the state of
/// the prefills the rule takes that pair with a decode, in the list's
/// order and up to the first that can take the request ([`stands`]),
/// whether the decision counted them or not. One of them that is ready,
/// under no hold, and came under its thresholds since the decision keeps
/// no shed over the prefills. The decision's count of each list is not
/// read again: a decode, or a prefill the rule does not take, whose state
/// changes behind the decision leaves the answer as it is, though that
/// selection asks its filter first and judges the list behind it
/// (`:2866-2884`). A second read here would only move that instant.
///
/// A pair held to the two workers its request names
/// ([`target::pair`](super::target::pair)) is asked no second time: behind
/// a worker it cannot send to it has no worker, and its shed stands.
///
/// A pair held to the prefill its request names alone is asked as any
/// pair is, its rule of that one place. Where the rule then takes no
/// worker of a list, the shed the call ends on names that list's side:
/// the prefills' where the rule refuses the named prefill, and the
/// decodes' where it takes that prefill and no decode. No decode is
/// asked behind a refused prefill, so a rule that refuses both names the
/// prefills' side. Its caller sheds the request under the worker's name
/// on that side. The gateway's own selection asks the rule at other
/// reads, and of every prefill it can pair: it can place the pair, or
/// refuse for the other role. Behind a refused named prefill it judges
/// the prefills left, and can place the pair on one of them, by its
/// fallback over a veto too. Where one of them is open and none pairs
/// with an open decode, it refuses for the decode's role, unless that
/// fallback finds a pair.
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
    /// `pair` with each side's places beside its list.
    fn held<'w>(pair: PairLists<'w>, prefills: &'w [u32], decodes: &'w [u32]) -> PairLists<'w> {
        PairLists {
            prefill_places: Some(prefills),
            decode_places: Some(decodes),
            ..pair
        }
    }
    match call.named {
        super::Named::Both => return Err(shed.unwrap_or(Unplaced::NoWorkers)),
        // A call held ahead to the workers its rule takes of both lists:
        // the decision that shed it judged those workers alone, and its
        // answer stands with no rule asked.
        super::Named::ByRule => {
            if let Some(shed) = shed {
                return Err(shed);
            }
        }
        super::Named::Neither | super::Named::Prefill => {}
    }
    let (mut prefills, mut decodes) = (None, None);
    // What the call answers where one decision more, held to the rule's
    // prefills alone, sheds no request over them.
    let mut unjudged = None;
    // The rule is asked of a list once a call: behind the first ask.
    if call.spent.get() == 0 {
        // The list the first decision shed the request over as saturated,
        // by that decision's own word, which stands behind such a shed
        // alone. Read ahead of the rule: a rule may place a request on
        // this thread, and that decision writes its own word.
        let saturated = |shed: &Unplaced| reason_of(shed) == Some(ShedReason::Saturated);
        let over = shed.filter(saturated);
        let over = over.and_then(|shed| Some((shed, shed_over()?)));
        // The rule is asked of no encoder: a shed made over the encoders
        // stands, and no rule is asked behind it.
        if let Some((shed, ShedOver::Encoders)) = over {
            return Err(shed);
        }
        // The places its host states for the prefills or the decodes hand
        // the decision the workers at them, and the encode door hands a
        // pair a part behind a hard demand. A list the decision counted
        // may then be a part: no word of the prefills or the decodes is
        // acted on for such a request. A pair's own request that states
        // a hard demand is held to none.
        let demands = demands_alone(request);
        let whole = request.demands == demands
            && lists.prefill_places.is_none()
            && lists.decode_places.is_none();
        let over = over.filter(|_| whole);
        // The rule is asked among the workers that meet such a demand,
        // as the request's decision holds it.
        let mut meets = [Vec::new(), Vec::new()];
        let among = if request.admits.is_some() {
            meeting(engine, demands, lists, &mut meets)?
        } else {
            [lists.prefill_places, lists.decode_places]
        };
        let prefill = lists.prefill;
        // A first decision's shed with no endpoint, which stands where
        // the rule takes no worker of a list, and names no side there: the
        // rule narrowed the lists that decision judged.
        let no_endpoint = shed.filter(|shed| reason_of(shed) == Some(ShedReason::NoEndpoints));
        let no_endpoint = no_endpoint.map(|shed| sided(shed, None));
        // A pair held to the prefill its request names alone is shed on
        // the side of the list the rule takes no worker of, the named
        // prefill's first: no decode is asked behind its refusal.
        let names_prefill = call.named == super::Named::Prefill;
        let emptied = |list: PairSide| names_prefill.then_some(list);
        let asked = hold_to_rule(request, Some(prefill), among[0], &mut prefills);
        if let Err(none) = asked {
            // The rule takes no prefill: a shed made over the prefills
            // stands.
            return Err(match over {
                Some((shed, ShedOver::Prefills)) => shed,
                _ => sided(no_endpoint.unwrap_or(none), emptied(PairSide::Prefill)),
            });
        }
        // The rule takes prefills, and none that pairs with a decode: it
        // is answered as one that takes no prefill ([`ruled`]). A shed made
        // over the prefills stands, and the decodes are not asked.
        let taken = prefills.as_deref().unwrap_or_default();
        if let Some((shed, ShedOver::Prefills)) = over {
            if ruled(lists, taken).next().is_none() {
                return Err(shed);
            }
        }
        let asked = hold_to_rule(request, Some(lists.decode), among[1], &mut decodes);
        if let Err(none) = asked {
            // The rule takes a prefill and no decode: the shed stands by
            // what the rule's prefills are, for the side they say
            // ([`stands`]).
            let side = over.and_then(|(_, word)| stands(lists, taken, word));
            if let (Some((shed, _)), Some(_)) = (over, side) {
                return Err(sided(shed, side));
            }
            let told = sided(no_endpoint.unwrap_or(none), emptied(PairSide::Decode));
            // No shed stands. One decision more is held to the rule's
            // prefills, with no decode lent, for a request held to no
            // part of a list: the binding's word of such a list is a
            // decision's to say.
            if !whole {
                return Err(told);
            }
            unjudged = Some(told);
            decodes = Some(Vec::new());
        }
    }
    // A shed stands where the rule was not asked here: behind a later ask,
    // and under no rule.
    if let (Some(shed), None) = (shed, &prefills) {
        return Err(shed);
    }
    let lent = match (request.lists, &prefills, &decodes) {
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
        // No places were found here: the next ask is lent what this one was.
        _ => *lent,
    };
    // The next ask's answer is the call's, returned as it is made: a
    // placement is not moved once more on its way out.
    let Some(told) = unjudged else {
        return call.again(|call| next(&lent, call));
    };
    // The decision held to the rule's prefills alone: its shed as saturated
    // over them is the call's answer, and no other shed of it is. Lent no
    // decode, its question finds no decode to count. An encode request's
    // decision judges its encoders first, and says so where it sheds over
    // them: that shed is no word of the rule's prefills.
    match call.again(|call| next(&lent, call)) {
        // A refusal of that decision is the call's, as behind any ask: a
        // decision that panics is answered as refused.
        Err(refused @ Unplaced::Refused(_)) => Err(refused),
        Err(judged)
            if reason_of(&judged) == Some(ShedReason::Saturated)
                && shed_over() != Some(ShedOver::Encoders) =>
        {
            Err(judged)
        }
        // No decode was lent, so that decision places no pair. Were one
        // placed, its guard ends the pick's lease as it is dropped here.
        Err(_) | Ok(_) => Err(told),
    }
}
