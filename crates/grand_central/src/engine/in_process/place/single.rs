//! A single request's asks: the first ask of a call for a request over one
//! list ([`single`], and [`ruled`] for one that states its route's rule),
//! the ask itself ([`ask`], [`ask_seeded`]), and what a document asks
//! ahead of the request's maker.
//!
//! Ahead of its maker a request may be asked its place ([`place_ahead`]),
//! and by the document's word its draw, a key or the place that owes its
//! send ([`drawn_ahead`], [`key_ahead`], [`owing_ahead`]). A request that
//! such an ask answers is not made. The placing call tests the document's
//! word and hands the request to the ask it names ([`InProcess::place`]).
//!
//! A pair's asks stand in [`super::pair`], an encode request's in
//! [`super::encode`], and the ask of a request that names its worker in
//! [`super::target`]. The walk, the holds and the charge of a made request
//! stay with the placing call, and these asks read them there.
//!
//! [`InProcess::place`]: crate::engine::in_process::InProcess::place

use std::{cell::Cell, sync::Arc, time::Instant};

use smg_worker::{identity::basic::Worker, runtime::RoutingState};

use super::{
    admitted, asked_on, asks_on, decide, hold_ahead, hold_to_rule, named, picked, raise, sendable,
    walk, worker_picked,
};
use crate::{
    document::{spec::AppliedSpec, DerivedKey},
    engine::{
        decision::{Decision, Target, ADMITS},
        decision_engine::{AlonePick, DecisionRefused, RequestMaker},
        demands::Demands,
        framework::{AloneAsks, OwnPicker, DRAW_FROM},
        in_process::{
            call::{Call, ASKED_AGAIN},
            lists::LentList,
            made::{ready, Made},
            request::{matched_of, plain_of, ByKeptName, PlaceRequest},
            single::Ahead,
            unplaced::Unplaced,
            Loaded, RuledBehind,
        },
        prompt_hashes::{prompt_bytes_of, prompt_tokens_of},
        records::worker_rank,
        view::{Phase, RequestFacts, WorkerId},
    },
    fresh_seed,
    tracking::{
        placement::{Followed, Unleased},
        rank_credit::SendSize,
        DecisionGuard, Encoders, Placement,
    },
    Draw,
};

/// The send a placement of `request` owes under no lease
/// ([`Placement::taken`]), behind the pointer of its encoders
/// ([`Encoders::owing`]): `engine`'s door, the `rank` of the target taken,
/// and what the request states of the send at `now`, the decision's
/// instant. That is the size a lease of the request's bare facts states
/// ([`Made::bare`]: its tokens, and its text's bytes where it states
/// none), and `now` on the engine's clock, the instant such a lease is
/// issued at: a count of sends is so handed what the lease's dispatch
/// would hand it. A lease of the request made would state the same two:
/// its facts take the size from the prompt and the instant from the
/// decision. It reads the request and nothing of its making: the walk
/// asks it while the call's record of its misses is lent. Out of line, in
/// one call: the ask of a request whose placement owes no send keeps its
/// body.
///
/// `counted` is `now` on the engine's clock as the decision wrote it into
/// its facts, where its caller holds that count: the number a lease of the
/// decision would carry, and the one the clock counts of `now`, made once
/// ([`Dated`]). `None` counts the instant here. Counted here for every send
/// owed, the clock's subtraction alone ran 36 instructions a decision,
/// counted with Callgrind.
///
/// [`Dated`]: crate::engine::in_process::made::Dated
#[inline(never)]
pub(super) fn owing(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    now: Instant,
    counted: Option<u64>,
    rank: (WorkerId, u16),
) -> Encoders {
    debug_assert!(
        counted.is_none_or(|counted| counted == engine.clock.micros(now)),
        "a decision's facts state its instant as the engine's clock counts it"
    );
    let prompt = request.prompt;
    let tokens = prompt_tokens_of(prompt.tokens);
    let stated = Unleased {
        size: SendSize::stating(tokens, prompt_bytes_of(prompt.tokens, prompt.text)),
        issued_micros: counted.unwrap_or_else(|| engine.clock.micros(now)),
    };
    Encoders::owing(engine.object, rank, stated, now)
}

/// An ask's answer where the place `pick` names is its request's whole
/// answer ([`ask_seeded`]), under a document whose counts of sends take a
/// lease's dispatch
/// ([`FirstAsk::owes_sends_unadmitted`](super::super::first_ask::FirstAsk)): the
/// placement on the worker at the place, which owes its send ([`owing`]).
/// The send names the worker as the lease of a noted pick names it
/// ([`single::noted`](super::super::single::noted)): by the id the list's records
/// hold for the place ([`named`]), at the rank its registration states
/// ([`worker_rank`]). It is dated at `dated`, the instant the pass read,
/// and at this call's own where the pass read none: a place dates nothing.
/// `key` is the routing value the placement names.
///
/// Where the document's counts of sends serve its admissions' load limits
/// alone
/// ([`FirstAsk::sends_serve_load_limits`](super::super::first_ask::FirstAsk::sends_serve_load_limits)),
/// a load limit reads a send over the workers its pools ever took, and over
/// no other. A list that names none of them moves no load limit
/// ([`PoolMembers::listed`](super::super::PoolMembers::listed)): its placement
/// owes no send, and names its worker and its key alone. `ASK` says that
/// this call asks the list that word, on the value it finds for the
/// worker's id: so the pick inside a decision's pass is asked. The pick
/// ahead of a request's maker asked it on the value its pick read
/// ([`owing_pick`]), and comes here for a placement that owes its send.
///
/// A worker its route's rule refuses joins the ones the call missed, the
/// rule is asked of the list, and the call's next ask answers, as that
/// ask's own arm has it for a pick whose record stands: the rule is asked
/// on of no list under a document that takes a word on a lease
/// ([`asks_on`]).
///
/// Out of line: a place of a document that counts no send pays one test of
/// that document's word, ahead of this call.
///
/// # Errors
///
/// [`Unplaced::NoWorkers`] where the list holds no worker at the place,
/// and what the call's next ask answers behind a worker the rule refuses.
#[inline(never)]
fn placed_owing<'a, const RULE: bool, const ASK: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
    pick: AlonePick,
    key: Option<&'a str>,
    dated: Option<Instant>,
) -> Result<Placement<'a>, Unplaced> {
    let worker = worker_picked(engine, list, pick).ok_or(Unplaced::NoWorkers)?;
    // A worker was picked, so a list is lent. Its value holds the records
    // that name the worker ([`named`]) and the list's word of its sends.
    let members = engine.members_of(list.ok_or(Unplaced::NoWorkers)?);
    let records = members.records(&engine.document.spec, &engine.clock);
    let id = records.ids().get(pick.place as usize).copied();
    let id = id.ok_or(Unplaced::NoWorkers)?;
    if RULE && !admitted(request, worker.as_ref()) {
        call.missed.push(id);
        hold_to_rule(request, list, None, &mut call.admitted)?;
        return call.again(|call| ask::<RULE, false>(engine, request, list, call));
    }
    let mut placement = Placement::alone(Arc::clone(worker), engine.label_at(pick.profile));
    placement.routing_key = key;
    if ASK && engine.document.first_ask.sends_serve_load_limits && !members.listed(engine) {
        return Ok(placement);
    }
    let now = dated.unwrap_or_else(Instant::now);
    // A place dated no records: its instant is counted here.
    let rank = (id, worker_rank(worker.as_ref()));
    placement.encoders = owing(engine, request, now, None, rank);
    Ok(placement)
}

/// The first ask of a call for a single request over `list`, under a
/// document that asks such a request's place first
/// ([`SingleFirst::Place`]). The place of a plain request that states no
/// route's rule ([`plain_of`], [`PlaceRequest::admits`]) is picked ahead
/// of the request's maker ([`Made`]), which is not built for it. The pick
/// is the request's whole answer: no decision is made, and no clock read
/// but a budget's.
///
/// The pick runs under the engine's catch, as a decision does: a picker
/// that panics costs its request alone, and so does a list lent with
/// facts of another count than its workers
/// ([`DecisionRefused::Faulted`]).
///
/// Every other request is asked as under any document. One that is not
/// plain is asked a decision at once ([`single`]), but for one that a hard
/// demand its whole list meets keeps from plain: it is placed as a plain
/// one ([`not_plain`]). One that states a rule
/// is asked its decision ahead of this ask, by the call's own test
/// ([`placed_under`]), and never comes here: where its rule is asked is
/// its call's asks' to say. One whose pick keeps nobody is asked its
/// first decision behind the pick ([`behind_pick`]), which asks no pick
/// again: a rotation hands a request one turn of its list. The pick names
/// no place of a model whose place is a charged one: such a request is
/// charged and picked behind it ([`charged_ahead`]).
///
/// A model whose requests find their bindings by their own facts has no
/// word of its list, so its request is named no pick here. Under a
/// document that picks each of its single places but for its binding's
/// match, such a request is picked under the binding it finds
/// ([`picked_by_request`]). No place of such a document is a charged
/// one.
///
/// A request that states a budget has the budget's instant read ahead of
/// the pick, where its first ask reads it under any document
/// ([`Call::left`]): the asks behind the pick count the budget from there.
///
/// Out of line, as the read of a worker a request names is
/// ([`target::single`]): a request that is asked a decision first pays
/// nothing for this function.
///
/// [`placed_under`]: super::placed_under
/// [`target::single`]: super::target::single
/// [`SingleFirst::Place`]: crate::engine::in_process::document::SingleFirst::Place
#[inline(never)]
pub(super) fn place_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    debug_assert!(request.admits.is_none(), "a rule is asked of a decision");
    let Some(plain) = plain_of(request, &[], None) else {
        return not_plain(engine, request, Some(list), &mut Call::default());
    };
    let began = (request.budget_micros != 0).then(Instant::now);
    let pick = engine.caught(|| {
        let members = engine.members_of(list);
        // No place of such a document asks a key: the word is not asked.
        Ok(super::super::single::alone_by(
            engine,
            request.model,
            plain,
            members,
            |_, _, _| true,
        ))
    });
    let pick = match pick.map_err(Unplaced::Refused)? {
        Ahead::Place(pick) => pick,
        // No pick by the list's word. Under a document that picks each
        // single place but for its match, the binding the request's own
        // facts find names the pick. Under any other, and where that
        // pick keeps nobody too, the request is asked its decision. A
        // charged place is charged and picked on that road.
        // Each answers the request whole and is called last: the frame
        // of a pick the word names holds nothing of either. With the
        // other pick's answer in this frame, the word's pick paid six
        // instructions more, counted with Callgrind.
        Ahead::Bare | Ahead::Charged | Ahead::Made => {
            return if engine.document.first_ask.picked_by_request {
                picked_by_request(engine, request, list, began)
            } else {
                behind_pick(engine, request, list, began, None)
            };
        }
    };
    let worker = worker_picked(engine, Some(list), pick).ok_or(Unplaced::NoWorkers)?;
    let label = engine.label_at(pick.profile);
    Ok(Placement::alone(Arc::clone(worker), label))
}

/// The first ask of a call for a single request over `list`, under a
/// document that asks first for a place that owes its send
/// ([`SingleFirst::Owing`]): the counts of sends take a lease's dispatch,
/// one pick decides some single place for every request, and the request
/// of every other single place is made.
///
/// It reads the list's value where that stands
/// ([`Loaded::members_kept`]) and the kind of the word the value keeps
/// ([`super::super::PoolMembers::keeps_no_pick`]), and nothing else. Nothing is
/// compared and nothing is called, so this ask builds no frame: it hands
/// the request on as it took it. A list whose word names no pick is the
/// list of a place no pick decides, and its request is asked its decision
/// behind that word ([`behind_word`]), which makes sure of the word by
/// the request's model. Every other request is asked its pick
/// ([`owing_pick`]): its list keeps the word of a place one pick decides,
/// or no word yet.
///
/// Out of line, behind [`first_ahead`].
///
/// [`first_ahead`]: super::first_ahead
/// [`SingleFirst::Owing`]: crate::engine::in_process::document::SingleFirst::Owing
#[inline(never)]
pub(super) fn owing_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    let kept = engine.members_kept(list);
    match kept {
        Some(members) if members.keeps_no_pick() => behind_word(engine, request, list, members),
        _ => owing_pick(engine, request, list, kept),
    }
}

/// The first decision of a call's single request whose list keeps a word
/// that names no pick ([`owing_ahead`]): no pick decides the place of the
/// list's model, so the request is made. Its decision asks no pick and no
/// word of the list again, and is given all of the request's budget,
/// counted from the instant this ask read, as the decision behind a pick
/// that kept nobody is ([`behind_pick`], [`ask`]).
///
/// The word is the request's where the list keeps it for the request's
/// model: a gateway's list is one model's, and the two names are compared
/// here, inside the frame the decision builds anyway
/// ([`super::super::PoolMembers::alone_kept`]). A request of another model than
/// the word's is asked as the document's every request ([`owing_pick`]),
/// which asks the document that model's word. So is a request that states
/// a route's rule.
///
/// No charge stands ahead of this decision, as one stands behind a pick
/// ([`charged_ahead`]). The document's counts of sends take a lease's
/// dispatch, and under a lease's event no place is charged ahead of its
/// pick here
/// ([`FirstAsk::picks_charged`](super::super::first_ask::FirstAsk::picks_charged)).
/// A charged place's pick stands inside a decision's pass there
/// ([`FirstAsk::notes_charged`](super::super::first_ask::FirstAsk::notes_charged)),
/// and this decision asks its pass no pick: it charges its own request.
///
/// Out of line, behind [`owing_ahead`].
#[inline(never)]
fn behind_word<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    members: &super::super::PoolMembers,
) -> Result<Placement<'a>, Unplaced> {
    let word = members.alone_kept(request.model);
    let unpicked = word.is_some_and(|word| !super::super::picks_alone(word));
    if request.admits.is_some() || !unpicked {
        return owing_pick(engine, request, list, Some(members));
    }
    debug_assert!(!engine.document.first_ask.picks_charged, "no charge ahead");
    let mut call = Call {
        began: (request.budget_micros != 0).then(Instant::now),
        ..Call::default()
    };
    ask::<false, true>(engine, request, Some(list), &mut call)
}

/// The pick of a call's single request ahead of the request's maker
/// ([`Made`]), under a document that asks first for a place that owes its
/// send ([`owing_ahead`]). The place of a plain request that states no
/// route's rule is picked as under a document that asks a place first
/// ([`place_ahead`]), and the placement owes its send ([`placed_owing`]).
/// The send is dated at the instant this ask read for a budget, and at its
/// own where it read none. The pick asked no key, so the placement names
/// none, as the pick of a decision's pass names none for a request that
/// is not made.
///
/// Where the document's counts of sends serve its admissions' load limits
/// alone
/// ([`FirstAsk::sends_serve_load_limits`](super::super::first_ask::FirstAsk::sends_serve_load_limits)),
/// the value of the list the pick read says whether a load limit reads a
/// send over the list ([`super::super::PoolMembers::listed`]). A list that shares
/// no worker with a pool a load limit counts moves no load limit: its place
/// owes no send, and is answered as [`place_ahead`] answers a place, with
/// nothing of the send stated and no clock read for it.
///
/// The list's word is read first, ahead of whether the request is plain:
/// a request of a place no pick decides is told so with nothing of it
/// read, and its first decision is asked behind that word
/// ([`behind_pick`]), which asks no pick and no word again. So is the
/// decision of a request that is not plain, which that pass asks no pick
/// for either, and of one whose pick keeps nobody. A request that states a
/// rule is asked as under any document ([`single`]): where its rule is
/// asked is its call's asks' to say.
///
/// `kept` is the list's value where it stood at the call's ask
/// ([`Loaded::members_kept`]). Where it keeps the word of the request's
/// model, the word is read with no catch around it
/// ([`super::super::PoolMembers::alone_kept`]): that read asks no stage and
/// fills nothing. The pick runs under the engine's catch, as a decision
/// does. So do the list's first fill and the word of another model than
/// the list's, which ask the document. A request that states a budget has
/// the budget's instant read ahead of them ([`Call::left`]): the asks
/// behind count the budget from there.
///
/// Out of line, behind [`owing_ahead`].
#[inline(never)]
fn owing_pick<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    kept: Option<&super::super::PoolMembers>,
) -> Result<Placement<'a>, Unplaced> {
    if request.admits.is_some() {
        return single(engine, request, Some(list), &mut Call::default());
    }
    let began = (request.budget_micros != 0).then(Instant::now);
    // The profile whose pick decides the place of a plain request: the
    // word `Nothing`, and no other.
    let picks = |word: Option<super::super::AloneWord>| match word {
        Some((profile, AloneAsks::Nothing)) => plain_of(request, &[], None).map(|_| profile),
        _ => None,
    };
    let picked = |profile: super::super::AloneProfile, members: &super::super::PoolMembers| {
        let eligible = |state: RoutingState| state.eligible();
        let position = engine.pick_ahead(profile, members, eligible);
        let place = position.and_then(|position| u32::try_from(position).ok());
        place.map(|place| AlonePick {
            place,
            profile: profile.0,
            generation: engine.document.spec.generation(),
        })
    };
    let kept = kept.and_then(|members| Some((members, members.alone_kept(request.model)?)));
    // Each pick is answered beside the list's value it read: the value
    // keeps the list's word of its sends.
    let pick = match kept {
        Some((members, word)) => match picks(word) {
            Some(profile) => {
                engine.caught(|| Ok(picked(profile, members).map(|pick| (pick, members))))
            }
            None => Ok(None),
        },
        None => engine.caught(|| {
            let members = engine.members_of(list);
            let word = members.alone(&engine.document.spec, request.model);
            let pick = picks(word).and_then(|profile| picked(profile, members));
            Ok(pick.map(|pick| (pick, members)))
        }),
    };
    let Some((pick, members)) = pick.map_err(Unplaced::Refused)? else {
        // No binding was looked up ahead: the decision finds its own.
        return behind_pick(engine, request, list, began, None);
    };
    // Under a document whose counts of sends serve load limits alone, a send
    // over a list that shares no worker with a pool of a load limit moves no
    // load limit: the place is answered as under a document with no admission,
    // and owes no send. The answer behind asks that word no second time.
    if engine.document.first_ask.sends_serve_load_limits && !members.listed(engine) {
        let worker = worker_picked(engine, Some(list), pick).ok_or(Unplaced::NoWorkers)?;
        let label = engine.label_at(pick.profile);
        return Ok(Placement::alone(Arc::clone(worker), label));
    }
    let call = &mut Call::default();
    placed_owing::<false, false>(engine, request, Some(list), call, pick, None, began)
}

/// The pick of a plain single request over `list` whose list's word
/// named none ([`place_ahead`]), under a document that picks each of its
/// single places but for its binding's match
/// ([`FirstAsk::picked_by_request`](super::super::first_ask::FirstAsk::picked_by_request)).
/// A model whose requests find their bindings by their own facts has no
/// word of its list. The binding is found by what a match reads of the
/// request, with no request made ([`matched_of`]), by the one lookup a
/// decision of those facts runs, and one pick of that binding's profile
/// is the request's whole answer, as the pick of a list's word is
/// ([`Loaded::pick_ahead`]). The pick is placed here, where and as
/// [`place_ahead`] places the word's.
///
/// No pick where the list's word stands: the pick it named kept nobody,
/// and the request is asked its first decision behind that pick
/// ([`behind_pick`]), as under any document. None too for a request no
/// binding takes, and for one whose pick here keeps nobody: that
/// decision asks no pick again. It is asked from here, with `began`,
/// the instant the ask ahead read for a budget. Behind the lookup it is
/// lent what the lookup answered ([`ByRequest::Fell`]), and finds its
/// binding, or that none takes its request, with no second lookup.
///
/// The lookup and the pick run under the engine's catch, as the pick of
/// a list's word does. Out of line, and its caller's last call: that
/// pick holds none of this.
#[inline(never)]
fn picked_by_request<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    began: Option<Instant>,
) -> Result<Placement<'a>, Unplaced> {
    let found = engine.caught(|| {
        let members = engine.members_of(list);
        let spec = &engine.document.spec;
        let (word, kept) = members.alone_and_kept(spec, request.model);
        if word.is_some() {
            return Ok(ByRequest::Fell(None));
        }
        let facts = matched_of(request);
        let (profile, lent) = found_by_request(spec.engine(), kept, &facts);
        let Some(profile) = profile else {
            return Ok(ByRequest::Fell(lent));
        };
        let eligible = |state: RoutingState| state.eligible();
        let position = engine.pick_ahead(profile, members, eligible);
        let place = position.and_then(|position| u32::try_from(position).ok());
        Ok(place.map_or(ByRequest::Fell(lent), |place| {
            ByRequest::Picked(AlonePick {
                place,
                profile: profile.0,
                generation: spec.generation(),
            })
        }))
    });
    match found.map_err(Unplaced::Refused)? {
        ByRequest::Picked(pick) => {
            let worker = worker_picked(engine, Some(list), pick).ok_or(Unplaced::NoWorkers)?;
            let label = engine.label_at(pick.profile);
            Ok(Placement::alone(Arc::clone(worker), label))
        }
        ByRequest::Fell(lent) => behind_pick(engine, request, list, began, lent),
    }
}

/// The profile of the binding that the facts of a call's plain request
/// find, and the place to lend the decision behind the ask: what the pick
/// under a request's own binding is asked by ([`picked_by_request`]).
/// `facts` are what a match reads of the request ([`matched_of`]). `kept`
/// is what the request's list keeps of its first model, where the request
/// is of that model
/// ([`PoolMembers::alone_and_kept`](super::super::PoolMembers::alone_and_kept)).
///
/// A request of its list's model is found its profile among the bindings
/// its model's single requests can take, which the list keeps: one test
/// of each one's sizes and bands, up to the one that takes it, in this
/// frame ([`ModelTakers::found`](crate::engine::framework::ModelTakers::found)).
/// It reads no binding of the document, compares no name and calls
/// nothing. Every other request is found its binding by the engine's
/// lookup, out of line, as each was
/// ([`Engine::drawn_profile_of`](crate::engine::framework::Engine::drawn_profile_of)):
/// a request of another model, and one of a model a binding of which
/// asks more than a size and a band. The two answer alike, and a debug
/// build holds them to it.
#[inline(always)]
fn found_by_request(
    framework: &super::super::Engine,
    kept: Option<&super::super::AloneKept>,
    facts: &RequestFacts<'_>,
) -> (Option<super::super::AloneProfile>, Option<usize>) {
    debug_assert_eq!(facts.phase, Phase::Single, "a list keeps its singles' own");
    let Some(takers) = kept.and_then(|kept| kept.4.as_ref()) else {
        return framework.drawn_profile_of(facts);
    };
    let found = takers.found(facts);
    debug_assert_eq!(
        found,
        framework.drawn_profile_of(facts),
        "a list's bindings answer as the lookup of every binding does"
    );
    found
}

/// The profile [`found_by_request`] names, for the draw ahead of a making
/// ([`drawn_ahead`]), by the same two roads, each one call. A request of
/// its list's model is found its profile among the bindings the list
/// keeps ([`profile_among`]). Every other request is found its binding by
/// the engine's lookup, called from here as it was. A debug build holds
/// the first road to the second's answer.
#[inline(always)]
fn profile_ahead_of_draw(
    framework: &super::super::Engine,
    kept: Option<&super::super::AloneKept>,
    facts: &RequestFacts<'_>,
) -> Option<super::super::AloneProfile> {
    let Some(takers) = kept.and_then(|kept| kept.4.as_ref()) else {
        return framework.drawn_profile_of(facts).0;
    };
    let profile = profile_among(takers, facts);
    debug_assert_eq!(
        profile,
        framework.drawn_profile_of(facts).0,
        "a list's bindings answer as the lookup of every binding does"
    );
    profile
}

/// The profile that the bindings a list keeps of its model find for
/// `facts` ([`ModelTakers::found`](crate::engine::framework::ModelTakers::found)),
/// out of line: a leaf that calls nothing and saves no register. The
/// draw's function serves the model whose list's word names its profile
/// too, which asks nothing here: with a lookup in its frame such a
/// request paid 5 to 10 instructions for registers it never used,
/// counted with Callgrind.
#[inline(never)]
fn profile_among(
    takers: &super::super::ModelTakers,
    facts: &RequestFacts<'_>,
) -> Option<super::super::AloneProfile> {
    debug_assert_eq!(facts.phase, Phase::Single, "a list keeps its singles' own");
    takers.found(facts).0
}

/// What the lookup and the pick of [`picked_by_request`] answer of a
/// call's plain request.
enum ByRequest {
    /// The pick of the profile of the binding the request's facts found.
    Picked(AlonePick),
    /// No pick: the request is asked its decision behind this ask
    /// ([`behind_pick`]). With the place the engine's lookup lends that
    /// decision, where the lookup ran: the binding's, or the one that says
    /// no binding takes the request
    /// ([`Engine::lend_of`](crate::engine::framework::Engine::lend_of)).
    /// None where the list's word stood and no lookup ran.
    Fell(Option<usize>),
}

/// The first decision of a call whose pick ahead of it kept nobody
/// ([`place_ahead`], [`owing_pick`]), over `list`. The call's budget is
/// counted from `began`, the instant that pick's ask read. The decision is
/// given all of the budget and asks no pick for the request's place again
/// ([`ask`]). Out of line: a pick that keeps nobody is no request's first
/// path.
///
/// Under a document that names a charged place
/// ([`FirstAsk::picks_charged`](super::super::first_ask::FirstAsk::picks_charged))
/// the pick ahead named no place of such a model, and its charge and its
/// pick stand here ([`charged_ahead`]): one test of the document's word,
/// which a request of any other document pays on this road alone. A
/// request that was charged there and whose pick kept nobody is asked its
/// decision as no first ask ([`first_ask`]): it is charged once.
///
/// `lent` is what the engine's lookup answered where the ask ahead ran
/// it for the request's own facts ([`ByRequest::Fell`]). The making is
/// handed it, as the making behind a key's word is handed that key
/// ([`behind_key`]), and the decision is stated it over the facts made
/// ([`Made::lent`]): it runs no lookup of its own.
///
/// [`first_ask`]: super::super::made::first_ask
#[cold]
#[inline(never)]
fn behind_pick<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    began: Option<Instant>,
    lent: Option<usize>,
) -> Result<Placement<'a>, Unplaced> {
    let mut call = Call {
        began,
        ..Call::default()
    };
    if engine.document.first_ask.picks_charged {
        match charged_ahead(engine, request, list)? {
            Charged::Picked(pick) => {
                let worker = worker_picked(engine, Some(list), pick).ok_or(Unplaced::NoWorkers)?;
                let label = engine.label_at(pick.profile);
                return Ok(Placement::alone(Arc::clone(worker), label));
            }
            Charged::Nobody => call.spent.set(ASKED_AGAIN),
            Charged::No => {}
        }
    }
    let seed = |made: &Made<'_, 'a>| made.lent.set(lent);
    ask_seeded::<false, true, _>(engine, request, Some(list), &mut call, seed)
}

/// What [`charged_ahead`] answers of a call's plain request.
pub(super) enum Charged {
    /// The request's place is a charged one: it passed the charge, and
    /// this is its pick.
    Picked(AlonePick),
    /// The request's place is a charged one and the pick kept nobody: the
    /// charge stands, and the whole decision behind it is the call's
    /// later ask.
    Nobody,
    /// Nothing was charged and nothing picked: the place is no charged
    /// one, or the request carries a ticket.
    No,
}

/// The charge and the pick of a call's plain request at a charged place,
/// behind the pick ahead that named none ([`behind_pick`]). The request
/// is charged first, by the step that charges a whole decision
/// ([`admitted::charge_unmade`](super::super::admitted::charge_unmade)), over the facts that
/// find its binding ([`matched_of`]) and the size it states of its body.
/// A request that its host says it asks again
/// is charged nothing ([`PlaceRequest::asked_again`]). One that a limit in
/// `enforce` refuses is answered that limit's shed here, and takes no
/// turn of its list. One pick of the place's profile then names the
/// worker ([`single::charged`](super::super::single::charged)), and is the
/// request's whole answer, as [`place_ahead`]'s is: no request is made
/// and no decision.
///
/// Nothing is charged and nothing picked where the place of the
/// request's model is no charged place, and for a request that carries a
/// ticket: the call's first decision answers, and charges by its own
/// rules.
///
/// The list's value, its word, the charge and the pick run under the
/// engine's catch, as a whole decision's do ([`decide`]): a failure in
/// any of them costs its request alone and is counted
/// ([`DecisionRefused::Faulted`]).
#[inline(never)]
pub(super) fn charged_ahead(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
) -> Result<Charged, Unplaced> {
    if request.ticket.is_some() {
        return Ok(Charged::No);
    }
    let charged = engine.caught(|| {
        let members = engine.members_of(list);
        let word = members.alone(&engine.document.spec, request.model);
        let Some((profile, AloneAsks::Charged)) = word else {
            return Ok(Ok(Charged::No));
        };
        if !request.asked_again {
            let facts = matched_of(request);
            let now = Instant::now();
            // A host's own request: no call's request and no asker's word.
            let refused = super::super::admitted::charge_unmade(engine, &facts, request, now);
            if let Some(refused) = refused {
                // The limit's shed, as a whole decision answers it.
                names_amount(request, &refused);
                return Ok(picked(&refused).map(|_| Charged::Nobody));
            }
        }
        let pick = super::super::single::charged(engine, profile, members);
        Ok(Ok(pick.map_or(Charged::Nobody, Charged::Picked)))
    });
    charged.map_err(Unplaced::Refused)?
}

/// Writes in the cell that `request` lends the amount that `refused`
/// names, a limit's shed ([`PlaceRequest::refusal_amount_kept`]): the word of a
/// request that the limits' step refused ahead of a making, and of one
/// that a controller's limit refused. No made request stood under this
/// engine's own step there to write the amount by
/// ([`Made::refused_for`]), and the shed that answered carries it.
pub(super) fn names_amount(request: &PlaceRequest<'_>, refused: &Decision) {
    if let (Some(kept), Decision::Shed(shed)) = (request.refusal_amount_kept, refused) {
        kept.set(shed.amount);
    }
}

/// The charge of a call's plain request at a place whose draw is charged,
/// ahead of that draw ([`drawn_ahead`]): behind a list's bare word that
/// named no profile, under a document that names such a place
/// ([`FirstAsk::draws_charged`](super::super::first_ask::FirstAsk::draws_charged)).
/// `facts` are the ones that find the request's binding ([`matched_of`]),
/// and they are given the budget and the seed a draw's facts state. The
/// request is charged by the step that charges a whole decision
/// ([`admitted::charge_unmade`](super::super::admitted::charge_unmade)), at the draw's own
/// instant, over those facts and the size it states of its body: a limit
/// by tenant reads the tenant there. A request that its host says it asks
/// again is charged nothing ([`PlaceRequest::asked_again`]).
///
/// The answer ([`ChargedDraw`]) names the place's profile and the instant
/// for its caller's draw. For a request that a limit in `enforce` refuses
/// it is the draw's whole answer, which holds that limit's shed: no row
/// is drawn for it. Any other request is drawn by its caller over
/// `facts`, as a request of a place that is charged nothing is
/// ([`Loaded::place_drawn`]). Where that draw is not asked of the list,
/// or names no worker, the decision that `facts` are given answers at
/// that seed and instant. That decision stands behind the step that
/// charges, so the request is charged once.
///
/// The draw is called by the caller alone. A second call of it here stood
/// the draw out of line in a build, and every drawn request, charged or
/// not, then paid a call for it: about 29 instructions.
///
/// Its caller runs it under the engine's catch, the charge with the draw.
/// Out of line: a request of a place that is charged nothing runs none of
/// it.
#[inline(never)]
fn charge_ahead_of_draw(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    members: &super::super::PoolMembers,
    facts: &mut RequestFacts<'_>,
) -> ChargedDraw {
    if request.ticket.is_some() {
        return ChargedDraw::No;
    }
    let word = members.drawn_charged(&engine.document.spec, request.model);
    let Some(profile) = word else {
        return ChargedDraw::No;
    };
    facts.budget_micros = super::super::budget::shown(request.budget_micros);
    facts.seed = fresh_seed();
    let now = Instant::now();
    if !request.asked_again {
        // A host's own request: no call's request and no asker's word.
        let refused = super::super::admitted::charge_unmade(engine, facts, request, now);
        if let Some(refused) = refused {
            // The limit's shed, as a whole decision answers it.
            names_amount(request, &refused);
            if let Err(shed) = picked(&refused) {
                return ChargedDraw::Refused((Err(shed), profile, now));
            }
        }
    }
    ChargedDraw::Draw(profile, now)
}

/// What the draw ahead of a making answers of a request it took
/// ([`drawn_ahead`]): its place, or what its decision said where it named
/// no worker, with the place's profile and the draw's instant.
type Drawn = (
    Result<Target, Unplaced>,
    super::super::AloneProfile,
    Instant,
);

/// What [`charge_ahead_of_draw`] answers of a call's plain request.
enum ChargedDraw {
    /// Nothing was charged: the place of the request's model is no place
    /// whose draw is charged, or the request carries a ticket. The call's
    /// first decision answers, and charges by its own rules.
    No,
    /// The request passed the charge, or is charged nothing: its caller
    /// draws its place under this profile, at this instant.
    Draw(super::super::AloneProfile, Instant),
    /// A limit in `enforce` refused the request. This is the draw's whole
    /// answer of it, handed as its caller answers it.
    Refused(Drawn),
}

/// The first ask of a call for a single request over `list`, under a
/// document that asks such a request's draw first ([`SingleFirst::Drawn`]):
/// the draw of a request that states no route's rule ([`drawn_unruled`]),
/// or the draw among the workers a stated rule takes
/// ([`drawn_under_rule`]).
///
/// Each of the two stands out of line and is handed this ask's own
/// arguments as its last act, and the test between them is built into
/// this ask's caller ([`first_ahead`]), which holds no frame. So a request
/// that states no rule pays this one test for the ones that do, and a
/// request that states one pays no frame of the other's draw.
///
/// [`first_ahead`]: super::first_ahead
/// [`SingleFirst::Drawn`]: crate::engine::in_process::document::SingleFirst::Drawn
#[inline(always)]
pub(super) fn drawn_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    if request.admits.is_some() {
        return drawn_under_rule(engine, request, list);
    }
    drawn_unruled(engine, request, list)
}

/// The draw of a single request that states no route's rule, over `list`
/// ([`drawn_ahead`]). The place of a plain request is drawn ahead of the
/// request's maker ([`Made`]), which is not built for it:
/// under a seed drawn as a making draws one, the two rows the seed's
/// stream draws, their scores and the picker's order name the place, which
/// is the first target of the decision the request's bare facts are given
/// at that seed and instant ([`Loaded::place_drawn`]). The placement holds
/// no decision and no lease, and it owes its send as a decision issued no
/// lease does ([`owing`]).
///
/// The bare facts are the ones a making states of such a request
/// ([`Made::bare`]), with its budget whole as a call's first decision is
/// given it, but for the two lengths of its text: they are a lease's to
/// state, and none is issued.
///
/// The draw runs under the engine's catch, as a decision does. Where it is
/// not asked of the list, or names no worker, the decision the bare facts
/// are given answers at that same seed and instant, and its first target is
/// the place: no list pays for an ask its decision does not take. A
/// decision that names no worker answers its shed or its queue.
///
/// Every other request that states no rule is asked as under any document
/// ([`single`]): one that is not plain, and one of a model the document
/// names no place for. A request that a hard demand its whole list meets
/// keeps from plain is drawn as a plain one ([`not_plain`]).
///
/// A model whose requests find their bindings by their own facts has no
/// word of its list. Under a document that draws each of its single
/// places but for its binding's match
/// ([`FirstAsk::drawn_by_request`](super::super::first_ask::FirstAsk::drawn_by_request)),
/// such a request is drawn under the binding it finds. The binding is
/// found by what a match reads of the request, with no request made
/// ([`matched_of`]), by the one lookup a decision of those facts runs.
/// Those facts are handed to the draw, with the seed and the budget a
/// bare request's are given. So where the draw is not asked of the list,
/// or names no worker, the whole decision finds the same binding by them.
/// A request no binding takes is asked its decision, as before.
///
/// A model whose place is charged ahead of its draw has no bare word of
/// its list either: a decision over bare facts charges none. Under a
/// document that names such a place, its request is charged behind that
/// word's `None` ([`charge_ahead_of_draw`]) and then drawn here.
///
/// Out of line, behind [`first_ahead`]: that test holds no frame of this
/// ask, so a request that names its worker pays the test alone.
///
/// [`first_ahead`]: super::first_ahead
#[inline(never)]
fn drawn_unruled<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    debug_assert!(request.admits.is_none(), "a ruled request is drawn apart");
    let Some(plain) = plain_of(request, &[], None) else {
        return not_plain(engine, request, Some(list), &mut Call::default());
    };
    // The draw's instant on the engine's clock, as the draw wrote it into
    // its facts: the send owed states that count, and the instant is
    // counted no second time.
    let counted = Cell::new(None);
    let drawn = engine.caught(|| {
        let members = engine.members_of(list);
        // Every single place of such a document is drawn and none names a
        // source of a routing value, so a list's word is the bare one
        // wherever it has one ([`PoolMembers::alone`]): a model no binding
        // names has none, and neither has a model whose requests find
        // their bindings by their own facts, nor one whose place is
        // charged ahead of its draw.
        let spec = &engine.document.spec;
        let (word, kept) = members.alone_and_kept(spec, request.model);
        let now;
        let mut facts;
        let profile = if let Some((profile, _)) = word {
            now = Instant::now();
            facts = RequestFacts {
                model: request.model,
                phase: plain.phase,
                budget_micros: super::super::budget::shown(request.budget_micros),
                seed: fresh_seed(),
                prompt_tokens: plain.prompt_tokens,
                ..RequestFacts::default()
            };
            profile
        } else if engine.document.first_ask.drawn_by_request {
            // Behind a word that says none, and there alone, the binding
            // the request's own facts find names the profile. A request
            // no binding takes draws no seed and reads no clock here.
            facts = matched_of(request);
            let Some(profile) = profile_ahead_of_draw(spec.engine(), kept, &facts) else {
                return Ok(None);
            };
            facts.budget_micros = super::super::budget::shown(request.budget_micros);
            facts.seed = fresh_seed();
            now = Instant::now();
            profile
        } else if engine.document.first_ask.draws_charged {
            // Behind a word that says none under a document that names a
            // place whose draw is charged: the request is charged over
            // the facts that find its binding, and drawn over them.
            facts = matched_of(request);
            match charge_ahead_of_draw(engine, request, members, &mut facts) {
                ChargedDraw::No => return Ok(None),
                // The limit's shed: no row is drawn for the request.
                ChargedDraw::Refused(answer) => return Ok(Some(answer)),
                ChargedDraw::Draw(profile, at) => {
                    now = at;
                    profile
                }
            }
        } else {
            return Ok(None);
        };
        let first = engine.place_drawn(members, profile, &mut facts, now);
        counted.set(Some(facts.now_micros));
        Ok(Some((first, profile, now)))
    });
    let Some((first, profile, now)) = drawn.map_err(Unplaced::Refused)? else {
        return single(engine, request, Some(list), &mut Call::default());
    };
    let target = first?;
    let worker = list.workers.get(target.position as usize);
    let worker = worker.ok_or(Unplaced::NoWorkers)?;
    let mut placement = Placement::alone(Arc::clone(worker), engine.label_at(profile.0));
    let rank = (target.id, target.dp_rank);
    placement.encoders = owing(engine, request, now, counted.get(), rank);
    Ok(placement)
}

/// The place of a plain request that states a route's rule, drawn among
/// the workers the rule takes, ahead of the request's maker: what
/// [`drawn_ahead`] answers a request with no rule, with the rule asked in
/// the draw ([`Loaded::place_drawn_ruled`]). Its caller hands it every
/// request that states a rule. It draws for a plain one that states no
/// budget, over a list of sixteen workers or more that a scorer of its
/// profile holds to its rule ([`ruled`]): that word is read of the profile
/// the list's bare word names
/// ([`Engine::held_by_rows`](crate::engine::framework::Engine::held_by_rows)),
/// and no binding is looked up for it.
///
/// The two rows the seed's stream draws are drawn again while the rule
/// refuses a row's worker or a test of the profile refuses the row. So
/// they are two distinct uniform rows among the workers the rule takes
/// that every test keeps, and the better of the two leads: the pick the
/// whole decision makes among the rule's workers, by the same rule, and
/// the scorer's figure is of those two rows alone. The rule is asked of a
/// worker where a draw lands on it, ready or not, ahead of its record's
/// write: of two workers where it takes both, whatever the list's size.
/// It is not asked of the pick again: the draw asked it there.
///
/// Where no such draw answers, nothing of a call is written and the
/// request is asked as under any document ([`single`]): it is not plain;
/// it states a budget (below);
/// its list is under sixteen workers, where a refused row ends a draw; no
/// scorer of the profile holds it; the list holds an engine's ranks; the
/// model has no word of its list; the list's last draws ran out, or the
/// workers a wary list asks first turned the request away (both below);
/// or the draws held no two rows before their bound of refused rows, as
/// under a rule that takes few workers.
/// Where a scorer holds it, the rule is then asked of the list and the
/// request is decided among the workers it takes ([`hold_ahead`]), under
/// a seed its making draws.
///
/// A request that states a budget is not drawn. The time its rule takes
/// is the request's: on the full path the count of the budget starts
/// ahead of the rule's first call ([`Call::begin`]), and the request is
/// shed where none of it is left ([`Call::left`]). A draw keeps no such
/// count.
///
/// A draw that runs out is paid beside the list its request then asks. So
/// the list keeps how its last such draws ended
/// ([`PoolMembers::ruled_draw_behind`](crate::engine::in_process::PoolMembers::ruled_draw_behind)).
/// Behind draws that ran out its next ruled requests are asked whole with
/// no draw tried: one behind the first, and fifteen behind four in a row.
/// A draw that answers ends that. A rule that takes few workers so pays
/// one draw in sixteen requests, and not one at each. A longer list waits
/// later and less, since the same draws weigh less against what asking
/// it costs.
///
/// Another rule's draw that answers ends that wait too. So on a list of
/// two rules, the one that takes few workers would draw and run out at
/// each of its requests. A list such a rule sent a request to is
/// therefore wary for a while. A ruled request over it asks its rule of
/// two workers drawn at random ahead of its draw, and of a third where
/// the two differ ([`most_take`]). Where the rule refuses most of them,
/// the request is asked of the list at once and no draw is tried. The
/// list is told how many of its workers the rule of a request it was
/// sent takes ([`sent_to_list`]): by that count a rule takes few.
///
/// The placement holds no decision and no lease, and owes its send
/// ([`owing`]), as a place drawn with no rule does. The draw runs under
/// the engine's catch. The rule is its host's: a panic raised while it is
/// asked is raised again at that catch
/// ([`InProcess::caught_asking`](crate::engine::in_process::InProcess::caught_asking)).
/// So it passes to the caller and counts no fault of the engine, as a
/// rule's panic inside a decision does ([`Made::asks`]).
///
/// Out of line, and asked with its caller's own arguments as that
/// caller's last act: a request that states no rule runs none of it.
#[inline(never)]
fn drawn_under_rule<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    let ruled = match request.admits {
        // From sixteen rows on a draw is made again behind a refused row:
        // over such a list, and no shorter one, the draw asks the rule.
        // A request that states a budget is not drawn: the time its rule
        // takes is the request's, and the full path counts it from the
        // rule's first call ([`Call::begin`]).
        Some(rule) if list.workers.len() >= DRAW_FROM && request.budget_micros == 0 => {
            plain_of(request, &[], None).map(|plain| (rule, plain))
        }
        _ => None,
    };
    let Some((rule, plain)) = ruled else {
        return single(engine, request, Some(list), &mut Call::default());
    };
    // Set while the rule is asked: a panic raised then is the rule's own.
    let asking = Cell::new(false);
    let takes = |worker: &dyn Worker| {
        asking.set(true);
        let taken = rule(worker);
        asking.set(false);
        taken
    };
    // Where no place is drawn and the request was sent to its list: by a
    // draw that named none, or by the workers a wary list asks first
    // (`true`). The list is then told how the request ended there.
    let sent = Cell::new(None);
    let drawn = engine.caught_asking(&asking, || {
        let members = engine.members_of(list);
        let word = members.ruled_draw_word();
        if word != 0 {
            // The list keeps something of its last ruled draws: it is
            // asked whole for this request, or it is wary and the rule is
            // asked of a few workers first.
            let first = || most_take(list.workers, &takes);
            match members.ruled_draw_behind(word, first) {
                RuledBehind::Draw => {}
                RuledBehind::Whole => return Ok(None),
                RuledBehind::TurnedAway => {
                    sent.set(Some(true));
                    return Ok(None);
                }
            }
        }
        let spec = &engine.document.spec;
        let Some((profile, _)) = members.alone(spec, request.model) else {
            return Ok(None);
        };
        if !spec.engine().held_by_rows(profile) {
            return Ok(None);
        }
        let now = Instant::now();
        let mut facts = RequestFacts {
            model: request.model,
            phase: plain.phase,
            // The request states no budget (above): a stage is shown none.
            budget_micros: super::super::budget::shown(0),
            seed: fresh_seed(),
            prompt_tokens: plain.prompt_tokens,
            ..RequestFacts::default()
        };
        let first = engine.place_drawn_ruled(members, profile, &mut facts, now, &takes);
        let Some(target) = first else {
            sent.set(Some(false));
            return Ok(None);
        };
        if word != 0 {
            members.ruled_draw_answered(word, facts.seed);
        }
        // The draw's instant on the engine's clock, as the draw wrote it
        // into its facts: the send owed states that count.
        Ok(Some((target, profile, now, facts.now_micros)))
    });
    let Some((target, profile, now, counted)) = drawn.map_err(Unplaced::Refused)? else {
        let Some(asked_first) = sent.get() else {
            return single(engine, request, Some(list), &mut Call::default());
        };
        return sent_to_list(engine, request, list, asked_first);
    };
    let worker = list.workers.get(target.position as usize);
    let worker = worker.ok_or(Unplaced::NoWorkers)?;
    let mut placement = Placement::alone(Arc::clone(worker), engine.label_at(profile.0));
    let rank = (target.id, target.dp_rank);
    placement.encoders = owing(engine, request, now, Some(counted), rank);
    Ok(placement)
}

/// Whether `takes`, a route's rule, takes most of three workers of
/// `workers` drawn at random: what a wary list asks ahead of a ruled draw
/// ([`PoolMembers::ruled_draw_behind`](crate::engine::in_process::PoolMembers::ruled_draw_behind)).
/// The two asked first say it where they agree, and the third is asked
/// where they do not.
///
/// The workers are drawn under a seed of their own, each among the whole
/// list, so one may be drawn twice. What they say is no part of the
/// request's draw: it steers which road places the request, and not where
/// either road places it.
fn most_take(workers: &[Arc<dyn Worker>], takes: &impl Fn(&dyn Worker) -> bool) -> bool {
    let mut draw = Draw::new(fresh_seed());
    let mut taken = || {
        let worker = workers.get(draw.below(workers.len()));
        worker.is_some_and(|worker| takes(worker.as_ref()))
    };
    let (first, second) = (taken(), taken());
    if first == second {
        first
    } else {
        taken()
    }
}

/// A ruled request that was sent to its list with no place drawn
/// ([`drawn_under_rule`]): its draw named none, or the workers a wary list
/// asks first turned it away (`asked_first`). The request is asked as
/// under any document ([`single`]), and the list is told how it ended
/// there
/// ([`PoolMembers::ruled_draw_out`](crate::engine::in_process::PoolMembers::ruled_draw_out)):
/// with how many of its workers the rule takes, as the call's hold found
/// them ([`hold_ahead`]), and with none where the rule shed the request.
/// A rule that refuses no worker holds its call to no places, and says
/// nothing here.
///
/// The list's cell was filled under the draw's catch, so reading it here
/// fills nothing. Out of line: a request whose draw names its place runs
/// none of it.
#[inline(never)]
fn sent_to_list<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    asked_first: bool,
) -> Result<Placement<'a>, Unplaced> {
    let mut call = Call::default();
    let placed = single(engine, request, Some(list), &mut call);
    let taken = match (&placed, &call.admitted) {
        (_, Some(places)) => Some(places.len()),
        (
            Err(Unplaced::Shed {
                emptied_by: ADMITS, ..
            }),
            None,
        ) => Some(0),
        _ => None,
    };
    engine.members_of(list).ruled_draw_out(asked_first, taken);
    placed
}

/// What a call's first ask found where it asked, ahead of the request's
/// maker, whether its request states a key of its place's sessions rule
/// ([`key_ahead`]): the key as the binding's sources hold it, with its
/// text, and the inner `None` where no source holds one. The outer `None`:
/// the word was not asked. The making behind that ask takes it as the
/// maker's own word ([`Made::said`]), and derives no key again.
type KeyAhead<'a> = Option<Option<(DerivedKey<'a>, &'a str)>>;

/// What the ask of [`key_ahead`] answered under the engine's catch.
enum KeyAnswer {
    /// The short path's own answer ([`super::super::single::alone_by`]).
    Ahead(Ahead),
    /// The place of the pin a request that states a key follows with no
    /// request made, behind a short path that left the request to its rule
    /// ([`Loaded::follow_ahead`](super::super::Loaded::follow_ahead)), and what
    /// the request's send tells the session table of it.
    Followed(AlonePick, Followed),
}

/// The first ask of a call for a single request over `list`, under a
/// document that asks first whether such a request states a key
/// ([`SingleFirst::Key`]). The place of a plain request that states no
/// route's rule and no key of its place's sessions rule is picked ahead of
/// the request's maker ([`Made`]), which is not built for it, as under a
/// document that asks a place first ([`place_ahead`]). The pick is the
/// request's whole answer: the session table has no word for a request
/// that states no key, nothing else of the document takes a word of a
/// lease, and the worker is handed on the pick's one read of it.
///
/// The key is asked as a making asks it: by the sources the request's
/// binding names, over the request's headers and its id
/// ([`KeySources::session`]). The binding is the one the list keeps for
/// its model: a making finds it by the model at each request, and the
/// list found it once. A request of another model than the list's finds
/// it by the model, as a making does. The short path asks at a place
/// under a sessions rule and nowhere else ([`super::super::single::alone_by`]):
/// a request of a binding that states no rule pays no read of a header.
///
/// A request that states a key is its rule's. Under a document that names
/// a place whose rule lets a key's pin be followed
/// ([`FirstAsk::follows_settled`](super::super::first_ask::FirstAsk::follows_settled)),
/// it follows its key's pin behind the short path's answer, while the key
/// stands settled and the pin's worker reads eligible
/// ([`Loaded::follow_ahead`](super::super::Loaded::follow_ahead)): the worker its
/// decision would follow. No request is made and no lease is issued. The
/// placement owes its send all the same, as under a lease: that send tells
/// the session table the request's dispatch ([`Encoders::following`]),
/// which writes nothing while the key stands settled and puts the pin back
/// where a claim took its place since the follow. The placement names the
/// routing value the key leaves in the clear, as a request made names it
/// ([`Made::key`]).
///
/// Any other request that states a key has its first decision asked
/// behind the word ([`behind_key`]), made with the key the word derived:
/// no source is read a second time. So is the decision of a request whose
/// pick keeps nobody, and it asks no pick again. Every other request is
/// asked as under any document ([`single`]): one that is not plain, and
/// one that states a rule. A request that states no rule and that a hard
/// demand its whole list meets keeps from plain is asked as a plain one
/// ([`not_plain`]).
///
/// The pick runs under the engine's catch, as a decision does, and so does
/// the follow. A request that states a budget has the budget's instant
/// read ahead of the pick ([`Call::left`]): the decision behind the word
/// counts the budget from there.
///
/// Out of line, behind [`first_ahead`].
///
/// [`KeySources::session`]: crate::document::KeySources::session
/// [`first_ahead`]: super::first_ahead
/// [`SingleFirst::Key`]: crate::engine::in_process::document::SingleFirst::Key
#[inline(never)]
pub(super) fn key_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    let unruled = request.admits.is_none();
    let Some(plain) = plain_of(request, &[], None).filter(|_| unruled) else {
        if unruled {
            return not_plain(engine, request, Some(list), &mut Call::default());
        }
        return single(engine, request, Some(list), &mut Call::default());
    };
    let began = (request.budget_micros != 0).then(Instant::now);
    let mut said: KeyAhead<'a> = None;
    let asked = engine.caught(|| {
        let members = engine.members_of(list);
        let states_key = |spec: &AppliedSpec, at: Option<u32>, _| {
            let sources = match at {
                Some(at) => spec.key_sources_at(at),
                None => spec.key_sources_for(request.model, Phase::Single),
            };
            let headers = ByKeptName::of(request);
            let session = sources.and_then(|sources| sources.session(&headers, request.request_id));
            said = Some(session);
            session.is_some()
        };
        let ahead =
            super::super::single::alone_by(engine, request.model, plain, members, states_key);
        // A request left to its rule follows its key's settled pin, under
        // a document that names a place whose rule lets it.
        if matches!(ahead, Ahead::Made) && engine.document.first_ask.follows_settled {
            let follow = || {
                let (derived, _) = said??;
                engine.follow_ahead(request.model, derived.key, members)
            };
            if let Some((pick, sent)) = follow() {
                return Ok(KeyAnswer::Followed(pick, sent));
            }
        }
        Ok(KeyAnswer::Ahead(ahead))
    });
    let placed = |pick: AlonePick| {
        let worker = worker_picked(engine, Some(list), pick).ok_or(Unplaced::NoWorkers)?;
        let label = engine.label_at(pick.profile);
        Ok(Placement::alone(Arc::clone(worker), label))
    };
    match asked.map_err(Unplaced::Refused)? {
        KeyAnswer::Ahead(Ahead::Place(pick)) => placed(pick),
        KeyAnswer::Followed(pick, sent) => {
            let mut placement = placed(pick)?;
            // The table is owed the request's dispatch, under no lease.
            placement.encoders = Encoders::following(engine.object, sent);
            let key = said.flatten();
            placement.routing_key = key.and_then(|(derived, _)| derived.key.plain);
            Ok(placement)
        }
        KeyAnswer::Ahead(_) => behind_key(engine, request, list, began, said),
    }
}

/// The first decision of a call behind the word [`key_ahead`] asked, over
/// `list`: the request states a key of its place's rule, or its pick kept
/// nobody. The call's budget is counted from `began`, the instant that
/// word's ask read. The decision is given all of the budget and asks no
/// pick for the request's place again ([`ask`]). Its request is made with
/// what the word found (`said`): the making derives no key again.
///
/// Out of line: a request that states no key and whose pick names its
/// worker runs none of it.
#[inline(never)]
fn behind_key<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    began: Option<Instant>,
    said: KeyAhead<'a>,
) -> Result<Placement<'a>, Unplaced> {
    let mut call = Call {
        began,
        ..Call::default()
    };
    let generation = engine.document.spec.generation();
    let seed = |made: &Made<'_, 'a>| {
        if let Some(session) = said {
            made.said.set(session);
            made.said_under.set(Some(generation));
        }
    };
    ask_seeded::<false, true, _>(engine, request, Some(list), &mut call, seed)
}

/// One ask for a single request over `list`, the list its caller lent:
/// one decision, and the first of its targets that can be sent to
/// ([`walk`]): ready ([`ready`]) and admitted by its route's rule. At a
/// pick the rule is asked of a worker that is ready, and of no other. A
/// target the decision asked is taken by the answer it was given there
/// ([`Sent`]): it is read once a decision, and its rule asked once. So is
/// the worker of a pick noted with its lease, for a request that states
/// no rule: the pick read it ([`Made::pick_read`]).
/// Where none can be sent to, the decision is given up by name, its
/// targets join the ones the call's next ask leaves out
/// ([`Call::missed`]), and the call's next ask answers ([`Call::again`]).
/// The later asks of a request that states a rule are held to the
/// workers the rule takes ([`hold_to_rule`]). A place the rule refuses
/// under the crate's own `passthrough` is answered here, by the next
/// worker of the list's order that the rule takes and that is eligible
/// ([`asked_on`]): the call asks no second time for it.
///
/// `RULE` says whether the request may state a rule. The call's first
/// ask of a request that states none is the instance that asks no rule
/// ([`single`]): such a request pays no test for a rule at its pick or
/// at a target of its walk. A walk that takes no target tests once
/// whether a rule is stated ([`hold_to_rule`]), in both instances.
///
/// `ASKED_AHEAD` is set for the call's first decision behind an ask that
/// stood ahead of it: the pick that [`place_ahead`] or [`owing_pick`]
/// asked for the request's place and that kept nobody ([`behind_pick`]),
/// the word [`key_ahead`] asked ([`behind_key`]), and the word a list
/// keeps that names no pick ([`behind_word`]). That ask is given all of
/// the request's budget, and its decision asks no pick for the place
/// again ([`decide`]). Every other ask leaves it unset.
///
/// `seed` is handed the request's maker ahead of its decision: the ask
/// behind [`key_ahead`] writes there what that word found, and the ask
/// behind a pick that kept nobody writes the place its lookup lends
/// ([`behind_pick`]). Every other ask hands one that writes nothing
/// ([`ask`]), and its instance holds no code of it.
///
/// [`Sent`]: crate::engine::in_process::made::Sent
fn ask_seeded<'a, const RULE: bool, const ASKED_AHEAD: bool, S>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
    seed: S,
) -> Result<Placement<'a>, Unplaced>
where
    S: FnOnce(&Made<'_, 'a>),
{
    let mut made = Made {
        budget_micros: if ASKED_AHEAD {
            request.budget_micros
        } else {
            call.left(request)?
        },
        ..Made::asked(engine, request, call)
    };
    seed(&made);
    let mut whole = None;
    let plain = if ASKED_AHEAD { None } else { made.plain() };
    let decided = decide(engine, &made, plain, &mut whole);
    if let Some(panic) = made.panicked.take() {
        raise(engine.object, panic, whole, decided);
    }
    let (alone, dated) = decided.map_err(Unplaced::Refused)?;
    let at = |place: u32| list?.workers.get(place as usize);
    // Each arm answers its own placement: a place's holds no decision, and
    // is written without the room of one.
    match alone {
        // The engine picked the place on the read of the worker that
        // found it eligible: the worker is not read again here, and its
        // route's rule is asked of it.
        Some(pick) => {
            // A place under a document whose counts of sends take a
            // lease's dispatch owes them its send, as a decision issued no
            // lease does: its whole answer stands out of line
            // ([`placed_owing`]). One test of the document's word for a
            // place of any other document: nothing of it takes that
            // dispatch. That answer asks the list whether a load limit reads
            // the send, where the counts serve load limits alone.
            if engine.document.first_ask.owes_sends_unadmitted {
                let key = made.key();
                return placed_owing::<RULE, true>(engine, request, list, call, pick, key, dated);
            }
            let worker = worker_picked(engine, list, pick).ok_or(Unplaced::NoWorkers)?;
            if RULE && !admitted(request, worker.as_ref()) {
                // Under the crate's own `passthrough` the rule is asked on
                // of the list in its order: the first worker it takes
                // that is eligible is the request's place, as the call's
                // next decision would name it. The request's key is read
                // ahead of it: the walk writes in the call.
                let on = match list {
                    Some(list) if asks_on(engine, request.model, pick, call) => {
                        let key = made.key();
                        asked_on(request, list, pick, call)?.map(|next| (next, key))
                    }
                    _ => None,
                };
                let Some((next, key)) = on else {
                    let id = named(engine, list, pick.place).ok_or(Unplaced::NoWorkers)?;
                    call.missed.push(id);
                    // The pick read the worker ready, and a place holds no
                    // decision: the rule is asked of the list at once.
                    hold_to_rule(request, list, None, &mut call.admitted)?;
                    return call.again(|call| ask::<RULE, false>(engine, request, list, call));
                };
                let mut placement =
                    Placement::alone(Arc::clone(next), engine.label_at(pick.profile));
                placement.routing_key = key;
                return Ok(placement);
            }
            let mut placement = Placement::alone(Arc::clone(worker), engine.label_at(pick.profile));
            placement.routing_key = made.key();
            Ok(placement)
        }
        None => {
            // The word on the request's key is stated where the walk makes
            // the placement's guard, off the maker's own cell: the guard
            // is told the kind of the key's source beside its profile's
            // word, and the walk reads nothing of the decision for it
            // ([`DecisionGuard::tell_key_from`]). The cell is borrowed
            // here, ahead of the call's list of misses: the maker borrows
            // that list.
            let from = &made.key_from;
            let states = |held: &mut DecisionGuard<_>| held.tell_key_from(from.get());
            // The pass writes its decision ahead of every answer but a
            // place. The walk reads it in this room: taken out of it, the
            // decision was copied once more on every road. The walk makes
            // the one guard of it ([`DecideOutcome::copied`]): nothing
            // behind the walk makes another of this room.
            let Some((decided, later)) = &whole else {
                return Err(Unplaced::Refused(DecisionRefused::Faulted));
            };
            let (key, sent) = (made.key(), made.sent.get());
            let now = dated.unwrap_or_else(Instant::now);
            // A pick that was issued no lease under a document whose counts
            // of sends take a lease's dispatch owes them its send, beside
            // the load limits of an admission too: a decision over a request's
            // bare facts holds none there. The walk asks behind its own
            // test of the lease: a leased decision reads nothing here.
            //
            // The send states `now` on the engine's clock as the decision
            // in this room kept it beside the request ([`Dated`]): read
            // where a send is owed, of the one cell and nothing else of the
            // request's making, whose call lends its misses to the walk.
            let owes = |rank| {
                if engine.document.first_ask.owes_sends_unadmitted {
                    owing(engine, request, now, made.dated.micros_at(now), rank)
                } else {
                    Encoders::default()
                }
            };
            let missed = &mut call.missed;
            let taken = walk(
                engine,
                decided,
                *later,
                now,
                missed,
                owes,
                states,
                |target| {
                    let worker = at(target.position);
                    // The lookup's answer stands for a target it asked, and
                    // a noted pick's own read for its worker.
                    let sendable = sent.answer(target.position).unwrap_or_else(|| {
                        worker.is_some_and(|worker| {
                            // A request with no rule is sent to a worker that
                            // is ready.
                            if RULE {
                                sendable(request, worker.as_ref())
                            } else {
                                ready(worker.as_ref())
                            }
                        })
                    });
                    match worker {
                        Some(worker) if sendable => Ok((Arc::clone(worker), None)),
                        _ => Err([Some(target.id), None]),
                    }
                },
            );
            // One match takes the placement out of the walk's answer. A
            // `?` ahead of a `let else` takes it out in two steps, and a
            // build copies it at each.
            match taken {
                Ok(Some(mut placement)) => {
                    placement.routing_key = key;
                    Ok(placement)
                }
                Ok(None) => {
                    // The walk gave the decision up: a rule is asked of
                    // the list while the call holds none.
                    hold_to_rule(request, list, None, &mut call.admitted)?;
                    call.again(|call| ask::<RULE, false>(engine, request, list, call))
                }
                Err(unplaced) => Err(unplaced),
            }
        }
    }
}

/// [`ask_seeded`] with nothing found ahead of the request's maker: every
/// ask of a call but the one behind [`key_ahead`]. Built into its callers:
/// each instance is the one it was, and the seed is no code in it.
#[inline(always)]
pub(super) fn ask<'a, const RULE: bool, const ASKED_AHEAD: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    ask_seeded::<RULE, ASKED_AHEAD, _>(engine, request, list, call, |_| ())
}

/// The decision of a call's single request that an ask ahead of its maker
/// did not find plain ([`plain_of`]) and that states no route's rule: that
/// ask's last call, with the four arguments its decision took
/// ([`single`]). So an ask's own lines are what they were, but for the
/// name called.
///
/// A request that states no hard demand is handed to its decision at
/// once: one test of its demand here, and nothing built for it. A request
/// that states one is asked whether its list meets it ([`demanding`]).
///
/// Out of line. With the demand's test in an ask's own lines the compiler
/// formed that ask's test of a plain request anew, and a plain request
/// paid 6 to 8 instructions more, counted with Callgrind. With other
/// arguments than its decision's at an ask's last call, a plain request
/// paid 2 more.
#[inline(never)]
pub(super) fn not_plain<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    debug_assert!(request.admits.is_none(), "a rule is asked of a decision");
    if request.demands.is_none() {
        return single(engine, request, list, call);
    }
    demanding(engine, request, list, call)
}

/// [`not_plain`] of a request that states a hard demand.
///
/// A hard demand that every worker of the request's list meets narrows
/// nothing: the request's decision would keep every worker the demand is
/// judged of. Such a request is asked again as one that states none, where
/// that makes it plain ([`met`]). A first attempt whose demand a worker of
/// the list fails is held to the workers that meet it, where one pick
/// among them answers it ([`unmet`]). A retry is handed to its decision,
/// as it was.
///
/// Two tests here tell the three apart early. A retry is never plain
/// ([`plain_of`]), so it leaves ahead of the list's entry: a host may
/// state a retry's runtime as a demand, and a list of one runtime meets
/// that. Then the demand's runtime alone is judged of the list
/// ([`list_meets`]), the first of a request's demands
/// ([`Demands::unmet_by`]): a list of two runtimes fails it. The whole
/// demand is judged behind both ([`met`], [`held_to_demand`]), so neither
/// test decides what a request is answered.
///
/// Out of line: a request that states no demand runs none of it. The
/// whole demand is not judged here, and no demand behind the runtime is
/// judged here alone. Judged at once, the whole demand read every field
/// ahead of its first compare, in a frame of six saved registers: a
/// request whose list failed the runtime paid 54 instructions more than
/// its decision, counted with Callgrind. Judged here one demand after
/// another, the later demands were left as calls, and the frame they
/// need was built for every request: that request paid 44 more, and one
/// whose list failed the last demand 145.
#[inline(never)]
fn demanding<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    let first = request.attempt == 0 && request.tried.is_empty();
    let runtime = Demands {
        runtime: request.demands.runtime,
        ..Demands::default()
    };
    if !first {
        return single(engine, request, list, call);
    }
    if list_meets(engine, list, runtime) {
        return met(engine, request, list, call);
    }
    unmet(engine, request, list, call)
}

/// Whether every worker of `list` meets `demands`: the runtime a request
/// states alone ([`demanding`]), or the whole of what it states ([`met`]).
/// `false` where no list is lent.
///
/// The list says so by its own entry, one judgement for the list and no
/// row read
/// ([`PoolRecords::all_meet`](crate::engine::records::PoolRecords::all_meet)).
/// The entry is read where the list's records stand
/// ([`Loaded::members_kept`]): nothing is made here, so the test refuses
/// no list lent wrong and stands under no catch.
///
/// So a request that states a demand is decided, as it was, in three
/// cases, whatever its list states. A list's first such request is, where
/// nothing made the list's records ahead of it: its decision makes them.
/// A request whose named profile brings in a document of its own is, each
/// time: a list's cell takes the value of the document in force first.
/// And so is each such request over a list that its host published ahead
/// of the document in force, until the host publishes the list again.
///
/// In its caller's own lines: it calls nothing.
#[inline(always)]
fn list_meets(engine: Loaded<'static, '_>, list: Option<LentList<'_>>, demands: Demands) -> bool {
    let records = list.and_then(|lent| engine.members_kept(lent));
    let records = records.and_then(|members| members.records.get());
    records.is_some_and(|records| records.all_meet(demands))
}

/// [`demanding`] of a first attempt whose list meets the runtime it
/// demands.
///
/// Where every worker of the list meets the whole demand ([`list_meets`])
/// and the request is plain but for it ([`plain_of`]), a copy of the
/// request with the demand cleared takes the road the document asks of a
/// plain request ([`placed_under`]), as a request whose band is cut is
/// asked by a copy ([`placed_cut`]): it is placed where the plain request
/// is, and no decision is made for it. One whose demand a worker fails
/// goes the way of a list that fails the runtime ([`unmet`]). One that is
/// not plain for another reason too is handed to its decision, as it was.
///
/// The whole demand is judged, and not the part of it that the request's
/// role holds ([`Demands::held_by`]): a list that meets the whole meets
/// each part, and a request whose role holds less is decided, as it was.
///
/// Both tests stand ahead of the copy that is asked: a request that is
/// decided pays for none. Out of line: [`demanding`] builds no frame.
///
/// [`placed_under`]: super::placed_under
/// [`placed_cut`]: super::placed_cut
#[inline(never)]
fn met<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    let undemanding = || PlaceRequest {
        demands: Demands::default(),
        ..*request
    };
    if !list_meets(engine, list, request.demands) {
        return unmet(engine, request, list, call);
    }
    if plain_of(&undemanding(), &[], None).is_none() {
        return single(engine, request, list, call);
    }
    super::placed_under(engine, &undemanding())
}

/// [`demanding`] of a first attempt whose list does not meet its demand by
/// the list's entry ([`list_meets`]): a worker fails the runtime it
/// demands, or a demand judged behind the runtime ([`met`]), or the list
/// keeps no records yet.
///
/// Under a document one of whose profiles turns the crate's own rotation
/// ([`Engine::turns_a_set`]) the request is held first to the workers that
/// meet its demand, where one pick among them answers it
/// ([`held_to_demand`]). Under every other document it is handed to its
/// decision, as it was, behind one read of the build's mark.
///
/// So it is under a document a binding of which names a source of a
/// routing value ([`AppliedSpec::names_key_source`]), behind one read
/// more: a request made states its key, which its placement names, and a
/// pick names none. Such a request's placement names the value, as it
/// did, so the hold turns no answer of any document.
///
/// Where a hold may follow, the word the list keeps is read ahead of it,
/// of whatever model it is
/// ([`super::super::PoolMembers::alone_of_first`]). A word that names no
/// place the rotation picks at alone hands the request to its decision
/// here: no pick would follow a hold, and a place of another kind pays
/// these reads and no more. No name is compared for it. A gateway's list
/// is one model's, and a request of another model than the list's is
/// decided there, as it was. Where the word names such a place, and where
/// the list keeps none yet, the hold compares the name and asks what is
/// missing.
///
/// Out of line, and it builds no frame: it reads what stands and calls
/// nothing, and the call it hands the request to is its last act.
///
/// [`Engine::turns_a_set`]: crate::engine::framework::Engine::turns_a_set
#[inline(never)]
fn unmet<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    let spec = engine.document.spec.engine();
    if !spec.turns_a_set() || engine.document.spec.names_key_source() {
        return single(engine, request, list, call);
    }
    let kept = list.and_then(|lent| engine.members_kept(lent));
    if let Some(word) = kept.and_then(|members| members.alone_of_first()) {
        let follows = match word {
            Some((profile, AloneAsks::Nothing)) => {
                spec.own_picker(profile.0) == Some(OwnPicker::Turns)
            }
            _ => false,
        };
        if !follows {
            return single(engine, request, list, call);
        }
    }
    held_to_demand(engine, request, list, call)
}

/// [`unmet`] under a document one of whose profiles turns the crate's own
/// rotation: the call's first ask ([`ask`]), behind the hold of that
/// rotation to the workers that meet the request's demand.
///
/// A request's decision keeps the workers of its list that meet its hard
/// demand ahead of every stage, and is made among their places
/// ([`PoolRecords::meeting`]). Under the crate's own rotation that
/// decision takes no turn of the list: the workers it keeps take turns by
/// the rotation of their own set. One pick among the same places names
/// the same worker by the same turn, as it does for a request held to the
/// workers its route's rule takes ([`ruled`]). So the call is held here as
/// that one is held ([`hold_ahead`]): the places the demand keeps stand in
/// the call ([`Call::admitted`]) under the rotation's mark
/// ([`Call::held_by_rotation`]), and a copy of the request with the demand
/// cleared is asked. The copy is plain but for the places
/// ([`Made::held`]): the engine's short path picks among them, and no
/// whole decision is made. Where that path names no pick, the copy is
/// decided among the places: where no worker that meets the demand is
/// eligible, where the list is dialed on no wire the request states, and
/// at each later ask of the call. No stage reads a request's demand
/// behind the door that keeps it, so that decision is the one the request
/// was asked.
///
/// No request is made for a pick, so a pick's placement names no routing
/// value. A decision's names the one its binding's sources derive, so no
/// request comes here under a document that names such a source
/// ([`unmet`]): the pick withholds no value that the decision named.
///
/// The pick is the whole answer: none is noted with a lease
/// ([`single::noted`](super::super::single::noted)). A first attempt is
/// held here where the call asks a place or a key first ([`not_plain`]):
/// the document of a draw names no place of the rotation. Such a document
/// keeps no sample, and takes no word on a lease beside its session
/// table's, which has none for this pick. Under a document that asks
/// more of a pick, the call asks a request that states a demand its
/// decision first, as the request states it.
///
/// The request is held where all of this is so, and is handed to its
/// decision ([`single`]) where any of it is not. Its list keeps records:
/// nothing is made here, as nothing is where the list's entry is read
/// ([`list_meets`]). Its place is one where a pick follows the hold: the
/// list's own word names the place's profile and asks nothing beside it
/// ([`AloneAsks::Nothing`], as the short path reads it), and that
/// profile's picker is the crate's own rotation ([`OwnPicker::Turns`]).
/// At a place that asks more of a request (the charge of its binding's
/// admission, its labels, a key of its sessions rule), and under any
/// other picker, the short path names no pick for a held request: every
/// ask is a whole decision, which its own door holds to the same places,
/// and no hold is opened for it. The word is read as the list keeps it
/// ([`super::super::PoolMembers::alone_kept`]): that read asks no stage
/// and fills nothing. A list that keeps no word of the request's model
/// is asked it under the engine's catch ([`word_asked`]). Most requests
/// whose place takes no pick never come here: [`unmet`] reads the list's
/// word first, with no name compared. The request is plain but for its
/// demand ([`plain_of`]). And a worker of the list fails the demand while
/// another meets it, judged as the decision judges a single request's: as
/// the request states it, of the list whole. A demand that no worker
/// meets is the decision's to refuse by its own word, as it is behind a
/// rule that takes no worker ([`taken_by_none`]).
///
/// The hold is none of the call's asks ([`ASKS`]), and its time is the
/// request's: the count of the budget starts ahead of it
/// ([`Call::begin`]), as ahead of a rule's hold.
///
/// Out of line: a request under a document with no such profile runs none
/// of it.
///
/// [`PoolRecords::meeting`]: crate::engine::records::PoolRecords::meeting
/// [`ASKS`]: super::super::call::ASKS
/// [`taken_by_none`]: super::taken_by_none
#[inline(never)]
fn held_to_demand<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    debug_assert!(call.admitted.is_none(), "a call's first ask");
    let Some(lent) = list else {
        return single(engine, request, list, call);
    };
    let Some(members) = engine.members_kept(lent) else {
        return single(engine, request, list, call);
    };
    let word = match members.alone_kept(request.model) {
        Some(word) => word,
        None => word_asked(engine, members, request.model)?,
    };
    let Some((profile, AloneAsks::Nothing)) = word else {
        return single(engine, request, list, call);
    };
    let spec = engine.document.spec.engine();
    if spec.own_picker(profile.0) != Some(OwnPicker::Turns) {
        return single(engine, request, list, call);
    }
    let undemanding = PlaceRequest {
        demands: Demands::default(),
        ..*request
    };
    let records = members.records.get();
    let (Some(records), Some(_)) = (records, plain_of(&undemanding, &[], None)) else {
        return single(engine, request, list, call);
    };
    call.begin(request);
    let mut places = Vec::with_capacity(lent.workers.len());
    let failed = records.meeting(request.demands, None, &mut places);
    if failed.is_none() || places.is_empty() {
        return single(engine, request, list, call);
    }
    call.admitted = Some(places);
    call.held_by_rotation = true;
    ask::<false, false>(engine, &undemanding, list, call)
}

/// The list's own word of the single place of `model`, asked where
/// `members` keeps no word of that model
/// ([`super::super::PoolMembers::alone`]): the list's first fill, or the
/// word of another model than the list's, which asks the document. It
/// runs under the engine's catch, as the same ask ahead of a plain
/// request's pick does ([`place_ahead`]): a fault costs its request alone.
/// The list keeps its first fill, so every later request of that model
/// reads the word where it stands.
///
/// Out of line: a gateway's list is one model's, and asks once.
#[cold]
#[inline(never)]
fn word_asked(
    engine: Loaded<'static, '_>,
    members: &super::super::PoolMembers,
    model: &str,
) -> Result<Option<super::super::AloneWord>, Unplaced> {
    let spec = &engine.document.spec;
    let word = engine.caught(|| Ok(members.alone(spec, model)));
    word.map_err(Unplaced::Refused)
}

/// The first ask of a call for a single request over `list` ([`ask`]),
/// behind one test of whether the request states a route's rule
/// ([`PlaceRequest::admits`]). A request that states none is asked by the
/// instance that asks no rule: this test stands in place of the one its
/// pick ran, and of the one each ready target of its walk ran. One that
/// states a rule opens its call out of line ([`ruled`]), under a document
/// one of whose profiles holds such a request ahead: its picker takes
/// turns, or one of its scorers orders by its rows
/// ([`Engine::some_hold_ahead`](crate::engine::framework::Engine::some_hold_ahead)).
/// Under any other no call is held ahead, and the request is asked at
/// once by the instance that asks its rule: of its pick, and of each
/// ready target of its walk.
pub(super) fn single<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if request.admits.is_some() {
        // Under a document none of whose profiles holds a ruled request
        // no call is held ahead: one read of the build's mark, and the
        // ask at once. The rule is asked of the pick there, as behind a
        // hold.
        if engine.document.spec.engine().some_hold_ahead() {
            return ruled(engine, request, list, call);
        }
        return ask::<true, false>(engine, request, list, call);
    }
    ask::<false, false>(engine, request, list, call)
}

/// The first ask of a call for a single request that states a route's
/// rule ([`PlaceRequest::admits`]): [`ask`], behind the hold of a picker
/// that takes turns or of a scorer that orders by its rows.
///
/// Under a profile whose picker takes turns
/// ([`Picker::takes_turns`](crate::engine::Picker::takes_turns)), or one
/// of whose scorers orders a single request's rows by a figure it takes
/// over them
/// ([`Scorer::orders_by_its_rows`](crate::engine::Scorer::orders_by_its_rows)),
/// the rule is asked of every worker of the list ahead of the call's first
/// ask ([`hold_ahead`]). Where it refuses one and takes another, every
/// ask of the call is held to the workers it takes. Under a picker that
/// takes turns the request's turn
/// goes among them, by their own rotation, and it takes no turn of the
/// whole list. A turn of the list is a request's that may be sent to
/// every worker of it. The first ask's request is one pick among them
/// where it is plain but for the hold ([`Made::held`]) and its picker is
/// the crate's own rotation: the engine's short path reads each of them
/// once, and makes no whole decision. A later ask, a retry, a request
/// that states a demand, every request under a host's own picker and
/// every request such a scorer holds are
/// decided whole among them: the scorer's figure counts no worker the
/// rule refuses. Where the rule takes every worker, the request
/// takes the list's turn, as one with no rule does. Where it takes none,
/// the request is shed there, or left to the decision that refuses it
/// for a demand no worker meets ([`taken_by_none`]). Under a profile
/// that holds no request so, the rule is asked of a decision's targets in
/// their order, and of the list where none of them can be sent to
/// ([`hold_to_rule`]). So it is, whatever its stages, for a request of a
/// model whose first binding asks a fact of the request: the two words
/// are read by the model alone, and no one profile is such a model's.
///
/// One request that such a scorer holds may never come here: a plain one
/// that states no budget, over sixteen workers or more, under a document
/// that draws each single place. Its place is drawn among the workers its
/// rule takes, ahead of this ask ([`drawn_under_rule`]): the rule is asked
/// of the workers the draws land on and of no other. Where that draw
/// names no place, the request is asked here and held as every other is.
///
/// A call that holds places already keeps them: a request that names its
/// worker is held to that worker's one place ([`target`]). A request with
/// no list lent has no worker to ask the rule of.
///
/// The hold is none of the call's asks ([`ASKS`]), and its time is the
/// request's: the count of the budget starts ahead of it
/// ([`Call::begin`]). The rule is asked of a pick all the same, and its
/// answer there decides.
///
/// Out of line: a request with no rule runs none of it.
///
/// [`ASKS`]: super::super::call::ASKS
/// [`taken_by_none`]: super::taken_by_none
/// [`target`]: super::target
#[inline(never)]
fn ruled<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if let Some(list) = list {
        let spec = engine.document.spec.engine();
        if call.admitted.is_none() {
            if let Some(rotation) = spec.turns_for(request.model, request.phase()) {
                call.begin(request);
                hold_ahead(engine, request, list, call, rotation)?;
            }
        }
    }
    ask::<true, false>(engine, request, list, call)
}
