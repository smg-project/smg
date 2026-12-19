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
        decision::{Decision, LiftedVeto, ShedReason, Target, ADMITS},
        decision_engine::{AlonePick, DecisionRefused, RequestMaker},
        framework::{AloneAsks, HeldAhead, DRAW_FROM},
        in_process::{
            call::{Call, ASKED_AGAIN},
            lists::LentList,
            made::{ready, Made},
            request::{
                matched_of, plain_of, plain_single, shown, ByKeptName, PlaceRequest, ShownHeaders,
            },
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

mod demand;

/// The send a placement of `request` owes under no lease ([`Placement::taken`]), for
/// [`Encoders::owing`]: the target's `rank`, and what a lease of the request's bare facts states
/// ([`Made::bare`]: its tokens, and its text's bytes where it states none), issued at `now` on the
/// engine's clock. A count of sends so gets what a lease's dispatch would give it. It reads the
/// request and nothing of its making: the walk calls it while the call's misses are lent.
///
/// `counted` is `now` as the decision's facts count it ([`Dated`]); `None` counts it here.
/// Passing it saves counting the clock again on every send owed. Out of line, so the ask of a
/// request that owes no send does not carry this body.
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

/// The whole answer of a request whose pass picked `pick`, under a document whose counts of sends
/// take a lease's dispatch: the worker at the place, owing its send ([`owing`]) dated at `dated`,
/// or now where the pass read none. With `ASK`, none is owed over a list no load limit reads
/// ([`PoolMembers::listed`](super::super::PoolMembers::listed)) where those counts serve them alone.
///
/// # Errors
///
/// [`Unplaced::NoWorkers`] where the list holds no worker at the place, and what the call's next
/// ask answers behind a worker the rule refuses.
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

/// The first ask of a call for a single request over `list` under [`SingleFirst::Place`]. A plain
/// request with no route's rule is picked ahead of its maker ([`Made`]): the pick is its whole
/// answer, with no decision made and no clock read but a budget's. The pick runs under the
/// engine's catch: a panicking picker, or a list lent with facts of another count than its
/// workers, costs its request alone ([`DecisionRefused::Faulted`]).
///
/// A request that is not plain goes to [`not_plain`]; a ruled one never comes here. Where the
/// pick names no place (a charged place, a model whose requests find their binding by their own
/// facts, a pick that keeps nobody), the request goes to [`picked_by_request`] under a document
/// that picks by the request's binding, else to [`behind_pick`].
///
/// [`SingleFirst::Place`]: crate::engine::in_process::document::SingleFirst::Place
#[inline(never)]
pub(super) fn place_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    debug_assert!(request.admits.is_none(), "a rule is asked of a decision");
    let Some(plain) = plain_single(request) else {
        return not_plain_ahead(engine, request, list);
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
        // No pick by the list's word: the request's own binding names the pick under a document that
        // picks so; else, or where that pick keeps nobody, the request is asked its decision. Each
        // answers the request whole and is called last, so the frame of the word's pick holds neither.
        Ahead::Bare | Ahead::Charged | Ahead::Made => {
            return if engine.document.first_ask.picked_by_request {
                picked_by_request(engine, request, list, began)
            } else {
                behind_pick(engine, request, list, began, None, None)
            };
        }
    };
    let worker = worker_picked(engine, Some(list), pick).ok_or(Unplaced::NoWorkers)?;
    let label = engine.label_at(pick.profile);
    Ok(Placement::alone(Arc::clone(worker), label))
}

/// Cold fallback for [`place_ahead`] when the request is not plain, keeping `Call::default()`
/// construction off the hot frame.
#[cold]
#[inline(never)]
fn not_plain_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    not_plain(engine, request, Some(list), &mut Call::default())
}

/// The first ask of a call for a single request over `list` under [`SingleFirst::Owing`]: the
/// counts of sends take a lease's dispatch, one pick decides some single place for every request,
/// and the request of every other single place is made.
///
/// It reads only the list's kept value ([`Loaded::members_kept`]) and the kind of its word, so it
/// builds no frame. A list whose word names no pick
/// ([`PoolMembers::keeps_no_pick`](super::super::PoolMembers::keeps_no_pick)) goes to
/// [`behind_word`], which checks the word by the request's model; every other request, a list
/// that keeps no word yet included, goes to [`owing_pick`].
///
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

/// The first decision of a request whose list keeps a word that names no pick ([`owing_ahead`]):
/// it is made, given its whole budget counted from this ask's instant, and asks no pick or word of
/// the list again ([`ask`]). A request of another model than the word's, or that states a rule,
/// goes to [`owing_pick`]. No charge stands ahead: this decision asks its pass no pick and charges
/// its own request ([`FirstAsk::notes_charged`](super::super::first_ask::FirstAsk::notes_charged)).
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

/// The pick ahead of the maker under [`owing_ahead`]: a plain request with no rule is picked as
/// [`place_ahead`] picks, and owes its send ([`placed_owing`]), dated at this ask's budget instant
/// or else at the placement's own; the placement names no key. A ruled request goes to [`single`];
/// a word that names no pick, a request not plain, or a pick that keeps nobody to [`behind_pick`].
/// A `kept` word is read outside the engine's catch (it asks no stage and fills nothing).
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
        return behind_pick(engine, request, list, began, None, None);
    };
    // Where the counts of sends serve load limits alone, a list that shares no worker with a load
    // limit's pool owes no send, and is answered as under no admission. `placed_owing` does not ask
    // that again.
    if engine.document.first_ask.sends_serve_load_limits && !members.listed(engine) {
        let worker = worker_picked(engine, Some(list), pick).ok_or(Unplaced::NoWorkers)?;
        let label = engine.label_at(pick.profile);
        return Ok(Placement::alone(Arc::clone(worker), label));
    }
    let call = &mut Call::default();
    placed_owing::<false, false>(engine, request, Some(list), call, pick, None, began)
}

/// The pick of a plain request whose list's word named none ([`place_ahead`]), under
/// [`FirstAsk::picked_by_request`](super::super::first_ask::FirstAsk::picked_by_request): its own
/// facts find its binding with no request made ([`matched_of`]), and one pick of that profile
/// ([`Loaded::pick_ahead_bounded`]), under the engine's catch, is its whole answer. Else (a word
/// that stands, no binding, a pick that keeps nobody — including an in-order picker whose first
/// [`DRAW_BOUND`](crate::engine::framework::DRAW_BOUND) workers are ineligible) [`behind_pick`]
/// decides from `began`, lent what a lookup answered and any view headers read to find it.
#[inline(never)]
fn picked_by_request<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    began: Option<Instant>,
) -> Result<Placement<'a>, Unplaced> {
    let mut kept_headers = None;
    let found = engine.caught(|| {
        let members = engine.members_of(list);
        let spec = &engine.document.spec;
        let (word, kept) = members.alone_and_kept(spec, request.model);
        if word.is_some() {
            return Ok(ByRequest::Fell(None));
        }
        let facts = matched_of(request);
        let (profile, lent) = found_by_request(spec, kept, request, &facts, &mut kept_headers);
        let Some(profile) = profile else {
            return Ok(ByRequest::Fell(lent));
        };
        let eligible = |state: RoutingState| state.eligible();
        let position = engine.pick_ahead_bounded(profile, members, eligible);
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
        ByRequest::Fell(lent) => behind_pick(engine, request, list, began, lent, kept_headers),
    }
}

/// The profile of the binding `facts` find ([`matched_of`]), and the place to lend the decision
/// behind ([`picked_by_request`]). A request of the list's model (`kept`) is found among the
/// bindings the list keeps ([`ModelTakers::found`](crate::engine::framework::ModelTakers::found))
/// in this frame, with no call; any other, or one whose model has a binding that asks more than a
/// size and a band, by [`drawn_profile_with_headers`].
#[inline(always)]
fn found_by_request<'a>(
    spec: &AppliedSpec,
    kept: Option<&super::super::AloneKept>,
    request: &PlaceRequest<'a>,
    facts: &RequestFacts<'_>,
    kept_headers: &mut Option<ShownHeaders<'a>>,
) -> (Option<super::super::AloneProfile>, Option<usize>) {
    debug_assert_eq!(facts.phase, Phase::Single, "a list keeps its singles' own");
    let Some(takers) = kept.and_then(|kept| kept.4.as_ref()) else {
        return drawn_profile_with_headers(spec, request, facts, kept_headers);
    };
    let found = takers.found(facts);
    debug_assert_eq!(
        found,
        spec.engine().drawn_profile_of(facts),
        "a list's bindings answer as the lookup of every binding does"
    );
    found
}

/// [`Engine::drawn_profile_of`](crate::engine::framework::Engine::drawn_profile_of) over `facts`
/// plus the view's headers read off `request` ([`shown`]), storing the snapshot in `kept_headers`
/// so [`behind_pick`] seeds [`Made::headers`] with the same headers that lent the place. A view
/// with no headers reads none. Out of line: a model whose bindings are kept in
/// [`ModelTakers`](crate::engine::framework::ModelTakers) never calls here.
#[inline(never)]
fn drawn_profile_with_headers<'a>(
    spec: &AppliedSpec,
    request: &PlaceRequest<'a>,
    facts: &RequestFacts<'_>,
    kept_headers: &mut Option<ShownHeaders<'a>>,
) -> (Option<super::super::AloneProfile>, Option<usize>) {
    let framework = spec.engine();
    if spec.view_headers().next().is_none() {
        return framework.drawn_profile_of(facts);
    }
    let headers = kept_headers.insert(shown(spec, request.headers, |_| None));
    let with_headers = RequestFacts {
        headers: headers.as_slice(),
        ..*facts
    };
    framework.drawn_profile_of(&with_headers)
}

/// The profile [`found_by_request`] names, for a headerless draw ahead of a making
/// ([`drawn_ahead`]), by the same two roads, each one call: a request of its list's model among
/// the bindings the list keeps ([`profile_among`]), any other by the engine's lookup. A debug
/// build holds the first road to the second's answer.
#[inline(always)]
fn profile_ahead_of_draw(
    framework: &super::super::Engine,
    takers: Option<&super::super::ModelTakers>,
    facts: &RequestFacts<'_>,
) -> Option<super::super::AloneProfile> {
    let Some(takers) = takers else {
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

/// Populate `kept_headers` once with the view headers from `request`, attach them to `facts`,
/// and return the matching binding's draw profile
/// ([`Engine::drawn_profile_of`](crate::engine::framework::Engine::drawn_profile_of)). Keeping the
/// single snapshot on `facts` ensures [`Loaded::place_drawn`] fallback sees the same headers.
/// Out of line: models without header-matched bindings never call here.
#[inline(never)]
fn profile_with_headers<'r, 'a>(
    spec: &AppliedSpec,
    request: &PlaceRequest<'a>,
    kept_headers: &'r mut Option<ShownHeaders<'a>>,
    facts: &mut RequestFacts<'r>,
) -> Option<super::super::AloneProfile>
where
    'a: 'r,
{
    let shown_headers = kept_headers.insert(shown(spec, request.headers, |_| None));
    facts.headers = shown_headers.as_slice();
    spec.engine().drawn_profile_of(facts).0
}

/// The profile the bindings a list keeps of its model find for `facts`
/// ([`ModelTakers::found`](crate::engine::framework::ModelTakers::found)). Out of line, a leaf that
/// calls nothing and saves no register: the draw's frame then holds no lookup for a request whose
/// list's word names its profile.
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
    /// No pick: [`behind_pick`] decides, lent the place the engine's lookup lends
    /// ([`Engine::lend_of`](crate::engine::framework::Engine::lend_of)); `None` where no lookup ran.
    Fell(Option<usize>),
}

/// The first decision of a call whose pick ahead kept nobody ([`place_ahead`], [`owing_pick`]):
/// given the whole budget, counted from `began`, and asking no pick again ([`ask`]). Under
/// [`FirstAsk::picks_charged`](super::super::first_ask::FirstAsk::picks_charged) a charged place is
/// charged and picked here first ([`charged_ahead`]); a request charged there whose pick kept nobody
/// is asked as no first ask, so it is charged once. `lent` and any `headers` read for that lookup
/// go to the making ([`Made::lent`], [`Made::headers`]).
#[cold]
#[inline(never)]
fn behind_pick<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    began: Option<Instant>,
    lent: Option<usize>,
    headers: Option<ShownHeaders<'a>>,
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
    let seed = |made: &Made<'_, 'a>| {
        made.lent.set(lent);
        if let Some(headers) = headers {
            let _ = made.headers.set(headers);
        }
    };
    ask_seeded::<false, true, true, _>(engine, request, Some(list), &mut call, seed)
}

/// What [`charged_ahead`] answers of a call's plain request.
pub(super) enum Charged {
    /// The request's place is a charged one: it passed the charge, and
    /// this is its pick.
    Picked(AlonePick),
    /// A charged place whose pick kept nobody: the charge stands, and the call's later ask decides.
    Nobody,
    /// Nothing was charged and nothing picked: the place is no charged
    /// one, or the request carries a ticket.
    No,
}

/// The charge and the pick of a call's plain request at a charged place, behind a pick ahead that
/// named none ([`behind_pick`]). The request is charged as a whole decision charges
/// ([`admitted::charge_unmade`](super::super::admitted::charge_unmade)), over the facts that find
/// its binding ([`matched_of`]) and the size it states of its body; one its host asks again is
/// charged nothing ([`PlaceRequest::asked_again`]). One a limit in `enforce` refuses is answered
/// that limit's shed, and takes no turn of its list. Else one pick of the place's profile
/// ([`single::charged`](super::super::single::charged)) is its whole answer: no request is made.
///
/// Nothing is charged or picked ([`Charged::No`]) where the model's place is no charged one, or
/// the request carries a ticket: the call's first decision then charges by its own rules. All of
/// it runs under the engine's catch: a failure costs its request alone and is counted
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
                names_refusal(engine, request, &facts, &refused);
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

/// [`names_amount`] of a request that the limits' step of `engine`
/// refused ahead of a making, with the limit's `refusal` block named
/// beside the amount and by it ([`PlaceRequest::refusal_block_kept`]):
/// the block of the binding that `facts`, the step's own, find under the
/// document that `engine` reads.
fn names_refusal(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    facts: &RequestFacts<'_>,
    refused: &Decision,
) {
    names_amount(request, refused);
    if let Decision::Shed(shed) = refused {
        super::super::refusal::told_by(engine, request, facts, shed.amount);
    }
}

/// A plain request's charge ahead of its place's charged draw ([`drawn_ahead`]), as a whole
/// decision charges ([`admitted::charge_unmade`](super::super::admitted::charge_unmade)): over
/// `facts`, given a draw's budget and seed, at the draw's instant. A refusal by a limit in
/// `enforce` is the draw's whole answer. Its caller runs it under the engine's catch, with the
/// draw, and only the caller draws: a second call here put the draw out of line in a build.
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
            names_refusal(engine, request, facts, &refused);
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
    Result<(Target, LiftedVeto), Unplaced>,
    super::super::AloneProfile,
    Instant,
);

/// What [`charge_ahead_of_draw`] answers of a call's plain request.
enum ChargedDraw {
    /// Nothing charged: the model's place is no charged draw, or the request carries a ticket. The
    /// call's first decision answers, and charges by its own rules.
    No,
    /// The request passed the charge, or is charged nothing: its caller
    /// draws its place under this profile, at this instant.
    Draw(super::super::AloneProfile, Instant),
    /// A limit in `enforce` refused the request. This is the draw's whole
    /// answer of it, handed as its caller answers it.
    Refused(Drawn),
}

/// The first ask of a call for a single request over `list` under [`SingleFirst::Drawn`]: the
/// draw of a request with no route's rule ([`drawn_unruled`]), or among the workers a stated rule
/// takes ([`drawn_under_rule`]).
///
/// Each stands out of line and is handed this ask's arguments as its last act, and this test is
/// built into its caller ([`first_ahead`]), which holds no frame: an unruled request pays one test
/// for the ruled, and a ruled one no frame of the other's draw.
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

/// The draw of a plain request with no route's rule, ahead of its maker ([`Loaded::place_drawn`]):
/// the place is the first target of the decision its facts ([`Made::bare`], or those that find its
/// binding; budget whole) get at a fresh seed and the draw's instant, and that decision answers
/// where the draw is not asked of the list or names no worker. The placement holds no lease and
/// owes its send ([`owing`]). Not plain: [`not_plain`]; any other it does not draw: [`single`].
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
        // Every single place here is drawn and none names a routing value's source, so a list's word is
        // the bare one where it has one: a model no binding names has none, nor one whose requests find
        // their binding by their own facts, nor one whose draw is charged.
        let spec = &engine.document.spec;
        let (word, kept) = members.alone_and_kept(spec, request.model);
        let now;
        let mut kept_headers = None;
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
            let takers = kept.and_then(|kept| kept.4.as_ref());
            let profile = if takers.is_none() && spec.view_headers().next().is_some() {
                profile_with_headers(spec, request, &mut kept_headers, &mut facts)
            } else {
                profile_ahead_of_draw(spec.engine(), takers, &facts)
            };
            let Some(profile) = profile else {
                return Ok(None);
            };
            facts.budget_micros = super::super::budget::shown(request.budget_micros);
            facts.seed = fresh_seed();
            now = Instant::now();
            profile
        } else if engine.document.first_ask.draws_charged {
            // A charged draw: charged over the facts that find its binding, and drawn over them. A decision
            // behind the draw stands behind the charge, so the request is charged once.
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
    let (target, lifted) = first?;
    let worker = list.workers.get(target.position as usize);
    let worker = worker.ok_or(Unplaced::NoWorkers)?;
    request.note_lifted(lifted);
    let mut placement = Placement::alone(Arc::clone(worker), engine.label_at(profile.0));
    let rank = (target.id, target.dp_rank);
    placement.encoders = owing(engine, request, now, counted.get(), rank);
    Ok(placement)
}

/// The draw of a plain ruled request with no budget among the workers its rule takes, ahead of
/// its maker ([`Loaded::place_drawn_ruled`]), over a list of [`DRAW_FROM`] workers or more whose
/// profile (the list's word) a scorer holds to its rule; its placement holds no lease and owes its
/// send. Else, or where the list's last draws say to ask it whole ([`PoolMembers::ruled_draw_behind`](crate::engine::in_process::PoolMembers::ruled_draw_behind)),
/// [`single`]; where its draw names no place, or a wary list's first workers turn it away, [`sent_to_list`].
#[inline(never)]
fn drawn_under_rule<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    let ruled = match request.admits {
        // From sixteen rows on a draw is made again behind a refused row: over such a list, and no
        // shorter one, the draw asks the rule. A request that states a budget is not drawn: its rule's
        // time is the request's, counted from the rule's first call ([`Call::begin`]).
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

/// Whether `takes`, a route's rule, takes most of three workers drawn at random: the two asked
/// first say it where they agree, else the third. What a wary list asks ahead of a ruled draw
/// ([`PoolMembers::ruled_draw_behind`](crate::engine::in_process::PoolMembers::ruled_draw_behind)).
/// They are drawn under a seed of their own, each among the whole list, so one may be drawn twice.
/// Their answer steers which road places the request, not where either road places it.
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

/// A ruled request sent to its list with no place drawn ([`drawn_under_rule`]): its draw named
/// none, or a wary list's first workers turned it away (`asked_first`). It is asked as under any
/// document ([`single`]), and the list is told how many workers its rule takes (the places the
/// call was held to), 0 where the rule shed it, and no count where the call holds no places
/// ([`PoolMembers::ruled_draw_out`](crate::engine::in_process::PoolMembers::ruled_draw_out)).
#[inline(never)]
fn sent_to_list<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    asked_first: bool,
) -> Result<Placement<'a>, Unplaced> {
    let mut call = Call::default();
    let placed = single(engine, request, Some(list), &mut call);
    let taken = match (&placed, call.admitted.as_deref()) {
        (_, Some(places)) => Some(places.len()),
        (
            Err(Unplaced::Shed {
                emptied_by: ADMITS, ..
            }),
            None,
        ) => Some(0),
        _ => None,
    };
    // The draw's catch filled the list's cell, so this read fills nothing.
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
    /// The model has no model-only short-path word under a document that matches request facts.
    Unmatched,
    /// The pin a request that states a key follows with no request made
    /// ([`Loaded::follow_ahead`](super::super::Loaded::follow_ahead)), and what its send tells the table.
    Followed(AlonePick, Followed),
}

/// The first ask of a call for a single request over `list` under
/// [`SingleFirst::Key`](crate::engine::in_process::document::SingleFirst::Key). A plain request
/// with no route's rule and no key of its place's sessions rule is picked as [`place_ahead`]
/// picks, and the pick is its whole answer: the session table has no word for it. The key is read
/// as a making reads it ([`KeySources::session`](crate::document::KeySources::session)), only at a
/// place under a sessions rule ([`super::super::single::alone_by`]).
///
/// Under [`FirstAsk::follows_settled`](super::super::first_ask::FirstAsk::follows_settled) a keyed
/// request left to its rule follows its key's pin with no request made, while the key is settled
/// and the pin's worker eligible ([`Loaded::follow_ahead`](super::super::Loaded::follow_ahead)); its
/// send still tells the table ([`Encoders::following`]). Other keyed requests, and picks that keep
/// nobody, go to [`behind_key`]; a ruled request to [`single`], one not plain to [`not_plain`].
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
        let spec = &engine.document.spec;
        if engine.document.matches_requests && members.alone(spec, request.model).is_none() {
            return Ok(KeyAnswer::Unmatched);
        }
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
        KeyAnswer::Unmatched => behind_key::<false>(engine, request, list, began, None),
        KeyAnswer::Ahead(_) => behind_key::<true>(engine, request, list, began, said),
    }
}

/// The first decision behind [`key_ahead`]'s word, over `list`: the request states a key of its
/// place's rule, or its pick kept nobody. It is given the whole budget, counted from `began`, and
/// under `ASKED_AHEAD` asks no pick again ([`ask`]); its making takes what the word found (`said`)
/// and derives no key again.
#[inline(never)]
fn behind_key<'a, const ASKED_AHEAD: bool>(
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
    ask_seeded::<false, true, ASKED_AHEAD, _>(engine, request, Some(list), &mut call, seed)
}

/// One ask for a single request over `list`: one decision, and the first of its targets that is
/// ready and admitted by its route's rule ([`walk`]); where none is, its targets join
/// [`Call::missed`] and the call asks again ([`Call::again`]). `RULE` says the request may state a
/// rule; `seed` writes into the maker what an ask ahead found ([`behind_key`], [`behind_pick`]).
///
/// # Invariants
///
/// - A target the decision asked is taken by that answer ([`Sent`](super::super::made::Sent)), as
///   is a noted pick's worker with no rule stated ([`Made::pick_read`]): read once a decision.
/// - At a pick the rule is asked of a worker that is ready, and of no other.
/// - A pick the rule refuses under the crate's `passthrough`, where the rule is asked on
///   ([`asks_on`]), goes to the list's next eligible worker it takes, if one ([`asked_on`]).
/// - Later asks of a ruled request are held to its rule's workers ([`hold_to_rule`]); a walk that
///   takes no target tests once whether a rule is stated, in both `RULE` instances. So is the
///   ask behind a shed as saturated, as a pair's is, where the rule refuses a worker: its
///   decision judged the whole list.
/// - `FULL_BUDGET` gives the decision the whole budget; `ASKED_AHEAD` skips asking a pick again
///   ([`decide`]).
fn ask_seeded<'a, const RULE: bool, const FULL_BUDGET: bool, const ASKED_AHEAD: bool, S>(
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
        budget_micros: if FULL_BUDGET {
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
            // Under a document whose counts of sends take a lease's dispatch the place owes its send, out of
            // line ([`placed_owing`]), which asks whether a load limit reads it where those counts serve load
            // limits alone. A place of any other document pays this one test.
            if engine.document.first_ask.owes_sends_unadmitted {
                let key = made.key();
                return placed_owing::<RULE, true>(engine, request, list, call, pick, key, dated);
            }
            let worker = worker_picked(engine, list, pick).ok_or(Unplaced::NoWorkers)?;
            if RULE && !admitted(request, worker.as_ref()) {
                // Under the crate's own `passthrough` the rule is asked on of the list in its order: the first
                // eligible worker it takes is the place, as the call's next decision would name it. The key is
                // read first: the walk writes in the call.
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
            // The guard is told the key's source kind off the maker's own cell, so the walk reads nothing of
            // the decision for it ([`DecisionGuard::tell_key_from`]). The cell is borrowed here, ahead of the
            // call's misses, which the maker borrows.
            let from = &made.key_from;
            let states = |held: &mut DecisionGuard<_>| held.tell_key_from(from.get());
            // The pass writes its decision ahead of every answer but a place, and the walk reads it in this
            // room: taken out, it was copied once more on every road. The walk makes its one guard
            // ([`DecideOutcome::copied`]).
            let Some((decided, later)) = &whole else {
                return Err(Unplaced::Refused(DecisionRefused::Faulted));
            };
            let (key, sent) = (made.key(), made.sent.get());
            let now = dated.unwrap_or_else(Instant::now);
            // Under a document whose counts of sends take a lease's dispatch, a pick issued no lease owes its
            // send, dated at `now` as this room's decision kept it ([`Dated`]); the walk asks only behind its
            // own test of the lease. Only that cell is read: the call lends its misses to the walk.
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
                    request.note_lifted(decided.decision.trace().lifted);
                    placement.routing_key = key;
                    Ok(placement)
                }
                Ok(None) => {
                    // The walk gave the decision up: a rule is asked of
                    // the list while the call holds none.
                    hold_to_rule(request, list, None, &mut call.admitted)?;
                    call.again(|call| ask::<RULE, false>(engine, request, list, call))
                }
                Err(
                    shed @ Unplaced::Shed {
                        reason: ShedReason::Saturated,
                        ..
                    },
                ) if RULE && call.admitted.is_none() => {
                    hold_to_rule(request, list, None, &mut call.admitted)?;
                    let held = call.admitted.as_deref().map_or(0, <[u32]>::len);
                    if held == list.map_or(0, |list| list.workers.len()) {
                        return Err(shed);
                    }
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
    ask_seeded::<RULE, ASKED_AHEAD, ASKED_AHEAD, _>(engine, request, list, call, |_| ())
}

/// The decision of a call's single request with no route's rule that an ask ahead of its maker did
/// not find plain ([`plain_of`]): that ask's last call. A request that states no hard demand goes
/// to [`single`] at once; one that does is asked whether its list meets it
/// ([`demand::demanding`]).
///
/// Out of line, with [`single`]'s four arguments: with the demand's test, or other arguments, in an
/// ask's own lines a plain request paid 2 to 8 instructions more (Callgrind).
#[inline(never)]
pub(super) fn not_plain<'a, 'l>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'l>>,
    call: &mut Call<'l>,
) -> Result<Placement<'a>, Unplaced> {
    debug_assert!(request.admits.is_none(), "a rule is asked of a decision");
    if request.demands.is_none() {
        return single(engine, request, list, call);
    }
    demand::demanding(engine, request, list, call)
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
        // Under a document none of whose profiles holds a ruled request no call is held ahead: one read
        // of the build's mark, and the rule is asked of the pick at once, as behind a hold.
        if engine.document.spec.engine().some_hold_ahead() {
            return ruled(engine, request, list, call);
        }
        return ask::<true, false>(engine, request, list, call);
    }
    ask::<false, false>(engine, request, list, call)
}

/// The first ask of a call for a request that states a route's rule ([`PlaceRequest::admits`]):
/// [`ask`], behind the rule's hold ahead ([`hold_ahead`]) under a profile whose picker takes turns
/// ([`Picker::takes_turns`](crate::engine::Picker::takes_turns)) or one of whose scorers orders by
/// its rows ([`Scorer::orders_by_its_rows_at`](crate::engine::Scorer::orders_by_its_rows_at)).
///
/// # Invariants
///
/// - When live sticky pins exist on the phase, [`try_pin_ahead`] tries the indexed pin path
///   before [`hold_ahead`], checking the rule once on a hit and falling back to [`hold_ahead`]
///   without spending one of the call's three held asks on a miss, ineligibility, cap, shadow,
///   scope, or refusal.
/// - Where the rule refuses a worker and takes another, every ask is held to those it takes: a
///   turn under a rotation goes by theirs, none of the whole list's; a scorer counts no other.
/// - The first ask of a request plain but for the hold, under the crate's own rotation, is one
///   pick among them ([`Made::held`]); every other ask is decided whole among them.
/// - The profiles are those of the binding that takes the model's every request, and its canary's;
///   a model whose first binding asks a fact of the request is checked by [`turns_by_request`].
/// - The hold is none of the call's asks ([`ASKS`](super::super::call::ASKS)); its time is the
///   request's, so the budget's count starts ahead of it ([`Call::begin`]).
/// - The rule is still asked of a pick, and its answer there decides. A call that holds places
///   already keeps them ([`target`](super::target)).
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
            // The request's own hold is its own function's, with its own
            // copy of the hold: this one's loop over the list is entered
            // from the model's answer alone.
            let held = match spec.turns_for(request.model, request.phase()) {
                HeldAhead::Yes(rotation) => {
                    call.begin(request);
                    Some(rotation)
                }
                HeldAhead::ByRequest => turns_by_request(engine, request, call)?,
                HeldAhead::No => None,
            };
            if let Some(rotation) = held {
                if !call.unkeyed && !list.workers.is_empty() && spec.pins_at(request.phase()) {
                    if let Some(placement) = try_pin_ahead(engine, request, list, call)? {
                        return Ok(placement);
                    }
                }
                hold_ahead(engine, request, list, call, rotation)?;
            }
        }
    }
    ask::<true, false>(engine, request, list, call)
}

/// Try the indexed sticky-pin path (`follow_pin`) before scanning the worker list in
/// [`hold_ahead`], without ever falling through to an unfiltered full decision or spending an ask
/// when the pinned worker is missed or refused.
#[inline(never)]
fn try_pin_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    call: &mut Call,
) -> Result<Option<Placement<'a>>, Unplaced> {
    let mut made = Made {
        budget_micros: call.left(request)?,
        ..Made::asked(engine, request, call)
    };
    let mut whole = None;
    let decided = engine.decide_pin_into(&made, list, &mut whole);
    if let Some(panic) = made.panicked.take() {
        raise(
            engine.object,
            panic,
            whole,
            decided.map(|dated| (None, dated)),
        );
    }
    let Some(now) = decided.map_err(Unplaced::Refused)? else {
        return Ok(None);
    };
    let Some((decided, later)) = &whole else {
        return Err(Unplaced::Refused(DecisionRefused::Faulted));
    };
    let from = &made.key_from;
    let states = |held: &mut DecisionGuard<_>| held.tell_key_from(from.get());
    let (key, sent) = (made.key(), made.sent.get());
    let owes = |rank| {
        if engine.document.first_ask.owes_sends_unadmitted {
            owing(engine, request, now, made.dated.micros_at(now), rank)
        } else {
            Encoders::default()
        }
    };
    let taken = walk(
        engine,
        decided,
        *later,
        now,
        &mut call.missed,
        owes,
        states,
        |target| {
            let worker = list.workers.get(target.position as usize);
            let sendable = sent
                .answer(target.position)
                .unwrap_or_else(|| worker.is_some_and(|worker| sendable(request, worker.as_ref())));
            match worker {
                Some(worker) if sendable => Ok((Arc::clone(worker), None)),
                _ => Err([Some(target.id), None]),
            }
        },
    );
    match taken? {
        Some(mut placement) => {
            request.note_lifted(decided.decision.trace().lifted);
            placement.routing_key = key;
            Ok(Some(placement))
        }
        None => Ok(None),
    }
}

/// [`Engine::turns_by`](crate::engine::framework::Engine::turns_by) for a request whose model
/// has no one profile ([`HeldAhead::ByRequest`]): its facts, stated as `call`'s own
/// ([`Made::asked`]) with no request made, find the profiles that may decide it. Stating them
/// reads its headers and, under a match by estimate, hashes its prompt: the budget counts first.
///
/// # Errors
///
/// [`DecisionRefused::Faulted`] where stating the facts panics.
#[cold]
#[inline(never)]
fn turns_by_request(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    call: &mut Call,
) -> Result<Option<bool>, Unplaced> {
    call.begin(request);
    let held = engine.caught(|| {
        let spec = &engine.document.spec;
        let asked = Made::asked(engine, request, call);
        Ok(spec.engine().turns_by(&asked.matched(spec)))
    });
    held.map_err(Unplaced::Refused)
}
