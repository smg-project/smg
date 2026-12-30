//! A single request's asks: the first ask of a call and what a document asks ahead of the request's
//! maker; a request such an ask answers is not made.

use std::{cell::Cell, sync::Arc, time::Instant};

use smg_worker::{identity::basic::Worker, runtime::RoutingState};

use super::{
    admitted, asked_on, asks_on, decide, hold_ahead, hold_to_rule, named, picked, raise, sendable,
    walk, worker_picked,
};
use crate::{
    document::{spec::AppliedSpec, SessionKey},
    engine::{
        decision::{Decision, LiftedVeto, ShedReason, Target, ADMITS},
        decision_engine::{AlonePick, DecisionRefused, RequestMaker},
        framework::{AloneAsks, HeldAhead, ADMISSIONS, DRAW_FROM},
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

/// `counted` is `now` as the decision's facts count it, and `None` counts it here. It reads nothing
/// of the making: the walk calls it while the call's misses are lent.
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
    let rank = (id, worker_rank(worker.as_ref()));
    placement.encoders = owing(engine, request, now, None, rank);
    Ok(placement)
}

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

#[cold]
#[inline(never)]
fn not_plain_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    not_plain(engine, request, Some(list), &mut Call::default())
}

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
        return behind_pick(engine, request, list, began, None, None);
    };
    // Where counts of sends serve load limits alone, a list sharing no worker with a load limit's
    // pool owes no send and is answered as under no admission; `placed_owing` does not ask again.
    if engine.document.first_ask.sends_serve_load_limits && !members.listed(engine) {
        let worker = worker_picked(engine, Some(list), pick).ok_or(Unplaced::NoWorkers)?;
        let label = engine.label_at(pick.profile);
        return Ok(Placement::alone(Arc::clone(worker), label));
    }
    let call = &mut Call::default();
    placed_owing::<false, false>(engine, request, Some(list), call, pick, None, began)
}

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
    let headers = kept_headers.insert(shown(spec, request.headers, None));
    let with_headers = RequestFacts {
        headers: headers.as_slice(),
        ..*facts
    };
    framework.drawn_profile_of(&with_headers)
}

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
    let shown_headers = kept_headers.insert(shown(spec, request.headers, None));
    facts.headers = shown_headers.as_slice();
    spec.engine().drawn_profile_of(facts).0
}

#[inline(never)]
fn profile_among(
    takers: &super::super::ModelTakers,
    facts: &RequestFacts<'_>,
) -> Option<super::super::AloneProfile> {
    debug_assert_eq!(facts.phase, Phase::Single, "a list keeps its singles' own");
    takers.found(facts).0
}

enum ByRequest {
    Picked(AlonePick),
    /// `None` if the engine's lookup did not run.
    Fell(Option<usize>),
}

/// A request charged at a charged place whose pick kept nobody is asked as no first ask, so it is
/// charged once.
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

pub(super) enum Charged {
    Picked(AlonePick),
    Nobody,
    No,
}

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
            let refused = super::super::admitted::charge_unmade(engine, &facts, request, now);
            if let Some(refused) = refused {
                names_refusal(engine, request, &facts, &refused);
                return Ok(picked(&refused).map(|_| Charged::Nobody));
            }
        }
        let pick = super::super::single::charged(engine, profile, members);
        Ok(Ok(pick.map_or(Charged::Nobody, Charged::Picked)))
    });
    charged.map_err(Unplaced::Refused)?
}

pub(super) fn names_amount(request: &PlaceRequest<'_>, refused: &Decision) {
    if let (Some(kept), Decision::Shed(shed)) = (request.refusal_amount_kept, refused) {
        kept.set(shed.amount);
    }
}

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

/// Its caller runs it under the engine's catch, with the draw.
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
        let refused = super::super::admitted::charge_unmade(engine, facts, request, now);
        if let Some(refused) = refused {
            names_refusal(engine, request, facts, &refused);
            if let Err(shed) = picked(&refused) {
                return ChargedDraw::Refused((Err(shed), profile, now));
            }
        }
    }
    ChargedDraw::Draw(profile, now)
}

type Drawn = (
    Result<(Target, LiftedVeto), Unplaced>,
    super::super::AloneProfile,
    Instant,
);

enum ChargedDraw {
    No,
    Draw(super::super::AloneProfile, Instant),
    Refused(Drawn),
}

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

#[inline(never)]
fn drawn_unruled<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    debug_assert!(request.admits.is_none(), "a ruled request is drawn apart");
    // No load limit judges a passed request, and the draw's road judges each.
    let passed = request.passed && limited(engine);
    let Some(plain) = plain_of(request, &[], None).filter(|_| !passed) else {
        return not_plain(engine, request, Some(list), &mut Call::default());
    };
    let counted = Cell::new(None);
    let drawn = engine.caught(|| {
        let members = engine.members_of(list);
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
            // A decision behind the draw stands behind the charge, so the request is charged once.
            facts = matched_of(request);
            match charge_ahead_of_draw(engine, request, members, &mut facts) {
                ChargedDraw::No => return Ok(None),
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

#[inline(always)]
fn limited(engine: Loaded<'_, '_>) -> bool {
    engine.document.spec.engine().seat_flags() & ADMISSIONS != 0
}

#[inline(never)]
fn drawn_under_rule<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    let ruled = match request.admits {
        // From [`DRAW_FROM`] rows on, a draw is made again behind a refused row. A request that
        // states a budget is not drawn: its rule's time counts from the rule's first call. Nor is
        // one under load limits, which this draw does not read.
        Some(rule)
            if list.workers.len() >= DRAW_FROM
                && request.budget_micros == 0
                && !limited(engine) =>
        {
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
    // Set where no place is drawn and the request goes to its list: by a draw that named
    // none (`false`), or by the workers a wary list asks first (`true`).
    let sent = Cell::new(None);
    let drawn = engine.caught_asking(&asking, || {
        let members = engine.members_of(list);
        let word = members.ruled_draw_word();
        if word != 0 {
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
    engine.members_of(list).ruled_draw_out(asked_first, taken);
    placed
}

/// The inner `None`: no source holds a key; the outer `None`: the word was not asked.
type KeyAhead<'a> = Option<Option<(SessionKey<'a>, &'a str)>>;

enum KeyAnswer {
    Ahead(Ahead),
    Unmatched,
    Followed(AlonePick, Followed),
}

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
            let session =
                sources.and_then(|sources| sources.session_found(&headers, request.request_id));
            said = Some(session);
            session.is_some()
        };
        let ahead =
            super::super::single::alone_by(engine, request.model, plain, members, states_key);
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
            placement.encoders = Encoders::following(engine.object, sent);
            let key = said.flatten();
            placement.routing_key = key.and_then(|(derived, _)| derived.key.plain);
            Ok(placement)
        }
        KeyAnswer::Unmatched => behind_key::<false>(engine, request, list, began, None),
        KeyAnswer::Ahead(_) => behind_key::<true>(engine, request, list, began, said),
    }
}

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
    match alone {
        Some(pick) => {
            if engine.document.first_ask.owes_sends_unadmitted {
                let key = made.key();
                return placed_owing::<RULE, true>(engine, request, list, call, pick, key, dated);
            }
            let worker = worker_picked(engine, list, pick).ok_or(Unplaced::NoWorkers)?;
            if RULE && !admitted(request, worker.as_ref()) {
                // The key is read first: the walk writes in the call.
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
            // The cell is borrowed here, ahead of the call's misses, which the maker borrows.
            let from = &made.key_from;
            let states = |held: &mut DecisionGuard<_>| held.tell_key_from(from.get());
            let Some((decided, later)) = &whole else {
                return Err(Unplaced::Refused(DecisionRefused::Faulted));
            };
            let (key, sent) = (made.key(), made.sent.get());
            let now = dated.unwrap_or_else(Instant::now);
            // Of the maker only `made.dated` is read: the call lends its misses to the walk.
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
                    let sendable = sent.answer(target.position).unwrap_or_else(|| {
                        worker.is_some_and(|worker| {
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
            match taken {
                Ok(Some(mut placement)) => {
                    request.note_lifted(decided.decision.trace().lifted);
                    // Only a placement on the pick's first target states its overlap: an alternate takes no class.
                    if placement.overlap.of != 0 {
                        super::note_selection(&decided.decision);
                    }
                    placement.routing_key = key;
                    Ok(placement)
                }
                Ok(None) => {
                    hold_to_rule(request, list, None, &mut call.admitted)?;
                    call.again(|call| ask::<RULE, false>(engine, request, list, call))
                }
                Err(
                    shed @ Unplaced::Shed {
                        reason: ShedReason::Saturated,
                        ..
                    },
                ) if RULE && call.admitted.is_none() => {
                    let block = super::super::refusal::take_overload_block();
                    hold_to_rule(request, list, None, &mut call.admitted)?;
                    let held = call.admitted.as_deref().map_or(0, <[u32]>::len);
                    if held == list.map_or(0, |list| list.workers.len()) {
                        super::super::refusal::restore_overload_block(block);
                        return Err(shed);
                    }
                    call.again(|call| ask::<RULE, false>(engine, request, list, call))
                }
                Err(unplaced) => Err(unplaced),
            }
        }
    }
}

#[inline(always)]
pub(super) fn ask<'a, const RULE: bool, const ASKED_AHEAD: bool>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    ask_seeded::<RULE, ASKED_AHEAD, ASKED_AHEAD, _>(engine, request, list, call, |_| ())
}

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

pub(super) fn single<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'_>>,
    call: &mut Call,
) -> Result<Placement<'a>, Unplaced> {
    if request.admits.is_some() {
        if engine.document.spec.engine().some_hold_ahead() {
            return ruled(engine, request, list, call);
        }
        return ask::<true, false>(engine, request, list, call);
    }
    ask::<false, false>(engine, request, list, call)
}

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
            let held = match spec.turns_for(request.model, request.phase()) {
                HeldAhead::Yes(rotation) => {
                    // The hold's time is the request's: the budget counts from ahead of it.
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

/// Never falls through to an unfiltered full decision, and spends no ask when the pinned worker is
/// missed or refused.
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
            // Only a placement on the pick's first target states its overlap: an alternate takes no class.
            if placement.overlap.of != 0 {
                super::note_selection(&decided.decision);
            }
            placement.routing_key = key;
            Ok(Some(placement))
        }
        None => Ok(None),
    }
}

/// Stating the facts reads the request's headers and, under a match by estimate, hashes its prompt,
/// so the budget counts first.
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
