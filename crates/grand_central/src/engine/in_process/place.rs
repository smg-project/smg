//! One call for one request ([`InProcess::place`]): makes the request's facts from what its caller
//! states and picks the worker it goes to.

#[cfg(feature = "follower")]
mod asked;
mod decode_again;
mod encode;
mod key_reads;
mod overriding;
mod pair;
mod rule_places;
mod single;
pub(crate) mod target;

use std::{
    any::Any,
    cell::Cell,
    future::Future,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::Arc,
    time::Instant,
};
#[cfg(not(feature = "follower"))]
use std::{convert::Infallible, fmt, marker::PhantomData};

use smg_worker::{identity::basic::Worker, registry::Generation};

#[cfg(all(feature = "follower", any(test, feature = "test-util")))]
pub use self::asked::{take_decode_place_searches, DecodePlaceSearches};
#[cfg(feature = "follower")]
pub use self::asked::{Asked, DecodeAsked};
use self::{
    key_reads::{key_verdicts, states_key_read},
    rule_places::{hold_ahead, hold_to_rule, taken_ahead},
    single::{drawn_ahead, key_ahead, owing_ahead, place_ahead, single},
};
#[cfg(feature = "follower")]
use super::ByHost;
use super::{
    call::{Call, Named, ASKED_AGAIN},
    document::SingleFirst,
    encode::{splits, EncodeLists},
    made::{leads_a_prompt, ready, Made, Sent, Stated},
    request::{matched_of, plain_of, shown, ByKeptName, PlaceRequest, Ticket},
    sheds::Owed,
    unplaced::{GivenUp, Turn, Unplaced},
    InProcess, Loaded, WorkerLists,
};
use crate::{
    document::{
        spec::{AppliedSpec, DecodePick},
        SessionSource,
    },
    engine::{
        decision::{
            Decision, PairSide, Pick, ShedReason, Target, ADMITS, ENCODE_ITEMS, MAX_TARGETS,
        },
        decision_engine::{
            AlonePick, DecideOutcome, DecisionRefused, Plain, Request, RequestMaker, TextKey,
            TokenKey,
        },
        framework::{admission::FIRST, AloneAsks, LeftTurn, Lent, PairTurns},
        in_process::lists::LentList,
        prompt_hashes::{prompt_bytes_of, prompt_chars_of, PromptHashes},
        records::worker_id,
        selection::SelectionClass,
        sticky_sessions::SessionVerdict,
        view::{Constraints, Header, Identity, Phase, RequestFacts, WorkerId},
    },
    fresh_seed,
    policies::consistent_hashing::LentRing,
    store::GatewayId,
    tracking::{lease::ReleaseReason, DecisionGuard, Encoders, KeyRead, Placement},
};

impl<'a> Made<'_, 'a> {
    #[inline(always)]
    fn request_of<'w>(&'w self, spec: &'w AppliedSpec, stated: Stated<'a, 'w>) -> Request<'w> {
        let request = self.request;
        let (keys, ring, places, decode_places) = stated;
        let session_key = keys.session.map_or(Identity::NONE, |derived| derived.key);
        self.key.set(session_key.plain);
        let overridden = keys.session.filter(|_| spec.engine().a_rule_overrides());
        let from = overridden.map(|derived| KeyRead::of(derived.source));
        self.key_from.set(from.unwrap_or(KeyRead::NONE));
        let headers: &[Header<'_>] = if spec.view_headers().next().is_none() {
            &[]
        } else {
            let whole = keys.session.filter(|_| spec.hands_keys_whole());
            let own = whole.and_then(|derived| match derived.source {
                SessionSource::Header(Some(at)) => derived.key.plain.map(|text| (at, text)),
                SessionSource::Header(None) | SessionSource::Rid => None,
            });
            // Two arms, so the inlined `shown` sees a literal `None` and drops its `own` check.
            let made = match own {
                None => self
                    .headers
                    .get_or_init(|| shown(spec, request.headers, None)),
                Some(own) => self
                    .headers
                    .get_or_init(move || shown(spec, request.headers, Some(own))),
            };
            made.as_slice()
        };
        let mut facts = RequestFacts {
            model: request.model,
            namespace_seed: request.prompt.seeds.partition,
            phase: request.phase(),
            // The text where the host hands it, else its fingerprint; zero is the absent key's.
            tenant: request
                .tenant
                .map_or_else(|| Identity::hashed(request.tenant_hash), Identity::plain),
            priority: request.stated_band(spec),
            streaming: request.streaming,
            max_output_tokens: request.max_output_tokens,
            session_counted: session_key.plain.is_some(),
            session_key,
            session_key_from_rid: keys
                .session
                .is_some_and(|derived| !leads_a_prompt(derived.source)),
            client_key: keys.client_key,
            ring,
            ring_positions: places,
            decode_ring_positions: decode_places,
            attempt: request.attempt,
            tried: request.tried,
            budget_micros: self.budget_micros,
            headers,
            media: request.media,
            seed: fresh_seed(),
            ..RequestFacts::default()
        };
        let (tokens, text) = (request.prompt.tokens, request.prompt.text);
        if spec.reads_no_block() {
            let (sized, seeds) = (spec.needs().prompt_size, request.prompt.seeds);
            PromptHashes::sizes_into(&mut facts, tokens, text, sized, seeds);
        } else if tokens.is_some() || text.is_some() {
            let placed = spec.hashes_keyed_on_rings_alone()
                && ring.is_some()
                && !places.is_empty()
                && decode_places.is_none_or(|places| !places.is_empty());
            let hashes = self.hashes_of_call(spec, placed);
            hashes.write_to(&mut facts);
            if spec.engine().matches_by_estimate() {
                facts.held_tokens = self.held_tokens(spec, hashes);
            }
        }
        let later = request.asks_decode_again()
            && spec.decode_pick() == DecodePick::AfterPrefill
            && !self.of_call.is_some_and(|call| call.named == Named::Both)
            && self.named_decode.is_none()
            && !request.encode.is_some_and(|items| {
                items.holds_decode_to_images(request.media.holds_pixels())
                    || splits(&items, request.demands)
            });
        debug_assert!(
            self.found_alike(spec, &facts),
            "the facts stated with no request made find the binding the made request finds"
        );
        let mut out = Request {
            id: request.request_id.map_or(&[], str::as_bytes),
            facts,
            constraints: Constraints {
                excluded: self.missed,
                places: self.places,
                decode_later: later,
                counted_on_decode: request.counted_on_decode,
                demands: request.demands,
                target_worker: self.named_decode,
                ..Constraints::default()
            },
        };
        if spec.has_pd_overflow() {
            out.constraints.allow_local_overflow = self.allows_local_overflow();
        }
        out
    }

    #[cold]
    #[inline(never)]
    fn allows_local_overflow(&self) -> bool {
        self.request.local_overflow.is_some_and(|ov| {
            (self.request.admits.is_none() || ov.admits.is_some())
                && self.named_decode.is_none()
                && !self
                    .of_call
                    .is_some_and(|call| matches!(call.named, Named::Prefill | Named::Both))
        })
    }
}

impl RequestMaker for Made<'_, '_> {
    fn model(&self) -> &str {
        self.request.model
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        // The request's place is taken at the first making: a later one asks the ring nothing and
        // hashes nothing again.
        match self.request.ring {
            None => self.request_of(spec, (self.keys(spec, |_, _| None), None, &[], None)),
            Some(ring) => self.request_of(spec, self.stated(spec, ring)),
        }
    }

    fn shadow_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        shadow: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        let ring = self.request.ring?;
        let (engine, profiles) = (spec.engine(), (Some(usize::from(shadow)), None));
        let (_, ring, places, _) = if engine.key_place_of(profiles) {
            self.stated_key::<true>(spec, ring)
        } else {
            let rule = engine.head_rule_of(profiles)?;
            let first = usize::from(*self.shadow_heads.get_or_init(|| shadow));
            let heads = match engine.head_rule_of((Some(first), profiles.0)) {
                Some(_) => &self.heads,
                None if self.heads.get().is_some_and(|heads| heads.unplaced) => return None,
                None => &self.decode_heads,
            };
            self.stated_heads::<true>(spec, ring, rule, heads)
        };
        Some((ring?, places))
    }

    fn canary_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        canary: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        Self::canary_ring(self, spec, canary)
    }

    fn plain(&self) -> Option<Plain> {
        plain_of(self.request, self.missed, self.places)
    }

    fn states_session_key(&self, spec: &AppliedSpec) -> bool {
        let request = self.request;
        if self.of_call.is_some_and(|call| call.unkeyed) {
            return false;
        }
        let Some(sources) = spec.key_sources_by_lookup(request.model, request.phase()) else {
            return false;
        };
        let session = sources.session_found(&ByKeptName::of(request), request.request_id);
        self.said.set(session);
        self.said_under.set(Some(spec.generation()));
        session.is_some()
    }

    #[inline(never)]
    fn states_client_key(&self, spec: &AppliedSpec) -> bool {
        let request = self.request;
        if self.of_call.is_some_and(|call| call.unkeyed) {
            return false;
        }
        let Some(sources) = spec.key_sources_by_lookup(request.model, request.phase()) else {
            return false;
        };
        let client = sources.client(&ByKeptName::of(request));
        self.said_client.set(Some(client));
        client.is_some()
    }

    fn request_id<'w>(&'w self, _: &'w AppliedSpec) -> &'w [u8] {
        self.request.request_id.map_or(&[], str::as_bytes)
    }

    fn explain_id(&self) -> &[u8] {
        let request = self.request;
        match (request.explain_id, request.explain_id_header) {
            (Some(id), _) => id.as_bytes(),
            (None, Some(name)) => request.headers.header(name).unwrap_or(&[]),
            (None, None) => &[],
        }
    }

    fn prompt_chars(&self) -> u32 {
        let prompt = self.request.prompt;
        prompt_chars_of(prompt.tokens, prompt.text, self.sized)
    }

    fn prompt_bytes(&self) -> u32 {
        let prompt = self.request.prompt;
        prompt_bytes_of(prompt.tokens, prompt.text)
    }

    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        self.request.prompt.entry?.token_key(page)
    }

    fn prefill_token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        self.request.prompt.entry?.prefill_token_key(page)
    }

    fn event_seed(&self) -> u64 {
        self.request.prompt.seeds.event
    }

    fn text_key(&self) -> Option<TextKey<'_>> {
        self.request.prompt.entry?.text_key()
    }

    // A panic of the caller's rule is kept, not raised here (the engine's catch would answer it as
    // a decision that faulted); the call raises it again behind the decision.
    fn sends_to(&self, target: &Target) -> bool {
        match self.request.lists {
            WorkerLists::None => true,
            WorkerLists::Single(list) => self.asks(list, target.position, &self.sent),
            WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                let side = |list: LentList<'_>, place: u32, kept: &Cell<Sent>| {
                    let held = kept.get().answer(place);
                    held.unwrap_or_else(|| self.asks(list, place, kept))
                };
                match target.pair {
                    Some(pair) => {
                        (self.decode_alone || side(lists.prefill, target.position, &self.sent))
                            && side(lists.decode, pair.decode_position, &self.decodes)
                    }
                    None if self.request.local_overflow.is_some() => {
                        let matches_id = |list: LentList<'_>| {
                            list.workers
                                .get(target.position as usize)
                                .is_some_and(|w| worker_id(w.as_ref()) == target.id)
                        };
                        if matches_id(lists.prefill) {
                            self.asks_local(lists.prefill, PairSide::Prefill, target.position)
                        } else if matches_id(lists.decode) {
                            self.asks_local(lists.decode, PairSide::Decode, target.position)
                        } else {
                            false
                        }
                    }
                    None => false,
                }
            }
        }
    }

    fn sends_to_encoder(&self, position: u32) -> bool {
        let WorkerLists::Encode(lists) = &self.request.lists else {
            return true;
        };
        let kept = self.encoders.borrow().answer(position);
        kept.unwrap_or_else(|| {
            let worker = lists.encoders.workers.get(position as usize);
            let sendable = worker.is_some_and(|worker| ready(worker.as_ref()));
            let mut answered = self.encoders.borrow_mut();
            if answered.0.capacity() == 0 {
                answered.0 = encode::room();
            }
            answered.0.push((position, sendable));
            sendable
        })
    }
}

/// Stand-in for a controller's answer on a build without the feature `follower`: the type has no
/// value, so a host writes its placing path once.
#[cfg(not(feature = "follower"))]
pub struct Asked<'k, G> {
    never: Infallible,
    borrows: PhantomData<&'k G>,
}

#[cfg(not(feature = "follower"))]
impl<G> fmt::Debug for Asked<'_, G> {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.never {}
    }
}

#[cfg(not(feature = "follower"))]
impl<G: Generation> Asked<'_, G> {
    /// Whether the controller's answer is its own refusal of the request.
    #[must_use]
    pub fn refused(&self) -> bool {
        match self.never {}
    }
}

fn admitted(request: &PlaceRequest<'_>, worker: &dyn Worker) -> bool {
    request.admits.is_none_or(|admits| admits(worker))
}

/// The route's rule is asked only of a worker that is ready, and of no other.
pub(super) fn sendable(request: &PlaceRequest<'_>, worker: &dyn Worker) -> bool {
    ready(worker) && admitted(request, worker)
}

const fn declined(stated: &'static str) -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::PolicyDeclined,
        emptied_by: stated,
        retry_after_secs: 1,
        side: None,
    }
}

/// Answers the place, or `None` with the whole decision written into `whole`, and the instant it
/// was dated at; a place dates nothing.
#[inline]
pub(super) fn decide(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    plain: Option<Plain>,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> Result<(Option<AlonePick>, Option<Instant>), DecisionRefused> {
    let dated = Cell::new(None);
    let alone = engine.caught(|| decide_pass(engine, made, plain, &dated, whole))?;
    Ok((alone, dated.get()))
}

#[inline(never)]
fn decide_pass(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    plain: Option<Plain>,
    dated: &Cell<Option<Instant>>,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> Result<Option<AlonePick>, DecisionRefused> {
    let clock = || {
        let now = Instant::now();
        dated.set(Some(now));
        now
    };
    engine.placed_or(made, Some(made), || plain, clock, whole)
}

pub(super) fn picked(decision: &Decision) -> Result<&Pick, Unplaced> {
    match decision {
        Decision::Pick(pick) => Ok(pick),
        Decision::Shed(shed) => Err(Unplaced::Shed {
            reason: shed.reason,
            emptied_by: shed.emptied_by,
            retry_after_secs: shed.retry_after_secs,
            side: shed.side,
        }),
        Decision::Queue(_) => Err(Unplaced::Queued),
    }
}

pub(super) fn picked_local<'d>(
    own: Loaded<'_, '_>,
    decision: &'d Decision,
) -> Result<&'d Pick, Unplaced> {
    let answer = picked(decision);
    if let (Decision::Shed(shed), Err(unplaced)) = (decision, answer) {
        if shed.reason == ShedReason::Saturated && unplaced.refusal().is_none() {
            super::refusal::note_overload_block(own, shed.trace.profile);
        }
    }
    answer
}

fn picked_own(decision: &Decision) -> Result<&Pick, Unplaced> {
    match decision {
        Decision::Pick(pick) => Ok(pick),
        Decision::Queue(queue) => Err(Unplaced::Held(Ticket {
            id: queue.ticket,
            max_wait_micros: queue.max_wait_micros,
        })),
        Decision::Shed(_) => picked(decision),
    }
}

pub(super) type Sides = (Arc<dyn Worker>, Option<Arc<dyn Worker>>);

/// `sides` can panic, a route's own rule among it: a leased decision is then given up by name and
/// the panic goes on to the caller.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "a decision as its call holds it, what the placement owes under no lease and what states its word under one"
)]
pub(super) fn walk<'a>(
    engine: Loaded<'static, '_>,
    decided: &DecideOutcome,
    later: bool,
    now: Instant,
    missed: &mut Vec<WorkerId>,
    owes: impl FnOnce((WorkerId, u16)) -> Encoders,
    states: impl FnOnce(&mut DecisionGuard<&'static InProcess>),
    sides: impl Fn(&Target) -> Result<Sides, [Option<WorkerId>; 2]>,
) -> Result<Option<Placement<'a>>, Unplaced> {
    walk_naming_side(
        engine, decided, later, now, missed, None, owes, states, sides,
    )
}

/// [`walk`], which names a side too. Where no target holds, `unsent` is told the side the walk
/// could not send to ([`Call::unsent`]): the decode side where a target lost its decode alone,
/// its prefill being one that could be sent to, and the prefill side otherwise. A walk that
/// takes a target writes nothing, and a walk handed no `unsent` names no side.
///
/// # Errors
///
/// The decision's shed or its queue ([`picked`]).
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "a decision as its call holds it, the call's records of a miss and what the placement owes under no lease"
)]
pub(super) fn walk_naming_side<'a>(
    engine: Loaded<'static, '_>,
    decided: &DecideOutcome,
    later: bool,
    now: Instant,
    missed: &mut Vec<WorkerId>,
    unsent: Option<(&mut Option<PairSide>, Option<PairTurns>)>,
    owes: impl FnOnce((WorkerId, u16)) -> Encoders,
    states: impl FnOnce(&mut DecisionGuard<&'static InProcess>),
    sides: impl Fn(&Target) -> Result<Sides, [Option<WorkerId>; 2]>,
) -> Result<Option<Placement<'a>>, Unplaced> {
    let pick = match &decided.decision {
        Decision::Shed(_) => picked_local(engine, &decided.decision)?,
        other => picked_own(other)?,
    };
    let mut failed = [[None; 2]; MAX_TARGETS];
    let mut ask = || {
        for (index, target) in pick.targets.iter().enumerate() {
            match sides(target) {
                Ok(sides) => return Some((index, sides)),
                Err(ids) => failed[index] = ids,
            }
        }
        None
    };
    let held = if decided.lease.is_some() {
        match catch_unwind(AssertUnwindSafe(ask)) {
            Ok(held) => held,
            Err(panic) => {
                give_up(engine.object, decided, later, now);
                resume_unwind(panic)
            }
        }
    } else {
        ask()
    };
    let Some((index, (worker, decode))) = held else {
        let turns = unsent
            .as_ref()
            .and_then(|&(_, turns)| turns.or_else(super::pair::pair_turns));
        give_up(engine.object, decided, later, now);
        // A target that lost its decode alone had a prefill that could be sent to.
        let mut decode_alone = false;
        for ids in failed {
            decode_alone |= matches!(ids, [None, Some(_)]);
            for id in ids.into_iter().flatten() {
                if !missed.contains(&id) {
                    missed.push(id);
                }
            }
        }
        if let Some((unsent, _)) = unsent {
            *unsent = Some(if decode_alone {
                PairSide::Decode
            } else {
                PairSide::Prefill
            });
            let (prefill_turn, decode_turn) = turns.unwrap_or_default();
            let lost = pick.targets.iter().zip(failed).find_map(|(target, ids)| {
                matches!(ids, [Some(_), None])
                    .then(|| target.pair.map(|p| (target.position, p.decode_position)))?
            });
            let lost = lost
                .zip(decode_turn)
                .map(|(places, origin)| LeftTurn::Decode(places, origin))
                .or_else(|| {
                    let place = pick.targets.first()?.position;
                    let all_decodes = pick
                        .targets
                        .iter()
                        .zip(failed)
                        .all(|(_, ids)| matches!(ids, [None, Some(_)]));
                    let origin = all_decodes.then_some(prefill_turn).flatten()?;
                    Some(LeftTurn::Prefill(place, origin))
                });
            Lent::leave(lost);
        }
        return Ok(None);
    };
    Ok(Placement::taken(
        engine, decided, later, now, index, worker, decode, owes, states,
    ))
}

pub(super) fn give_up(
    engine: &'static InProcess,
    decided: &DecideOutcome,
    later: bool,
    now: Instant,
) {
    if decided.lease.is_some() {
        DecisionGuard::holding(engine, GatewayId::LOCAL, decided.copied(), later, now)
            .released(ReleaseReason::CommitFailed, now);
    }
}

const fn shed_under_admits() -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: ADMITS,
        retry_after_secs: 1,
        side: None,
    }
}

#[inline]
fn asks_on(engine: Loaded<'static, '_>, model: &str, pick: AlonePick, call: &Call) -> bool {
    let document = engine.document;
    let rules = document.spec.engine();
    rules.picks_in_order(pick.profile)
        && !document.leases_or_samples
        && call.admitted.is_none()
        && !rules.holds_labels_for(model, Phase::Single)
}

#[cold]
#[inline(never)]
fn asked_on<'l>(
    request: &PlaceRequest<'_>,
    list: LentList<'l>,
    pick: AlonePick,
    call: &mut Call,
) -> Result<Option<&'l Arc<dyn Worker>>, Unplaced> {
    let workers = &list.workers[..];
    let refused = pick.place as usize;
    let takes = |worker: &Arc<dyn Worker>| admitted(request, worker.as_ref());
    let mut behind = Vec::new();
    for (place, worker) in (pick.place + 1..).zip(workers.iter().skip(refused + 1)) {
        if takes(worker) {
            if worker.routing_state().eligible() {
                call.left(request)?;
                return Ok(Some(worker));
            }
            behind.push(place);
        }
    }
    let ahead = (0..).zip(workers.iter().take(refused));
    let mut places: Vec<u32> = ahead
        .filter_map(|(place, worker)| takes(worker).then_some(place))
        .collect();
    places.append(&mut behind);
    if places.is_empty() {
        return Err(shed_under_admits());
    }
    call.admitted = Some(places.into());
    Ok(None)
}

/// The read may be the list's first and so fill its cell: it stands under the engine's catch, as a
/// decision's does.
#[cold]
#[inline(never)]
fn taken_by_none(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
) -> Result<(), Unplaced> {
    let demands = request.demands;
    if !demands.is_none() {
        let spec = &engine.document.spec;
        let none_meets = engine
            .caught(|| {
                let records = engine.members_of(list).records(spec, &engine.clock);
                let mut meeting = Vec::new();
                let unmet = records.meeting(demands, None, &mut meeting);
                Ok(unmet.is_some() && meeting.is_empty())
            })
            .map_err(Unplaced::Refused)?;
        if none_meets {
            return Ok(());
        }
    }
    Err(shed_under_admits())
}

/// The ask's decision filled the list's cell, so this read of the cell fills nothing.
fn named(engine: Loaded<'_, '_>, list: Option<LentList<'_>>, place: u32) -> Option<WorkerId> {
    let records = engine
        .members_of(list?)
        .records(&engine.document.spec, &engine.clock);
    records.ids().get(place as usize).copied()
}

/// A lease the decision was issued is given up by name first, before the panic is raised again.
#[cold]
#[inline(never)]
fn raise(
    engine: &'static InProcess,
    panic: Box<dyn Any + Send>,
    whole: Option<(DecideOutcome, bool)>,
    decided: Result<(Option<AlonePick>, Option<Instant>), DecisionRefused>,
) -> ! {
    if let (Some((outcome, later)), Ok((_, dated))) = (whole, decided) {
        give_up(engine, &outcome, later, dated.unwrap_or_else(Instant::now));
    }
    resume_unwind(panic)
}

#[inline]
fn worker_picked<'l>(
    engine: Loaded<'_, '_>,
    list: Option<LentList<'l>>,
    pick: AlonePick,
) -> Option<&'l Arc<dyn Worker>> {
    let worker = list?.workers.get(pick.place as usize)?;
    debug_assert!(
        list.and_then(|list| engine.members_of(list).records.get())
            .is_none_or(|rows| rows.ids()[pick.place as usize] == worker_id(&**worker)),
        "a caller of `place` states no worker id of its own"
    );
    Some(worker)
}

#[cold]
#[inline(never)]
pub(super) fn charged_made(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    members: &super::PoolMembers,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> Option<Option<AlonePick>> {
    let word = members.alone(&engine.document.spec, made.request.model);
    let Some((profile, AloneAsks::Charged)) = word else {
        return None;
    };
    charged_then(engine, made, whole, || {
        super::single::charged(engine, profile, members)
    })
}

#[cold]
#[inline(never)]
pub(super) fn labelled_made(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    plain: Plain,
    members: &super::PoolMembers,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> Option<Option<AlonePick>> {
    if !plain.wires.is_empty() && !plain.wires.contains(members.wires()) {
        return None;
    }
    let word = members.labelled_charged(&engine.document.spec, made.request.model)?;
    charged_then(engine, made, whole, || {
        super::single::labelled_charged(engine, word, members)
    })
}

#[inline]
fn charged_then(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    whole: &mut Option<(DecideOutcome, bool)>,
    pick: impl FnOnce() -> Option<AlonePick>,
) -> Option<Option<AlonePick>> {
    let (request, call) = (made.request, made.of_call?);
    if request.ticket.is_some() {
        return None;
    }
    let (facts, size) = (matched_of(request), request.body_tokens);
    let now = Instant::now();
    let refused = super::admitted::charge(engine, &facts, size, FIRST, Some(made), None, now);
    if let Some(refused) = refused {
        super::single::unleased(refused, false, whole);
        return Some(None);
    }
    let pick = pick();
    if pick.is_none() {
        call.spent.set(call.spent.get() | ASKED_AGAIN);
    }
    pick.map(Some)
}

#[cold]
#[inline(never)]
pub(super) fn unnoted(engine: Loaded<'_, '_>, made: &Made<'_, '_>, members: &super::PoolMembers) {
    let word = members.alone(&engine.document.spec, made.request.model);
    if let (Some((_, AloneAsks::Charged)), Some(call)) = (word, made.of_call) {
        call.spent.set(call.spent.get() | ASKED_AGAIN);
    }
}

/// The words are told apart by comparing with the key's, so their declared order matters; the
/// assertion behind this function holds it at build time.
#[inline(never)]
fn first_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    first: SingleFirst,
) -> Result<Placement<'a>, Unplaced> {
    debug_assert!(asked_out_of_line(first), "one of the four words");
    let (word, key) = (first as u8, SingleFirst::Key as u8);
    if word < key {
        return target::single(engine, request, list);
    }
    if word != key {
        if word == SingleFirst::Drawn as u8 {
            return drawn_ahead(engine, request, list);
        }
        return owing_ahead(engine, request, list);
    }
    key_ahead(engine, request, list)
}

const fn asked_out_of_line(first: SingleFirst) -> bool {
    match first {
        SingleFirst::Decision | SingleFirst::Place => false,
        SingleFirst::Target | SingleFirst::Drawn | SingleFirst::Key | SingleFirst::Owing => true,
    }
}

const _: () = assert!(
    (SingleFirst::Target as u8) < (SingleFirst::Key as u8)
        && (SingleFirst::Key as u8) < (SingleFirst::Drawn as u8)
        && (SingleFirst::Drawn as u8) < (SingleFirst::Owing as u8)
);

thread_local! {
    /// Armed by [`InProcess::with_selection`] across one synchronous placing call.
    static SELECTION: Cell<Option<Option<SelectionClass>>> = const { Cell::new(None) };
}

struct SelectionScope(Option<Option<SelectionClass>>);

impl SelectionScope {
    #[inline]
    fn arm() -> Self {
        Self(SELECTION.replace(Some(None)))
    }
}

impl Drop for SelectionScope {
    fn drop(&mut self) {
        SELECTION.set(self.0);
    }
}

#[cold]
#[inline(never)]
pub(super) fn note_selection(decision: &Decision) {
    if SELECTION.get().is_some() {
        SELECTION.set(Some(decision.pick().and_then(Pick::selection)));
    }
}

impl InProcess {
    /// Places one request: decides it, and answers the worker it goes to as a [`Placement`] its
    /// caller keeps with the request.
    pub fn place<'a>(&'static self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced> {
        let placed = self.placed(request);
        #[cfg(feature = "follower")]
        let placed = self.marked(request.without_controller, placed);
        let _owed = if let Err(Unplaced::Shed {
            reason, emptied_by, ..
        }) = placed
        {
            Some(Owed {
                engine: self,
                reason,
                name: emptied_by,
                kept: request.refusal_block_kept,
            })
        } else {
            None
        };
        placed
    }

    #[cfg(feature = "follower")]
    #[inline(always)]
    fn marked<'a>(
        &'static self,
        why: Option<ByHost>,
        mut answer: Result<Placement<'a>, Unplaced>,
    ) -> Result<Placement<'a>, Unplaced> {
        if let (Some(why), Ok(placement)) = (why, &mut answer) {
            placement.owes_count(self.placed_by_host.for_send(why));
        }
        answer
    }

    fn placed<'a>(&'static self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced> {
        if request.encode.is_some() && !matches!(request.lists, WorkerLists::Encode(_)) {
            return Err(declined(ENCODE_ITEMS));
        }
        let document = self.in_force();
        placed_under(self.under(&document).for_request(request), request)
    }

    /// Dropped before it ends (even before its first poll), the wait gives the ticket up.
    pub fn turn(&'static self, ticket: Ticket) -> impl Future<Output = Turn> {
        self.turn_of(ticket.id)
    }

    /// Releases a ticket on file or its restored paid record; a second call is a no-op.
    pub fn give_up(&self, ticket: Ticket, reason: ReleaseReason) {
        #[cfg(feature = "follower")]
        {
            let said = match reason {
                ReleaseReason::ClientGone => reason,
                _ => ReleaseReason::Abandoned,
            };
            if self.asked_ended(ticket.id, Some(said)) {
                return;
            }
        }
        let _ = reason;
        self.given_up(ticket.id);
    }

    /// Ends every ticket and holds no new one: the first step of a host's shutdown.
    pub fn close_admission(&self) {
        self.close_tickets();
    }

    /// Places `request` by the controller's answer its host holds for it, and by this engine where
    /// it holds none: one placing call for a host that may run under a controller.
    #[inline]
    pub fn place_by<'a, G: Generation>(
        &'static self,
        request: &PlaceRequest<'a>,
        answer: Option<Asked<'_, G>>,
    ) -> (Result<Placement<'a>, Unplaced>, Option<GivenUp>) {
        match answer {
            #[cfg(feature = "follower")]
            Some(asked) => asked.place_saying(request),
            #[cfg(not(feature = "follower"))]
            Some(asked) => match asked.never {},
            None => (self.place(request), None),
        }
    }

    /// Runs one synchronous placing call on this thread and returns its placement with the
    /// accepted cache-aware [`SelectionClass`] of a classified single first-target pick, if any.
    #[inline]
    pub fn with_selection<'a>(
        placing: impl FnOnce() -> Result<Placement<'a>, Unplaced>,
    ) -> (Result<Placement<'a>, Unplaced>, Option<SelectionClass>) {
        let _guard = SelectionScope::arm();
        let placed = placing();
        let class = placed
            .as_ref()
            .is_ok_and(|placement| placement.decode.is_none() && placement.overlap.of != 0)
            .then(|| SELECTION.get().flatten())
            .flatten();
        (placed, class)
    }
}

#[inline(always)]
fn placed_under<'a>(
    own: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
) -> Result<Placement<'a>, Unplaced> {
    if own.cuts_bands() && request.made.get().is_none() {
        std::hint::cold_path();
        return placed_cut(own, request);
    }
    match request.lists {
        WorkerLists::Pair(ref lists) if own.document.spec.names_target() => {
            target::pair(own, request, lists, None)
        }
        WorkerLists::Pair(ref lists) => pair::place(own, request, lists, &mut Call::default()),
        WorkerLists::Single(list) => match own.document.single_first {
            SingleFirst::Decision => single(own, request, Some(list), &mut Call::default()),
            SingleFirst::Place if request.admits.is_some() => {
                single(own, request, Some(list), &mut Call::default())
            }
            SingleFirst::Place => place_ahead(own, request, list),
            first => first_ahead(own, request, list, first),
        },
        WorkerLists::None => single(own, request, None, &mut Call::default()),
        // A pair's and an encode request's lists are read where the request holds them: a
        // copy here would cost every request a larger frame.
        WorkerLists::Encode(ref lists)
            if own.document.spec.names_target() && !request.pair_already_targeted =>
        {
            target::encode(own, request, lists)
        }
        WorkerLists::Encode(ref lists) => encode::three(own, request, lists),
    }
}

#[inline(never)]
fn placed_cut<'a>(
    own: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
) -> Result<Placement<'a>, Unplaced> {
    let _made = own.band_made_in_line(request, true);
    placed_under(own, request)
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/place/tests/mod.rs"]
mod tests;
