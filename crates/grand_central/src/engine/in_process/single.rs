use std::{
    cell::Cell,
    sync::{atomic::Ordering, Arc},
    time::Instant,
};

use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot, runtime::RoutingState};

use super::{
    keys,
    made::Made,
    overlap::{self, Keeps, Lending, Room},
    request::{Retried, WorkerRule},
    Loaded, PoolMembers,
};
use crate::{
    document::AppliedSpec,
    engine::{
        decision::{Decision, Shed, ShedReason, Trace, MAX_TARGETS, NO_STAGE, SUBSET_HINT, WIRES},
        decision_engine::{AlonePick, DecideOutcome, Leased, Plain, Request, RequestMaker},
        demands::UnmetDemand,
        framework::{undecided, AloneAsks, Engine, HardRetryNeeds, PoolWord, RowTest},
        lease_events,
        records::{self, DecisionClock, HeldPlaces, PoolRecords},
        sticky_sessions::SessionVerdict,
        view::{
            AffinityHolder, Constraints, EngineIndex, HardExclusions, MaskDigest, Phase,
            RequestFacts, Role, Session, WorkerId,
        },
    },
    stages::Lifecycle,
    tracking::lease::{EventKind, Lease, LeaseId, LeaseKind, Side, DISPATCH_TTL},
};

thread_local! {
    static MEETING: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };

    pub(super) static TRIED: Cell<Vec<WorkerId>> = const { Cell::new(Vec::new()) };

    static HARD_PLACES: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };

    static HARD_ENGINES: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };

    static IDS: Cell<(u64, u64, u64)> = const { Cell::new((0, 0, 0)) };
}

pub(super) const ID_RUN: u64 = 64;

/// Ids left of a run name no lease; a pair's id may be above a single's issued after it.
#[inline]
fn lease_id(own: Loaded<'_, '_>) -> LeaseId {
    let engine = own.document.thread_keeps_under;
    let (of, next, left) = IDS.get();
    if left != 0 && of == engine {
        IDS.set((of, next + 1, left - 1));
        return LeaseId(next);
    }
    let first = own.leases.0.fetch_add(ID_RUN, Ordering::Relaxed) + 1;
    IDS.set((engine, first + 1, ID_RUN - 1));
    LeaseId(first)
}

pub(super) use crate::engine::decision::PLACES;

pub(super) enum Ahead {
    Place(AlonePick),
    Bare,
    Charged,
    Made,
}

pub(super) fn alone(
    own: Loaded<'_, '_>,
    maker: &(impl RequestMaker + ?Sized),
    plain: Plain,
    members: &PoolMembers,
) -> Ahead {
    alone_by(own, maker.model(), plain, members, |spec, _, by_client| {
        maker.states_session_key(spec) || (by_client && maker.states_client_key(spec))
    })
}

#[inline]
pub(super) fn alone_by(
    own: Loaded<'_, '_>,
    model: &str,
    plain: Plain,
    members: &PoolMembers,
    states_key: impl FnOnce(&AppliedSpec, Option<u32>, bool) -> bool,
) -> Ahead {
    debug_assert_eq!(plain.phase, Phase::Single, "a single request's");
    if !plain.wires.is_empty() && !plain.wires.contains(members.wires()) {
        return Ahead::Made;
    }
    let spec = &own.document.spec;
    let (word, at) = members.alone_at(spec, model);
    let Some((profile, asks)) = word else {
        return Ahead::Made;
    };
    let eligible = |state: RoutingState| state.eligible();
    let position = match asks {
        AloneAsks::Nothing | AloneAsks::SessionKeyByPicker => {
            if asks == AloneAsks::SessionKeyByPicker && states_key(spec, at, false) {
                return Ahead::Made;
            }
            let Some(position) = own.pick_ahead(profile, members, eligible) else {
                return Ahead::Made;
            };
            position
        }
        AloneAsks::Bare => return Ahead::Bare,
        // The charge comes ahead of the pick, and it is the caller's.
        AloneAsks::Charged => return Ahead::Charged,
        AloneAsks::SessionKey | AloneAsks::RingKey => {
            if states_key(spec, at, asks == AloneAsks::RingKey) {
                return Ahead::Made;
            }
            let Some(position) = own.pick_assigned(members, eligible) else {
                return Ahead::Made;
            };
            position
        }
    };
    let Ok(place) = u32::try_from(position) else {
        return Ahead::Made;
    };
    Ahead::Place(AlonePick {
        place,
        profile: profile.0,
        generation: spec.generation(),
    })
}

#[inline(never)]
pub(super) fn alone_by_request(
    own: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    plain: Plain,
    members: &PoolMembers,
) -> (Option<AlonePick>, Option<usize>) {
    if !plain.wires.is_empty() && !plain.wires.contains(members.wires()) {
        return (None, None);
    }
    let spec = &own.document.spec;
    let Some(takers) = members.single_takers(spec, made.model()) else {
        return (None, None);
    };
    let headers = takers.reads_headers().then(|| made.shown_unkeyed(spec));
    let (matched, lent) = made
        .request
        .match_single(spec, takers, headers.unwrap_or(&[]));
    let Some((at, Some((profile, asks)))) = matched else {
        return (None, Some(lent));
    };
    let eligible = |state: RoutingState| state.eligible();
    let pos = match asks {
        AloneAsks::Nothing | AloneAsks::SessionKeyByPicker
            if asks == AloneAsks::Nothing || !made.states_key_at(spec, at, false) =>
        {
            own.pick_direct(profile, members, eligible)
        }
        AloneAsks::SessionKey | AloneAsks::RingKey
            if !made.states_key_at(spec, at, asks == AloneAsks::RingKey) =>
        {
            own.pick_assigned(members, eligible)
        }
        _ => None,
    };
    let pick = pos
        .and_then(|p| u32::try_from(p).ok())
        .map(|place| AlonePick {
            place,
            profile: profile.0,
            generation: spec.generation(),
        });
    (pick, Some(lent))
}

impl PoolMembers {
    pub(super) fn pick_retry<'a>(
        &self,
        spec: &AppliedSpec,
        clock: &DecisionClock,
        model: &str,
        plain: Plain,
        retry: Retried<'a>,
        mut ask: impl FnMut(WorkerRule<'a>, &dyn Worker) -> Option<bool>,
    ) -> Option<AlonePick> {
        let Retried {
            tried,
            demands,
            admits,
        } = retry;
        debug_assert_eq!(plain.phase, Phase::Single, "a single request's");
        if !plain.wires.is_empty() && !plain.wires.contains(self.wires()) {
            return None;
        }
        let (word, _) = self.alone_at(spec, model);
        let Some((profile, AloneAsks::Nothing)) = word else {
            return None;
        };
        let leaves_tried = spec.engine().retries_alone(profile.0)?;
        let picker = spec.engine().alone_picker(profile)?;
        let workers = &self.workers;
        let demands = demands.held_by(plain.phase.role());
        let off_tried = leaves_tried && !tried.is_empty();
        let mut listed = None;
        if off_tried || !demands.is_none() {
            let records = self.records(spec, clock);
            if !(demands.is_none() || records.all_meet(demands)) {
                return None;
            }
            if off_tried {
                if records.has_ranks() {
                    return None;
                }
                listed = Some(records);
            }
        }
        let ids = listed.map_or(&[][..], PoolRecords::ids);
        let pool = PoolWord {
            rows: workers.len(),
            word: &self.rotation.0,
        };
        let mut asks = MAX_TARGETS;
        let position = picker.pick_alone(&pool, &mut |at| {
            if asks == 0 {
                return false;
            }
            let was_tried = ids.get(at).is_some_and(|id| tried.contains(id));
            let worker = workers.get(at).filter(|_| !was_tried);
            let Some(worker) = worker.filter(|worker| worker.routing_state().eligible()) else {
                return false;
            };
            admits.is_none_or(|admits| {
                asks -= 1;
                let taken = ask(admits, worker.as_ref());
                // A rule that panicked is asked no more.
                if taken.is_none() {
                    asks = 0;
                }
                taken == Some(true)
            })
        })?;
        let place = u32::try_from(position).ok()?;
        // The call asks the rule of the pick once more; where it refuses, an in-order picker walks
        // the list behind the pick, so the pick stands only where each tried worker is ahead of it.
        if let (Some(records), Some(_)) = (listed, admits) {
            let ahead = |id: &WorkerId| records.place_of(*id).is_some_and(|at| at < place);
            if spec.engine().picks_in_order(profile.0) && !tried.iter().all(ahead) {
                return None;
            }
        }
        Some(AlonePick {
            place,
            profile: profile.0,
            generation: spec.generation(),
        })
    }
}

#[cold]
#[inline(never)]
pub(super) fn labelled(
    own: Loaded<'_, '_>,
    model: &str,
    plain: Plain,
    members: &PoolMembers,
) -> Option<AlonePick> {
    debug_assert!(
        own.document.picks_labelled && !own.document.leases_or_samples,
        "asked under a document one pick decides a labelled place of"
    );
    if members.skips_labelled() {
        return None;
    }
    if !plain.wires.is_empty() && !plain.wires.contains(members.wires()) {
        return None;
    }
    let word = members.labelled(&own.document.spec, model);
    labelled_by(own, members, word, |state| state.eligible())
}

/// The caller must already have read the word, tested the request's wires and charged the request.
pub(super) fn labelled_charged(
    own: Loaded<'_, '_>,
    word: super::LabelledWord,
    members: &PoolMembers,
) -> Option<AlonePick> {
    debug_assert!(
        own.document.first_ask.charges_labelled && !own.document.leases_or_samples,
        "asked under a document that charges a labelled place ahead of its pick"
    );
    labelled_by(own, members, Some(word), |state| state.eligible())
}

#[inline(always)]
fn labelled_by(
    own: Loaded<'_, '_>,
    members: &PoolMembers,
    word: Option<super::LabelledWord>,
    admits: impl Fn(RoutingState) -> bool + Copy,
) -> Option<AlonePick> {
    let spec = &own.document.spec;
    let Some((profile, at, super::OwnPicker::Turns)) = word else {
        let (profile, at, _) = word?;
        return labelled_alone(own, members, profile, at);
    };
    let (cut, key) = members.records(spec, &own.clock).cut_at(at)?;
    let position = own.pick_cut(profile, members, cut, key, admits)?;
    Some(AlonePick {
        place: u32::try_from(position).ok()?,
        profile: profile.0,
        generation: spec.generation(),
    })
}

#[inline(never)]
fn labelled_alone(
    own: Loaded<'_, '_>,
    members: &PoolMembers,
    profile: super::AloneProfile,
    at: u8,
) -> Option<AlonePick> {
    let spec = &own.document.spec;
    let (cut, _) = members.records(spec, &own.clock).cut_at(at)?;
    let position = own.pick_cut_alone(profile, members, cut, |state| state.eligible())?;
    Some(AlonePick {
        place: u32::try_from(position).ok()?,
        profile: profile.0,
        generation: spec.generation(),
    })
}

/// The caller must charge the request first, as a whole decision is charged ahead.
pub(super) fn charged(
    own: Loaded<'_, '_>,
    profile: super::AloneProfile,
    members: &PoolMembers,
) -> Option<AlonePick> {
    debug_assert!(
        own.document.first_ask.picks_charged || own.document.first_ask.notes_charged,
        "asked under a document one pick decides a charged place of"
    );
    let position = own.pick_ahead(profile, members, |state| state.eligible())?;
    Some(AlonePick {
        place: u32::try_from(position).ok()?,
        profile: profile.0,
        generation: own.document.spec.generation(),
    })
}

#[inline(never)]
pub(super) fn alone_among(
    own: Loaded<'_, '_>,
    model: &str,
    plain: Plain,
    members: &PoolMembers,
    places: &[u32],
) -> Option<AlonePick> {
    debug_assert_eq!(plain.phase, Phase::Single, "a single request's");
    if !plain.wires.is_empty() && !plain.wires.contains(members.wires()) {
        return None;
    }
    let spec = &own.document.spec;
    let (profile, AloneAsks::Nothing) = members.alone(spec, model)? else {
        return None;
    };
    let position = own.pick_eligible(profile, members, places)?;
    Some(AlonePick {
        place: u32::try_from(position).ok()?,
        profile: profile.0,
        generation: spec.generation(),
    })
}

/// `false`, with `whole` left as it stood, where the list holds no worker at the place.
pub(super) fn noted(
    own: Loaded<'_, '_>,
    pick: AlonePick,
    members: &PoolMembers,
    plain: Plain,
    text: (u32, u32),
    now: Instant,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> bool {
    let position = pick.place as usize;
    let Some(worker) = members.workers().get(position) else {
        return false;
    };
    let document = own.document;
    let records = members.records(&document.spec, &own.clock);
    let Some(&id) = records.ids().get(position) else {
        return false;
    };
    let dp_rank = records::worker_rank(worker.as_ref());
    let lease = Lease {
        id: lease_id(own),
        kind: LeaseKind::Credit,
        side: Side::Single,
        target_index: 0,
        booked: id,
        generation: pick.generation,
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        issued_micros: own.clock.micros(now),
        tokens: plain.prompt_tokens,
        chars: text.0,
        bytes: text.1,
    };
    let decided = DecideOutcome {
        decision: pick.decision(id, dp_rank),
        lease: Some(Leased {
            lease,
            due: now + DISPATCH_TTL,
        }),
        decode_session: Session::NONE,
    };
    let (decided, _) = whole.insert((decided, false));
    if document.takes(EventKind::Issued) {
        let stages = document.spec.engine();
        own.word_caught(|| stages.on_decision_issued(&lease, &decided.decision));
    }
    true
}

pub(super) trait WholeDecision {
    const KEYED: bool = true;

    const KEYED_BEHIND: bool = false;

    /// Set only where the form decides by [`records::decide`]: a retry run out of line is
    /// decided by [`records::decide_retried`] in its place.
    const TURNS_RETRIES: bool = false;

    const BY_REQUEST: bool = false;

    /// Set only where the form is the plain [`records::decide`]: a capped holders' lookup calls
    /// [`records::decide_or_again`] in its place.
    const ASKS_AGAIN: bool = false;

    /// Set only when sized admission reads the deepest eligible overlap from the affinity feed.
    const TRACKS_DEEPEST: bool = false;

    #[inline(always)]
    fn rows(&self) -> u16 {
        1
    }

    fn decide(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision;

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "what `decide` takes, and the keyed entry"
    )]
    fn decide_keyed(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
        _: impl FnOnce(&mut RequestFacts<'_>) -> Option<Decision>,
    ) -> Decision {
        self.decide(engine, records, workers, live, facts, cx)
    }
}

const fn keyed_first<W: WholeDecision>(_: &W) -> bool {
    W::KEYED
}

const fn turns_retries<W: WholeDecision>(_: &W) -> bool {
    W::TURNS_RETRIES
}

pub(super) struct WithoutShadow;

impl WholeDecision for WithoutShadow {
    const TURNS_RETRIES: bool = true;
    const ASKS_AGAIN: bool = true;

    #[inline(always)]
    fn decide(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        records::decide(engine, records, workers, live, facts, cx)
    }
}

pub(super) struct ByRequest(pub(super) u16);

impl WholeDecision for ByRequest {
    const TURNS_RETRIES: bool = true;
    const BY_REQUEST: bool = true;
    const ASKS_AGAIN: bool = true;

    #[inline(always)]
    fn rows(&self) -> u16 {
        self.0
    }

    #[inline(always)]
    fn decide(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        records::decide(engine, records, workers, live, facts, cx)
    }
}

/// No key's rows answer ahead: they say the binding's own profile's word of a request its canary
/// may take.
pub(super) struct SecondByRequest(pub(super) u16);

impl WholeDecision for SecondByRequest {
    const KEYED: bool = false;
    const BY_REQUEST: bool = true;

    #[inline(always)]
    fn rows(&self) -> u16 {
        self.0
    }

    #[inline(always)]
    fn decide(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        records::decide_by_request(engine, records, workers, live, facts, cx)
    }
}

pub(super) struct Unmade;

impl WholeDecision for Unmade {
    const ASKS_AGAIN: bool = true;

    #[inline(always)]
    fn decide(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        records::decide(engine, records, workers, live, facts, cx)
    }
}

pub(super) trait Stepped {
    type Whole<W: WholeDecision>: WholeDecision;

    fn whole<W: WholeDecision>(self, whole: W) -> Self::Whole<W>;
}

pub(super) struct Unstepped;

impl Stepped for Unstepped {
    type Whole<W: WholeDecision> = W;

    #[inline(always)]
    fn whole<W: WholeDecision>(self, whole: W) -> W {
        whole
    }
}

pub(super) struct SteppedBy<F>(pub(super) F);

impl<F> Stepped for SteppedBy<F>
where
    F: FnMut(&RequestFacts<'_>, &Constraints<'_>) -> Option<Decision>,
{
    type Whole<W: WholeDecision> = BehindStep<F, W>;

    fn whole<W: WholeDecision>(self, whole: W) -> BehindStep<F, W> {
        BehindStep {
            step: self.0,
            whole,
        }
    }
}

/// No key's rows answer ahead: the keyed entry renews a pin it follows, and a request the step
/// answers must leave nothing but that answer.
pub(super) struct BehindStep<F, W> {
    step: F,
    whole: W,
}

impl<F, W: WholeDecision> WholeDecision for BehindStep<F, W>
where
    F: FnMut(&RequestFacts<'_>, &Constraints<'_>) -> Option<Decision>,
{
    const KEYED: bool = false;
    const KEYED_BEHIND: bool = W::KEYED;
    const BY_REQUEST: bool = W::BY_REQUEST;
    const TRACKS_DEEPEST: bool = true;

    #[inline(always)]
    fn rows(&self) -> u16 {
        self.whole.rows()
    }

    fn decide(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        self.decide_keyed(engine, records, workers, live, facts, cx, |_| None)
    }

    /// The entry is asked after the naming, so the count of leaves that guards a pin made ahead
    /// ([`overlap::decide_behind`]) has no window to cover.
    fn decide_keyed(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
        keyed: impl FnOnce(&mut RequestFacts<'_>) -> Option<Decision>,
    ) -> Decision {
        if let Some(answer) = (self.step)(&*facts, cx) {
            return answer;
        }
        if Self::KEYED_BEHIND {
            if let Some(keyed) = keyed(facts) {
                return keyed;
            }
        }
        self.whole.decide(engine, records, workers, live, facts, cx)
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "a made request, its list, its maker and the request its call made, the loads, the instant and the whole decision"
)]
pub(super) fn decide(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    whole: impl WholeDecision,
) -> Decision {
    decide_lent(own, request, members, maker, late, loads, now, whole, None)
}

pub(super) struct Lent<'a> {
    pub(super) room: &'a mut Room,
    pub(super) kept: &'a mut bool,
}

/// A decision made inside a lent tree's walk is written into the room, the flag says so, and the
/// value returned then states none.
#[expect(
    clippy::too_many_arguments,
    reason = "a made request, its list, its maker and the request its call made, the loads, the instant, the whole decision and what the pass lends"
)]
pub(super) fn decide_lent(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    whole: impl WholeDecision,
    lent: Option<Lent<'_>>,
) -> Decision {
    let spec = &own.document.spec;
    let cx = request.constraints;
    // These two declines are repeated in `names_the_shed` in `binding_labels`: a decline added here
    // must be added there too.
    if cx.subset_hint.is_some() {
        return declined(own, request, SUBSET_HINT);
    }
    if !cx.wire_modes.is_empty() && !cx.wire_modes.contains(members.wires()) {
        return declined(own, request, WIRES);
    }
    let records = members.records(spec, &own.clock);
    let tried_engines = late.map_or(&[][..], |made| made.request.tried_engines);
    let needs_hard = cx.demands.native_realtime
        && cx.hard_excluded.is_none()
        && (!request.facts.tried.is_empty() || !tried_engines.is_empty());
    let mut meeting = None;
    let mut held_cut = None;
    let mut cut_meta = (None, None);
    let narrowed;
    let cx = if cx.demands.is_none() {
        &cx
    } else {
        match held(
            records,
            cx,
            request.facts.phase,
            needs_hard,
            &mut meeting,
            &mut held_cut,
            &mut cut_meta,
        ) {
            Ok(held) => {
                narrowed = held;
                &narrowed
            }
            Err(unmet) => return left_nobody(own, request, meeting, unmet),
        }
    };
    let decision = if needs_hard {
        decide_lent_hard(
            own, request, *cx, members, records, cut_meta, maker, late, loads, now, whole, lent,
        )
    } else {
        decide_lent_body(
            own, request, cx, members, records, maker, late, loads, now, whole, lent,
        )
    };
    if let Some(meeting) = meeting {
        MEETING.set(meeting);
    }
    decision
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "resolves compact native realtime exclusions out of line against the final projected constraints"
)]
fn decide_lent_hard<'a>(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    cx: Constraints<'a>,
    members: &PoolMembers,
    records: &'a PoolRecords,
    cut_meta: (Option<MaskDigest>, Option<EngineIndex<'a>>),
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    whole: impl WholeDecision,
    lent: Option<Lent<'_>>,
) -> Decision {
    use crate::engine::view::KeyedDigest;

    let tried_engines = late.map_or(&[][..], |made| made.request.tried_engines);
    let mut places = HARD_PLACES.take();
    let mut engines = HARD_ENGINES.take();
    records.resolve_hard_exclusions(
        request.facts.tried.iter().copied(),
        tried_engines.iter().copied(),
        &mut places,
        &mut engines,
    );
    let has_hard = !places.is_empty()
        || !engines.is_empty()
        || !request.facts.tried.is_empty()
        || !tried_engines.is_empty();
    let retry_needs = if has_hard {
        let facts = request.facts;
        own.document.spec.engine().hard_retry_needs_for(
            facts.model,
            facts.phase,
            || facts,
            |_| facts.held_tokens,
        )
    } else {
        HardRetryNeeds::default()
    };
    let proj_engines = (!engines.is_empty())
        .then(|| {
            cx.places
                .and_then(|p| cut_meta.1.or_else(|| records.hard_places_engines(p)))
        })
        .flatten();
    let list_digest = retry_needs.turn_key.then_some(()).and_then(|()| {
        let digest = match cx.places {
            Some(p) => cut_meta.0.or_else(|| records.hard_places_digest(p))?,
            None => records.whole_digest(),
        };
        Some(KeyedDigest::of(cx.places, digest))
    });
    let excluded_digest = retry_needs
        .turn_key
        .then(|| records.excluded_digest(cx.places, proj_engines, &places, &engines));
    let engine_slots = (!engines.is_empty())
        .then(|| records.engine_slots(cx.places, proj_engines))
        .flatten();
    // Bind precomputed `StalledMask` strictly to its matching projection (`None` or retained cut).
    let stalled_digest = if !retry_needs.stalled_digest {
        None
    } else if cx.stalled.is_empty() {
        Some(KeyedDigest::of(cx.places, MaskDigest::EMPTY))
    } else {
        maker
            .stalled_mask()
            .filter(|mask| mask.matches_projection(records.serial(), cx.places, cx.stalled))
            .map(|mask| {
                KeyedDigest::of(
                    cx.places,
                    mask.digest_excluding_for(
                        records.fixed(),
                        records.place_engines(),
                        cx.places,
                        &places,
                        &engines,
                    ),
                )
            })
    };
    let hard = has_hard.then_some(HardExclusions {
        places: &places,
        engines: &engines,
        list_digest,
        engine_slots,
        excluded_digest,
        stalled_digest,
        written_stalled: false,
    });
    let next_cx = if hard.is_some() {
        Constraints {
            hard_excluded: hard.as_ref(),
            ..cx
        }
    } else {
        cx
    };
    let decision = decide_lent_body(
        own, request, &next_cx, members, records, maker, late, loads, now, whole, lent,
    );
    HARD_PLACES.set(places);
    HARD_ENGINES.set(engines);
    decision
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "shares `decide_lent` body between unexcluded calls and out-of-line native exclusions"
)]
fn decide_lent_body(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    cx: &Constraints<'_>,
    members: &PoolMembers,
    records: &PoolRecords,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    whole: impl WholeDecision,
    lent: Option<Lent<'_>>,
) -> Decision {
    let spec = &own.document.spec;
    let facts = &mut request.facts;
    let mut name = [0; Session::TEXT_LEN];
    let key = if spec.engine().needs().session_in_flight {
        maker.session_counted_under().name(facts, &mut name)
    } else {
        None
    };
    let document = own.document;
    let unread = late.is_some() && !document.reads_best_rows();
    let first_alone =
        document.fronts_first_asks && late.is_some_and(Made::names_first_target_alone);
    let verdicts = if late.is_some_and(Made::passed) {
        None
    } else {
        own.worker_verdicts(facts, &[members], loads, now, true)
    };
    let live = records::Live::of_front(spec.engine(), &own.clock, now, loads, key)
        .judged_by(Role::Single, verdicts.as_ref().map(|v| v.as_dyn()))
        .turning(&members.rotation.0)
        .unread(unread)
        .first_alone(first_alone);
    let turned = || {
        let engine = spec.engine();
        engine.every_retry_turns() && records.turns_a_retry(engine, cx)
    };
    if facts.tried.is_empty()
        || !((records.has_ranks() && !cx.demands.native_realtime)
            || (turns_retries(&whole) && !cx.has_hard_exclusions() && turned()))
    {
        by_facts::<false, _>(
            own, members, records, &live, facts, cx, maker, late, now, whole, lent,
        )
    } else {
        retried(
            own, members, records, &live, facts, cx, maker, late, now, whole,
        )
    }
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "a made request, its list, its maker and call request, loads, instant and holder rows"
)]
pub(super) fn decide_pin(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    rows: u16,
) -> Option<Decision> {
    let cx = &request.constraints;
    if cx.subset_hint.is_some()
        || cx.is_restricted()
        || request.facts.session_key.is_none()
        || (!cx.wire_modes.is_empty() && !cx.wire_modes.contains(members.wires()))
        || (cx.demands.native_realtime
            && (!request.facts.tried.is_empty()
                || request.facts.attempt != 0
                || late.is_some_and(|m| !m.request.tried_engines.is_empty())))
    {
        return None;
    }
    let spec = &own.document.spec;
    let records = members.records(spec, &own.clock);
    let demands = cx.demands.held_by(request.facts.phase.role());
    if !demands.is_none() && !records.all_meet(demands) {
        return None;
    }
    let facts = &mut request.facts;
    let mut name = [0; Session::TEXT_LEN];
    let key = if spec.engine().needs().session_in_flight {
        maker.session_counted_under().name(facts, &mut name)
    } else {
        None
    };
    debug_assert!(!(own.document.admits && members.admits_ahead(spec, facts.model, facts.phase)));
    debug_assert!(late.is_none_or(|m| !m.reads_first_target_alone()));
    let unread = late.is_some() && !own.document.reads_best_rows();
    let live = records::Live::of_front(spec.engine(), &own.clock, now, loads, key)
        .turning(&members.rotation.0)
        .unread(unread);
    let epochs = own.affinity.epochs();
    let (engine, workers) = (spec.engine(), members.workers());
    let keyed = if !facts.tried.is_empty() && records.has_ranks() && !cx.demands.native_realtime {
        let tried = PoolRecords::tried_engines([records], facts.tried, || TRIED.take());
        let mut widened = RequestFacts {
            tried: tried.as_deref().unwrap_or(facts.tried),
            ..*facts
        };
        let _lending = engine.lend_on(facts, &widened);
        let keyed = keys::decide_pin(engine, records, workers, &live, &mut widened, cx);
        facts.now_micros = widened.now_micros;
        if let Some(tried) = tried {
            TRIED.set(tried);
        }
        keyed
    } else {
        keys::decide_pin(engine, records, workers, &live, facts, cx)
    }?;
    Some(
        if rows == 0 || !lease_events::stages_hear(&keyed, Side::Single) {
            keyed
        } else {
            overlap::decide_behind(
                &own.affinity,
                members.affinity().of_rows(rows, spec),
                spec,
                workers,
                records.ids(),
                facts,
                |page| maker.token_key(page),
                || maker.text_key(),
                |target| maker.sends_to(target),
                || late?.hashed_whole(spec),
                || now,
                epochs,
                keyed,
            )
        },
    )
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "a decision's inputs, the request's maker, the request its call made, the decision's instant, the whole decision and what the pass lends"
)]
fn by_facts<const RETRY: bool, W: WholeDecision>(
    own: Loaded<'_, '_>,
    members: &PoolMembers,
    records: &PoolRecords,
    live: &records::Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    now: Instant,
    mut whole: W,
    lent: Option<Lent<'_>>,
) -> Decision {
    let spec = &own.document.spec;
    let (engine, workers) = (spec.engine(), members.workers());
    let rows = whole.rows();
    // Read before the keyed entry, so a leave told after a pin's choice is
    // seen where the pin is handed on.
    let epochs = own.affinity.epochs();
    let keyed = if keyed_first(&whole) {
        keys::decide(engine, records, workers, live, facts, cx, late)
    } else {
        // The keyed entry dates the decision; a form that skips it is
        // dated here, since the lookup below reads its list by that instant.
        facts.now_micros = live.now_micros();
        None
    };
    match keyed {
        Some(keyed) if rows == 0 || !lease_events::stages_hear(&keyed, Side::Single) => keyed,
        Some(keyed) if rows > 1 => overlap::decide_behind(
            &own.affinity,
            members.affinity().of_rows(rows, spec),
            spec,
            workers,
            records.ids(),
            facts,
            |page| maker.token_key(page),
            || maker.text_key(),
            |target| maker.sends_to(target),
            || late?.hashed_whole(spec),
            || now,
            epochs,
            keyed,
        ),
        Some(keyed) => handed_on(
            own, members, records, facts, maker, late, keyed, epochs, now,
        ),
        None if rows == 0 || !engine.needs_for_phase(facts.phase).affinity => {
            debug_assert!(
                rows == 0 || !engine.needs_for(facts.model, facts.phase).affinity,
                "a phase's needs hold the needs of each of its decisions"
            );
            if RETRY && turns_retries(&whole) {
                records::decide_retried(engine, records, workers, live, facts, cx)
            } else if W::KEYED_BEHIND {
                let entry = |facts: &mut RequestFacts<'_>| {
                    if !engine.may_key(facts) {
                        return None;
                    }
                    keys::decide(engine, records, workers, live, facts, cx, late)
                };
                whole.decide_keyed(engine, records, workers, live, facts, cx, entry)
            } else {
                whole.decide(engine, records, workers, live, facts, cx)
            }
        }
        None if W::KEYED_BEHIND && engine.may_key(facts) => {
            let mut ahead = *facts;
            let named = (rows, W::BY_REQUEST, W::TRACKS_DEEPEST);
            looked_up::<overlap::Never>(
                own,
                members,
                records,
                live,
                facts,
                cx,
                maker,
                late,
                now,
                named,
                |facts, _| {
                    if RETRY && turns_retries(&whole) {
                        records::decide_retried(engine, records, workers, live, facts, cx)
                    } else {
                        let entry = |_: &mut RequestFacts<'_>| {
                            keys::decide(engine, records, workers, live, &mut ahead, cx, late)
                        };
                        whole.decide_keyed(engine, records, workers, live, facts, cx, entry)
                    }
                },
                lent,
            )
        }
        None => {
            let named = (rows, W::BY_REQUEST, W::TRACKS_DEEPEST);
            looked_up::<(W, Road<RETRY>)>(
                own,
                members,
                records,
                live,
                facts,
                cx,
                maker,
                late,
                now,
                named,
                |facts, capped| {
                    if RETRY && turns_retries(&whole) {
                        records::decide_retried(engine, records, workers, live, facts, cx)
                    } else if <(W, Road<RETRY>) as overlap::Again>::ASKS && capped {
                        records::decide_or_again(engine, records, workers, live, facts, cx)
                    } else {
                        whole.decide(engine, records, workers, live, facts, cx)
                    }
                },
                lent,
            )
        }
    }
}

enum Road<const RETRY: bool> {}

impl<W: WholeDecision, const RETRY: bool> overlap::Again for (W, Road<RETRY>) {
    const ASKS: bool = W::ASKS_AGAIN && !(RETRY && W::TURNS_RETRIES);
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what `by_facts` takes, the form's two words of the naming, and the decision"
)]
fn looked_up<A: overlap::Again>(
    own: Loaded<'_, '_>,
    members: &PoolMembers,
    records: &PoolRecords,
    live: &records::Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    now: Instant,
    (rows, by_request, tracks_deepest): (u16, bool, bool),
    decide: impl FnMut(&mut RequestFacts<'_>, bool) -> Decision,
    lent: Option<Lent<'_>>,
) -> Decision {
    let spec = &own.document.spec;
    let (engine, workers) = (spec.engine(), members.workers());
    let (room, kept) = match lent {
        Some(Lent { room, kept }) => (Some(room), Some(kept)),
        None => (None, None),
    };
    let hand = Lending::new(
        |facts, holders, head| {
            if cx.has_hard_exclusions()
                && holders.iter().all(|holder| {
                    records
                        .fixed()
                        .get(holder.row as usize)
                        .is_some_and(|row| !cx.admits_place(holder.row, row.engine))
                })
            {
                return Some(None);
            }
            let test = engine.keeps_for(by_request, facts.model, facts.phase, facts, cx)?;
            let read = |place: u32| records.read(workers, live, place);
            let keeps = |at: u32| {
                read(at).is_some_and(|row| cx.admits_place(at, row.engine) && test.keeps(&row))
            };
            let first = holders.iter().position(|holder| keeps(holder.row));
            if first.is_some() || !head {
                return Some(first);
            }
            let stands = refused(&test, holders, cx, records, workers, live);
            stands.map(|kept| kept.then_some(0))
        },
        room,
    );
    let decision = if tracks_deepest {
        let column_filter = overlap::ColumnFilter {
            eligible: overlap::Eligible::from_places(cx.places, records),
            excluded: cx.hard_excluded.map(|hard| (hard, records.fixed())),
        };
        overlap::decide_hashed_lent_filtered::<A>(
            &own.affinity,
            members.affinity().of_rows(rows, spec),
            spec,
            workers,
            records.ids(),
            facts,
            cx.places,
            &column_filter,
            |page| maker.token_key(page),
            || maker.text_key(),
            |target, _| maker.sends_to(target),
            || late?.hashed_whole(spec),
            &hand,
            || now,
            decide,
        )
    } else {
        overlap::decide_hashed_lent::<A>(
            &own.affinity,
            members.affinity().of_rows(rows, spec),
            spec,
            workers,
            records.ids(),
            facts,
            cx.places,
            |page| maker.token_key(page),
            || maker.text_key(),
            |target, _| maker.sends_to(target),
            || late?.hashed_whole(spec),
            &hand,
            || now,
            decide,
        )
    };
    if let Some(kept) = kept {
        *kept = hand.took();
    }
    decision
}

#[inline(never)]
fn refused(
    test: &RowTest<'_>,
    holders: &[AffinityHolder],
    cx: &Constraints<'_>,
    records: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &records::Live<'_>,
) -> Option<bool> {
    let read = |place: u32| records.read(workers, live, place);
    let hard = |at: u32| {
        read(at).is_some_and(|row| cx.admits_place(at, row.engine) && test.keeps_hard(&row))
    };
    if !holders.iter().any(|holder| hard(holder.row)) {
        return Some(false);
    }
    let other = |place: u32| holders.iter().all(|holder| holder.row != place);
    let passes = |at: u32| {
        other(at) && read(at).is_some_and(|row| cx.admits_place(at, row.engine) && test.keeps(&row))
    };
    let elsewhere = match cx.places {
        Some(places) => places.iter().any(|&place| passes(place)),
        None => (0..workers.len() as u32).any(passes),
    };
    elsewhere.then_some(false)
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the list and its records, the request's facts, its maker and the request its call made, the answer, the leaves read ahead of it and the decision's instant"
)]
fn handed_on(
    own: Loaded<'_, '_>,
    members: &PoolMembers,
    records: &PoolRecords,
    facts: &mut RequestFacts<'_>,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    keyed: Decision,
    epochs: overlap::AffinityEpochs,
    now: Instant,
) -> Decision {
    let spec = &own.document.spec;
    overlap::decide_behind(
        &own.affinity,
        members.affinity(),
        spec,
        members.workers(),
        records.ids(),
        facts,
        |page| maker.token_key(page),
        || maker.text_key(),
        |target| maker.sends_to(target),
        || late?.hashed_whole(spec),
        || now,
        epochs,
        keyed,
    )
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "a decision's inputs, the request's maker, the request its call made, the decision's instant and the whole decision"
)]
fn retried(
    own: Loaded<'_, '_>,
    members: &PoolMembers,
    records: &PoolRecords,
    live: &records::Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    now: Instant,
    whole: impl WholeDecision,
) -> Decision {
    let tried = (!cx.demands.native_realtime)
        .then(|| PoolRecords::tried_engines([records], facts.tried, || TRIED.take()))
        .flatten();
    let mut widened = RequestFacts {
        tried: tried.as_deref().unwrap_or(facts.tried),
        ..*facts
    };
    // The binding the labels' road lent the request goes on with the retry's copy: the word names
    // the facts it was stated for, and the copy's are others.
    let _lending = own.document.spec.engine().lend_on(facts, &widened);
    let decision = by_facts::<true, _>(
        own,
        members,
        records,
        live,
        &mut widened,
        cx,
        maker,
        late,
        now,
        whole,
        None,
    );
    facts.now_micros = widened.now_micros;
    if let Some(tried) = tried {
        TRIED.set(tried);
    }
    decision
}

/// The places go in `meeting`, taken from [`MEETING`] only where a row is judged; the caller must
/// put it back.
#[inline(never)]
fn held<'a>(
    records: &'a PoolRecords,
    cx: Constraints<'a>,
    phase: Phase,
    cache_cut: bool,
    meeting: &'a mut Option<Vec<u32>>,
    held_cut: &'a mut Option<HeldPlaces<'a>>,
    cut_meta: &mut (Option<MaskDigest>, Option<EngineIndex<'a>>),
) -> Result<Constraints<'a>, UnmetDemand> {
    let demands = cx.demands.held_by(phase.role());
    let cx = Constraints { demands, ..cx };
    if demands.is_none() {
        return Ok(cx);
    }
    held_taking(records, cx, cache_cut, meeting, held_cut, cut_meta)
}

#[inline(never)]
fn held_taking<'a>(
    records: &'a PoolRecords,
    cx: Constraints<'a>,
    cache_cut: bool,
    meeting: &'a mut Option<Vec<u32>>,
    held_cut: &'a mut Option<HeldPlaces<'a>>,
    cut_meta: &mut (Option<MaskDigest>, Option<EngineIndex<'a>>),
) -> Result<Constraints<'a>, UnmetDemand> {
    if records.all_meet(cx.demands) {
        return Ok(cx);
    }
    if (cx.has_hard_exclusions() || cache_cut) && cx.places.is_none() {
        return match records.held_to_cached(cx.demands) {
            (None, _) => Ok(cx),
            (Some(_), Some((places, digest, engines))) => {
                *cut_meta = (digest, engines);
                Ok(Constraints {
                    places: Some(held_cut.insert(places)),
                    ..cx
                })
            }
            (Some(unmet), None) => Err(unmet),
        };
    }
    walked_in(records, cx, meeting.insert(MEETING.take()))
}

#[cold]
#[inline(never)]
fn left_nobody(
    own: Loaded<'_, '_>,
    request: &Request<'_>,
    meeting: Option<Vec<u32>>,
    unmet: UnmetDemand,
) -> Decision {
    if let Some(meeting) = meeting {
        MEETING.set(meeting);
    }
    shed(own, request, ShedReason::NoEndpoints, unmet.stage())
}

pub(super) fn held_in<'a>(
    records: &PoolRecords,
    cx: Constraints<'a>,
    kept: &'a mut Vec<u32>,
) -> Result<Constraints<'a>, UnmetDemand> {
    if records.all_meet(cx.demands) {
        return Ok(cx);
    }
    walked_in(records, cx, kept)
}

#[inline(always)]
pub(super) fn walked_in<'a>(
    records: &PoolRecords,
    cx: Constraints<'a>,
    kept: &'a mut Vec<u32>,
) -> Result<Constraints<'a>, UnmetDemand> {
    match records.meeting(cx.demands, cx.places, kept) {
        None => Ok(cx),
        Some(unmet) if kept.is_empty() => Err(unmet),
        Some(_) => Ok(Constraints {
            places: Some(kept),
            ..cx
        }),
    }
}

pub(super) fn over_none(own: Loaded<'_, '_>, request: &Request<'_>) -> Decision {
    shed(own, request, ShedReason::NoEndpoints, NO_STAGE)
}

#[cold]
pub(super) fn declined(
    own: Loaded<'_, '_>,
    request: &Request<'_>,
    stage: &'static str,
) -> Decision {
    shed(own, request, ShedReason::PolicyDeclined, stage)
}

pub(super) fn shed(
    own: Loaded<'_, '_>,
    request: &Request<'_>,
    reason: ShedReason,
    emptied_by: &'static str,
) -> Decision {
    Decision::Shed(Shed {
        reason,
        emptied_by,
        retry_after_secs: 1,
        wait_allowed: false,
        amount: None,
        side: None,
        trace: Trace {
            seed: request.facts.seed,
            generation: own.document.spec.generation(),
            ..Trace::default()
        },
    })
}

pub(super) fn issued(
    own: Loaded<'_, '_>,
    decision: Decision,
    request: &Request<'_>,
    now: Instant,
) -> DecideOutcome {
    let lease = leased(own, &decision, request, now);
    DecideOutcome {
        decision,
        lease,
        decode_session: Session::NONE,
    }
}

/// A charged pick is leased whatever the spec hears of leases: the lease's end trues the limits up.
pub(super) fn issued_kept(
    own: Loaded<'_, '_>,
    decision: Decision,
    request: &Request<'_>,
    now: Instant,
) -> DecideOutcome {
    let lease = leased_by::<true>(own, &decision, request, now);
    DecideOutcome {
        decision,
        lease,
        decode_session: Session::NONE,
    }
}

#[inline(always)]
pub(super) fn issued_into(
    own: Loaded<'_, '_>,
    decision: Decision,
    request: &Request<'_>,
    now: Instant,
    later: bool,
    whole: &mut Option<(DecideOutcome, bool)>,
) {
    let decided = DecideOutcome {
        decision,
        lease: None,
        decode_session: Session::NONE,
    };
    let (decided, _) = whole.insert((decided, later));
    decided.lease = leased(own, &decided.decision, request, now);
}

#[inline(always)]
pub(super) fn kept_in(
    decision: Decision,
    later: bool,
    whole: &mut Room,
) -> &mut (DecideOutcome, bool) {
    let decided = DecideOutcome {
        decision,
        lease: None,
        decode_session: Session::NONE,
    };
    whole.insert((decided, later))
}

#[inline(always)]
pub(super) fn kept_by_walk(later: bool, whole: &mut Room) -> &mut (DecideOutcome, bool) {
    debug_assert!(whole.is_some(), "the word of a room that holds no decision");
    let kept = whole.get_or_insert_with(unwritten);
    kept.1 = later;
    kept
}

#[cold]
#[inline(never)]
fn unwritten() -> (DecideOutcome, bool) {
    let decided = DecideOutcome {
        decision: undecided(),
        lease: None,
        decode_session: Session::NONE,
    };
    (decided, false)
}

#[inline(always)]
pub(super) fn issued_where_kept(
    own: Loaded<'_, '_>,
    request: &Request<'_>,
    now: Instant,
    late: Option<&Made<'_, '_>>,
    kept: &mut (DecideOutcome, bool),
) {
    let (decided, _) = kept;
    if let Some(made) = late.filter(|_| own.document.owes_sends_alone) {
        debug_assert!(
            decided.decision.pick().is_none_or(|pick| {
                pick.session_verdict == SessionVerdict::None && !pick.untold()
            }),
            "no binding names a sessions rule where a count of sends alone takes a lease's word"
        );
        made.dated.keep(now, request.facts.now_micros);
    } else {
        decided.lease = leased(own, &decided.decision, request, now);
    }
}

fn leased(
    own: Loaded<'_, '_>,
    decision: &Decision,
    request: &Request<'_>,
    now: Instant,
) -> Option<Leased> {
    leased_by::<false>(own, decision, request, now)
}

#[inline(always)]
fn leased_by<const KEPT: bool>(
    own: Loaded<'_, '_>,
    decision: &Decision,
    request: &Request<'_>,
    now: Instant,
) -> Option<Leased> {
    let facts = &request.facts;
    let document = own.document;
    let noted = decision
        .pick()
        .filter(|pick| KEPT || document.hears_leases_of(pick.session_verdict));
    let lease = noted.and_then(|pick| {
        let first = pick.targets.first()?;
        Some(Lease {
            id: lease_id(own),
            kind: LeaseKind::Credit,
            side: Side::Single,
            target_index: 0,
            booked: first.id,
            generation: pick.trace.generation,
            session: facts.session(),
            session_verdict: pick.session_verdict,
            issued_micros: facts.now_micros,
            tokens: facts.prompt_tokens,
            chars: facts.prompt_chars,
            bytes: facts.prompt_bytes,
        })
    });
    let issue = document.takes(EventKind::Issued);
    if let Some(lease) = lease.as_ref().filter(|_| issue) {
        if lease_events::stages_hear(decision, Side::Single) {
            own.word_caught(|| document.spec.engine().on_decision_issued(lease, decision));
        }
    }
    lease.map(|lease| Leased {
        lease,
        due: now + DISPATCH_TTL,
    })
}

#[inline(always)]
pub(super) fn issued_bare(
    own: Loaded<'_, '_>,
    decision: Decision,
    request: &Request<'_>,
    made: &Made<'_, '_>,
    now: Instant,
    whole: &mut Option<(DecideOutcome, bool)>,
) {
    if !own.document.first_ask.owes_sends_unadmitted {
        return issued_into(own, decision, request, now, false, whole);
    }
    made.dated.keep(now, request.facts.now_micros);
    unleased(decision, false, whole);
}

#[inline(always)]
pub(super) fn unleased(decision: Decision, later: bool, whole: &mut Option<(DecideOutcome, bool)>) {
    debug_assert!(
        decision
            .pick()
            .is_none_or(|pick| { pick.session_verdict == SessionVerdict::None && !pick.untold() }),
        "no binding names a sessions rule where a count of sends alone takes a lease's word"
    );
    let decided = DecideOutcome {
        decision,
        lease: None,
        decode_session: Session::NONE,
    };
    *whole = Some((decided, later));
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/single/tests.rs"]
pub(crate) mod tests;
