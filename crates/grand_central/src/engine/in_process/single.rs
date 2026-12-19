//! A single request's whole decision in a gateway's own process, by one of
//! three paths:
//!
//! - **Short path** ([`alone`]): where one pick decides the place
//!   ([`Place::Alone`](crate::engine::Place::Alone)), the decision is that
//!   pick, with one read of each worker the picker's rule asks. It writes no
//!   record, takes no lock and makes no request.
//! - **Key's rows** ([`keys::decide`]): a made keyed request is decided by the
//!   rows its key names (its sessions rule's pin, or the workers its key
//!   reaches on the ring), where they say what the whole pass would.
//! - **Whole pass** ([`decide`]): every other request is made and decided over
//!   records written from the gateway's own data ([`records::decide`]).
//!
//! Also:
//!
//! - A hard demand holds the request to the places whose worker meets it
//!   ([`held_in`]), so a pin on a worker that misses it is not followed.
//! - A retry over a list where an engine holds several workers counts every
//!   worker of a tried worker's engine as tried ([`retried`]); a tried worker
//!   the list no longer holds counts alone.
//! - A retry the engine's own call made is answered on that call's first ask
//!   by one pick, off the workers it tried, where one pick decides its place
//!   ([`PoolMembers::pick_retry`]); a pick that keeps nobody leaves it to the whole pass.
//! - A request with a subset hint, or one that states wires over a list with a
//!   worker dialed on a wire it does not state, is declined ([`declined`]).
//! - The keyed decision leaves a request held to places ([`Constraints::places`])
//!   to the whole pass; a pair whose request states places is declined ([`PLACES`]).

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
        framework::{undecided, AloneAsks, Engine, PoolWord, RowTest},
        lease_events,
        records::{self, DecisionClock, PoolRecords},
        sticky_sessions::SessionVerdict,
        view::{AffinityHolder, Constraints, Phase, RequestFacts, Role, Session, WorkerId},
    },
    stages::Lifecycle,
    tracking::lease::{EventKind, Lease, LeaseId, LeaseKind, Side, DISPATCH_TTL},
};

thread_local! {
    /// The calling thread's list of places that meet a request's demands, taken for
    /// one decision and put back after it, so it allocates nothing once grown.
    static MEETING: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };

    /// The calling thread's list of the workers a retry counts as tried where an
    /// engine holds several ([`retried`]), taken and put back as [`MEETING`] is.
    pub(super) static TRIED: Cell<Vec<WorkerId>> = const { Cell::new(Vec::new()) };

    /// The calling thread's run of lease ids ([`lease_id`]): the spec's
    /// `thread_keeps_under` number it was taken under, the next id, the ids left.
    static IDS: Cell<(u64, u64, u64)> = const { Cell::new((0, 0, 0)) };
}

/// The ids a thread takes of its engine's counter at once.
pub(super) const ID_RUN: u64 = 64;

/// The id of the next lease the calling thread issues a single request; no other
/// lease of the engine has it. A thread takes [`ID_RUN`] ids of the shared counter
/// at once and issues them in rising order, so the counter is written once a run.
/// Ids left of a run name no lease; a pair's id may be above a single's issued after
/// it. A run stands under one `thread_keeps_under` number; another takes a new run.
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

/// The stage a pair whose request states places is declined under: one set of
/// places cannot hold a pair's two lists. So is an encode request stating its own.
pub(super) use crate::engine::decision::PLACES;

/// What the short path answers of a plain single request ([`alone`]).
pub(super) enum Ahead {
    /// The place one pick decided, and the profile whose pick it is.
    Place(AlonePick),
    /// No pick decides the place; its whole decision reads only the seed and the
    /// instant, so a caller holding those runs it unmade ([`Loaded::decide_bare`]).
    Bare,
    /// One pick decides the place but for its binding's admission charge ([`charged`]); a request
    /// the call does not state is made. No profile: carrying one costs every short-path caller.
    Charged,
    /// The request is made and takes the whole pass ([`decide`]).
    Made,
}

/// The short path, for a single-phase request only: the place in `members` of the
/// worker picked for the plain request `maker` would make, and the profile whose pick
/// it is ([`Ahead::Place`]). [`Ahead::Made`] where one pick does not decide the place,
/// a worker of the list is not dialed on a wire the request states, or the pick finds
/// no eligible worker; the places [`Ahead::Bare`] and [`Ahead::Charged`] name answer those.
///
/// Three kinds of place also take a request whose maker says it states no key: a
/// sessions rule whose assignment decides it, a ring keyed by a key's text (both by the
/// assignment's draws, [`Loaded::pick_assigned`]), and a rule that leaves it to the
/// profile's picker. The maker is asked that at those places only. Under a profile whose
/// whole decision draws the list's turn, a turn that found no eligible worker is handed
/// back ([`Loaded::pick_ahead`]). Which picks are noted on a lease: [`issued`], [`noted`].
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

/// [`alone`] for a caller that holds no maker: by the request's `model`,
/// and `states_key`, whether it states a key of its place's. `states_key`
/// is asked only at the three kinds of place that ask a key, with the spec,
/// the place of the request's binding in it where the list keeps one
/// ([`PoolMembers::alone_at`]), and whether a client's value counts behind a
/// session's key (a ring's place). [`alone`] answers it by its maker;
/// [`super::place`] answers it ahead of its own maker.
#[inline]
pub(super) fn alone_by(
    own: Loaded<'_, '_>,
    model: &str,
    plain: Plain,
    members: &PoolMembers,
    states_key: impl FnOnce(&AppliedSpec, Option<u32>, bool) -> bool,
) -> Ahead {
    debug_assert_eq!(plain.phase, Phase::Single, "a single request's");
    // The whole pass declines such a list by name.
    if !plain.wires.is_empty() && !plain.wires.contains(members.wires()) {
        return Ahead::Made;
    }
    let spec = &own.document.spec;
    let (word, at) = members.alone_at(spec, model);
    let Some((profile, asks)) = word else {
        return Ahead::Made;
    };
    let eligible = |state: RoutingState| state.eligible();
    // An arm that picks nobody returns at once, so the arms meet with a
    // position.
    let position = match asks {
        // A rule that places no keyless request leaves it to the profile's
        // own pick; a request that states a key is the rule's. Both places
        // end in one call of the pick.
        AloneAsks::Nothing | AloneAsks::SessionKeyByPicker => {
            if asks == AloneAsks::SessionKeyByPicker && states_key(spec, at, false) {
                return Ahead::Made;
            }
            let Some(position) = own.pick_ahead(profile, members, eligible) else {
                return Ahead::Made;
            };
            position
        }
        // No pick decides the place: its whole decision does, over the
        // request's bare facts where the caller holds them.
        AloneAsks::Bare => return Ahead::Bare,
        // The charge comes ahead of the pick, and it is the caller's.
        AloneAsks::Charged => return Ahead::Charged,
        // The rule's assignment decides a keyless request. The ring ranks no row for a
        // request that states neither a session's key nor, asked only behind no session's
        // key, a client's value. Both places end in one call of the draws.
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

/// Short path for a plain single request when bindings match on request facts.
/// Snapshots view headers into `made.headers` once when bindings read headers.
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
    /// One pick for a retry that is plain but for its attempt, the workers it tried, what it demands
    /// and its route's rule ([`Made::retried`]), at a place of `model` that one pick decides and that
    /// asks nothing of a request ([`AloneAsks::Nothing`]): the place in this pool and its profile.
    ///
    /// The pick is the profile's picker's own over the list ([`Engine::retries_alone`]), held off the
    /// workers tried where the profile lists that filter, so it names a worker the whole pass would.
    /// `ask` checks the route's rule for up to [`MAX_TARGETS`] workers. Its `None` ends the pick.
    /// The call asks the rule of the pick once more. Under the picker that picks in a list's order
    /// a refusal there walks the list behind the pick (`place::asked_on`), so a retry that states a
    /// rule is picked only where each worker it tried stands ahead of the pick.
    ///
    /// `None` leaves the retry to the whole pass: under a rotation or a host's own picker, where a
    /// worker of the list may fail its demands ([`PoolRecords::all_meet`]), off a tried worker over a
    /// list of ranks ([`PoolRecords::has_ranks`]), under the in-order picker where a tried worker is
    /// not ahead of the pick, and where the pick keeps nobody.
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
        // The whole pass declines such a list by name.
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
        // What a worker of the request's role holds of the demands, as the
        // whole pass judges them ([`held_in`]). The list's records are read where
        // the pick is held to a demand or off a worker, and nowhere else: a
        // retry that demands nothing and names nobody reads none, and neither
        // does one that demands nothing under a profile that keeps the workers
        // tried.
        let demands = demands.held_by(plain.phase.role());
        let off_tried = leaves_tried && !tried.is_empty();
        // The list's records, where the pick is held off a worker.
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
        // The calls of the rule the pick has left. Behind the last of them it
        // keeps no worker and reads none.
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
            // A retry that states no rule is sent to a worker that is ready.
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
        // The call asks the rule of the pick once more, and a rule may refuse
        // there the worker it took here. Under the picker that picks in a
        // list's order the call then asks it on of the list behind the pick
        // (`place::asked_on`), a walk that leaves no worker out. So such a pick
        // stands only where each worker the retry tried has a place in the
        // list ahead of it: the walk then reads none of them.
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

/// The pick of a plain single request at a place whose binding asks only its labels,
/// under one of the crate's own pickers ([`super::OwnPicker`]): the place in `members`
/// of a worker of the list's cut for the binding's mask ([`PoolRecords::cut_at`]), and
/// the profile whose pick it is. A rotation takes one step of the cut's rotation
/// ([`Loaded::pick_cut`]); the other pickers take the cut's first eligible worker or a
/// uniform draw by the calling thread's own sequence, not the request's seed, and name
/// no alternate ([`Loaded::pick_cut_alone`]). A pick leaves no record, so under a spec
/// that keeps a sample or takes a word on a lease this is not asked.
///
/// `None`, and the request is made, where the place of `model` is no such place or is
/// under a limit ([`labelled_charged`]), the pick lands on no eligible worker, a worker of
/// the list is not dialed on a wire the request states, or [`PoolMembers::skips_labelled`].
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

/// [`labelled`] at a labelled place under a limit, by `word`, the list's
/// word of that place ([`PoolMembers::labelled_charged`]). The caller
/// ([`labelled_made`](super::place::labelled_made)) must already have read
/// the word, tested the request's wires and charged the request.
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

/// The body of [`labelled`] and [`labelled_charged`]: the pick by the
/// list's word of a labelled place, `None` under no word. `admits` is each
/// caller's own closure, so each inlines its own copy of the rotation's
/// turn ([`Loaded::pick_cut`]): the uncharged pick tests nothing of the
/// charged one's, and the charged one reads its word once.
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

/// [`labelled`] under the crate's own picker that picks in list order or
/// by draw: its pick over the list's cut at `at`
/// ([`Loaded::pick_cut_alone`]). `None` where it keeps no worker: the
/// request is made. Out of line, off the rotation's path.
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

/// The pick of a plain single request of a place whose binding asks only
/// its admission's charge, an admission with a rate limit and no load limit
/// ([`Ahead::Charged`]): the place in `members` of the worker the picker of
/// `profile` picks, as the short path picks ([`alone_by`]). No request is
/// made. The caller must charge the request first, as a whole decision is
/// charged ahead.
///
/// `None` where the pick keeps nobody: the request is made and its whole
/// decision names its shed; the turn a rotation took is handed back
/// ([`Loaded::pick_ahead`]). A pick leaves no record, so under a spec that
/// keeps a sample this is not asked.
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

/// The short path of a call's request held, ahead of its first ask, to the workers its
/// route's rule takes or to those that meet its hard demand ([`Made::held`]): the place
/// in `members` of the worker picked among `places`, and the profile whose pick it is.
/// `None`, and the whole pass ([`decide`]) held to the places, where one pick does not
/// decide every request of the place of `model` (a place that asks a key among them: no
/// maker is asked here), a worker of the list is not dialed on a wire the request
/// states, or no worker at the places is eligible.
///
/// Only the crate's own rotation picks here, by the places' own set's rotation as a
/// whole decision held to them does, taking no turn of the list ([`Loaded::pick_eligible`]).
/// A host's own turn-taking picker keeps the whole decision: its pick among a set
/// ([`Picker::pick_among`](crate::engine::Picker::pick_among)) may take the first.
#[inline(never)]
pub(super) fn alone_among(
    own: Loaded<'_, '_>,
    model: &str,
    plain: Plain,
    members: &PoolMembers,
    places: &[u32],
) -> Option<AlonePick> {
    debug_assert_eq!(plain.phase, Phase::Single, "a single request's");
    // The whole pass declines such a list by name.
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

/// The short path's pick under a spec that takes a word on a lease, as its
/// host takes it: the decision naming the worker at the place picked
/// ([`AlonePick::decision`]), and its lease, issued as a whole pass's is
/// ([`issued`]): the size `plain` states, `text`'s length in chars and
/// bytes, no session, dated at `now` on the engine's clock. Where stages
/// take the issue, they hear it under one catch around them all.
///
/// The decision is written into `whole`, the caller's room, with no later
/// decode (a returned value was written twice). `false`, with `whole` left
/// as it stood, where the list holds no worker at the place.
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
    // The list's records hold each worker's id, so no address is hashed.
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

/// How a made request's whole decision runs over its pool's records, stated as a type
/// so [`decide`] holds no test of it and each constant is fixed at compile time. Forms:
/// [`WithoutShadow`] (the live profile alone), [`ByRequest`] (the same, holders named by
/// the request), [`Unmade`] (the same, over bare facts), [`SecondByRequest`] (the canary
/// of the binding found for the request), those of [`super::with_shadow`] (a shadow
/// behind) and [`super::by_canary`] (the canary in the live profile's place), and
/// [`BehindStep`] (any of them behind a step).
pub(super) trait WholeDecision {
    /// Whether the rows a keyed request's key names answer it first, where they answer: they
    /// say what the binding's own profile would, so a canary's form answers for its key itself.
    const KEYED: bool = true;

    /// Whether the form asks those rows itself, behind its own step
    /// ([`Self::decide_keyed`]): a [`BehindStep`] that wraps a keyed form.
    const KEYED_BEHIND: bool = false;

    /// Whether a retry run out of line ([`retried`]) is decided by [`records::decide_retried`].
    /// Set where the form decides by [`records::decide`] and its request may name a tried worker.
    const TURNS_RETRIES: bool = false;

    /// Whether requests are named their holders by the request ([`Self::rows`]): the holders'
    /// test's `by_request` ([`Engine::keeps_for`]). Unset, the model's test reads no spec word.
    const BY_REQUEST: bool = false;

    /// Whether the holders' lookup may ask the decision again ([`overlap::Again`]): set it
    /// where the form is the plain [`records::decide`] with no step, canary or second profile.
    const ASKS_AGAIN: bool = false;

    /// The rows the request is named its holders from, where a binding of its phase reads them
    /// ([`Engine::names_holders`]): 0 for none, 1 for the list's own table, above 1 a later set
    /// ([`overlap::PoolAffinity::of_rows`]). Every form answers 1 but [`ByRequest`],
    /// [`SecondByRequest`] and the shadow's form beside a request match, which answer the
    /// request's own value.
    #[inline(always)]
    fn rows(&self) -> u16 {
        1
    }

    /// The engine's whole decision over `records`, the records of
    /// `workers`, for the request `facts` state. Taken by reference: the
    /// lookup that names a request's holders takes a decision it may ask
    /// again ([`overlap::decide`]), and asks it once.
    fn decide(
        &mut self,
        engine: &Engine,
        records: &PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision;

    /// [`Self::decide`], handed the keyed entry ([`keys::decide`]) as a
    /// function of the facts the decision is made over. Only a form with
    /// [`Self::KEYED_BEHIND`] asks it, between its step and the wrapped
    /// form's decision; its every answer, a followed pin or a ring's walk,
    /// is then the form's own.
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

/// [`WholeDecision::KEYED`] of `whole`'s form, a constant.
const fn keyed_first<W: WholeDecision>(_: &W) -> bool {
    W::KEYED
}

/// [`WholeDecision::TURNS_RETRIES`] of `whole`'s form, a constant: the code
/// behind it compiles to nothing where it is unset.
const fn turns_retries<W: WholeDecision>(_: &W) -> bool {
    W::TURNS_RETRIES
}

/// The whole decision by the live profile alone.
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

/// The whole decision by the live profile alone, for a model whose requests are named
/// their holders by the request ([`Engine::names_by_request`]): a binding of the spec
/// matches by a fact of the request, the model's bindings name more than one profile, and
/// one of them reads who holds a prompt. The value is [`WholeDecision::rows`] of the
/// profile that decides this request ([`Engine::names_holders`]). A request whose profile
/// reads none (0) takes the whole pass, and nothing is kept of where its prompt went.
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

/// The whole decision for a model whose requests ask their binding's canary by the
/// request ([`Engine::SECOND_BY_REQUEST`]): a binding of the spec matches by a fact of
/// the request, and one of the model's bindings names a canary. The engine reads the
/// canary off the binding its own lookup finds, and that canary takes the request or
/// leaves it ([`records::decide_by_request`]). No key's rows answer ahead: they say the
/// binding's own profile's word of a request its canary may take. The value is as in
/// [`ByRequest`], of the binding's own profile, whichever profile decides.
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

/// [`WithoutShadow`] over a request's bare facts
/// ([`Loaded::decide_bare`](super::Loaded::decide_bare)). A form of its
/// own so [`decide`] is compiled once for each of its two callers: one
/// instance for both called a made request's decision out of line, 30
/// instructions a decision more. Bare facts name no tried worker
/// ([`Made::bare`]), so [`WholeDecision::TURNS_RETRIES`] stays unset.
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

/// Whether a made single request's road takes a step inside its whole
/// decision: none ([`Unstepped`]), or the admission step of a request its
/// load limits size by its estimate ([`SteppedBy`]). Each function of the
/// road hands it on, and the one that states the form wraps it
/// ([`Self::whole`]). A type, so under [`Unstepped`] no function of the
/// road holds a test of a step.
pub(super) trait Stepped {
    /// The form `W` as this word leaves it.
    type Whole<W: WholeDecision>: WholeDecision;

    /// The form the road's last function states, with the step in front.
    fn whole<W: WholeDecision>(self, whole: W) -> Self::Whole<W>;
}

/// No step: the form stands as its road states it.
pub(super) struct Unstepped;

impl Stepped for Unstepped {
    type Whole<W: WholeDecision> = W;

    #[inline(always)]
    fn whole<W: WholeDecision>(self, whole: W) -> W {
        whole
    }
}

/// A step taken where the whole decision is handed its rows: the function
/// is asked with the facts the decision is made over and its constraints,
/// and answers a decision in the whole decision's place, or none.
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

/// The form `W` behind a step ([`SteppedBy`]): the step is asked first, with the rows the
/// request was named in its facts, and the form decides where it answers nothing. A
/// request the step answers has no stage asked, and the naming stores nothing for it.
///
/// No key's rows answer ahead ([`WholeDecision::KEYED`]): the keyed entry renews a pin it
/// follows, and a request the step answers must leave nothing but that answer. Behind a
/// step that passes, a keyed wrapped form asks those rows itself
/// ([`WholeDecision::KEYED_BEHIND`]). A retry takes no step, so `TURNS_RETRIES` stays unset.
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

    #[inline(always)]
    fn rows(&self) -> u16 {
        self.whole.rows()
    }

    /// The step, then the wrapped form, with no keyed entry.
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

    /// The step, then the keyed entry where the wrapped form is keyed, then
    /// that form. The entry is asked after the naming, so the count of
    /// leaves that guards a pin made ahead ([`overlap::decide_behind`]) has
    /// no window to cover.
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

/// One made request's decision over `members`, the list its host handed, at `now`: by
/// the rows its key names where they answer ([`keys::decide`]), else the engine's whole
/// decision over records written from the list's workers, run as `whole` states
/// ([`WholeDecision`]). Each worker's report is read from `loads`, the host's load
/// snapshot for this decision. A request that states what no stage here runs is declined
/// under that stage's name; a hard demand holds it to the workers that meet it ([`held`]).
///
/// `maker` is asked for the request's entry in a tree or placement map the host lends
/// ([`RequestMaker::token_key`], [`RequestMaker::text_key`]); a maker that names none
/// costs nothing. `late` is the request as the engine's own call made it, where that call
/// asks ([`Loaded::decide_into`]): its decision is kept behind a placement, so where no stage
/// takes the issue and the spec keeps no sample, the run reads no best rows.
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

/// What the pass that places a made single request lends its plain road
/// ([`decide_lent`]): the room its caller keeps for the answer, and the
/// pass's flag that the decision stands in that room.
///
/// The room rides to the lookup that names a request's holders, beside the
/// pass's test of a row ([`Lending`]), and a lent tree's walk writes its
/// decision there. The flag is written after that lookup, in line, by
/// [`looked_up`] from its own frame, so no call is handed the flag's place.
pub(super) struct Lent<'a> {
    /// The room of the request's answer.
    pub(super) room: &'a mut Room,
    /// Whether the decision stands in the room: `true` where a lent tree's
    /// walk wrote it there.
    pub(super) kept: &'a mut bool,
}

/// [`decide`] for the pass that places a made single request, which lends
/// the plain road its caller's room (`lent`). The room goes only to the
/// lookup that names a request's holders, where that lookup is handed a
/// decision still to make ([`looked_up`]). A decision made inside a lent
/// tree's walk is written into the room, the flag says so, and the value
/// returned then states none ([`overlap::decide_hashed_lent`]). Every
/// other decision is returned as a value: a decline, a shed, a pin's
/// answer, a retry's and the whole pass's pick. [`decide`] is this with
/// nothing lent.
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
    // These two declines are repeated where a labelled binding's request
    // is left no place (`names_the_shed`, in `binding_labels`): a decline
    // added here must be added there too.
    if cx.subset_hint.is_some() {
        return declined(own, request, SUBSET_HINT);
    }
    if !cx.wire_modes.is_empty() && !cx.wire_modes.contains(members.wires()) {
        return declined(own, request, WIRES);
    }
    let records = members.records(spec, &own.clock);
    // The calling thread's list of places, where the request states a
    // demand: taken for this decision and put back after it.
    let mut meeting = None;
    let narrowed;
    let cx = if cx.demands.is_none() {
        &cx
    } else {
        match held(records, cx, request.facts.phase, &mut meeting) {
            Ok(held) => {
                narrowed = held;
                &narrowed
            }
            Err(unmet) => return left_nobody(own, request, meeting, unmet),
        }
    };
    let facts = &mut request.facts;
    // One value for every record of the decision: its instant, the host's snapshot, the
    // name the key's requests are counted under (asked only where the spec reads that
    // count), and the list's rotation, the one a pick alone turns.
    let mut name = [0; Session::TEXT_LEN];
    let key = if spec.engine().needs().session_in_flight {
        maker.session_counted_under().name(facts, &mut name)
    } else {
        None
    };
    // A request the engine's own call made (`late`) has its decision kept
    // behind a placement: only a kept sample or a stage that takes the
    // issue reads the best rows of its trace.
    let document = own.document;
    let unread = late.is_some() && !document.reads_best_rows();
    // That call's first ask reads only the decision's first target for a request that
    // states no rule of its route (`Made::names_first_target_alone`). The spec says once
    // whether such a decision may be answered the rows a rank left in front.
    let first_alone =
        document.fronts_first_asks && late.is_some_and(Made::names_first_target_alone);
    let verdicts = if late.is_some_and(Made::passed) {
        None
    } else {
        own.worker_verdicts(facts, &[members], loads, now)
    };
    let live = records::Live::of_front(spec.engine(), &own.clock, now, loads, key)
        .judged_by(Role::Single, verdicts.as_ref())
        .turning(&members.rotation.0)
        .unread(unread)
        .first_alone(first_alone);
    // Out of line: a retry over a list where an engine holds several workers, and, under a spec
    // whose every profile turns the crate's own rotation, one the list says turns. The spec's
    // word is read in line, so under any other spec a retry reaches the first road with no call.
    let turned = || {
        let engine = spec.engine();
        engine.every_retry_turns() && records.turns_a_retry(engine, members.workers(), cx)
    };
    let decision = if facts.tried.is_empty()
        || !(records.has_ranks() || (turns_retries(&whole) && turned()))
    {
        by_facts::<false, _>(
            own, members, records, &live, facts, cx, maker, late, now, whole, lent,
        )
    } else {
        retried(
            own, members, records, &live, facts, cx, maker, late, now, whole,
        )
    };
    if let Some(meeting) = meeting {
        MEETING.set(meeting);
    }
    decision
}

/// Try only the indexed sticky-pin path for a made single request, never falling through
/// to a full scan or `whole.decide`.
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
        || cx.places.is_some()
        || (!cx.wire_modes.is_empty() && !cx.wire_modes.contains(members.wires()))
        || request.facts.session_key.is_none()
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
    // `placed_pin` bails when admissions apply (`worker_verdicts` is `None`), and ruled requests
    // never read the first target alone (`first_alone` is false).
    debug_assert!(!(own.document.admits && members.admits_ahead(spec, facts.model, facts.phase)));
    debug_assert!(late.is_none_or(|m| !m.reads_first_target_alone()));
    let unread = late.is_some() && !own.document.reads_best_rows();
    let live = records::Live::of_front(spec.engine(), &own.clock, now, loads, key)
        .turning(&members.rotation.0)
        .unread(unread);
    let leaves = own.affinity.leaves();
    let (engine, workers) = (spec.engine(), members.workers());
    let keyed = if !facts.tried.is_empty() && records.has_ranks() {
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
                leaves,
                keyed,
            )
        },
    )
}

/// [`decide`]'s decision by the facts handed, the request's own or a retry's ([`retried`]): by the
/// rows the key names where they answer, else `whole`'s decision. A pin its rule keeps from the
/// profile ([`lease_events::stages_hear`]), and any answer made ahead for a request named no
/// holder, is returned as it stands; a pin that is the profile's own goes through the holders'
/// lookup ([`handed_on`]). One instance per caller (`RETRY`) keeps a first attempt's code in line.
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
    // A constant under every form but the three that answer their
    // request's own.
    let rows = whole.rows();
    // Read before the keyed entry, so a leave told after a pin's choice is
    // seen where the pin is handed on.
    let leaves = own.affinity.leaves();
    // A call that reads only this decision's first target is named that target alone:
    // nobody reads its trace's best rows, and the call sends there or gives the decision
    // up. The keyed entry asks that of `late` where a ring's walk is reached.
    let keyed = if keyed_first(&whole) {
        keys::decide(engine, records, workers, live, facts, cx, late)
    } else {
        // The keyed entry dates the decision; a form that skips it is
        // dated here, since the lookup below reads its list by that instant.
        facts.now_micros = live.now_micros();
        None
    };
    match keyed {
        // Returned as it stands, no holder named and nothing kept of where its prompt went:
        // a pin its rule keeps from the profile, and any answer made ahead (a pin or a ring's
        // walk) for a request named no holder, whose whole pass keeps nothing either.
        Some(keyed) if rows == 0 || !lease_events::stages_hear(&keyed, Side::Single) => keyed,
        // A pin that is the profile's own goes through the lookup with its
        // answer made: here through the table of a later set of rows, for a
        // request named its holders from one.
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
            leaves,
            keyed,
        ),
        Some(keyed) => handed_on(
            own, members, records, facts, maker, late, keyed, leaves, now,
        ),
        // No binding of the phase reads who holds a prompt, or the request is named no
        // holder: the whole pass, asked here so this decision does not pay for laying out
        // the lookup's arguments. The phase-needs half is the lookup's own check, kept here.
        None if rows == 0 || !engine.needs_for_phase(facts.phase).affinity => {
            debug_assert!(
                rows == 0 || !engine.needs_for(facts.model, facts.phase).affinity,
                "a phase's needs hold the needs of each of its decisions"
            );
            // Only a retry's instance, under a form that says so; both are
            // constants.
            if RETRY && turns_retries(&whole) {
                records::decide_retried(engine, records, workers, live, facts, cx)
            } else if W::KEYED_BEHIND {
                // The entry runs over the facts the form decides by, only where it
                // can answer at all (`Engine::may_key`). Its answer is returned as it
                // stands, as the whole pass's pick is on this road.
                let entry = |facts: &mut RequestFacts<'_>| {
                    if !engine.may_key(facts) {
                        return None;
                    }
                    keys::decide(engine, records, workers, live, facts, cx, late)
                };
                whole.decide_keyed(engine, records, workers, live, facts, cx, entry)
            } else {
                // Any other form. `KEYED_BEHIND` is a constant, so it holds
                // no test or call for it here.
                whole.decide(engine, records, workers, live, facts, cx)
            }
        }
        // A form keyed behind its step asks the key's rows inside the lookup, over the facts as
        // they stand here; the lookup hands the prompt on as behind a pin the pass follows. A
        // request carrying a column, one its host handed included, the entry leaves to the pass.
        None if W::KEYED_BEHIND && engine.may_key(facts) => {
            let mut ahead = *facts;
            let named = (rows, W::BY_REQUEST);
            // The step and the keyed entry run inside this decision, so it
            // is asked once.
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
            let named = (rows, W::BY_REQUEST);
            // Where the road says so (`Road`, a constant), the lookup may ask this decision
            // again, saying whether the naming reports its cap (`capped`): such a naming gets
            // the records' decision that may answer so, every other the form's plain one.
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

/// Which instance of [`by_facts`] asks a form's plain decision, a first
/// attempt's or a retry's (`RETRY`), for [`overlap::Again`]. A type only.
enum Road<const RETRY: bool> {}

/// Asked again where the form says so ([`WholeDecision::ASKS_AGAIN`]),
/// except on a retry's road under [`WholeDecision::TURNS_RETRIES`], whose
/// decision answers a full naming as it stands.
impl<W: WholeDecision, const RETRY: bool> overlap::Again for (W, Road<RETRY>) {
    const ASKS: bool = W::ASKS_AGAIN && !(RETRY && W::TURNS_RETRIES);
}

/// [`by_facts`]'s decision through the lookup that names a request's holders
/// ([`overlap::decide_hashed_lent`]): `decide` decides over the facts the lookup hands, told
/// whether their naming reports its cap; `A` says whether the lookup may ask it again. `named` is
/// ([`WholeDecision::rows`], [`WholeDecision::BY_REQUEST`]). `lent`'s room rides beside the
/// test ([`Lending`]); the pass's flag is written here from [`Keeps::took`], by no callee.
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
    (rows, by_request): (u16, bool),
    decide: impl FnMut(&mut RequestFacts<'_>, bool) -> Decision,
    lent: Option<Lent<'_>>,
) -> Decision {
    let spec = &own.document.spec;
    let (engine, workers) = (spec.engine(), members.workers());
    let (room, kept) = match lent {
        Some(Lent { room, kept }) => (Some(room), Some(kept)),
        None => (None, None),
    };
    // The whole pass's test of a row, asked of each named holder's record, read fresh, up
    // to the first that every filter keeps. A head (`head`) stands by such a holder; where
    // none is, its answer is worked out of line (`refused`). Built anew for each ask.
    let hand = Lending::new(
        |facts, holders, head| {
            let test = engine.keeps_for(by_request, facts.model, facts.phase, facts, cx)?;
            let read = |place: u32| records.read(workers, live, place);
            let keeps = |at: u32| read(at).is_some_and(|row| test.keeps(&row));
            let first = holders.iter().position(|holder| keeps(holder.row));
            if first.is_some() || !head {
                return Some(first);
            }
            let stands = refused(&test, holders, cx.places, records, workers, live);
            stands.map(|kept| kept.then_some(0))
        },
        room,
    );
    let decision = overlap::decide_hashed_lent::<A>(
        &own.affinity,
        members.affinity().of_rows(rows, spec),
        spec,
        workers,
        records.ids(),
        facts,
        cx.places,
        |page| maker.token_key(page),
        || maker.text_key(),
        |target| maker.sends_to(target),
        || late?.hashed_whole(spec),
        &hand,
        || now,
        decide,
    );
    // A walk that took the room wrote its decision there, and the value
    // above states none: the pass's flag says so.
    if let Some(kept) = kept {
        *kept = hand.took();
    }
    decision
}

/// The holder test's answer, for [`looked_up`], at a head none of whose `holders` passes every
/// filter of `test`: `Some(false)` passes the head for the next; `None` lets the pass say which
/// rows stay, so the head stands as named. The head is passed where the hard filters refuse every
/// holder ([`RowTest::keeps_hard`]), or where a worker the request may take (its `places`, else
/// the list), not a holder, passes every filter: then no soft filter steps aside.
#[inline(never)]
fn refused(
    test: &RowTest<'_>,
    holders: &[AffinityHolder],
    places: Option<&[u32]>,
    records: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &records::Live<'_>,
) -> Option<bool> {
    let read = |place: u32| records.read(workers, live, place);
    let hard = |at: u32| read(at).is_some_and(|row| test.keeps_hard(&row));
    if !holders.iter().any(|holder| hard(holder.row)) {
        return Some(false);
    }
    let other = |place: u32| holders.iter().all(|holder| holder.row != place);
    let passes = |at: u32| other(at) && read(at).is_some_and(|row| test.keeps(&row));
    let elsewhere = match places {
        Some(places) => places.iter().any(|&place| passes(place)),
        None => (0..workers.len() as u32).any(passes),
    };
    elsewhere.then_some(false)
}

/// A followed pin that is the profile's own ([`lease_events::stages_hear`]), handed through
/// the holders' lookup ([`overlap::decide_behind`]) with `keyed`, its answer, in the whole
/// decision's place. The lookup returns it as handed (no stage asked again, no row written
/// for a decision's pass) and, where the profile's stages read who holds the prompt, does
/// with it what it does behind any pick ([`overlap::decide`]). Out of line.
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
    leaves: u64,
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
        leaves,
        keyed,
    )
}

/// A retry's decision, out of line and cold: by a copy of its facts whose tried workers
/// are its own plus every other worker of their engines ([`PoolRecords::tried_engines`],
/// kept in [`TRIED`]), so the key's rows, the whole pass and a binding's shadow read one
/// list. The request's own facts keep the list its host made and take back the decision's
/// instant, which dates the request's lease.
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
    let tried = PoolRecords::tried_engines([records], facts.tried, || TRIED.take());
    let mut widened = RequestFacts {
        tried: tried.as_deref().unwrap_or(facts.tried),
        ..*facts
    };
    // The binding the labels' road lent the request goes on with the
    // retry's copy: the word names the facts it was stated for, and the
    // copy's are others.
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
        // A retry is lent no room: its decision is answered as a value.
        None,
    );
    facts.now_micros = widened.now_micros;
    if let Some(tried) = tried {
        TRIED.set(tried);
    }
    decision
}

/// The constraints of a request that states a hard demand ([`held_in`]), held to what a
/// worker of `phase`'s role holds of the demands
/// ([`Demands::held_by`](crate::engine::demands::Demands::held_by)), as the request stands
/// alone. The places go in `meeting`, taken from [`MEETING`] only where a row is judged
/// ([`held_taking`]); the caller must put it back.
#[inline(never)]
fn held<'a>(
    records: &PoolRecords,
    cx: Constraints<'a>,
    phase: Phase,
    meeting: &'a mut Option<Vec<u32>>,
) -> Result<Constraints<'a>, UnmetDemand> {
    let demands = cx.demands.held_by(phase.role());
    let cx = Constraints { demands, ..cx };
    // Where the role holds none of them, no row is judged.
    if demands.is_none() {
        return Ok(cx);
    }
    held_taking(records, cx, meeting)
}

/// [`held_in`] for a single request: the calling thread's list ([`MEETING`]) is taken
/// into `meeting` only where the test of the list's entry fails ([`PoolRecords::all_meet`]),
/// so where every worker meets the demands nothing is taken and [`decide`] has none to put
/// back. Out of line behind [`held`], so such a request runs the test and the walk in one.
#[inline(never)]
fn held_taking<'a>(
    records: &PoolRecords,
    cx: Constraints<'a>,
    meeting: &'a mut Option<Vec<u32>>,
) -> Result<Constraints<'a>, UnmetDemand> {
    if records.all_meet(cx.demands) {
        return Ok(cx);
    }
    walked_in(records, cx, meeting.insert(MEETING.take()))
}

/// The shed of a request whose demands leave its list nobody ([`held`]): no endpoint, under
/// the stage of the demand that took its last worker ([`UnmetDemand::stage`]). The calling
/// thread's list of places is put back first ([`MEETING`]). Cold and out of line, so it does
/// not count toward the guarded pass of a host's own entry ([`Loaded::decide_into`]), which is
/// inlined only while the compiler counts it small.
#[cold]
#[inline(never)]
fn left_nobody(
    own: Loaded<'_, '_>,
    request: &Request<'_>,
    meeting: Option<Vec<u32>>,
    unmet: UnmetDemand,
) -> Decision {
    MEETING.set(meeting.unwrap_or_default());
    shed(own, request, ShedReason::NoEndpoints, unmet.stage())
}

/// The constraints a request that states a hard demand is decided under:
/// its own, held to the places of the list whose worker meets its demands,
/// within the places its host holds it to ([`PoolRecords::meeting`]). They
/// become the decision's places ([`Constraints::places`]), so no other
/// worker is answered. Where every worker the request may take meets the
/// demands, it is held to no more than its host said; where none does, the
/// answer is the demand that took the last worker.
///
/// A list whose own entry meets the demands is not walked ([`PoolRecords::all_meet`])
/// and `kept` stays as it was; else the places are written into `kept`, the caller's
/// list. A caller that tests the entry itself calls [`walked_in`] instead.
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

/// [`held_in`] after the test of the list's entry: the walk of the list's
/// rows ([`PoolRecords::meeting`]), and the constraints held to the places
/// it keeps. For a caller that tests the entry once itself, before what it
/// sets up for the walk: a single request before taking its thread's list
/// ([`held_taking`]), each side of a pair before its constraints
/// ([`super::pair`]). Inlined, so the walk costs no extra call.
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

/// The answer for a request whose host handed no list: a pool of no worker,
/// which no stage emptied.
pub(super) fn over_none(own: Loaded<'_, '_>, request: &Request<'_>) -> Decision {
    shed(own, request, ShedReason::NoEndpoints, NO_STAGE)
}

/// The answer for a request that states what no stage of this engine runs,
/// under the name of the stage that would have run it. Cold, so
/// [`decide`]'s tests are predicted to pass: without it one more test in
/// front of the whole pass kept the pass from being inlined, 43
/// instructions a decision.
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

/// The decision as its host takes it. Under a spec that takes a word on a lease, a pick is
/// issued a lease before the answer leaves: the next id, booked on the pick's first target,
/// dated at the decision's instant. The stages that take the issue hear of it here, on the
/// calling thread under a catch of its own ([`super::InProcess::word_caught`]): a stage that
/// panics is held and counted, the stages after it do not hear it, and the pick and lease
/// are answered all the same. From the answer the lease is its guard's; nothing of it is
/// filed. A pick the binding's sessions rule keeps from the profile is issued too, and no
/// stage hears its issue ([`lease_events::stages_hear`]).
///
/// No lease (no id taken) under a spec that takes no word, or one whose session table alone
/// takes one, for a pick the table has no word for ([`SessionVerdict::None`]: a request with
/// no key or under a binding that names no rule, and any other pick the table is told nothing of).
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

/// [`issued`] for a request a limit of tokens charged
/// ([`Beside::Kept`](super::with_shadow::Beside::Kept)): its pick is issued
/// a lease whatever the spec hears of one ([`leased_by`]), and the lease's
/// end trues the limits up, out of line. The stages hear the issue where
/// the spec takes it, as for any pick.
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

/// [`issued`], written into `whole` (the pass caller's room) beside
/// `later`. The decision is written there once, first, and its lease is
/// issued over it in place ([`leased`]), so a stage that takes the issue is
/// handed it there; returned as a value it was written three times.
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

/// A made single request's decision written once into `whole`, the pass
/// caller's room, beside `later`, with no lease and no later decode's
/// session, returning its place there; the pass issues it in place
/// ([`issued_where_kept`]).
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

/// The decision a lent tree's walk wrote into `whole` ([`Lent`]), with
/// `later` set beside it here, before the issue ([`issued_where_kept`]):
/// the walk states no later decode.
///
/// The walk's one write takes the room ([`Keeps::keep`]), so the pass's
/// flag that it was taken stands beside a decision. An empty room still
/// gets an answer ([`unwritten`]); a debug build stops there.
#[inline(always)]
pub(super) fn kept_by_walk(later: bool, whole: &mut Room) -> &mut (DecideOutcome, bool) {
    debug_assert!(whole.is_some(), "the word of a room that holds no decision");
    let kept = whole.get_or_insert_with(unwritten);
    kept.1 = later;
    kept
}

/// The answer of a room no road wrote, with no later decode: it states no
/// decision ([`undecided`]) and reads as a shed. Cold: no road reaches it
/// ([`kept_by_walk`]).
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

/// The issue of a made single request's decision in place in its keeper's
/// room (`kept`), for the pass that places the request
/// ([`Loaded::placed_or`]), whether the pass wrote it there ([`kept_in`]) or
/// a lent tree's walk did ([`Lent`], [`kept_by_walk`]). Its lease is issued
/// over it in place ([`leased`]), so a stage that takes the issue is handed
/// it there.
///
/// The decision of a request the engine's own call made (`late`) goes only
/// into a placement. Under a spec where a count of sends is all that takes
/// a word of a lease it is issued none ([`unleased`]): the request keeps
/// the decision's instant with the count its facts state, which its
/// placement's send reads.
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

/// The lease `decision`'s pick is issued, due a dispatch's time after `now`, or `None` where
/// it is issued none ([`issued`]); the stages that take the issue hear of it here. Not
/// generic, so every pick no limit of tokens charged is issued by one function compiled in
/// this crate, not by a generic issue ([`leased_by`]) compiled into each host's own entry.
fn leased(
    own: Loaded<'_, '_>,
    decision: &Decision,
    request: &Request<'_>,
    now: Instant,
) -> Option<Leased> {
    leased_by::<false>(own, decision, request, now)
}

/// [`leased`], and the lease of a request a limit of tokens charged:
/// `KEPT` ([`issued_kept`]), under which the pick is issued a lease
/// whatever the spec hears of one. A constant, so no other issue tests it.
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
        // Asked after the spec's own word, so a spec whose stages take no
        // issue reads nothing of the pick here.
        if lease_events::stages_hear(decision, Side::Single) {
            let stages = document.spec.engine();
            own.issue_word_caught(stages, decision, || {
                stages.on_decision_issued(lease, decision);
            });
        }
    }
    lease.map(|lease| Leased {
        lease,
        due: now + DISPATCH_TTL,
    })
}

/// [`issued`] for a decision over a request's bare facts ([`Loaded::decide_bare_at`]), asked by
/// the engine's own call for a request alone; its answer goes only into a placement, written into
/// `whole`, the caller's room, once and with no later decode. Under a spec that keeps no sample
/// and where the counts of sends, with the load limits of an admission a binding turns on, are
/// all that take a word of a lease
/// ([`FirstAsk::owes_sends_unadmitted`](super::first_ask::FirstAsk)), the pick is issued no
/// lease and nothing of it is told: a bare-facts place's binding names no sessions rule and no
/// admission, so it books nothing a load limit would end; a count reads of a single request's
/// lease its dispatch alone, which the placement states at its send; and `made` keeps the
/// decision's instant and the bare facts' count for it ([`Dated`](super::made::Dated)). Under
/// any other spec it is issued as every whole decision is ([`issued_into`]).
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

/// A decision written into `whole` beside `later` with no lease, where the placement it
/// goes into owes its send: over a request's bare facts ([`issued_bare`]), beside the load
/// limits of an admission too; or a limit's shed ahead of a charged pick, under any spec
/// (`place::charged_made`): a shed is issued no lease.
///
/// The decision of a single request the engine's own call made is issued no lease the same
/// way by its pass ([`issued_where_kept`]) under
/// [`InForce::owes_sends_alone`](super::document::InForce): its facts state the instant and
/// size its placement states at its send, and the placement keeps the decision's share of the
/// worker for that send, which a count that credits a send's remainder takes off the send. No
/// binding of such a spec states a sessions rule, which would make the session table take a
/// lease's words.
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
