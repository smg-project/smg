//! A single request's whole decision in a gateway's own process, by one of
//! three paths:
//!
//! - **Short path** ([`alone`]): where the spec decides the place by one
//!   pick ([`Place::Alone`](crate::engine::Place::Alone)), the decision is
//!   that pick: the picker's rule over the list, with one read of each
//!   worker the rule asks (a rotation reads the worker its turn lands on, a
//!   scan reads in order up to the first eligible worker). It writes no
//!   record, takes no lock and makes no request: it answers a plain request
//!   ([`Plain`]) where the rule finds an eligible worker. Under a spec that
//!   keeps a sample, the maker is asked the request id behind the pick
//!   ([`RequestMaker::request_id`]). Some places also take a request that
//!   states no key; [`alone`] lists them.
//! - **Key's rows** ([`keys::decide`]): a made keyed request is decided by
//!   the rows its key names (its sessions rule's pin, which is one
//!   worker's record, or the workers its key reaches on the ring its
//!   caller lent), where they say what the whole pass would; else it
//!   answers nothing.
//! - **Whole pass** ([`decide`]): every other request is made and decided
//!   over records written from the gateway's own data
//!   ([`records::decide`]): one no key's rows answered, a retry that names
//!   tried workers, a list where the picker finds no eligible worker, and a
//!   place a scorer orders. So the rule for a pool whose every worker is
//!   vetoed, and the test of a tried worker, have one home.
//!
//! Also:
//!
//! - **Hard demand** ([`Demands`](crate::engine::Demands)): the request is
//!   held to the places of its list whose worker meets it, by what the host
//!   said of each worker when the list's records were made and by the rank
//!   the worker's object registered ([`PoolRecords::meeting`]), within the
//!   places its host holds it to. It is then decided as a request held to
//!   places, so a key's pin on a worker that misses the demand is not
//!   followed. A list the demands empty is shed with no endpoint, under the
//!   stage of the demand that took its last worker. A pair is held a side
//!   at a time ([`PairLists::decide`](super::pair::PairLists::decide)).
//! - **Retry** ([`RequestFacts::tried`]): over a list where an engine holds
//!   several workers (a data-parallel engine's ranks), every worker of a
//!   tried worker's engine counts as tried ([`PoolRecords::tried_engines`]):
//!   a failed attempt reached the engine they share. A stage that passes a
//!   tried worker over so passes its engine over, and hands the engine
//!   again where no other worker is left. The keyed decision and the whole
//!   pass read the same list. A tried worker the list no longer holds
//!   counts alone.
//! - **Declined by name**: a request that states wires, over a list with a
//!   worker dialed on a wire it does not state, and one with a subset hint,
//!   are declined under the stage that would have run them.
//! - **Places**
//!   ([`Constraints::places`](crate::engine::view::Constraints::places)): a
//!   request held to places is made and decided over the list's own
//!   records: it is not plain, the keyed decision leaves it to the whole
//!   pass, and that pass opens with the places. A pair whose request states
//!   places is declined ([`PLACES`]).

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
    Loaded, PoolMembers,
};
use crate::{
    document::AppliedSpec,
    engine::{
        decision::{Decision, Shed, ShedReason, Trace, NO_STAGE, SUBSET_HINT, WIRES},
        decision_engine::{AlonePick, DecideOutcome, Leased, Plain, Request, RequestMaker},
        demands::UnmetDemand,
        framework::{undecided, AloneAsks, Engine, RowTest},
        lease_events,
        records::{self, PoolRecords},
        sticky_sessions::SessionVerdict,
        view::{AffinityHolder, Constraints, Phase, RequestFacts, Session, WorkerId},
    },
    stages::Lifecycle,
    tracking::lease::{EventKind, Lease, LeaseId, LeaseKind, Side, DISPATCH_TTL},
};

thread_local! {
    /// The calling thread's list of the places that meet a request's
    /// demands, taken for one decision and put back after it: such a
    /// request allocates nothing once the list has grown to its pool.
    static MEETING: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };

    /// The calling thread's list of the workers a retry counts as tried
    /// where an engine of its list holds several ([`retried`]), taken and
    /// put back as [`MEETING`] is. A pair's retry takes it too.
    pub(super) static TRIED: Cell<Vec<WorkerId>> = const { Cell::new(Vec::new()) };

    /// The calling thread's run of lease ids ([`lease_id`]): the spec's
    /// `thread_keeps_under` number it was taken under, the next id, and
    /// how many ids are left.
    static IDS: Cell<(u64, u64, u64)> = const { Cell::new((0, 0, 0)) };
}

/// The ids a thread takes of its engine's counter at once.
pub(super) const ID_RUN: u64 = 64;

/// The id of the next lease the calling thread issues a single request; no
/// other lease of the engine has it. A thread takes [`ID_RUN`] ids of the
/// engine's counter at once and issues them in rising order, so the counter
/// all deciding threads share is written once a run (a write per lease made
/// each caller wait for the others' cache line). Ids left of a run name no
/// lease. A pair's lease takes its own step of the counter, so its id may
/// be above a single's the thread issues after it.
///
/// A run stands under one `thread_keeps_under` number; another number takes
/// a new run. A request that names its profile is decided under a spec held
/// beside the one in force, and takes the next id of the same run.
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

/// The stage a pair whose request states places is declined under
/// ([`Constraints::places`](crate::engine::view::Constraints::places)):
/// one set of places cannot hold a pair's two lists. So is an encode
/// request that states places of its own.
pub(super) use crate::engine::decision::PLACES;

/// What the short path answers of a plain single request ([`alone`]).
pub(super) enum Ahead {
    /// The place one pick decided, and the profile whose pick it is.
    Place(AlonePick),
    /// No pick decides the place, and its whole decision reads only the
    /// request's seed and the instant ([`AloneAsks::Bare`]): a caller that
    /// holds the bare facts runs that decision over them and makes no
    /// request ([`Loaded::decide_bare`](super::Loaded::decide_bare)).
    Bare,
    /// One pick decides the place but for its binding's admission charge
    /// ([`AloneAsks::Charged`]). Nothing was picked. The call that places a
    /// request charges a request it states itself and then picks
    /// ([`charged`]); any other request is made, as under [`Self::Made`].
    /// No profile here: carrying one cost every short-path caller four or
    /// five instructions (Callgrind), so the charged road reads it again.
    Charged,
    /// The request is made and takes the whole pass ([`decide`]).
    Made,
}

/// The short path, for a single-phase request only: the place in `members`
/// (the engine's value of the list its host lent) of the worker picked for
/// the plain request `maker` would make, and the profile whose pick it is
/// ([`Ahead::Place`]). Else the request takes the whole pass ([`decide`]):
/// one pick does not decide its place, a worker of the list is not dialed
/// on a wire it states, or the pick finds no eligible worker. That pass
/// reads a made request ([`Ahead::Made`]), but at a place whose decision
/// reads only the seed and the instant ([`Ahead::Bare`]). At a charged
/// place it picks nothing and says so ([`Ahead::Charged`]); the list's one
/// word names such a place, so no other place reads a word for it.
///
/// The pick is the profile's picker's, for every plain request of a place
/// that picker decides alone. Three kinds of place also take a request
/// whose maker says it states no key ([`RequestMaker::states_session_key`];
/// a request that states one is made and decided as usual):
/// - a sessions rule whose assignment decides a keyless request
///   ([`Engine::alone_for`]): the pick is that assignment's draws
///   ([`Loaded::pick_assigned`]);
/// - a hash ring keyed by a key's own text, which ranks no row for a
///   keyless request: the same draws, where the maker then also says the
///   request states no client's value ([`RequestMaker::states_client_key`]);
/// - a place one pick decides under no rule, under a sessions rule that
///   places no keyless request: the profile's picker's pick (under round
///   robin, such a request and a new key's first request take the turns of
///   one rotation, the list's).
///
/// The maker is asked these words at those places only, and no other fact
/// of the request, so none is made ahead of the pick. Draws that all land
/// on workers that are not eligible answer [`Ahead::Made`] too.
///
/// Where the rule finds no eligible worker, under a profile whose whole
/// decision draws the list's turn, the turn a rotation took is handed back
/// ([`Loaded::pick_ahead`]): the whole pass then takes one turn if it draws
/// and none if it does not.
///
/// Nothing a host is handed of a pick is built here. Under a spec that
/// takes no word on a lease the place is the whole answer; so it is under
/// one whose session table alone takes a word, since that table has no word
/// for a pick under a binding that names no rule or for a request that
/// states no key of its rule ([`issued`]). Any other pick is noted
/// ([`noted`]).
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
        // The rule's assignment decides a keyless request, the rule one
        // that states a key. The ring ranks no row for a request that
        // states neither a session's key nor, asked only behind no
        // session's key, a client's value. Both places end in one call of
        // the draws: two calls stand out of line, 19 instructions a pick.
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

/// The pick of a plain single request of a place whose binding asks only
/// its labels, under one of the crate's own pickers that pick among a part
/// of a list ([`PoolMembers::labelled`], [`super::OwnPicker`]): the place in
/// `members` of a worker of the list's cut for the binding's mask
/// ([`PoolRecords::cut_at`]), and the profile whose pick it is.
///
/// Asked by [`Loaded::placed_or`](super::Loaded::placed_or), for a request
/// the engine's own call states, behind the short path's [`Ahead::Made`]
/// and under a spec that names such a place
/// ([`InForce::picks_labelled`](super::document::InForce::picks_labelled)),
/// so the short path runs none of it. A host's own maker never asks it, nor
/// does [`super::place`], which picks under a spec whose every single place
/// one pick decides, for every request or for one that states no key, or by
/// a request's match, and a labelled place is none
/// ([`Engine::singles_alone`](crate::engine::Engine::singles_alone)).
///
/// The pick by picker:
/// - rotation ([`Loaded::pick_cut`]): one step of the rotation of the set
///   of the cut's every row, and one read of the worker its turn lands on.
///   A whole decision held to the cut turns that rotation where it keeps
///   every row, so while every labelled worker is eligible a pick and a
///   made request share one rotation. A turn on a worker that is not
///   eligible is left to the pass over the cut, whose passing workers take
///   turns by their own set's rotation, as a whole decision turns them;
/// - in list order or by draw ([`Loaded::pick_cut_alone`]): the cut's
///   first eligible worker, or a uniform draw over its eligible workers,
///   as a whole decision held to the cut picks, but drawn by the calling
///   thread's own sequence, not the request's seed. A pick names no
///   alternate.
///
/// `None`, and the request is made, where:
/// - the place of `model` is no such place, or a place under a limit,
///   whose word the list keeps apart ([`PoolMembers::labelled_charged`];
///   picked by [`labelled_charged`]);
/// - the cut holds no eligible worker (the made road names its shed), or
///   every draw lands on a worker that is not eligible;
/// - the request states wires and a worker of the list is dialed on a wire
///   it does not state (the whole pass declines it by name);
/// - the list's single requests so far, from the first that asked, are all
///   of its first model, whose single place is not labelled
///   ([`PoolMembers::skips_labelled`]): then no word is read and no name
///   compared.
///
/// A pick leaves no record, so under a spec that keeps a sample or takes a
/// word on a lease this is not asked and the request is made.
///
/// A rotation's place costs one test of the list's word; every other
/// answer is read behind it, out of line ([`labelled_alone`]). Out of line
/// and cold here too, so the paths of a pick and of a made request keep
/// their layout, and a place that lists no label runs none of this.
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
/// ([`Loaded::pick_ahead`]).
///
/// A pick leaves no record. Under a spec that takes a word on a lease and
/// keeps no sample, the caller's pass answers it as a pick of no limit,
/// noted where a stage takes that word ([`noted`]). Under a spec that keeps
/// a sample this is not asked and the request is made.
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

/// The short path of a call's request held, ahead of its first ask, to the
/// workers its route's rule takes or to those that meet its hard demand,
/// and plain but for those places ([`Made::held`]): the place in `members`
/// of the worker picked among `places`, and the profile whose pick it is.
/// `None`, and the whole pass ([`decide`]) held to the places, where one
/// pick does not decide every request of the place of `model`, a worker of
/// the list is not dialed on a wire the request states, or no worker at
/// the places is eligible.
///
/// Only the crate's own rotation picks here ([`Made::held`] holds no
/// request under another picker). A host's own turn-taking picker keeps
/// the whole decision: its pick among a set
/// ([`Picker::pick_among`](crate::engine::Picker::pick_among)) may be the
/// trait's default, which takes the first.
///
/// The pick ([`Loaded::pick_held`]) is the pass a plain request's refused
/// turn takes, over these places alone: their eligible workers take turns
/// by their own set's rotation, as a whole decision held to them does, and
/// no turn of the list is taken. Over a list at rest, where the places are
/// a third of it or more, no worker is read ([`Loaded::pick_eligible`]):
/// the set's key is folded from the list's rows, or taken as the list keeps
/// it where more than a few places are every worker of one kind. Over a
/// list not at rest, and for fewer places, the pass picks.
///
/// The whole pass decides at a place where a key decides
/// ([`AloneAsks::SessionKey`], [`AloneAsks::RingKey`]): the hold is for a
/// turn-taking picker, and such a place's one pick is a draw. So it does
/// under a rule that leaves a keyless request to its profile
/// ([`AloneAsks::SessionKeyByPicker`]): no maker is asked here, so a held
/// request cannot say whether it states a key.
///
/// Out of line: a request held to no places runs none of it.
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

/// How a made request's whole decision runs over its pool's records. The
/// caller of [`decide`] states the form as a type, so [`decide`] holds no
/// test of it. The forms:
/// - [`WithoutShadow`]: the binding's live profile alone, one call of
///   [`records::decide`];
/// - [`ByRequest`]: the same, for a model whose requests are named their
///   holders by the request;
/// - [`Unmade`]: the same, over the bare facts of a request not made;
/// - [`SecondByRequest`]: asks the canary of the binding the engine finds
///   for the request;
/// - in [`super::with_shadow`]: the live profile with the shadow behind it,
///   and `ShadowByRequest`, [`SecondByRequest`] with the found binding's
///   shadow behind it;
/// - in [`super::by_canary`]: the binding's canary in the live profile's
///   place;
/// - [`BehindStep`]: any of them behind a step, where its road states one.
///
/// Each constant is fixed by the form's type, so no decision holds a test
/// of it at run time.
pub(super) trait WholeDecision {
    /// Whether the rows a keyed request's key names answer it ahead of this
    /// decision, where they answer ([`keys::decide`]). Those rows say what
    /// the binding's own profile would, so a canary's form answers for its
    /// key itself.
    const KEYED: bool = true;

    /// Whether the form asks those rows itself, behind its own step
    /// ([`Self::decide_keyed`]): a [`BehindStep`] that wraps a keyed form.
    /// [`by_facts`] keeps the request's facts as they stand ahead of the
    /// naming for such a form alone.
    const KEYED_BEHIND: bool = false;

    /// Whether a retry that [`decide`] runs out of line ([`retried`]) is
    /// decided by the records' decision of one
    /// ([`records::decide_retried`]). The decision is the same, but a retry
    /// the crate's own rotation's draw leaves is asked no draw, and over a
    /// list at rest it takes its set's turn with no record written. Set it
    /// where the form's decision is the records' plain one
    /// ([`records::decide`]) and its request may name a worker it tried.
    /// Unset, [`decide`] holds its one test of a retry and no code of this
    /// road.
    const TURNS_RETRIES: bool = false;

    /// Whether the form's requests are named their holders by the request
    /// ([`Self::rows`]). The lookup passes it to the holders' test of a lent
    /// placement map ([`Engine::keeps_for`]), which then asks the request's
    /// own profile where the spec's profiles read rows of their own. Unset,
    /// the test is the model's, and no word of the spec is read.
    const BY_REQUEST: bool = false;

    /// Whether the lookup that names a request's holders may ask the form's
    /// decision again ([`overlap::Again`]). For a naming that reports its
    /// cap it then asks [`records::decide_or_again`] in place of
    /// [`Self::decide`], and a naming whose holder the pass keeps costs no
    /// test of its own. Set it where the form's decision is the records'
    /// plain one ([`records::decide`]) and nothing runs with it: no step,
    /// no canary and no second profile. Unset, a full naming is held to the
    /// pass's test ahead of the decision.
    const ASKS_AGAIN: bool = false;

    /// The rows the request is named its holders from, where a binding of
    /// its phase reads them ([`Engine::names_holders`]): 0 for none, 1 for
    /// the list's own table, above 1 a later set of rows
    /// ([`overlap::PoolAffinity::of_rows`]). Every form answers 1 but three,
    /// which answer their request's own value ([`ByRequest`],
    /// [`SecondByRequest`] and the shadow's form beside a request match).
    /// A form that names every request holds no test of 0.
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

/// The whole decision by the live profile alone, for a model whose
/// requests are named their holders by the request
/// ([`Engine::names_by_request`]): a binding of the spec matches by a fact
/// of the request, the model's bindings name more than one profile, and one of
/// them reads who holds a prompt. The value is [`WholeDecision::rows`] of
/// the profile that decides this request ([`Engine::names_holders`]): the
/// list's own table, or a later set where two such profiles read rows of
/// their own. A request whose profile reads none (0) takes the whole pass,
/// and nothing is kept of where its prompt went.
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

/// The whole decision for a model whose requests ask their binding's
/// canary by the request ([`Engine::SECOND_BY_REQUEST`]): a binding of the
/// spec matches by a fact of the request, and one of the model's bindings
/// names a canary. The engine reads the canary off the binding its own
/// lookup finds, and that canary takes the request or leaves it
/// ([`records::decide_by_request`]). No key's rows answer ahead: they say
/// the binding's own profile's word of a request its canary may take. The
/// value is as in [`ByRequest`], of the binding's own profile; the request
/// is named its holders by it whichever profile decides, as under the
/// canary of a binding that asks nothing.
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

/// The form `W` behind a step ([`SteppedBy`]): the step is asked first,
/// with the rows the request was named in its facts, and the form decides
/// where it answers nothing. A request the step answers has no stage asked,
/// and the naming around it stores nothing for it, as behind any decision
/// with no pick.
///
/// No key's rows answer ahead ([`WholeDecision::KEYED`]): the keyed entry
/// renews a pin it follows, and a request the step answers must leave
/// nothing but that answer. Behind a step that passes, the form asks those
/// rows itself where the wrapped form is keyed
/// ([`WholeDecision::KEYED_BEHIND`]), and the wrapped form decides where
/// they answer nothing. A wrapped form that is not keyed follows its key's
/// pin itself, as a canary's does. A retry takes no step, so
/// [`WholeDecision::TURNS_RETRIES`] stays unset.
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

/// One made request's decision over `members`, the list its host handed,
/// at `now`: by the rows its key names where they answer
/// ([`keys::decide`]), else the engine's whole decision over records
/// written from the list's workers, run as `whole` states
/// ([`WholeDecision`]). Each worker's report is read from `loads`, the
/// host's load snapshot for this decision. A request that states what no
/// stage here runs is declined under that stage's name.
///
/// - `maker` is asked, of its own type, for the request's entry in the
///   host's token tree of sent prefixes ([`RequestMaker::token_key`], also
///   its entry in a lent placement map) or string tree
///   ([`RequestMaker::text_key`]), where the host lends the place one
///   ([`overlap::decide`]); a maker that names none costs nothing. The
///   decision is compiled once per maker type, and once more for the trait
///   object a copy carrying signal cells asks through
///   ([`super::signals::decide`]).
/// - A hard demand holds the constraints to the workers that meet it
///   ([`held`]). A list the demands empty is shed with no endpoint under
///   the stage of the demand that took its last worker
///   ([`UnmetDemand::stage`]), as a pool its demands emptied is shed over a
///   store's rows.
/// - A retry over a list where an engine holds several workers counts every
///   worker of the engines it tried as tried ([`retried`]). A retry under a
///   spec whose every profile turns the crate's own rotation goes there
///   too, decided by [`records::decide_retried`] where the form says so
///   ([`WholeDecision::TURNS_RETRIES`]): from the draw's floor up, and
///   under it over a list at rest ([`PoolRecords::turns_a_retry`]). A first
///   attempt pays one test for both; a retry that takes neither runs the
///   first attempt's road behind at most two more tests, and a cold call
///   where every retry of the spec turns.
/// - `late` is the request as the engine's own call made it, where that
///   call asks ([`Loaded::decide_into`]); the lookup asks it for the
///   prompt's block hashes on a road that reads them
///   ([`Made::hashed_whole`]). Its decision is kept behind a placement,
///   which hands out no trace, so where no stage takes the issue and the
///   spec keeps no sample, the run reads no best rows
///   ([`records::Live::unread`]).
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
    // demand: taken for this decision and put back after it. The rest of
    // the decision is one path for both and takes its constraints by
    // reference.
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
    // One value for every record of the decision: its instant, the host's
    // snapshot, the name the key's requests are counted under on a worker
    // (the maker is asked it only under a spec that reads that count), and
    // the list's rotation, the one a pick alone turns ([`InProcess::pick`]):
    // a draw here takes the list's next turn.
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
    // That call's first ask reads only the decision's first target, for a
    // request that states no rule of its route
    // ([`Made::names_first_target_alone`]): it sends there or decides
    // again, and an ask named fewer than four workers is none of the call's
    // three, as a ring walk's one is none. The spec says once whether such
    // a decision may be answered the rows a rank left in front
    // ([`InForce::fronts_first_asks`]: a profile decides by rank, nobody
    // reads its decisions, no shadow); under any other spec this is one
    // test.
    let first_alone =
        document.fronts_first_asks && late.is_some_and(Made::names_first_target_alone);
    let live = records::Live::of_front(spec.engine(), &own.clock, now, loads, key)
        .turning(&members.rotation.0)
        .unread(unread)
        .first_alone(first_alone);
    // Out of line ([`retried`]): a retry over a list where an engine holds
    // several workers, and, under a spec whose every profile turns the
    // crate's own rotation, a retry the list says turns
    // ([`PoolRecords::turns_a_retry`]). The spec's word is read in line and
    // the list asked by a cold call behind it, so a retry under any other
    // spec reaches the first attempt's code with no call. The form's
    // constant comes first: a form unset for retries holds only the first
    // road's test.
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

/// [`decide`]'s decision by the facts handed, the request's own or a
/// retry's ([`retried`]): by the rows the key names where they answer, else
/// the whole decision as `whole` states.
///
/// A pin the keyed entry followed is the answer either way:
/// - where its rule keeps it from the profile
///   ([`lease_events::stages_hear`]) it is returned as it stands;
/// - where it is the profile's own it is handed through the lookup that
///   names a request's holders ([`handed_on`]), so its prompt is handed on
///   as behind any pick, and the rule records a followed pin the same on
///   both its paths;
/// - a request named no holder ([`WholeDecision::rows`]) has no such
///   lookup: an answer made ahead for it is returned as it stands, as its
///   whole pass's pick is.
///
/// A form behind a step is asked no key's rows ahead. Where the wrapped
/// form is keyed it asks them itself, behind its step
/// ([`WholeDecision::KEYED_BEHIND`]), handed the keyed entry on both roads
/// that ask it. Inside the lookup the entry reads the facts as they stood
/// before the naming, and the lookup hands its answer on as the whole
/// pass's pick; on the road with no lookup the answer is returned as it
/// stands. So a followed pin leaves on each road what the whole pass's pin
/// left.
///
/// In line at both callers. `RETRY` says which caller's instance this is,
/// [`retried`]'s or [`decide`]'s, so each instance has one caller and a
/// first attempt's code stays in line (one instance for both cost 30
/// instructions a decision). Only the retry's instance asks the records'
/// decision of a retry, under a form with [`WholeDecision::TURNS_RETRIES`].
///
/// `maker` is the request's own, a retry's too: the lookup asks it for the
/// request's entry in a lent tree or placement map, and which target of the
/// pick the request's caller sends to. `now` is the instant the records are
/// of: the lookup reads and writes a lent placement map by it, and no clock
/// is read again. `lent` goes to that lookup on the two roads that hand it
/// a decision still to make ([`looked_up`], [`decide_lent`]); a pin handed
/// through it is lent nothing.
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
    // A call that reads only this decision's first target is named that
    // target alone: nobody reads its trace's best rows, and the call sends
    // there or gives the decision up. The keyed entry asks that of `late`
    // where a ring's walk is reached.
    let keyed = if keyed_first(&whole) {
        keys::decide(engine, records, workers, live, facts, cx, late)
    } else {
        // The keyed entry dates the decision; a form that skips it is
        // dated here, since the lookup below reads its list by that instant.
        facts.now_micros = live.now_micros();
        None
    };
    match keyed {
        // Returned as it stands, no holder named and nothing kept of where
        // its prompt went: a pin its rule keeps from the profile, and any
        // answer made ahead (a pin or a ring's walk) for a request named no
        // holder, whose whole pass keeps nothing either.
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
        // No binding of the phase reads who holds a prompt, or the request
        // is named no holder: the whole pass, asked here. The lookup below
        // would ask the same first, but its call lays out its arguments
        // (the holders' test among them) before that, and this decision
        // must not pay for them. The phase-needs half is the lookup's own
        // check, kept here.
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
                // The entry runs over the facts the form decides by (no
                // naming changed them), only where it can answer at all
                // ([`Engine::may_key`]): a keyless request pays those tests
                // behind its step and nothing else. Its answer is returned
                // as it stands, as the whole pass's pick is on this road:
                // nothing is kept of where the prompt went.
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
        // A profile whose stages read who holds the prompt is named its
        // rows from the gateway's own data, at the instant written above,
        // and its pick can be recorded after. Under a tree index the prefix
        // of a pick named its rows by no tree is recorded nowhere, but for a
        // reader under an accounting time and a request hashed by token
        // blocks, which the record of sent prefixes names.
        //
        // A form that asks a key's rows behind its step asks them inside the
        // lookup, over the facts as they stand here, before the naming. The
        // lookup hands the decision its rows in the facts, and the entry
        // answers nothing for a request that carries a column, one its host
        // handed included, so that request stays the whole pass's. This arm
        // is taken only where the entry can answer at all
        // ([`Engine::may_key`]): a keyless request pays those tests and
        // takes the arm below, as each request of any other form does
        // behind a constant. The entry's answer here is the form's own: the
        // lookup states it and hands its prompt on as behind a pin the whole
        // pass follows.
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
            // Where the road says so ([`Road`], a constant), the lookup may
            // ask this decision again, saying beside the facts whether their
            // naming reports its cap (`capped`); such a naming gets the
            // records' decision that may answer so, every other the form's
            // plain decision.
            //
            // The lookup passes `capped` as a constant at each ask it makes
            // before its table, so the decision is one call there. It holds
            // the decision in line at each ask, two of them in the guarded
            // pass of a host's own entry, which is inlined into its caller
            // only while the compiler counts it small: a test of the naming
            // here with a second call behind it put it out of line, 89 to
            // 121 instructions a decision by that entry (Callgrind).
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

/// [`by_facts`]'s decision through the lookup that names a request's
/// holders ([`overlap::decide_hashed_lent`]): `decide` decides over the
/// facts the lookup hands it, told beside them whether their naming
/// reports its cap. `named` is ([`WholeDecision::rows`],
/// [`WholeDecision::BY_REQUEST`]). `A` says whether the lookup may ask
/// `decide` again ([`overlap::Again`]). In line at both arms of
/// [`by_facts`] that ask it, which differ only by `decide` and `A`.
///
/// `lent`'s room rides to the lookup beside the test, in the one value the
/// lookup takes by reference ([`Lending`]); after the lookup that value says
/// whether a walk took the room ([`Keeps::took`]), and the pass's flag is
/// written from it here, so the flag's place goes into no call.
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
    // The whole pass's test of a row, asked of each named holder's record,
    // read fresh, up to the first that every filter keeps. A lent placement
    // map asks it of each head (`head`), and a naming that fills its cap of
    // the holders named, unless the decision's own draw asked its filters
    // about them ([`overlap::Again`]). A head stands by a holder every
    // filter keeps; where none does, the head's answer is worked out of
    // line (`refused`). The test is built anew for each ask, one more
    // lookup of the request's binding.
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

/// The holder test's answer for a head none of whose named `holders`
/// passes every filter of `test`, for [`looked_up`]: `Some(false)` where
/// the head is passed for the next, and `None` where the pass alone says
/// which rows stay, so the head stands as named. The head is passed where:
/// - the hard filters refuse its every holder ([`RowTest::keeps_hard`]); or
/// - another worker the request may take (its `places` where it states
///   them, else the whole list) passes every filter, leaving out each
///   holder the head names, whether or not the places hold it. With each
///   record as read here, a holder that soft filters alone refuse would
///   stay in the pass only where each of them steps aside, and none does
///   while such a worker exists. Holders are left out because each read
///   makes a worker's record anew, and a holder that passes by then is no
///   reason to pass its own head.
///
/// Out of line, off the path of a head one of whose holders passes every
/// filter at its first read. Here it reads its holders' records again, up
/// to the first the hard filters keep, then the other workers', up to the
/// first that passes every filter; none of the others where the hard
/// filters refuse every holder.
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

/// A followed pin that is the profile's own ([`lease_events::stages_hear`]),
/// handed through the lookup that names a request's holders
/// ([`overlap::decide`]) with `keyed`, its answer, in the whole decision's
/// place. The lookup returns that answer as handed: no stage is asked again
/// and no row is written for a decision's pass. Where the profile's stages
/// read who holds the prompt, the lookup does what it does behind any pick:
/// - states in the pick what the pin's worker holds of the request, from
///   the rows it names, and no share for a request decided inside a lent
///   placement map;
/// - hands the prompt to a tree or placement map its host lends, by the
///   entry and target its maker names, or to the record of sent prefixes
///   where its rows or whole column were read there. Under a tree index a
///   pin named its rows and decided by no tree is handed to neither, but
///   for a reader under an accounting time and a request hashed by token
///   blocks, whose rows the record names;
/// - may read its list's table again, as any decision that finds it
///   expired, and a tree's match marks the path it walked as used.
///
/// Where no binding of the phase reads affinity, the lookup is one test.
/// Out of line, off the path of a request with no pin and of a pin its rule
/// keeps from the profile.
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

/// A retry's decision, out of line and cold ([`decide`] says which retries
/// come here; a first attempt pays one test, a retry that does not come
/// here at most two more, and a cold call where every retry of the spec
/// turns). Decided ([`by_facts`]) by a copy of its facts whose tried
/// workers are its own plus every other worker of their engines, named by
/// the list's records in one operation ([`PoolRecords::tried_engines`]);
/// over a list with no engine of several workers they hand none back and
/// the copy names the request's own. The key's rows, the whole pass and a
/// binding's shadow so read one list, and the request's own list stays as
/// its host made it. The maker goes with the copy, so a retry is decided
/// inside a lent tree or placement map as a first attempt is. The
/// decision's instant is written back into `facts`, since the request's
/// lease is dated by it.
///
/// The workers stand in the calling thread's list ([`TRIED`]), so a retry
/// allocates nothing once it has grown.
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

/// The constraints a request that states a hard demand is decided under
/// ([`held_in`]). The places go in `meeting`, the calling thread's list,
/// taken where a row is judged ([`held_taking`]); the caller must put it
/// back ([`MEETING`]). Out of line, off the path of a request with no
/// demand.
///
/// The request stands alone, so its list is held to what a worker of its
/// `phase`'s role holds of the demands ([`Demands::held_by`]): a prefill
/// worker holds the input alone, with no decode beside it to hold the rest.
/// A host states both bounds whatever the phase.
///
/// [`Demands::held_by`]: crate::engine::demands::Demands::held_by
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

/// [`held_in`] for a single request: the calling thread's list
/// ([`MEETING`]) is taken into `meeting` only where the test of the list's
/// entry fails ([`PoolRecords::all_meet`]), so where every worker meets the
/// demands nothing is taken and [`decide`] has none to put back. Out of
/// line behind [`held`], so a request whose demand a worker fails runs the
/// test and the walk in one function.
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

/// The shed of a request whose demands leave its list nobody ([`held`]):
/// no endpoint, under the stage of the demand that took its last worker
/// ([`UnmetDemand::stage`]). The calling thread's list of places is put
/// back first ([`MEETING`]), as [`decide`] does after a decision.
///
/// Cold and out of line, off the path of a request a worker meets and out
/// of the pass that holds [`decide`]: the guarded pass of a host's own
/// entry ([`Loaded::decide_into`]) is inlined into its caller only while
/// the compiler counts it small, and this shed with the list's return
/// counted.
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
/// A list whose own entry meets the demands is not walked: the demand is
/// judged once for the list ([`PoolRecords::all_meet`]), and `kept` stays
/// as it was. The places are written into `kept`, the caller's list (a
/// pair's decode count has its own, [`super::pair`]). A caller that tests
/// the entry itself calls [`walked_in`] instead: a single request
/// ([`held_taking`]), and each side of a pair, by what that side's role is
/// held to.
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

/// The decision as its host takes it. Under a spec that takes a word on a
/// lease, a pick is issued a lease before the answer leaves: the next id,
/// booked on the pick's first target, dated at the decision's instant. The
/// stages that take the issue hear of it here, on the calling thread under
/// a catch of its own ([`super::InProcess::word_caught`]): a stage that
/// panics is held and counted, the stages after it do not hear it, and the
/// pick and lease are answered all the same, the guard telling the lease's
/// dispatch and end as any lease's. From the answer the lease is its
/// guard's; nothing of it is filed. A pick the binding's sessions rule
/// keeps from the profile is issued too, and no stage hears its issue
/// ([`lease_events::stages_hear`]).
///
/// No lease (no id taken, the guard owes the engine nothing):
/// - under a spec that takes no word;
/// - under a spec whose session table alone takes one, for a pick the
///   table has no word for ([`SessionVerdict::None`]: a request with no
///   key or under a binding that names no rule, and any other pick the
///   table is told nothing of), since the table passes such a dispatch by.
///
/// A stage or a count of sends that takes a word keeps every pick's lease.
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

/// The lease `decision`'s pick is issued, due a dispatch's time after
/// `now`, or `None` where it is issued none ([`issued`]). The stages that
/// take the issue hear of it here.
///
/// Not generic, so every pick no limit of tokens charged is issued by one
/// function compiled in this crate. A generic issue ([`leased_by`]) is
/// compiled into each host's own entry instead, where a build may lay it
/// out another way.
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
            own.word_caught(|| document.spec.engine().on_decision_issued(lease, decision));
        }
    }
    lease.map(|lease| Leased {
        lease,
        due: now + DISPATCH_TTL,
    })
}

/// [`issued`] for a decision over a request's bare facts
/// ([`Loaded::decide_bare_at`]), asked by the engine's own call for a
/// request alone; its answer goes only into a placement. It is written into
/// `whole`, the caller's room, once and with no later decode.
///
/// Under a spec that keeps no sample and where the counts of sends, with
/// the load limits of an admission a binding turns on, are all that take a
/// word of a lease ([`FirstAsk::owes_sends_unadmitted`]), the pick is
/// issued no lease: no id is taken and nothing of it is told. A count reads
/// of a single request's lease its dispatch alone (rank, instant and size),
/// and the placement states those itself at its send
/// ([`Placement::sent`](crate::tracking::Placement::sent)), from what the
/// placing call states (`place::owing`). Such a place's binding names no
/// sessions rule, so the pick is the profile's own and the session table
/// has no word for it, and no admission, so the request books nothing a
/// load limit would end; the load limits take its send by its worker.
/// `made`, the request as its call states it, then keeps the decision's
/// instant and the count the bare facts state, the two a lease would carry
/// ([`Dated`]), for the send.
///
/// Under any other spec it is issued as every whole decision is
/// ([`issued_into`]).
///
/// [`FirstAsk::owes_sends_unadmitted`]: super::first_ask::FirstAsk
/// [`Dated`]: super::made::Dated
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

/// A decision written into `whole` beside `later` with no lease, where the
/// placement it goes into owes its send:
/// - over a request's bare facts ([`issued_bare`]), beside the load limits
///   of an admission too;
/// - a limit's shed ahead of a charged pick, under any spec
///   (`place::charged_made`): a shed is issued no lease.
///
/// The decision of a single request the engine's own call made is issued
/// no lease the same way, written by its pass ([`issued_where_kept`]),
/// under a spec where a count of sends is all that takes a word of a lease
/// ([`InForce::owes_sends_alone`]). A made request states in its facts the
/// instant and size its placement states at its send, which its lease
/// would carry. The decision states what the worker holds, which a lease's
/// dispatch reads: the placement keeps that share for its send, and a count
/// that credits a send's remainder takes the send less it. No binding of
/// such a spec states a sessions rule, which would make the engine's
/// session table take a lease's words.
///
/// [`InForce::owes_sends_alone`]: super::document::InForce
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
