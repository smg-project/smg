//! One `Decide` frame decided by the engine's in-process front, and the lease of its pick.
//!
//! - [`decide`] and [`issue`]: a single request's frame, and its pick's lease.
//! - [`decide_alone`]: a frame that stands alone at a side's phase.
//! - [`decide_pair`] and [`issue_pair`]: a pair, at its prefill, for both sides.
//! - [`decide_encode`]: an encode request, issued as a pair's, with no lease for an encoder.
//! - [`decide_decode`] and [`issue_decode`]: a decode call behind a pair's held prefill, under
//!   the pair's own lease.
//!
//! Each frame but a decode call is asked with its gateway's word of the admission step
//! ([`DecisionCall::asker`]). A decision runs on the store's one engine, under the document of
//! the world it read ([`StoreSnapshot::front`]): the list's value it asks, the lease it files,
//! the stages told of that issue and its shadow's count are that document's, whatever document
//! the store applies meanwhile.
//!
//! A frame's hard demands (`DecideRequest.demands`) hold each list to the workers that meet its
//! role's part of them (an encode request: [`decide_encode`]). A frame may name its worker
//! (`DecideRequest.named_worker`): a controller counts it as a host's own process does
//! ([`InProcess::place`](crate::engine::in_process::InProcess::place)), by the same number test,
//! counting functions ([`named_worker`]) and hard-demand tests. Its own tests of a worker are at
//! [`decide_named`].
//!
//! An encode-phase frame that does not state `DecideRequest.encode`, and a decode frame that
//! names no lease under a plan that pairs its phase, have no decision here: their deciding
//! thread answers them `Busy` and reads no list for them.

use std::{
    cell::Cell,
    mem,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{atomic::Ordering, Arc},
    time::{Duration, Instant},
};

use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot, UNKNOWN_MODEL_ID};
use tracing::error;

use super::{
    decision_slots::{DecisionCall, Part},
    frame_request::{EntryRequest, FrameRequest},
    gateway_places::{Asking, GatewayPlaces, Held, Joins, Listed, Taken},
    lease_words::{issued_later, issuing},
    wire::{spent_keys, Checked, FrameLists, ItemsPlaced, Lists},
};
use crate::{
    document::{spec::AppliedSpec, KeySources},
    engine::{
        decision::{
            shed, Decision, DecodePlacing, Overlap, Pair, PairSide, Pick, ShedReason, Target,
            PREFILL_GONE, PROFILE_OVERRIDE, TARGET_WORKER,
        },
        decision_engine::{DecisionRefused, DecodeRefused},
        explain::shadow::Shadowed,
        framework::{
            admission::booked::Key, release, EncodeItems, EncodePlaced, Engine, NumberHolds,
        },
        in_process::{
            self,
            named_worker::{self, Reached, ReachedPair},
            Asker, Loaded, PoolMembers, WorkerLists,
        },
        lease_events,
        records::PoolRecords,
        view::{fingerprint, Identity, Phase, RequestFacts, Role, Session, WorkerId},
        EncodeLists, LentList, PairLists,
    },
    policies::consistent_hashing::LentRing,
    stages::lifecycle::Lifecycle,
    store::{
        memory::HeldPair,
        snapshot::{GatewayVetoes, StandingVeto},
        DecodeIssue, DecodeSide, LeaseRecord, LeaseRefused, LeaseState, MemoryStore, PickRecord,
        StoreSnapshot,
    },
    tracking::lease::{Lease, LeaseId, LeaseKind, Side},
    worker_host::{reach::ListReach, Members, Objects, OpenAdmission, RowLent},
};

/// A deciding thread's buffers, kept from frame to frame, among them: `lists`, a frame's lists in
/// the engine's form; `places`, what its gateway may take of a single request's list or of a pair's
/// prefills (`decode_places` and `encoder_places` the same of its decodes and encoders); `joins`,
/// the thread's joins of a gateway's vetoes to a list; `placed`, where the last encode decision put
/// its items.
#[derive(Debug, Default)]
pub(crate) struct FrameBuffers {
    lists: Lists,
    places: GatewayPlaces,
    decode_places: GatewayPlaces,
    encoder_places: GatewayPlaces,
    joins: Joins,
    /// Empty between frames: an item's key borrows its frame.
    keys: Vec<Identity<'static>>,
    placed: EncodePlaced,
}

impl FrameBuffers {
    /// The answer of `request`, an encode request: the frame's id and, where
    /// `decision` (the thread's one decision of `request`) is a pick, each
    /// item's encoder as the thread's last encode decision placed it
    /// ([`Checked::into_answer`]). The engine's encode entry writes that room
    /// at each decision; a frame decided as its pair empties it first
    /// ([`decide_named_pair`]).
    pub(crate) fn answered(
        &self,
        request: Box<Checked>,
        decision: &Decision,
    ) -> (Vec<u8>, Option<ItemsPlaced>) {
        request.into_answer(decision, &self.placed)
    }
}

/// What a pick's lease takes of its frame, beside the decision: the
/// session and the prompt's tokens as the frame's one reader makes them,
/// and what the binding's shadow said behind the live decision.
#[derive(Debug)]
pub(crate) struct Booked {
    session: Session,
    tokens: u32,
    said: Option<Shadowed>,
}

/// What a pair's two leases take of its frame, beside the decision: each
/// side's session and the prompt's tokens, as the frame's one reader makes
/// them. Each side of a pair keeps a session of its own. With them, what
/// each side's shadow said behind the live pair, the prefill's word then
/// the decode's. Last comes the word of the row of the pair's prefill
/// ([`row_word`]), for a pick whose decode is asked for later, and `0`
/// for any other answer: the lease keeps it for the pair's decode call.
#[derive(Debug)]
pub(crate) struct PairBooked {
    said: [Option<Shadowed>; 2],
    session: Session,
    decode_session: Session,
    tokens: u32,
    prefill_row: u64,
}

/// A pair's lease's word of its prefill's row where that row moved under the decision that filed
/// it: no row's word equals it, so the pair's decode call is refused.
const ROW_MOVED: u64 = u64::MAX;

/// The word of `prefill`'s row as `generation`'s prefill list lends it ([`Objects::row_lent`],
/// which takes `place`): filed by a pair's first decision, tested by its decode call. It is the
/// row's revision plus one, so no word is `0`, a lease's "none"; [`ROW_MOVED`] where another object
/// stands for the row; `None` where the list lends no worker under the id. A revision moves at each
/// write of its stated facts, at no status change: two decisions reading one word paired it alike.
fn row_word(
    objects: &Objects<Members>,
    generation: &Members,
    prefill: WorkerId,
    place: impl FnOnce(LentList<'_>) -> Option<u32>,
) -> Option<u64> {
    let lent = objects.lent(generation, Role::Prefill);
    match objects.row_lent(lent, prefill, place(lent)) {
        RowLent::Absent => None,
        RowLent::Moved => Some(ROW_MOVED),
        RowLent::At(revision) => Some(revision.saturating_add(1)),
    }
}

/// Whether a pair's decode call is refused for `prefill`'s row: the call's own `generation` lends
/// it under another word than the lease's `sent_under` ([`row_word`], which takes `place`), or
/// under [`ROW_MOVED`]. A lease that says no word is refused too: no row's word is `0`. A prefill
/// the list lends no more is not refused here: the engine answers it.
fn row_moved(
    objects: &Objects<Members>,
    generation: &Members,
    prefill: WorkerId,
    sent_under: u64,
    place: impl FnOnce(LentList<'_>) -> Option<u32>,
) -> bool {
    let moved = |word: u64| word != sent_under || word == ROW_MOVED;
    row_word(objects, generation, prefill, place).is_some_and(moved)
}

/// The front and the document `frame` is decided under: `world`'s own, or for a frame that names a
/// profile (`DecideRequest.named_profile`) what `world`'s engine holds for the name under the
/// binding taking the frame at `phase`; `None` where [`Loaded::naming`] declines ([`declined`]).
/// A pick under a named profile is filed and told by `world`'s own ([`issue`]): the two hold the
/// same stage objects, each profile at its own place, under one generation.
#[inline(always)]
fn deciding<'w>(
    world: &'w StoreSnapshot,
    objects: &Objects<Members>,
    frame: &Checked,
    phase: Phase,
    left: Duration,
    lists: &mut Lists,
) -> Option<(Loaded<'w, 'w>, &'w AppliedSpec)> {
    let front = world.front();
    if !frame.names_profile() {
        return Some((front, world.spec()));
    }
    named_front(front, objects, frame, phase, left, lists)
}

/// [`deciding`] for a frame that names a profile. Its request is made over no list, for
/// [`Loaded::naming`] alone. Each list of the frame's model is read under `world`'s document first,
/// so a list's cell keeps that document's value for the frames that name none, as a host's own
/// process does ([`InProcess::place_overriding`](crate::engine::InProcess::place_overriding)).
#[cold]
#[inline(never)]
fn named_front<'w>(
    front: Loaded<'w, 'w>,
    objects: &Objects<Members>,
    frame: &Checked,
    phase: Phase,
    left: Duration,
    lists: &mut Lists,
) -> Option<(Loaded<'w, 'w>, &'w AppliedSpec)> {
    let read = lists.of(frame);
    let maker = FrameRequest::new(frame, &read, left, WorkerLists::None);
    let named = front.naming(&maker, phase, frame.named_profile())?;
    if let Some(generation) = generation_of(objects, frame.model()) {
        for role in [Role::Single, Role::Prefill, Role::Decode, Role::Encode] {
            front.members_of(objects.lent(&generation, role));
        }
    }
    Some((named, named.deciding_spec()))
}

/// The decline of a frame that names a profile its binding cannot take: the
/// request takes the profile it names or none, as in a host's own process,
/// and its gateway reads the name it is declined under
/// ([`PROFILE_OVERRIDE`]).
#[cold]
fn declined(frame: &Checked, world: &StoreSnapshot) -> Decision {
    let (seed, generation) = (frame.seed(), world.spec().generation());
    shed(
        ShedReason::PolicyDeclined,
        PROFILE_OVERRIDE,
        seed,
        generation,
    )
}

/// The decision of a single request's frame in one load's world: its engine and its gateway's
/// vetoes, over the registry's list for the frame's model at this read, with the reports of `loads`
/// (the load monitor's newest snapshot when the frame was taken) where [`hands_reports`] says so.
/// `own` counts a frame with more block hashes than the document reads, and the workers the
/// gateway's wires took.
/// - A gateway that dials no worker of the list, and a model with no worker: decided over none.
/// - A gateway whose wires or subset hint of 0 take every worker it dials: shed under that stage,
///   and the engine is asked nothing.
/// - A profile with a stage that may refuse by a report of leases: decided behind an apply of what
///   waits at the files of leases, where the decider lent its place.
/// - A frame whose number holds ([`held_alone`]): decided as [`decide_named`] says.
///
/// # Errors
///
/// [`DecisionRefused::Faulted`] where the decision panicked: the engine
/// caught it and counted it.
pub(crate) fn decide(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    buffers: &mut FrameBuffers,
    loads: &Arc<LoadSnapshot>,
    own: &Part,
) -> Result<(Decision, Booked), DecisionRefused> {
    decide_at(
        Phase::Single,
        store,
        world,
        objects,
        taken,
        buffers,
        loads,
        own,
    )
}

/// The decision of a frame that stands alone at a side's phase. Such a
/// frame is a prefill frame, or a decode frame that names no lease, whose
/// plan pairs no side of its phase. It is decided as a single request's
/// frame is ([`decide`]), by the binding of its own phase, over the list
/// the registry holds for the model at that phase's role. The reach and
/// the asking gateway's vetoes are that role's.
///
/// A hard demand the frame states holds the list as that role is held to
/// it ([`Demands::held_by`](crate::engine::demands::Demands::held_by)): a
/// prefill worker holds the input alone.
///
/// # Errors
///
/// Those of [`decide`].
#[inline(never)]
pub(crate) fn decide_alone(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    buffers: &mut FrameBuffers,
    loads: &Arc<LoadSnapshot>,
    own: &Part,
) -> Result<(Decision, Booked), DecisionRefused> {
    let phase = taken.request.phase();
    decide_at(phase, store, world, objects, taken, buffers, loads, own)
}

/// [`decide`] at `phase`, the frame's own: the binding the phase resolves
/// to and the list of the phase's role.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "a decider's seven, and the phase its two callers state"
)]
fn decide_at(
    phase: Phase,
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    buffers: &mut FrameBuffers,
    loads: &Arc<LoadSnapshot>,
    own: &Part,
) -> Result<(Decision, Booked), DecisionRefused> {
    let DecisionCall {
        request: frame,
        gateway,
        now,
        left,
        place,
        ..
    } = *taken;
    let under = deciding(world, objects, frame, phase, left, &mut buffers.lists);
    let Some((front, spec)) = under else {
        let none = Booked {
            session: Session::NONE,
            tokens: 0,
            said: None,
        };
        return Ok((declined(frame, world), none));
    };
    let model = frame.model();
    // The depth is read once: the count of a list cut, the request made
    // and its entry in the replica's tree all read this one.
    let depth = frame.hashes_read(spec);
    if frame.hashes() > depth {
        own.hashes_cut.fetch_add(1, Ordering::Relaxed);
    }
    let by_reports = spec.engine().refuses_by_reports(model, phase);
    if let Some(place) = place.filter(|_| by_reports) {
        place.apply_waiting();
    }
    let role = phase.role();
    let FrameBuffers {
        lists,
        places,
        joins,
        ..
    } = buffers;
    let read = lists.of(frame);
    let over_none = || FrameRequest::new(frame, &read, left, WorkerLists::None);
    // Read once, behind the world and ahead of the lists the decision takes from: the order
    // [`taken_of_members`] holds. A named profile's read in [`named_front`] decides nothing.
    let leaving = objects.leaving().then_some((store, world));
    let generation = generation_of(objects, model);
    let (decision, said) = match generation.as_ref() {
        Some(generation) => {
            let lent = objects.lent(generation, role);
            // The list's value is asked under the world's document, the
            // one the decision below runs under.
            let members = front.members_of(lent);
            let records = members.records(spec, front.clock());
            let reach = objects.reach(generation, role);
            let vetoes = (world.gateway_vetoes(gateway), generation, now);
            let asking = Asking::of(gateway, frame);
            let list = (reach, records);
            let decided = match taken_of(places, joins, leaving, list, asking, vetoes) {
                Taken::Held(held) => {
                    let list = WorkerLists::Single(lent);
                    let maker = FrameRequest::new(frame, &read, left, list);
                    let maker = maker.held_to(held.places, held.stalled, held.held);
                    let ring = lent_ring(world, (frame, &read), objects, generation, spec, phase);
                    let maker = maker.lending(ring);
                    let maker = if hands_reports(spec) {
                        maker.reading(loads)
                    } else {
                        maker
                    };
                    // What the frame's gateway says of the admission step:
                    // a request an admission holds is answered by it.
                    let asker = taken.asker();
                    // A number holds the frame where its profile reads it;
                    // any other frame goes as one that states none.
                    let stated = frame.named_worker();
                    match stated.filter(|_| held_alone(spec, frame, &read, phase)) {
                        // The request names its frame's entry in the
                        // replica's tree of sent prefixes, which the
                        // engine asks where it is lent that tree.
                        None => {
                            let maker = maker.naming_entry(depth, spec.block_size());
                            // An estimate or a host's place: [`decide_apart`].
                            if spec.engine().decides_apart() {
                                let asked = (frame, &read, depth);
                                decide_apart(front, members, asked, maker, &asker, now)
                            } else {
                                front.decide_without_lease_asked(&maker, &asker, now)
                            }
                        }
                        // A frame that names its worker goes its own way
                        // to its end, out of line, and names no entry.
                        Some(number) => {
                            let named = Named {
                                number,
                                phase,
                                workers: &lent.workers[..],
                                records,
                                held,
                                read: &read,
                                asker,
                            };
                            // In its host's place too where an admission
                            // may put a placed request out.
                            let decided = if spec.engine().puts_out() {
                                decide_named_apart(front, spec, frame, maker, named, now)
                            } else {
                                decide_named(front, spec, frame, maker, named, now)
                            };
                            count_undialed(places, own);
                            return decided;
                        }
                    }
                }
                Taken::Emptied(stage) => {
                    let (seed, generation) = (frame.seed(), spec.generation());
                    Ok((shed(ShedReason::NoEndpoints, stage, seed, generation), None))
                }
                Taken::Unreached => front.decide_without_lease(&over_none(), now),
            };
            // Counted whatever the decision came to.
            count_undialed(places, own);
            decided?
        }
        None => front.decide_without_lease(&over_none(), now)?,
    };
    Ok(booked(decision, said, frame, &read, true))
}

thread_local! {
    /// The leading blocks a worker holds of the prompt, and the size of one, as this thread's last
    /// [`decide_estimated`] took them, until [`estimate_taken`]; `(0, 0)` where none did.
    static ESTIMATED: Cell<(u16, u32)> = const { Cell::new((0, 0)) };
}

/// The decision under a document a binding of which matches by estimated uncached tokens: the
/// estimate ([`Loaded::held_blocks_of_frame`]) is taken here, stated in the request and kept for
/// [`estimate_taken`]. A frame over no list, or whose number holds ([`held_alone`]), takes none.
/// The validator refuses a target source where the estimate could give a request to a binding that
/// reads the number while its whole prompt finds one that reads none, or no binding.
#[cold]
#[inline(never)]
fn decide_estimated(
    front: Loaded<'_, '_>,
    members: &PoolMembers,
    (frame, read, depth): (&Checked, &FrameLists<'_>, usize),
    maker: EntryRequest<'_>,
    asker: &Asker,
    now: Instant,
) -> Result<(Decision, Option<Shadowed>), DecisionRefused> {
    let mut facts = frame.facts(read, depth, 0);
    facts.now_micros = front.clock().micros(now);
    // A frame that states no size of a block reads the document's, as the
    // wire says of the field. The lookup counts by it what a worker's
    // other cache groups can serve again, so it is stated first.
    facts.block_size = facts.block_size_or(front.deciding_spec().block_size());
    let held = front.held_blocks_of_frame(members, &facts, asker);
    ESTIMATED.set((held, facts.block_size));
    front.decide_without_lease_asked(&maker.estimated(held), asker, now)
}

/// Takes what the calling thread's last decision under a document that
/// matches by the estimate took of its frame ([`decide_estimated`]), once:
/// the blocks held, and the size of one. No block waits behind the take.
///
/// A deciding thread that keeps a sample takes it twice: ahead of the
/// decision, so that nothing of an earlier frame waits, and behind it, for
/// the binding that the sample names. A decision that took no estimate
/// leaves no block, and its sample names the binding that the frame's
/// whole prompt finds.
pub(super) fn estimate_taken() -> (u16, u32) {
    ESTIMATED.replace((0, 0))
}

/// [`decide_at`]'s decision under a document that sets it apart ([`Engine::decides_apart`]): the
/// estimate first where a binding matches by it ([`decide_estimated`]), and in the request's host's
/// place where an admission may put a placed request out ([`in_process::consenting`]). A host's
/// own engine lists a request its host took a wait for; a controller hears of no wait, so it lists
/// every request such an admission passes, and the host decides where its controller names it.
#[cold]
#[inline(never)]
fn decide_apart(
    front: Loaded<'_, '_>,
    members: &PoolMembers,
    asked: (&Checked, &FrameLists<'_>, usize),
    maker: EntryRequest<'_>,
    asker: &Asker,
    now: Instant,
) -> Result<(Decision, Option<Shadowed>), DecisionRefused> {
    let engine = front.deciding_spec().engine();
    let decide = || {
        if engine.matches_by_estimate() {
            decide_estimated(front, members, asked, maker, asker, now)
        } else {
            front.decide_without_lease_asked(&maker, asker, now)
        }
    };
    if engine.puts_out() {
        in_process::consenting(decide, files_booked)
    } else {
        decide()
    }
}

/// [`decide_named`] under a document whose admission may put a placed
/// request out: the thread decides in the place of the request's host
/// ([`in_process::consenting`]), as for a frame that names no worker
/// ([`decide_apart`]).
#[cold]
#[inline(never)]
fn decide_named_apart(
    front: Loaded<'_, '_>,
    spec: &AppliedSpec,
    frame: &Checked,
    maker: FrameRequest<'_>,
    named: Named<'_>,
    now: Instant,
) -> Result<(Decision, Booked), DecisionRefused> {
    let decide = || decide_named(front, spec, frame, maker, named, now);
    in_process::consenting(decide, files_booked)
}

/// The seed of `decided` where the thread files a lease whose request booked its part: a pick that
/// names a first target under that word, the filing's own test ([`issue`]). A request an admission
/// offers to an arrival stands booked and was left under that seed, so the thread keeps one only
/// for a decision whose filing takes it ([`rebooked`]).
fn files_booked<T>(decided: &Result<(Decision, T), DecisionRefused>) -> Option<u64> {
    let booked = |pick: &Pick| pick.targets.booked() && pick.targets.first().is_some();
    let (decision, _) = decided.as_ref().ok()?;
    let files = decision.pick().is_some_and(booked);
    files.then(|| decision.trace().seed)
}

/// The replica's lay of its gateways' ring over `generation` ([`Objects::ring`]), so a value, or a
/// prompt, keeps the worker its gateway's ring gives it: lent to `frame`'s request at `phase` where
/// the deciding document's word for it is a value's own place, or under `HEADS` (never for encode
/// items, which state no head) its heads' places too; `None` under any other word. The word is the
/// request's own binding's, asked with `read` as its gateway asked it, not the model's first one's.
#[inline(never)]
fn ring_under<'a, const HEADS: bool>(
    objects: &Objects<Members>,
    generation: &'a Members,
    spec: &AppliedSpec,
    (frame, read): (&Checked, &FrameLists<'_>),
    phase: Phase,
) -> Option<&'a dyn LentRing> {
    let engine = spec.engine();
    let profiles = engine.ring_profiles_of(frame.model(), phase, || frame.facts(read, 0, 0));
    // The heads' word is asked only where the value's is not the answer.
    let by_heads = || HEADS && engine.head_rule_of(profiles).is_some();
    if !engine.key_place_of(profiles) && !by_heads() {
        return None;
    }
    let ring: &dyn LentRing = objects.ring(generation);
    Some(ring)
}

/// The ring the replica lends the request of `frame`: its own, where the
/// frame states a place on its gateway's ring ([`Checked::ring_places`])
/// and the document that decides reads it ([`ring_under`]): a routing
/// value's own place, or the heads' places. A frame whose request names
/// its profile is read by `world`'s own word first ([`named_ring`]).
#[inline(always)]
fn lent_ring<'a>(
    world: &StoreSnapshot,
    (frame, read): (&Checked, &FrameLists<'_>),
    objects: &Objects<Members>,
    generation: &'a Members,
    spec: &AppliedSpec,
    phase: Phase,
) -> Option<&'a dyn LentRing> {
    if frame.ring_places().is_empty() {
        return None;
    }
    let asked = (frame, read);
    if frame.names_profile() {
        return named_ring(world, objects, generation, spec, asked, phase);
    }
    ring_under::<true>(objects, generation, spec, asked, phase)
}

/// [`lent_ring`] for a frame whose request names its profile, decided under `spec`. Its gateway
/// cut the list by `world`'s word or by `spec`'s, and the frame does not say which. Where `world`'s
/// word for the request is a value's own place, the ring is lent only where `spec`'s is one too (a
/// prompt named to the prefix form is placed by the stage's own ring); else by `spec`'s word, heads
/// too. `world`'s word is asked by the frame's request, as [`ring_under`] asks `spec`'s.
#[cold]
#[inline(never)]
fn named_ring<'a>(
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    generation: &'a Members,
    spec: &AppliedSpec,
    asked: (&Checked, &FrameLists<'_>),
    phase: Phase,
) -> Option<&'a dyn LentRing> {
    let own = world.spec().engine();
    let (frame, read) = asked;
    let profiles = own.ring_profiles_of(frame.model(), phase, || frame.facts(read, 0, 0));
    if own.key_place_of(profiles) {
        return ring_under::<false>(objects, generation, spec, asked, phase);
    }
    ring_under::<true>(objects, generation, spec, asked, phase)
}

/// The generation of the workers `model` names, read as the worker crate's registry reads a
/// request's model: its wildcard [`UNKNOWN_MODEL_ID`] (a host's word for a request that names no
/// model, or whose body it does not read) names every worker; any other name is read as written,
/// an alias with it, and a name nobody serves reads as none (a decision over no list).
fn generation_of(objects: &Objects<Members>, model: &str) -> Option<Arc<Members>> {
    let registry = objects.registry();
    if model == UNKNOWN_MODEL_ID {
        return Some(registry.global_generation());
    }
    registry.model_generation(model)
}

/// Counts in `own` the workers the asking gateway's wires took at the last
/// ask of `places`.
#[inline(always)]
fn count_undialed(places: &GatewayPlaces, own: &Part) {
    let undialed = places.undialed();
    if undialed > 0 {
        own.undialed.fetch_add(undialed, Ordering::Relaxed);
    }
}

/// The store and the world of a decision that read a write of the holder
/// between a row's leave and its object's end ([`Objects::leaving`]).
type Leaving<'a> = (&'a MemoryStore, &'a StoreSnapshot);

/// What `asking` may take of one list (`reach`, `records`, of the generation `of`) under the
/// world's gateway `vetoes` at `now`, through the thread's join of them in `joins`
/// ([`GatewayPlaces::taken_under`]). Under `leaving` it takes the list's members alone
/// ([`taken_of_members`]), under the vetoes that stand among the list's ids.
#[inline(always)]
fn taken_of<'a>(
    places: &'a mut GatewayPlaces,
    joins: &mut Joins,
    leaving: Option<Leaving<'_>>,
    (reach, records): (&ListReach, &PoolRecords),
    asking: Asking,
    (vetoes, of, now): (GatewayVetoes<'_>, &Arc<Members>, Instant),
) -> Taken<'a> {
    // Each place a veto or a hold states is one of `records`, and it is
    // read in `reach`.
    debug_assert_eq!(reach.workers().len(), records.len(), "one list");
    let ids = records.by_id();
    match leaving {
        None => places.taken_under(joins, reach, asking, vetoes, Listed { of, ids }, now),
        Some(leaving) => {
            let vetoes = vetoes.standing_among(ids, now);
            taken_of_members(places, leaving, (reach, records), asking, vetoes)
        }
    }
}

/// [`GatewayPlaces::taken`] while a write of the holder stands between a row's leave and its
/// object's end ([`Objects::leaving`]): a worker of the list that is no member is held back, as by
/// a veto no rule lifts. A member is a worker the decision's world or the store's standing world
/// lists ([`MemoryStore::lists`]): one that joined behind the decision's world is taken.
///
/// # Invariants
///
/// - Under the world of such a write (a removal, a key's next life, a cut laid whole) or a later
///   one, no answer names a worker whose row it took out: each named worker comes off a taking.
/// - The order holds that: the holder counts the write, the store publishes, the object ends, the
///   count is let go; a decider loads its world, reads the count, then the lists it decides over.
/// - A decider under the published world that reads no count read behind the object's end: the
///   registry made the worker not ready there. One that reads a count holds the worker back here.
/// - A decision under an older world takes the worker under that world's vetoes; until the end,
///   the lists lend it as its object states it.
/// - No place is stated twice: a world's vetoes name its members alone (a veto needs a row, a leave
///   takes them out), so no veto states a place the hold does.
#[cold]
#[inline(never)]
fn taken_of_members<'a>(
    places: &'a mut GatewayPlaces,
    (store, world): Leaving<'_>,
    (reach, records): (&ListReach, &PoolRecords),
    asking: Asking,
    vetoes: impl Iterator<Item = StandingVeto>,
) -> Taken<'a> {
    let member = |id| world.lists(id) || store.lists(id);
    // The places of the workers that are no member. The ids go by place:
    // the places rise.
    let left = (0_u32..).zip(records.ids()).filter(|&(_, &id)| !member(id));
    let hold = left.map(|(place, _)| StandingVeto { place, held: true });
    places.taken(reach, asking, vetoes.chain(hold))
}

/// `decision` with what the lease of its pick takes of its request, read
/// off `frame` where the frame's lists `read` still stand. `keyed` is
/// whether the request was made with its frame's keys: one made with none
/// books under no session, and its lease counts for none.
#[inline(always)]
fn booked(
    decision: Decision,
    said: Option<Shadowed>,
    frame: &Checked,
    read: &FrameLists<'_>,
    keyed: bool,
) -> (Decision, Booked) {
    let (session, tokens) = match decision.pick() {
        Some(_) => {
            let facts = frame.facts(read, 0, 0);
            let session = if keyed {
                facts.session()
            } else {
                Session::NONE
            };
            (session, facts.prompt_tokens)
        }
        None => (Session::NONE, 0),
    };
    let booked = Booked {
        session,
        tokens,
        said,
    };
    (decision, booked)
}

/// A frame whose request names its worker, as its decision takes it
/// ([`decide_named`]).
struct Named<'a> {
    /// The number the frame states (`DecideRequest.named_worker`).
    number: u32,
    /// The phase at which to look up the frame's binding and count the
    /// workers its request can reach.
    phase: Phase,
    /// The workers of the one list the frame is decided over, in the
    /// list's order.
    workers: &'a [Arc<dyn Worker>],
    /// That list's records: a hard demand the frame states is judged by
    /// them.
    records: &'a PoolRecords,
    /// What the asking gateway may take of that list.
    held: Held<'a>,
    /// The frame's lists as its decider read them: a pick's lease is read
    /// off them.
    read: &'a FrameLists<'a>,
    /// What the frame's gateway says of the admission step
    /// ([`DecisionCall::asker`]).
    asker: Asker,
}

/// A frame whose number holds ([`held_alone`]) goes to the worker it reaches or to none; with no
/// worker it can be sent to, it goes unkeyed as one naming none, its lease counting no session. It
/// counts the places `named.held` lets the gateway take, under no standing veto, whose worker is
/// available and, as in a host's own process, meets the hard demands. No route rule is asked.
///
/// # Errors
///
/// Those of [`decide`].
#[cold]
#[inline(never)]
fn decide_named(
    front: Loaded<'_, '_>,
    spec: &AppliedSpec,
    frame: &Checked,
    maker: FrameRequest<'_>,
    named: Named<'_>,
    now: Instant,
) -> Result<(Decision, Booked), DecisionRefused> {
    let Named {
        number,
        phase,
        workers,
        records,
        held,
        read,
        asker,
    } = named;
    // The places the gateway may take whose worker meets the frame's hard
    // demands, where a demand leaves a worker out: the count reads those.
    let mut meeting = Vec::new();
    let demands = frame.demands().held_by(phase.role());
    let narrowed = !demands.is_none()
        && records
            .meeting(demands, held.places, &mut meeting)
            .is_some();
    let counted = if narrowed {
        Some(&meeting[..])
    } else {
        held.places
    };
    // Both run ascending, as the count walks the list: each is read in
    // step with it.
    let mut may = counted.map(|places| places.iter().copied().peekable());
    let mut stalls = held.stalled.iter().copied().peekable();
    let reached = named_worker::reached(workers, Some(number), |place, worker| {
        let taken = may
            .as_mut()
            .is_none_or(|may| may.next_if_eq(&place).is_some());
        let stalled = stalls.next_if_eq(&place).is_some();
        taken && !stalled && worker.is_available()
    });
    match reached {
        Reached::Place(place) => {
            let one = [place];
            let maker = maker.held_to(Some(&one), held.stalled, held.held);
            let (decision, said) = front.decide_without_lease_asked(&maker, &asker, now)?;
            let answer = named_worker::held_answer(decision);
            Ok(booked(answer, said, frame, read, true))
        }
        Reached::NoWorker => {
            let (seed, generation) = (frame.seed(), spec.generation());
            let stage = TARGET_WORKER;
            let answer = shed(ShedReason::NoEndpoints, stage, seed, generation);
            Ok(booked(answer, None, frame, read, true))
        }
        Reached::NoneToCount => {
            let unkeyed = maker.unkeyed();
            let (decision, said) = front.decide_without_lease_asked(&unkeyed, &asker, now)?;
            Ok(booked(decision, said, frame, read, false))
        }
    }
}

/// Whether a frame's request is given the load monitor's snapshot under `spec`: its document reads
/// load reports or a named signal (whose values those reports state), and no stage of it keeps
/// reports. Such a stage is told each report by its engine's own task, which a controller does not
/// run ([`RequestMaker::loads`](crate::engine::RequestMaker::loads)), so its document's decisions
/// read no report here. No built-in stage keeps reports; a host may register one.
fn hands_reports(spec: &AppliedSpec) -> bool {
    let needs = spec.needs();
    (needs.loads || needs.signal_cells) && !spec.engine().keeps_loads()
}

/// The decision of a pair's frame at its prefill, in one load's world as [`decide`] takes it, over
/// the registry's prefills and decodes for the frame's model, with their pair classes under the
/// document's pairing. Each side is the asking gateway's to take by its own reach, wires and vetoes
/// ([`GatewayPlaces::taken`]). The pair's admission is open: a controller keeps no gate of its own.
/// What waits at the files of leases is applied first ([`decide`]) where either side's profile may
/// refuse by a report of leases. A hard demand holds each side as its role is held to it, a side at
/// a time. A frame that names its worker goes to [`decide_named_pair`]. The answers come in order:
/// 1. a model with no worker, or a side with no worker at all: decided over none (one side alone
///    is no pair);
/// 2. else a side the gateway dials and can take nothing of: shed under that stage;
/// 3. else a side the gateway dials no worker of: decided over none.
///
/// # Errors
///
/// Those of [`decide`].
pub(crate) fn decide_pair(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    buffers: &mut FrameBuffers,
    loads: &Arc<LoadSnapshot>,
    own: &Part,
) -> Result<(Decision, PairBooked), DecisionRefused> {
    decide_sides(None, store, world, objects, taken, buffers, loads, own)
}

/// The decision of an encode request's frame as [`decide_pair`] takes it: the pair and each item's
/// encoder over the registry's three lists, by the entry a gateway's own engine runs under its
/// leasing one ([`Loaded::decide_encode_without_lease`]), placing the items for
/// [`FrameBuffers::answered`]. With items, that entry holds the encoders and the sides to their
/// parts of the hard demands ([`beside_pair`](crate::engine::Demands::beside_pair),
/// [`beside_encoders`](crate::engine::Demands::beside_encoders)). The answers come in a pair's
/// order, a request with a key taking its encoders' list, by their own reach, wires and vetoes, as
/// a third; only then is the engine asked. A model with no encoder is the engine's to answer, under
/// the encode side's name; a request with no key reads no encoder's reach. Each of the three
/// profiles may ask for the apply a pair's frame asks, and the sides' shadows go as a pair's. A
/// frame that names its worker goes to [`decide_named_pair`].
///
/// # Errors
///
/// Those of [`decide_pair`]. The engine's entry refuses no frame this
/// function hands it: a frame with items is read at the prefill phase.
#[inline(never)]
pub(crate) fn decide_encode(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    buffers: &mut FrameBuffers,
    loads: &Arc<LoadSnapshot>,
    own: &Part,
) -> Result<(Decision, PairBooked), DecisionRefused> {
    // The keys in the engine's form, on the thread's buffer for them.
    let keys = taken.request.item_keys(mem::take(&mut buffers.keys));
    let items = taken.request.items(&keys);
    let decided = decide_sides(
        Some(items),
        store,
        world,
        objects,
        taken,
        buffers,
        loads,
        own,
    );
    buffers.keys = spent_keys(keys);
    decided
}

/// [`decide_pair`], and with `items` [`decide_encode`]: one order of
/// answers for both. In line in both its callers, so a pair's decision
/// stays the code it was: with no items every test of them is gone.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "a decider's seven, and the items its two callers state"
)]
fn decide_sides(
    items: Option<EncodeItems<'_>>,
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    buffers: &mut FrameBuffers,
    loads: &Arc<LoadSnapshot>,
    own: &Part,
) -> Result<(Decision, PairBooked), DecisionRefused> {
    let DecisionCall {
        request: frame,
        gateway,
        now,
        left,
        place,
        ..
    } = *taken;
    // A pair's binding is found at its prefill, an encode request's too.
    let lists = &mut buffers.lists;
    let under = deciding(world, objects, frame, Phase::Prefill, left, lists);
    let Some((front, spec)) = under else {
        let none = PairBooked {
            said: [None; 2],
            session: Session::NONE,
            decode_session: Session::NONE,
            tokens: 0,
            prefill_row: 0,
        };
        return Ok((declined(frame, world), none));
    };
    let model = frame.model();
    if frame.hashes() > frame.hashes_read(spec) {
        own.hashes_cut.fetch_add(1, Ordering::Relaxed);
    }
    // The decode phase's word carries the pair's decode side, and the
    // encode phase's the encode side of an encode request's pair.
    let refuses = |phase| spec.engine().refuses_by_reports(model, phase);
    let by_reports = [Phase::Prefill, Phase::Decode].into_iter().any(refuses)
        || (items.is_some() && refuses(Phase::Encode));
    if let Some(place) = place.filter(|_| by_reports) {
        place.apply_waiting();
    }
    let FrameBuffers {
        lists,
        places,
        decode_places,
        encoder_places,
        joins,
        placed,
        ..
    } = buffers;
    // An encode request with a key takes its encoders' list as a third.
    let keyed = items.is_some_and(|items| !items.keys.is_empty());
    let read = lists.of(frame);
    let over_none = || FrameRequest::new(frame, &read, left, WorkerLists::None);
    // Read once, behind the world and ahead of the lists the decision takes from: the order
    // [`taken_of_members`] holds. A named profile's read in [`named_front`] decides nothing.
    let leaving = objects.leaving().then_some((store, world));
    let generation = generation_of(objects, model);
    // The room for what each side's shadow says behind a pair's first
    // decision: the frame's booking takes it to the pair's filing.
    let mut said = [None; 2];
    let (decision, _) = match generation.as_ref() {
        Some(generation) => {
            // One side as the decision reads it: the list its role lends,
            // its records, and who may dial its workers.
            let side = |role| {
                let lent = objects.lent(generation, role);
                let records = front.members_of(lent).records(spec, front.clock());
                (lent, records, objects.reach(generation, role))
            };
            let (prefill, prefill_records, prefill_reach) = side(Role::Prefill);
            let (decode, decode_records, decode_reach) = side(Role::Decode);
            if prefill_records.is_empty() || decode_records.is_empty() {
                front.decide_without_lease(&over_none(), now)?
            } else {
                let asking = Asking::of(gateway, frame);
                // The gateway's vetoes are one run whatever the role: each
                // side reads it against its own list.
                let vetoes = (world.gateway_vetoes(gateway), generation, now);
                let list = (prefill_reach, prefill_records);
                let prefills = taken_of(places, joins, leaving, list, asking, vetoes);
                let list = (decode_reach, decode_records);
                let decodes = taken_of(decode_places, joins, leaving, list, asking, vetoes);
                // The encoders as a request with a key reads them. Any
                // other request reads none: every place, and no veto.
                let encoders = if keyed {
                    let (_, records, reach) = side(Role::Encode);
                    let list = (reach, records);
                    taken_of(encoder_places, joins, leaving, list, asking, vetoes)
                } else {
                    Taken::Held(Held {
                        places: None,
                        stalled: &[],
                        held: &[],
                    })
                };
                // Under an admission that may put a placed request out, the thread decides in the
                // pair's host's place ([`decide_apart`]); the pair it passed waits for its one
                // lease's filing ([`rebooked`]), and a decision that places nothing leaves none.
                let consent = spec.engine().puts_out().then(in_process::Consenting::begun);
                let decided = match (prefills, decodes, encoders) {
                    (Taken::Held(prefills), Taken::Held(decodes), Taken::Held(encoders)) => {
                        let pair = PairLists {
                            prefill,
                            decode,
                            classes: objects.pair_classes(generation, spec.pairing()),
                            admission: &OpenAdmission,
                            prefill_places: prefills.places,
                            decode_places: decodes.places,
                            prefill_stalled: prefills.stalled,
                            prefill_held: prefills.held,
                            decode_stalled: decodes.stalled,
                            decode_held: decodes.held,
                        };
                        // What an encode request's decision takes beside
                        // its pair.
                        let three = items.map(|items| {
                            let columns = objects.encode_columns(generation);
                            let lists = EncodeLists {
                                pair,
                                encoders: objects.lent(generation, Role::Encode),
                                encoders_places: encoders.places,
                                encoders_stalled: encoders.stalled,
                                encoders_held: encoders.held,
                                facts: columns.facts(),
                                prefill_classes: columns.prefill_classes(),
                            };
                            Three {
                                lists,
                                items,
                                placed,
                            }
                        });
                        let lists = match &three {
                            Some(three) => WorkerLists::Encode(three.lists),
                            None => WorkerLists::Pair(pair),
                        };
                        let maker = FrameRequest::new(frame, &read, left, lists);
                        // One place is both sides': the document's word
                        // is asked for the pair at its prefill.
                        let ring = lent_ring(
                            world,
                            (frame, &read),
                            objects,
                            generation,
                            spec,
                            Phase::Prefill,
                        );
                        let maker = maker.lending(ring);
                        let maker = if hands_reports(spec) {
                            maker.reading(loads)
                        } else {
                            maker
                        };
                        // A key's text is placed on the replica's ring where the encode
                        // profile's word is a value's own place: its frame carries the text,
                        // and the engine asks the ring for it.
                        let three = three.map(|three| {
                            let of = (frame, &read);
                            let ring = keyed
                                .then(|| {
                                    let at = Phase::Encode;
                                    ring_under::<false>(objects, generation, spec, of, at)
                                })
                                .flatten();
                            Three {
                                items: EncodeItems {
                                    ring,
                                    ..three.items
                                },
                                ..three
                            }
                        });
                        // What the frame's gateway says of the admission
                        // step: a pair an admission holds is answered by
                        // it, and so is an encode request.
                        let asker = taken.asker();
                        match (three, frame.named_worker()) {
                            (None, None) => {
                                let room = Some(&mut said);
                                front.decide_without_lease_beside(&maker, Some(&asker), now, room)
                            }
                            (Some(three), None) => {
                                let (items, placed) = (three.items, three.placed);
                                let (asker, room) = (Some(&asker), Some(&mut said));
                                front
                                    .decide_encode_without_lease(
                                        &maker, items, placed, asker, now, room,
                                    )
                                    .map(|decision| (decision, None))
                            }
                            // A frame that names its worker goes its own
                            // way to its answer, out of line.
                            (three, Some(number)) => decide_named_pair(
                                front,
                                spec,
                                maker,
                                (pair, [prefill_records, decode_records], three),
                                (frame, &read, number, asker),
                                now,
                                &mut said,
                            ),
                        }
                    }
                    (Taken::Emptied(stage), ..)
                    | (_, Taken::Emptied(stage), _)
                    | (.., Taken::Emptied(stage)) => {
                        let (seed, generation) = (frame.seed(), spec.generation());
                        Ok((shed(ShedReason::NoEndpoints, stage, seed, generation), None))
                    }
                    (Taken::Unreached, ..) | (_, Taken::Unreached, _) | (.., Taken::Unreached) => {
                        front.decide_without_lease(&over_none(), now)
                    }
                };
                if let Some(consent) = consent {
                    consent.decided(files_booked(&decided));
                }
                // Counted whatever the decision came to.
                let encoders_undialed = if keyed { encoder_places.undialed() } else { 0 };
                let undialed = places.undialed() + decode_places.undialed() + encoders_undialed;
                if undialed > 0 {
                    own.undialed.fetch_add(undialed, Ordering::Relaxed);
                }
                decided?
            }
        }
        None => front.decide_without_lease(&over_none(), now)?,
    };
    // What the leases of a pick take of its request, read where the frame's lists still stand:
    // the decode side's session is the request's under the decode phase. What the sides' shadows
    // said goes with a pick and with a shed alike.
    let booked = match decision.pick() {
        Some(pick) => {
            let facts = frame.facts(&read, 0, 0);
            let decode = RequestFacts {
                phase: Phase::Decode,
                ..facts
            };
            // A pair whose decode is asked later keeps its prefill's row word for the decode
            // call, read at the place the pick names (every target names the one prefill). A row
            // not read so had moved under the decision: filed as [`ROW_MOVED`], never as `0`.
            let prefill = pick.targets.first().filter(|_| frame.decode_later());
            let prefill_row = prefill.map_or(0, |target| {
                let (lent, at) = (generation.as_deref(), Some(target.position));
                let word = lent.and_then(|lent| row_word(objects, lent, target.id, |_| at));
                word.unwrap_or(ROW_MOVED)
            });
            PairBooked {
                said,
                session: facts.session(),
                decode_session: decode.session(),
                tokens: facts.prompt_tokens,
                prefill_row,
            }
        }
        None => PairBooked {
            said,
            session: Session::NONE,
            decode_session: Session::NONE,
            tokens: 0,
            prefill_row: 0,
        },
    };
    Ok((decision, booked))
}

/// The decision of a pair's frame that names its worker, over `pair` and each side's `records`: one
/// number serves the sides that read it ([`sides_named`]), counted with a controller's own tests
/// ([`decide_named`]) by [`named_worker::reached_pair`], or on the decode's side alone by
/// [`named_worker::opened`] and the engine ([`FrameRequest::naming_decode`]).
///
/// # Invariants
///
/// - A worker that fails a hard demand by its side's role is counted on neither side; an encode
///   request's items with a key leave the media's parts to their encoders.
/// - With the number unread, or no prefill counted or opening the pair, it goes as naming none
///   with its keys, unlike [`decide_named`]: on the plain ring a key keeps no prefill over a veto.
/// - Read on the prefill's side, a number that reaches no worker on a side sheds the pair under
///   `target-worker` ahead of admission; the side stays here (the answer has no field for it).
/// - Where a side reads the number, an encode frame the encode pass is not laid for goes as its
///   pair, by the pair's entry with no three-list decline; for others the number names no encoder.
/// - A host's own process with no route rule answers each case the same, but books a named decode
///   at once: here a `decode_later` frame's decode is filed chosen ([`issue_pair`]).
///
/// # Errors
///
/// Those of [`decide_pair`].
#[cold]
#[inline(never)]
fn decide_named_pair(
    front: Loaded<'_, '_>,
    spec: &AppliedSpec,
    maker: FrameRequest<'_>,
    (pair, records, three): (PairLists<'_>, [&PoolRecords; 2], Option<Three<'_, '_>>),
    (frame, read, number, asker): (&Checked, &FrameLists<'_>, u32, Asker),
    now: Instant,
    room: &mut [Option<Shadowed>; 2],
) -> Result<(Decision, Option<Shadowed>), DecisionRefused> {
    let model = frame.model();
    // The binding first: a pair that reads the number on neither side
    // leaves here, ahead of the count's reads of the records.
    let find = || found_by(spec, frame, read, Phase::Prefill);
    let (sides, taken) = sides_named(spec, frame, find);
    if sides == [false; 2] {
        return decided(front, &maker, three, &asker, now, room);
    }
    // An encode request's frame the encode pass is not laid for is its pair's alone from here, so
    // every road below asks it of its admission as a pair. A pair's decision writes no items: the
    // room the answer reads is emptied, so it names no encoder of an earlier frame.
    let (three, maker) = match three {
        Some(three) if three.items.lays_a_pass(frame.media().holds_pixels()) => {
            (Some(three), maker)
        }
        Some(three) => {
            three.placed.clear();
            (None, maker.over(WorkerLists::Pair(pair)))
        }
        None => (None, maker),
    };
    // The shed of a frame whose number reaches no worker on `side`.
    let missed = |side| {
        let (seed, generation) = (frame.seed(), spec.generation());
        shed(ShedReason::NoEndpoints, TARGET_WORKER, seed, generation).of_side(side)
    };
    // The places of each side the gateway may take whose worker meets the frame's hard demands,
    // where a demand leaves a worker out: the count reads those. Items with a key leave the
    // media's parts to their encoders.
    let mut meeting = [Vec::new(), Vec::new()];
    let mut stated = [pair.prefill_places, pair.decode_places];
    let demands = match &three {
        Some(three) if !three.items.keys.is_empty() => frame.demands().beside_encoders(),
        _ => frame.demands(),
    };
    if !demands.is_none() {
        let [prefills, decodes] = &mut meeting;
        let [prefill_records, decode_records] = records;
        let judged = [
            (prefill_records, Role::Prefill, stated[0], prefills),
            (decode_records, Role::Decode, stated[1], decodes),
        ];
        let narrowed = judged.map(|(records, role, among, kept)| {
            // A side held to no part of the demand keeps every place: its
            // records are not read.
            let demands = demands.held_by(role);
            if demands.is_none() {
                return false;
            }
            records.meeting(demands, among, kept).is_some()
        });
        for (side, narrowed) in narrowed.into_iter().enumerate() {
            if narrowed {
                stated[side] = Some(&meeting[side]);
            }
        }
    }
    let counted = [
        (stated[0], pair.prefill_stalled),
        (stated[1], pair.decode_stalled),
    ];
    let reached = match sides {
        // Each word of the binding is asked of the one the number was read
        // under: the model's one, or the one the frame's own facts found.
        [true, decode_named] => {
            let steers = || match taken {
                None => spec.engine().steers_all_vetoed(model),
                Some(at) => spec.engine().steers_all_vetoed_at(at),
            };
            let named = (Some(number), decode_named);
            named_worker::reached_pair(&pair, counted, named, None, steers)
        }
        // The decode's side alone (neither side left above): the decision, a pair's or an encode
        // request's, is lent the decodes the count reads and is stated the number.
        [false, _] => {
            let lifts = || match taken {
                None => spec.engine().lifts_prefills(model),
                Some(at) => spec.engine().lifts_prefills_at(at),
            };
            let Some(decodes) = named_worker::opened(&pair, counted, None, lifts) else {
                return decided(front, &maker, three, &asker, now, room);
            };
            let lent = PairLists {
                decode_places: Some(&decodes),
                ..pair
            };
            let lists = match &three {
                Some(three) => WorkerLists::Encode(EncodeLists {
                    pair: lent,
                    ..three.lists
                }),
                None => WorkerLists::Pair(lent),
            };
            let maker = maker.over(lists).naming_decode();
            // A pair's answer stands as it is. An encode request's does
            // too, but its pass's refusal of the lent decodes, which is
            // the target's miss.
            let answer: fn(Decision) -> Decision = match three {
                Some(_) => named_worker::decode_alone_answer,
                None => |decision| decision,
            };
            let (decision, said) = decided(front, &maker, three, &asker, now, room)?;
            return Ok((answer(decision), said));
        }
    };
    match reached {
        ReachedPair::Places(prefill, decode) => {
            let (prefill, decode) = ([prefill], decode.map(|decode| [decode]));
            let held_to = PairLists {
                prefill_places: Some(&prefill),
                decode_places: decode
                    .as_ref()
                    .map_or(pair.decode_places, |decode| Some(decode)),
                ..pair
            };
            let lists = match &three {
                Some(three) => WorkerLists::Encode(EncodeLists {
                    pair: held_to,
                    ..three.lists
                }),
                None => WorkerLists::Pair(held_to),
            };
            // What an encode request's decision answers for its encoders
            // is no miss of the worker its request names.
            let held_answer = match three {
                Some(_) => named_worker::held_encode_answer,
                None => named_worker::held_answer,
            };
            let maker = maker.over(lists);
            let (decision, said) = decided(front, &maker, three, &asker, now, room)?;
            Ok((held_answer(decision), said))
        }
        ReachedPair::NoWorker(side) => Ok((missed(side), None)),
        ReachedPair::NoneToCount => decided(front, &maker, three, &asker, now, room),
    }
}

/// What the decision of an encode request's frame takes beside its pair:
/// its three lists, its items, and where the decision puts them.
struct Three<'a, 'p> {
    lists: EncodeLists<'a>,
    items: EncodeItems<'a>,
    placed: &'p mut EncodePlaced,
}

/// The one decision, with no lease, of a frame that names its worker, over `maker`'s lists: a
/// pair's, or with `three` an encode request's by the entry for three lists. It states `asker` and
/// is lent `room` for its sides' shadows, as for a frame that names none. `NAMES` is the maker's
/// word of the decode's number ([`FrameRequest::naming_decode`]).
fn decided<const NAMES: bool>(
    front: Loaded<'_, '_>,
    maker: &FrameRequest<'_, false, NAMES>,
    three: Option<Three<'_, '_>>,
    asker: &Asker,
    now: Instant,
    room: &mut [Option<Shadowed>; 2],
) -> Result<(Decision, Option<Shadowed>), DecisionRefused> {
    match three {
        Some(Three { items, placed, .. }) => front
            .decide_encode_without_lease(maker, items, placed, Some(asker), now, Some(room))
            .map(|decision| (decision, None)),
        None => front.decide_without_lease_beside(maker, Some(asker), now, Some(room)),
    }
}

/// Which sides of `frame`'s pair read its number under `spec`, the prefill's then the decode's:
/// those whose profile is the plain hash ring (`Engine::names_worker_on`); neither where the spec
/// names no target source or no binding takes the frame (its host may have read the number under
/// another spec). Beside them, the binding's place where the frame's own facts found it by `find`
/// ([`taker_sources`]).
#[cold]
fn sides_named(
    spec: &AppliedSpec,
    frame: &Checked,
    find: impl FnOnce() -> Option<u32>,
) -> ([bool; 2], Option<u32>) {
    let (sources, taken) = taker_sources(spec, frame, Phase::Prefill, find);
    if !sources.is_some_and(KeySources::names_target) {
        return ([false; 2], taken);
    }
    let sides = match taken {
        None => spec.engine().names_worker_on(frame.model()),
        Some(at) => spec.engine().names_worker_at(at),
    };
    (sides, taken)
}

/// [`sides_named`] for a frame of one list: whether its number holds under `spec` (a target
/// source, a binding that takes it by [`taker_sources`], and a plain hash ring reading it at
/// `phase`). Where only a canary's profile reads it, the canary is asked of the frame's facts; no
/// served spec gets there, as the check refuses a canary that reads a ring by its own place. A
/// frame not held goes as one with no number: it names its entry and takes its estimate.
#[cold]
#[inline(never)]
fn held_alone(spec: &AppliedSpec, frame: &Checked, read: &FrameLists<'_>, phase: Phase) -> bool {
    let (sources, taken) = taker_sources(spec, frame, phase, || found_by(spec, frame, read, phase));
    if !sources.is_some_and(KeySources::names_target) {
        return false;
    }
    let bindings = spec.engine();
    let at = taken.or_else(|| bindings.binding_position(frame.model(), phase));
    at.is_some_and(|at| match bindings.names_worker_alone_at(at, phase) {
        NumberHolds::No => false,
        NumberHolds::Every => true,
        NumberHolds::Taken(canary) => canary.takes(&frame.facts(read, 0, 0)),
    })
}

/// The key sources of the binding that takes `frame`'s request at `phase` under `spec`, found as
/// its host found them
/// ([`InProcess::place_asked`](crate::engine::in_process::InProcess::place_asked)): by the model
/// first, reading no list; else, where a binding matches by a fact of the request and the spec
/// names a target source, by `find` over the whole prompt ([`found_by`]), with the place it found.
fn taker_sources<'s>(
    spec: &'s AppliedSpec,
    frame: &Checked,
    phase: Phase,
    find: impl FnOnce() -> Option<u32>,
) -> (Option<&'s KeySources>, Option<u32>) {
    let bindings = spec.engine();
    match bindings.binding_position(frame.model(), phase) {
        Some(at) => (spec.key_sources_at(at), None),
        None if bindings.matches_requests() && spec.names_target() => {
            let at = find();
            (at.and_then(|at| spec.key_sources_at(at)), at)
        }
        None => (None, None),
    }
}

/// The place of the binding that the facts `frame` states find at `phase`
/// under `spec`, over the frame's lists `read`: the find of
/// [`taker_sources`].
fn found_by(
    spec: &AppliedSpec,
    frame: &Checked,
    read: &FrameLists<'_>,
    phase: Phase,
) -> Option<u32> {
    let facts = frame.facts(read, 0, 0);
    spec.engine().binding_position_of(&facts, phase)
}

/// Whether the decode call `taken` asks again a decode its request names: its frame names its
/// worker, and the decode side of the binding that takes the call's own request reads that number
/// under the spec that decides the call ([`sides_named`], [`deciding`]), whatever spec decided the
/// pair's first frame and whatever it counted: the lease keeps neither. Such a call is refused as
/// one whose decode never stood chosen, and its gateway sends the decode the first decision named:
/// decided again, it would be picked by the routing value, off the named worker. A host's own
/// process refuses the same call (`Placement::decode_again`) and, under a spec that matches by a
/// fact of the request, sends no later decode for a pair that names its decode (`place_asked`).
/// A name the binding cannot take names no decode: the call is declined where it is decided. The
/// frame's lists are read onto `buffers` for the find by its facts alone.
#[inline]
pub(crate) fn names_decode(
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    buffers: &mut FrameBuffers,
) -> bool {
    let frame = taken.request;
    if frame.named_worker().is_none() {
        return false;
    }
    let lists = &mut buffers.lists;
    let under = deciding(world, objects, frame, Phase::Prefill, taken.left, lists);
    let Some((_, spec)) = under else {
        return false;
    };
    let find = || found_by(spec, frame, &lists.of(frame), Phase::Prefill);
    sides_named(spec, frame, find).0[1]
}

/// The record of the lease a pick asks on `side`: a credit on its first target, dated on the
/// engine's clock at the decision's first read, with its dispatch span; the store mints its id.
/// It keeps the pick's word of its first target ([`Pick::overlap`]) where the document's count of
/// sends credits a send's remainder, as under a host that holds its decisions. Else it keeps
/// none: the dispatch is lent the whole pick, also behind a later document that credits.
#[inline(always)]
fn record_of(
    front: Loaded<'_, '_>,
    taken: &DecisionCall<'_, Checked>,
    term: u64,
    (pick, first): (&Pick, &Target),
    side: Side,
    (session, tokens): (Session, u32),
) -> LeaseRecord {
    let lease = Lease {
        id: LeaseId::default(),
        kind: LeaseKind::Credit,
        side,
        target_index: 0,
        booked: first.id,
        generation: pick.trace.generation,
        session,
        session_verdict: pick.session_verdict,
        // The engine's own clock: its decisions and its stages read it.
        issued_micros: front.clock().micros(taken.now),
        tokens,
        // A frame states a count and no text's length.
        chars: 0,
        bytes: 0,
    };
    let stated = if front.credits_a_remainder() {
        pick.overlap()
    } else {
        Overlap::NONE
    };
    LeaseRecord {
        lease,
        gateway: taken.gateway,
        request: fingerprint(taken.request.id()),
        target: first.id,
        picked: PickRecord::of(&pick.targets).stating(stated),
        decode: None,
        // An issue states the word of a pick its sessions rule keeps from
        // the profile: a single's, and each side's of a pair.
        untold: false,
        term,
        issued_at: taken.now,
        dispatch_deadline: taken.due(),
        state: LeaseState::ISSUED,
    }
}

/// Files the lease of `decision`'s pick ahead of the read that lets its answer leave: a credit on
/// the pick's first target, minted and filed by the store under `term`, the fence's at the
/// decision's first read. The lease books its target's count of the leases on file, and the
/// document's stages are told of it under the store's hold of the file's turn. `None` for a shed.
///
/// # Invariants
///
/// - A keyed pick's lease counts for its key ([`MemoryStore::issue_keyed`]) on the target's worker
///   object, as a gateway's load guard counts each request that carries a key.
/// - The binding's shadow is counted behind a filing that stands and behind a shed; a filing the
///   store refuses counts none.
/// - A pick the sessions rule keeps from the profile is filed under that word
///   ([`LeaseRecord::untold`]): no stage hears its issue, and the store reads it at the dispatch.
/// - An admission's booking, and under a limit of tokens the word of the charge (every pick asks
///   for one), stand under the lease's number from the filing on ([`refiled`]).
/// - A pick the decision's world lists is filed with no further test, whatever a leave wrote since;
///   one it does not list takes [`filed_side`].
///
/// # Errors
///
/// The store's refusal: it stands under another term, or mints no id
/// under this one. [`LeaseRefused::NoMember`] for a pick that is no
/// member of the store ([`filed_side`]), where the store stands under
/// the record's term ([`no_member`]): nothing is filed for it.
pub(crate) fn issue(
    store: &MemoryStore,
    world: &StoreSnapshot,
    taken: &DecisionCall<'_, Checked>,
    term: u64,
    decision: &Decision,
    booked: Booked,
) -> Result<Option<Lease>, LeaseRefused> {
    let front = world.front();
    let Booked {
        session,
        tokens,
        said,
    } = booked;
    let pick = decision.pick();
    let Some((pick, first)) = pick.and_then(|pick| Some((pick, pick.targets.first()?))) else {
        front.count_shadow(said);
        return Ok(None);
    };
    let stages = world.spec().engine();
    let sized = (session, tokens);
    let hears = lease_events::stages_hear(decision, Side::Single);
    let record = LeaseRecord {
        untold: !hears,
        ..record_of(front, taken, term, (pick, first), Side::Single, sized)
    };
    // No word of a pick says that a limit charged its request, so under a document that states one
    // every pick asks ([`refiled`]), read where the store tells the lease and at a refusal. A pick
    // that booked nothing keeps no byte for it.
    let booked = pick.targets.booked();
    let keeps = || booked || stages.admitted().is_some_and(|on| on.trues_up());
    let told = |lease: &Lease| {
        if keeps() {
            // Ahead of every stage: one whose call unwinds below leaves
            // the booking and the word where the lease's words end them.
            refiled(stages, booked, pick.trace.seed, Some(lease));
        }
        if hears {
            stages.on_decision_issued(lease, decision);
        }
    };
    // A pick the decision's world does not list takes [`filed_side`].
    let listed = if world.lists(first.id) {
        Ok(())
    } else {
        filed_side(store, first.id, record.term)
    };
    let filed = listed.and_then(|()| {
        if session.is_none() {
            store.issue_decided(record, told)
        } else {
            store.issue_keyed(record, told)
        }
    });
    if filed.is_err() && keeps() {
        refiled(stages, booked, pick.trace.seed, None);
    }
    let lease = filed?;
    front.count_shadow(said);
    Ok(Some(lease))
}

/// At the filing of a pick that keeps something for it, a pair's at its first side told: the
/// booking where `booked` ([`rebooked`]), and under a rate limit of tokens the word of the charge
/// ([`in_process::take_unfiled`]), kept under `filed`'s number (`Admitted::charged`), or ended with
/// no lease, the request keeping its charge. The file tells the lease here, ahead of its stages: a
/// stage's call that unwinds the filing leaves both under a lease whose release ends them.
#[cold]
#[inline(never)]
fn refiled(stages: &Engine, booked: bool, seed: u64, filed: Option<&Lease>) {
    if booked {
        rebooked(stages, seed, filed);
    }
    let Some(admitted) = stages.admitted().filter(|on| on.trues_up()) else {
        return;
    };
    let word = in_process::take_unfiled();
    if let Some(lease) = filed {
        admitted.charged(Key::Lease(lease.id.0), word);
    }
}

/// What a deciding thread says of a frame whose handling faulted: the
/// word of a charge that the frame's decision left with the thread ends
/// here, untrued ([`in_process::take_unfiled`]). The frame's filing may
/// not have run, and no filing of a later frame may find the word. Its
/// request keeps its charge, as a pick that is filed no lease does
/// ([`refiled`]).
///
/// The request that the frame's decision left with the thread for an
/// arrival that may put it out ends here too
/// ([`in_process::take_offered`]): it is listed under no lease.
#[cold]
pub(crate) fn faulted() {
    in_process::take_unfiled();
    drop(in_process::take_offered());
}

/// At the filing of a pick whose request booked its part on an admission's load limits
/// ([`refiled`]): the booking moves from the request's seed to `filed`'s number, where the file's
/// words of the lease end it ([`lease_words`](super::lease_words)); with no lease it ends, on both
/// of a pair's pools. Under an admission that may put a placed request out, the request it passed
/// ([`in_process::take_offered`]) is kept under that number too, and the send's word lists it.
#[cold]
#[inline(never)]
fn rebooked(stages: &Engine, seed: u64, filed: Option<&Lease>) {
    let Some(admitted) = stages.admitted() else {
        return;
    };
    match filed {
        Some(lease) => admitted.rekey(seed, lease.id.0),
        None => {
            let both = lease_events::FIRST_POOL | lease_events::DECODE_POOL;
            admitted.unbook(Key::Seed(seed), both);
        }
    }
    if stages.puts_out() {
        let offered = in_process::take_offered();
        if let Some((lease, offered)) = filed.zip(offered) {
            admitted.keep_out(lease.id.0, offered);
        }
    }
}

/// The test of `target`, a pick's side the decision's world does not list, by the store's standing
/// world ([`MemoryStore::lists`]): a member that joined since books its count as any other. A
/// target neither lists is no member (inside a removal, behind the store's write and ahead of the
/// object's end, met under an older world or a table written around the holder): it is refused
/// ([`no_member`]) and nothing is filed. A decode filed chosen books nothing and is not tested.
#[cold]
#[inline(never)]
fn filed_side(store: &MemoryStore, target: WorkerId, term: u64) -> Result<(), LeaseRefused> {
    if store.lists(target) {
        Ok(())
    } else {
        Err(no_member(store, term))
    }
}

/// The refusal of a side issued on no member ([`filed_side`]): a store under another term than
/// `term` refuses it by that, as it refuses a member's, read as an issue of this decider reads it
/// ([`MemoryStore::acting_term`]); under its own term, [`LeaseRefused::NoMember`]. No id is minted
/// for the pick, so a term whose ids are spent is not told of it.
fn no_member(store: &MemoryStore, term: u64) -> LeaseRefused {
    let stands = store.acting_term();
    if term > stands {
        LeaseRefused::TermAhead {
            lease: term,
            store: stands,
        }
    } else if term < stands {
        LeaseRefused::Unminted {
            lease: term,
            store: stands,
        }
    } else {
        LeaseRefused::NoMember
    }
}

/// Files the two leases of a pair's pick as [`issue`] files a single's: a lease a side under the
/// one id the store mints, in one record and one write. The decode side stands on the first
/// target's decode, under the request's session of the decode phase. Each side that is issued
/// books its worker's count, and the stages are told once a side that is issued, the prefill's
/// first. `Ok` is the prefill side's lease, then the decode side's where it was issued; `None` for
/// a shed.
///
/// # Invariants
///
/// - A side the sessions rule keeps from the profile is filed under that word (the record's, or
///   [`DecodeSide::untold`]): no stage hears it, and the other side is told whole.
/// - A `DecideRequest.decode_later` frame files its decode side chosen, holding the pick's decodes:
///   it books nothing and no stage hears it until [`issue_decode`] or a dispatch names it.
/// - Each side's lease states its own session verdict: the prefill's the pick's, the decode's the
///   one the first target states of its decode.
/// - Keys count for each side as [`MemoryStore::issue_decided_pair`] says; shadows are counted as a
///   single's, each side's.
///
/// # Errors
///
/// Those of [`issue`].
pub(crate) fn issue_pair(
    store: &MemoryStore,
    world: &StoreSnapshot,
    taken: &DecisionCall<'_, Checked>,
    term: u64,
    decision: &Decision,
    booked: PairBooked,
) -> Result<Option<(Lease, Option<Lease>)>, LeaseRefused> {
    let front = world.front();
    let PairBooked {
        said,
        session,
        decode_session,
        tokens,
        prefill_row,
    } = booked;
    // Each target of a pair's pick names its decode.
    let named = decision.pick().and_then(|pick| {
        let first = pick.targets.first()?;
        Some((pick, first, first.pair?))
    });
    let Some((pick, first, chosen)) = named else {
        // The engine makes no pick of a pair whose first target names no
        // decode: one that did would file nothing, and is counted as none.
        debug_assert!(decision.pick().is_none(), "a pair's pick: {decision:?}");
        front.count_sides(said, false);
        return Ok(None);
    };
    let stages = world.spec().engine();
    let sized = (session, tokens);
    let hears = |side| lease_events::stages_hear(decision, side);
    let record = LeaseRecord {
        untold: !hears(Side::Prefill),
        ..record_of(front, taken, term, (pick, first), Side::Prefill, sized)
    };
    let later = taken.request.decode_later();
    let side = DecodeSide {
        target: chosen.decode_id,
        picked: PickRecord::of_decodes(&pick.targets),
        session: decode_session,
        session_verdict: chosen.decode_verdict.on(chosen.decode_id),
        state: if later {
            LeaseState::Chosen
        } else {
            LeaseState::ISSUED
        },
        tokens,
        target_index: 0,
        untold: !hears(Side::Decode),
    };
    // Each side is tested as a single's pick is ([`filed_side`]): a side on
    // no member files nothing for either side. A side filed chosen is not
    // tested: the dispatch that names it books its worker.
    let term = record.term;
    let listed = |side: WorkerId| {
        if world.lists(side) {
            Ok(())
        } else {
            filed_side(store, side, term)
        }
    };
    let both = listed(first.id).and_then(|()| {
        if later {
            Ok(())
        } else {
            listed(chosen.decode_id)
        }
    });
    // Each side's issue is told where its word as filed says its stages hear. The counts of sends
    // take a decode side there, ahead of the stages ([`Engine::decode_issued`]), and enter a rank
    // they do not know only where the standing world lists the worker: not behind a removal.
    let (prefill_untold, decode_untold) = (record.untold, side.untold);
    // What is kept for the filing is read as for a single's pick ([`issue`]).
    let booked = pick.targets.booked();
    let keeps = || booked || stages.admitted().is_some_and(|on| on.trues_up());
    let told = |lease: &Lease| {
        if lease.side != Side::Decode && keeps() {
            // Ahead of every stage, at the first side told. The second asks for neither: a booking
            // it found under the seed would be another request's.
            refiled(stages, booked, pick.trace.seed, Some(lease));
            if later {
                // The decode is filed chosen: nothing was issued for the
                // side, and the word of the charge stands apart for it.
                stands_chosen(stages, lease.id);
            }
        }
        let untold = match lease.side {
            Side::Decode => decode_untold,
            Side::Single | Side::Prefill | Side::Encode => prefill_untold,
        };
        if untold {
            return;
        }
        if lease.side == Side::Decode {
            if let Some(target) = lease_events::decode_target(decision) {
                stages.decode_issued(lease, &target, || store.lists(target.id));
                if booked {
                    // The counts of sends hold the decode from here, so its part of the booking
                    // ends behind them: a load limit reads it twice for an instant, never in
                    // neither.
                    decode_taken(stages, lease.id);
                }
            }
        }
        stages.on_decision_issued(lease, decision);
    };
    // The file keeps the decision's word of the binding's canary beside
    // the decode side: a decode call's decision follows it. With it goes
    // the decision's word of its prefill's row, which that call tests.
    let words = (chosen.decode_placing.under_canary(), prefill_row);
    let filed = both.and_then(|()| store.issue_decided_pair(record, side, words, told));
    if filed.is_err() && keeps() {
        refiled(stages, booked, pick.trace.seed, None);
    }
    let lease = filed?;
    front.count_sides(said, false);
    Ok(Some((lease, (!later).then(|| side.lease(&lease)))))
}

/// The decision of a decode call's frame, as [`decide_pair`] takes it: the pair's decode decided
/// again behind the prefill its lease holds, where `held` is the store's answer for that lease
/// ([`HeldPair`]). The decode side's list alone is the gateway's to take: the prefill was sent, and
/// the engine finds it in its list wherever it stands. The answers come in a pair's order for that
/// side; only then is the engine asked, and it alone looks for the prefill. Where it would be asked
/// and [`row_moved`] refuses the prefill's row, the call takes no worker and asks no stage: it is
/// shed under [`PREFILL_GONE`], and its gateway sends the decode the first decision named. What
/// waits at the files of leases is applied by the decode phase's word: no prefill stage runs at the
/// call. A hard demand holds the decodes whole and no prefill (the lease keeps none, so the call
/// states it again). The decode side's shadow is asked only where the engine is asked over the
/// decodes the gateway dials; elsewhere its words stand empty.
///
/// # Errors
///
/// Those of [`decide`].
#[expect(
    clippy::too_many_arguments,
    reason = "a decider's seven, and what the call's lease holds"
)]
pub(crate) fn decide_decode(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    (prefill, first, claimed, issued_micros, untold, canary, sent_under): HeldPair,
    buffers: &mut FrameBuffers,
    loads: &Arc<LoadSnapshot>,
    own: &Part,
) -> Result<(Decision, DecodeBooked), DecisionRefused> {
    let DecisionCall {
        request: frame,
        gateway,
        now,
        left,
        place,
        ..
    } = *taken;
    // The call states its request's name again: its lease keeps none. The binding is found at the
    // pair's prefill, as at its first frame; a name it cannot take declines the call, and the
    // decode its first decision chose stands.
    let lists = &mut buffers.lists;
    let under = deciding(world, objects, frame, Phase::Prefill, left, lists);
    let Some((front, spec)) = under else {
        return Ok((declined(frame, world), (Session::NONE, 0, [None; 2])));
    };
    let model = frame.model();
    if frame.hashes() > frame.hashes_read(spec) {
        own.hashes_cut.fetch_add(1, Ordering::Relaxed);
    }
    let by_reports = spec.engine().refuses_by_reports(model, Phase::Decode);
    if let Some(place) = place.filter(|_| by_reports) {
        place.apply_waiting();
    }
    let FrameBuffers {
        lists,
        decode_places,
        joins,
        ..
    } = buffers;
    let read = lists.of(frame);
    // The target the pair holds: its prefill, and the decode its first decision chose for it,
    // under that decision's words of the side and of the canary ([`HeldPair`]).
    let decode_placing = if untold {
        DecodePlacing::RULE_UNTOLD
    } else {
        DecodePlacing::STAGES
    };
    let decode_placing = decode_placing.decided_under(canary);
    let held = Target {
        id: prefill,
        pair: first.map(|(decode_id, decode_dp_rank)| Pair {
            decode_id,
            decode_dp_rank,
            decode_placing,
            ..Pair::default()
        }),
        ..Target::default()
    };
    let over_none = || FrameRequest::new(frame, &read, left, WorkerLists::None);
    // Read once, behind the world and ahead of the lists the decision takes from: the order
    // [`taken_of_members`] holds. A named profile's read in [`named_front`] decides nothing.
    let leaving = objects.leaving().then_some((store, world));
    let generation = generation_of(objects, model);
    // The decodes as the decision reads them: the list their role lends,
    // and its records.
    let listed = generation.as_ref().map(|generation| {
        let lent = objects.lent(generation, Role::Decode);
        let records = front.members_of(lent).records(spec, front.clock());
        (generation, lent, records)
    });
    // The room for what the decode side's shadow says beside the decode
    // decided again: the call's booking takes it to the side's issue.
    let mut said = [None; 2];
    let decision = match listed.filter(|(.., records)| !records.is_empty()) {
        Some((generation, decode, records)) => {
            let reach = objects.reach(generation, Role::Decode);
            let vetoes = (world.gateway_vetoes(gateway), generation, now);
            let asking = Asking::of(gateway, frame);
            let list = (reach, records);
            // The held prefill's place in the list its role lends, as that
            // list's records index its id ([`row_word`]).
            let placed = |lent: LentList<'_>| {
                let prefills = front.members_of(lent).records(spec, front.clock());
                prefills.place_of(prefill)
            };
            let decided = match taken_of(decode_places, joins, leaving, list, asking, vetoes) {
                // The engine would be asked, and [`row_moved`] refuses the held prefill's row:
                // the engine's own answer for a prefill that left its list, and no stage asked.
                Taken::Held(_) if row_moved(objects, generation, prefill, sent_under, placed) => {
                    let (seed, generation) = (frame.seed(), spec.generation());
                    let gone = shed(ShedReason::NoEndpoints, PREFILL_GONE, seed, generation);
                    Ok(gone.of_side(PairSide::Prefill))
                }
                Taken::Held(decodes) => {
                    let pair = PairLists {
                        prefill: objects.lent(generation, Role::Prefill),
                        decode,
                        classes: objects.pair_classes(generation, spec.pairing()),
                        admission: &OpenAdmission,
                        prefill_places: None,
                        decode_places: decodes.places,
                        prefill_stalled: &[],
                        prefill_held: &[],
                        decode_stalled: decodes.stalled,
                        decode_held: decodes.held,
                    };
                    let maker = FrameRequest::new(frame, &read, left, WorkerLists::Pair(pair));
                    // The call states its pair's one place again, and the
                    // word asked is the pair's, at its prefill.
                    let ring = lent_ring(
                        world,
                        (frame, &read),
                        objects,
                        generation,
                        spec,
                        Phase::Prefill,
                    );
                    let maker = maker.lending(ring);
                    let maker = if hands_reports(spec) {
                        maker.reading(loads)
                    } else {
                        maker
                    };
                    front.decide_decode_without_lease_beside(
                        &maker,
                        &held,
                        claimed,
                        issued_micros,
                        now,
                        Some(&mut said),
                    )
                }
                Taken::Emptied(stage) => {
                    let (seed, generation) = (frame.seed(), spec.generation());
                    Ok(shed(ShedReason::NoEndpoints, stage, seed, generation))
                }
                Taken::Unreached => front.decide_decode_without_lease(
                    &over_none(),
                    &held,
                    claimed,
                    issued_micros,
                    now,
                ),
            };
            // Counted whatever the decision came to.
            let undialed = decode_places.undialed();
            if undialed > 0 {
                own.undialed.fetch_add(undialed, Ordering::Relaxed);
            }
            decided?
        }
        // A model nobody serves, and one with no decode.
        None => {
            front.decide_decode_without_lease(&over_none(), &held, claimed, issued_micros, now)?
        }
    };
    // What the side's lease takes of its request, read where the frame's
    // lists still stand: a decode call's frame is read at the decode phase.
    // What the side's shadow said goes with a pick and with a shed alike.
    let booked = match decision.pick() {
        Some(_) => {
            let facts = frame.facts(&read, 0, 0);
            (facts.session(), facts.prompt_tokens, said)
        }
        None => (Session::NONE, 0, said),
    };
    Ok((decision, booked))
}

/// What a decode call's side takes of its frame, beside the decision
/// ([`decide_decode`]): the request's session of the decode phase and the
/// prompt's tokens. Last comes what the pair's shadows said beside the
/// decode decided again, in a pair's order: the decode side's word alone,
/// for no prefill is decided there.
pub(crate) type DecodeBooked = (Session, u32, [Option<Shadowed>; 2]);

/// Why a decode call's issue filed nothing for its pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodeUnissued {
    /// The lease refuses the call: it moved since the call's first test.
    Lease(DecodeRefused),
    /// The pick is no member of the store ([`filed_decode`]): no refusal of the call, as the pick
    /// goes on with no lease, as a single's does ([`LeaseRefused::NoMember`]).
    NoMember,
}

/// [`filed_side`] for a decode call's pick `target`: where the store's lookup does not list it
/// either, nothing is issued. The lease's own test runs first ([`MemoryStore::decode_refused`]), as
/// at an issue: a lease that moved under the decision refuses the call by its own reason, whatever
/// was picked.
#[cold]
#[inline(never)]
fn filed_decode(
    store: &MemoryStore,
    taken: &DecisionCall<'_, Checked>,
    lease: LeaseId,
    target: WorkerId,
) -> Result<(), DecodeUnissued> {
    if store.lists(target) {
        return Ok(());
    }
    let moved = store.decode_refused(taken.gateway, lease);
    Err(moved.map_or(DecodeUnissued::NoMember, DecodeUnissued::Lease))
}

/// Files a decode call's pick under `lease`, the pair's own, and tells the engine under one hold of
/// the file: the decode side on the pick's first decode, under the request's session of the decode
/// phase, booking that decode's count, with the call's own session verdict and word of whether its
/// stages hear ([`DecodeSide::untold`]). The lease comes with its issue's count, for an answer that
/// does not leave ([`MemoryStore::unissue_decode`]); `None` for a shed. A pick that is no member is
/// issued nothing, behind the lease's own test ([`filed_decode`]); the shadow counts as a single's.
///
/// The engine told is the lease's own generation's ([`issuing`]), dated at this call
/// ([`issued_later`]): behind a reload the engine of this instant decided the side, and of its
/// stages the ones it kept hear. A stage that panics there is held and counted; the caller still
/// gets the pick the file holds.
///
/// # Errors
///
/// [`DecodeUnissued`]: the lease moved since the call's first test, or
/// the pick is no member of the store.
pub(crate) fn issue_decode(
    store: &MemoryStore,
    world: &StoreSnapshot,
    taken: &DecisionCall<'_, Checked>,
    lease: LeaseId,
    decision: &Decision,
    (session, tokens, said): DecodeBooked,
) -> Result<Option<(Lease, DecodeIssue)>, DecodeUnissued> {
    let front = world.front();
    // Each target of the decode decided again names its decode.
    let named = decision
        .pick()
        .and_then(|pick| Some((pick, pick.targets.first()?.pair?)));
    let Some((pick, chosen)) = named else {
        // A pick that named no decode would leave with no lease, its side
        // still chosen: the engine makes none.
        debug_assert!(
            decision.pick().is_none(),
            "a decode call's pick: {decision:?}"
        );
        front.count_sides(said, true);
        return Ok(None);
    };
    let hears = lease_events::stages_hear(decision, Side::Decode);
    let side = DecodeSide {
        target: chosen.decode_id,
        picked: PickRecord::of_decodes(&pick.targets),
        session,
        session_verdict: chosen.decode_verdict.on(chosen.decode_id),
        state: LeaseState::ISSUED,
        tokens,
        target_index: 0,
        untold: !hears,
    };
    if !world.lists(chosen.decode_id) {
        filed_decode(store, taken, lease, chosen.decode_id)?;
    }
    let told = |lease: &Lease| {
        if !hears {
            return;
        }
        // The counts of sends of the engine in force take the side here, dated as its issue and
        // whatever stages stand to hear it ([`Engine::decode_issued`]); a rank they do not know is
        // entered as at a pair's first issue ([`issue_pair`]).
        if let Some(target) = lease_events::decode_target(decision) {
            let issued = Lease {
                issued_micros: world.micros(taken.now),
                ..*lease
            };
            let counts = world.spec().engine();
            counts.decode_issued(&issued, &target, || store.lists(target.id));
        }
        let Some(engine) = issuing(world, lease) else {
            return;
        };
        let heard = || issued_later(world, engine, lease, decision, taken.now);
        match catch_unwind(AssertUnwindSafe(heard)) {
            Ok(()) => store.call_returned(),
            Err(payload) => {
                release(payload);
                // The first fault of a streak writes its line, as under a
                // gateway's frame.
                if store.call_faulted() {
                    error!(
                        lease = lease.id.0,
                        "a stage's call panicked at a decode call's issue: held, and the side stands as issued"
                    );
                }
            }
        }
    };
    let issued = store.issue_decided_decode(taken.gateway, lease, side, taken.now, told);
    let stages = world.spec().engine();
    // A count of sends took the side here where its stages hear of it, and there alone the
    // decodes' part ends behind it; a side its sessions rule keeps books on to its dispatch
    // ([`decode_taken`]).
    if let Some(admitted) = stages.admitted().filter(|_| issued.is_ok()) {
        if hears {
            decode_taken(stages, lease);
            front.decode_call_issued(lease.0);
        }
        // Under a limit of tokens the charge waits for the pair's next word ([`decode_unasked`]).
        // No word of the lease is told between the issue and this move: a decode call runs on its
        // lease file's decider, and no other thread applies a report at that file meanwhile.
        if admitted.trues_up() {
            admitted.asked(Key::Lease(lease.0));
        }
    }
    let issued = issued.map_err(DecodeUnissued::Lease)?;
    front.count_sides(said, true);
    Ok(Some(issued))
}

/// Behind the issue of a pair's decode side that its stages hear of, under a document with an
/// admission: the booking the pair's lease keeps ends on the decodes' load limits, since a count of
/// sends takes the decode at that issue. A lease that keeps no booking ends nothing. It runs behind
/// the counts at a pair's filing for a decode issued with its prefill ([`issue_pair`]), at a decode
/// call's issue for a later decode ([`issue_decode`]), and where a decider takes its own issue back
/// (`decision_slots::take_back`).
///
/// [`lease_words`]: super::lease_words
///
/// # Invariants
///
/// - A side its sessions rule keeps from the profile is not ended at either issue: it books on to
///   its dispatch, where a count takes the send and the file's teller ends it ([`lease_words`]).
/// - An issue taken back, its answer not leaving, books no more: the file tells it as the side's
///   release, which ends what a kept side's issue left booked.
/// - A decider that takes its own issue back tells the file nothing and ends the part here: the
///   lease may leave the file at that write.
/// - From there, where the side's stages heard its issue, the decodes' load limits read one decode
///   too few until the pair's next decode call or its end.
/// - A kept side's next issue is counted nowhere and books nothing again: its load limits read one
///   too few until that side's dispatch, or the pair's end.
#[cold]
#[inline(never)]
pub(super) fn decode_taken(stages: &Engine, lease: LeaseId) {
    if let Some(admitted) = stages.admitted().filter(|admitted| admitted.holds()) {
        admitted.unbook(Key::Lease(lease.0), lease_events::DECODE_POOL);
    }
}

/// Behind the filing of a pair whose decode stands chosen, under a limit of tokens: the word of
/// the pair's charge, moved under the lease's number at the filing ([`refiled`]), stands apart
/// from here ([`Admitted::stands_chosen`]). With no limit of tokens there is no word to move.
///
/// [`Admitted::stands_chosen`]: crate::engine::framework::admission::Admitted::stands_chosen
#[cold]
#[inline(never)]
fn stands_chosen(stages: &Engine, lease: LeaseId) {
    if let Some(admitted) = stages.admitted().filter(|on| on.trues_up()) {
        admitted.stands_chosen(Key::Lease(lease.0));
    }
}

/// Behind a decider's take-back of its own decode call's issue, under a
/// document that states a limit of tokens: the decode stands chosen again,
/// and the word of the pair's charge with it
/// ([`Admitted::decode_given_up_under`]). The file tells no word of that
/// take-back, so its teller ends nothing for it
/// (`decision_slots::take_back`).
///
/// [`Admitted::decode_given_up_under`]: crate::engine::framework::admission::Admitted::decode_given_up_under
#[cold]
#[inline(never)]
pub(super) fn decode_unasked(stages: &Engine, lease: LeaseId) {
    if let Some(admitted) = stages.admitted().filter(|on| on.trues_up()) {
        admitted.decode_given_up_under(Key::Lease(lease.0));
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/frame_decision/tests/mod.rs"]
mod tests;
