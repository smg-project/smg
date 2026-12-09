//! One `Decide` frame decided by the engine's in-process front, and the
//! lease of its pick.
//!
//! A controller decides a single request over the list of its model's
//! single workers, as the replica's worker objects lend it
//! ([`Objects::lent`]). [`decide`] takes the engine and the list of one
//! load of the world, states what the asking gateway may take of the list
//! as places ([`GatewayPlaces::taken`]), makes the frame's request
//! ([`FrameRequest`]), gives it the load snapshot its deciding thread holds
//! ([`FrameLoads`](super::frame_loads::FrameLoads)) where the document
//! reads reports and keeps none, and asks the engine's entry that issues no
//! lease. A frame decided over one list is asked with what its gateway says
//! of the admission step: the ticket it states, and whether its session
//! takes one ([`DecisionCall::asker`]).
//! [`issue`] files a pick's lease in the store, which tells the document's
//! stages of it under its hold of the file's turn.
//!
//! A pair is decided at its prefill, for both sides, over its model's two
//! lists: [`decide_pair`] states each side's places by that side's own
//! list and gives the request the same snapshot, and [`issue_pair`] files
//! a lease a side under one id. A pair's frame is asked with its gateway's
//! word of the admission step too, and so is an encode request's: the
//! ticket the frame states, whether its gateway holds requests, and the
//! size a limit of tokens charges. A decode call behind a pair's held
//! prefill is decided over the same two lists, with the decode side's
//! places alone ([`decide_decode`]), and its pick is issued under the
//! pair's own lease ([`issue_decode`]).
//!
//! A frame's model is read as the worker crate's registry reads a
//! request's ([`generation_of`]). The wildcard a host states for a request
//! that names no model, or whose body it does not read, names every
//! worker: a single request's frame, a pair's and a decode call's are
//! decided over the registry's lists of them all. Any other name is read
//! as written, and a name nobody serves has no list.
//!
//! A decision runs on the store's one engine, under the document of the
//! world it read ([`StoreSnapshot::front`]). The list's value it asks, the
//! lease it files, the stages told that issue and its shadow's count are
//! that document's, whatever document the store applies meanwhile. A lease
//! is dated on that engine's clock, the one its decisions read.
//!
//! A prefill frame, and a decode frame that names no lease, whose plan
//! pairs no side of its phase stands alone: it is decided as a single
//! request's frame is, over the list of its own phase's role
//! ([`decide_alone`]).
//!
//! A frame decided over one list may name its request's worker by a number
//! (`DecideRequest.named_worker`) if the spec names a target source and
//! a binding takes the request whose profile for the frame's phase is the
//! plain hash ring. Its decision is held to the worker the number
//! reaches. The count is the same as in a host's own process
//! ([`decide_named`]). A pair's frame may state the number too, one for
//! its two sides: its decision is held to the places the pair's count
//! reaches, or counts the decode's number itself ([`decide_named_pair`]).
//! An encode request's frame states it as its pair's one request, and the
//! same count holds its pair: no encoder takes a number.
//! A decode call whose frame states the number is refused where the
//! decode's side reads it ([`names_decode`]): the decode its request named
//! stands.
//!
//! A frame states its request's hard demands (`DecideRequest.demands`). The
//! engine holds each list of its decision to the workers that meet them,
//! each side of a pair by its role's part. The count of a frame that names
//! its worker passes over the rest. Where an encode request carries an
//! item, its encoders are held to its runtime and its media's parts, and
//! its pair to every part but the media's.
//!
//! An encode request is its pair's one request, read at the prefill phase
//! ([`Checked::carries_items`]): [`decide_encode`] decides it over its
//! model's three lists, the pair's two and the encoders', by the engine's
//! entry for the three ([`Loaded::decide_encode_without_lease`]). A frame
//! that names its worker can leave that entry ([`decide_named_pair`]): it
//! is shed ahead of the entry, or the pair's entry decides it where the
//! encode pass is not laid for it.
//! Its pick is issued as a pair's is ([`issue_pair`]), with no lease for an
//! encoder, and its answer names each item's encoder
//! ([`FrameBuffers::answered`]).
//!
//! A frame of the encode phase that does not state `DecideRequest.encode`
//! has no decision here, and a decode frame that names no lease has none
//! under a plan that pairs its phase: their deciding thread answers them
//! `Busy` and reads no list for them.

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

/// A deciding thread's buffers for its frames, kept from frame to frame: a
/// frame's lists in the engine's form, and the places its gateway may take
/// of a single request's list or of a pair's prefills, of a pair's
/// decodes, and of an encode request's encoders, with that request's keys
/// in the engine's form and where its decision put its items. Beside them
/// the thread's joins of a gateway's vetoes to a list, kept from decision
/// to decision.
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
    /// What the answer of `request`, an encode request, takes of its
    /// frame: the frame's id and, where `decision` is a pick, each item's
    /// encoder as the thread's last encode decision placed it
    /// ([`Checked::into_answer`]). `decision` is that decision, the
    /// thread's one decision of `request`: a pick of an encode request is
    /// the engine's, whose encode entry writes where the items go at each
    /// decision. A frame decided as its pair empties that room first
    /// ([`decide_named_pair`]). Asked where the answer leaves.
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

/// A pair's lease's word of its prefill's row where that row had moved
/// under the decision that files it: no row's word equals it, so the
/// pair's decode call is refused.
const ROW_MOVED: u64 = u64::MAX;

/// The word of the row of `prefill` as the prefill list of `generation`
/// lends it: what a pair's first decision files with its lease, and what
/// the pair's decode call tests that lease's word against. It is one past
/// the revision of the row the lent object was built from, so no row's
/// word is `0`, which a lease that says none holds. A row's revision moves
/// at each write of its stated facts and at no status change, and a
/// generation's pair classes were derived from the objects it lends. So
/// two decisions that read one word of a prefill paired it by the same
/// facts. Where another object stands for the row by now the word is
/// [`ROW_MOVED`]. `None` where the list lends no worker under the id.
///
/// `place` says where its caller holds the prefill to stand in that list,
/// so the read walks no list: a first decision states the place its pick
/// names, and a decode call the one the list's records index the id at.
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

/// Whether a pair's decode call is refused for the row of `prefill`. The
/// pair's lease says the word `sent_under` of it, and the prefill list of
/// the call's own `generation` lends that prefill under another word
/// ([`row_word`], which takes `place`), or under one of a row that moved
/// at either end. A lease that says no word is refused with them: no
/// row's word is `0`. A prefill the list lends no more is the engine's to
/// answer.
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

/// The front and the document a frame is decided under: `world`'s own, and
/// for a frame whose request names a profile
/// (`DecideRequest.named_profile`), what the world's engine holds for that
/// name under the binding that takes the frame ([`Loaded::naming`]), found
/// at `phase`. A frame that names none pays one test of its rare words.
///
/// A pick made under a named profile's document is filed and told by the
/// world's own ([`issue`]): the two hold the same stage objects, each
/// profile at its own place, under one generation's number.
///
/// `None` where the frame's binding lets a request name its profile and
/// cannot take the name: the frame is declined ([`declined`]).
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

/// [`deciding`] for a frame that names a profile, out of line and cold: a
/// frame that names none holds no part of it.
///
/// The frame's request is made here for one thing: the lookup of its
/// binding where no one binding answers for its model, over no list.
///
/// Each list of the frame's model is read under the world's document
/// first, so the value a list's cell took first stays that document's,
/// where every frame that names no profile finds it at one compare. The
/// call that takes a name does the same in a host's own process
/// ([`InProcess::place_overriding`](crate::engine::InProcess::place_overriding)).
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

/// The decision of a single request's frame, in the world of one load: the
/// engine and the gateway's vetoes are that world's, and the list is the
/// one the worker objects' registry holds for the frame's model at this
/// read. The load reports are those of `loads`, the newest snapshot the
/// replica's load monitor published when the frame was taken, where the
/// document is given it ([`hands_reports`]). What the
/// decision counts, it counts in `own`, its decider's part:
/// a frame with more block hashes than the document reads, and the workers
/// its gateway's wires took.
///
/// A gateway that dials no worker of the list, and a model the registry
/// holds no worker of, are decided over no worker. A gateway whose wires
/// or whose subset hint of 0 take every worker it dials is shed under that
/// stage, and the engine is asked nothing.
///
/// A profile with a stage that may refuse by a report of leases is decided
/// behind an apply of what waits at the files of leases, where the decider
/// lent its place.
///
/// A frame whose request names its worker is decided for that worker or
/// for none ([`decide_named`]): one that states a number its profile
/// reads ([`held_alone`]). A frame that states none pays one test of the
/// number for it.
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
/// Out of line: a single request's decision holds no part of it.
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
/// to and the list of the phase's role. In line in both its callers, so a
/// single request's decision stays the code it was.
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
    // Read once, behind the world and ahead of every read of a list or a
    // worker below: the order [`taken_of_members`] holds a decision by.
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
                    // A number holds the frame where its profile reads it:
                    // any other frame takes the road of one that states
                    // none, with its entry and its estimate.
                    let stated = frame.named_worker();
                    match stated.filter(|_| held_alone(spec, frame, &read, phase)) {
                        // The request names its frame's entry in the
                        // replica's tree of sent prefixes, which the
                        // engine asks where it is lent that tree.
                        None => {
                            let maker = maker.naming_entry(depth, spec.block_size());
                            // Under a document a binding of which matches
                            // by the estimate the decider takes it first.
                            // Under one whose admission may put a placed
                            // request out it decides in a host's place.
                            // Both stand out of line, behind one word: any
                            // other document pays this one test.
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
                            // Decided in its host's place too, under a
                            // document whose admission may put a placed
                            // request out: one test of that word here, and
                            // the word itself out of line.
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
    /// What the calling thread's last decision under a document that
    /// matches by a request's estimated uncached tokens took of its frame
    /// ([`decide_estimated`]): the leading blocks that a worker holds of
    /// the prompt, and the size of one block as the request made of the
    /// frame states it. It waits here for the sample that the thread may
    /// keep of that decision ([`estimate_taken`]). No block where no such
    /// decision left one.
    static ESTIMATED: Cell<(u16, u32)> = const { Cell::new((0, 0)) };
}

/// The decision of a single request's frame under a document a binding of
/// which matches by a request's estimated uncached tokens
/// (`match.uncached_tokens`), behind what [`decide_at`] read for it. No
/// frame carries an estimate: the decider takes it here, ahead of the
/// engine's ask. It is the leading blocks of the frame's prompt that a
/// worker of `members` holds, the list the frame is decided over, by the
/// replica's own index of cache events
/// ([`Loaded::held_blocks_of_frame`]). The frame's block hashes are read
/// as deep as the decision reads them (`depth`), and the lookup is dated
/// at the decision's instant. The request made of the frame states the
/// count ([`EntryRequest::estimated`]), so the engine finds the request's
/// binding by it, and a ticket that the request takes keeps it.
///
/// An ask that hands back a ticket states the count its ticket keeps, and
/// no list is asked: its turn finds the binding whose admission held it,
/// whatever the index learned while it waited.
///
/// A frame over no list takes no estimate, and neither does one that
/// names its worker: each is matched by its whole prompt. A worker's
/// number comes from the spec's target source if the whole prompt finds
/// a binding where the frame is made. The controller also looks up the
/// binding by the whole prompt, and its profile says whether the number
/// names the worker ([`held_alone`]). The validator refuses the target
/// source where the estimate could give a request to a binding that
/// reads the number while its whole prompt finds one that reads none,
/// or no binding.
///
/// What was taken waits with the calling thread for the sample of this
/// decision ([`estimate_taken`]).
///
/// Out of line and cold: a frame under any other document holds no part
/// of it. Such a frame pays one test of its document's word, and its
/// request one test of the count.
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

/// The decision of a single request's frame under a document that sets its
/// decision apart ([`Engine::decides_apart`]), behind what [`decide_at`]
/// read for it. Under a document a binding of which matches by the estimate
/// the decider takes the estimate first ([`decide_estimated`]).
///
/// Under a document whose admission may put a placed request out
/// (`can_preempt`), the thread decides in the place of the request's host
/// ([`in_process::consenting`]). A host's own engine lists a request that
/// its host took a wait for. A controller hears no word of that wait, so it
/// lists every request such an admission passes, and the request's host
/// decides where its controller names the request. The request that the
/// admission step passed waits with the calling thread for the filing of
/// its pick ([`rebooked`]).
///
/// Out of line and cold: a frame under any other document holds no part of
/// it, and pays the one test of its document's word.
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
///
/// Out of line and cold: a frame under any other document holds no part of
/// it, and pays the one test of its document's word.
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

/// The seed of `decided` where the deciding thread files a lease for it
/// whose request booked its part: a pick that names a first target, under
/// that word. The test is the filing's own ([`issue`]). A request that an
/// admission offers to an arrival stands booked, so the thread keeps one
/// for no decision whose filing would not take it ([`rebooked`]). The
/// admission step left that request under the decision's seed.
fn files_booked<T>(decided: &Result<(Decision, T), DecisionRefused>) -> Option<u64> {
    let booked = |pick: &Pick| pick.targets.booked() && pick.targets.first().is_some();
    let (decision, _) = decided.as_ref().ok()?;
    let files = decision.pick().is_some_and(booked);
    files.then(|| decision.trace().seed)
}

/// The hash ring the replica lends a decision of the request of `frame`
/// at `phase`: its own lay of its gateways' ring over the workers of
/// `generation` ([`Objects::ring`]), so a value keeps under a controller
/// the worker its gateway's own ring gives it, and so does a prompt. It is
/// lent where the deciding document's word for the request is a value's
/// own place
/// ([`Engine::states_key_place`](crate::engine::Engine::states_key_place)),
/// and under `HEADS` where it is the request's heads' places too
/// ([`Engine::states_head_places`](crate::engine::Engine::states_head_places)):
/// a frame states either list, and the stage walks the ring from it. One
/// lookup of the binding answers both words
/// ([`Engine::ring_profiles_of`](crate::engine::Engine::ring_profiles_of)).
/// `None` under any other word, where the stage's own ring places as it
/// did, and no ring is laid for it.
///
/// An encode request's items are asked with no `HEADS`: an item states no
/// head, and the ring would be laid for nothing.
///
/// The words are asked by the frame's request, read with the frame's own
/// lists (`read`), as its gateway asked them of the request it made the
/// frame of. Under a document whose bindings read a ring by two rules for
/// one model the request's own binding answers at both ends: a frame is
/// lent the ring under its own binding's word, whatever the model's first
/// profile reads.
///
/// Out of line: a frame that states no place calls it nowhere, and an
/// encode request with no key neither.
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
///
/// In line: a frame that states no place pays one test of its list's
/// length, and its maker is handed `None` ([`FrameRequest::lending`]).
/// Such a decision pays 10 to 13 instructions in its caller, counted with
/// Callgrind.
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

/// [`lent_ring`] for a frame whose request names its profile, which is
/// decided under `spec`, the document held for the name or `world`'s own.
/// Its gateway cut the frame's list by one of two documents' words, and
/// the frame says nothing of which.
///
/// Where the word of `world`'s own document for the request is a routing
/// value's own place, the gateway stated that place, cut by that
/// document: the frame is lent the ring under the value's word alone, as
/// it was. A prompt named to the prefix form there is placed by the
/// stage's own ring. Under any other word of `world`'s document the
/// gateway stated the list of the document that decides, and the frame is
/// lent the ring by that document's word, its heads' places too. A
/// gateway of an older build states no list there, and is lent no ring.
///
/// The word of `world`'s document is asked by the frame's request, as
/// [`ring_under`] asks the deciding document's: under a document of two
/// rules for one model the frame's own binding answers, as it answered
/// its gateway.
///
/// Out of line and cold: a frame that names no profile runs none of it.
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

/// The generation of the workers a frame's `model` names, read as the
/// worker crate's registry reads a request's model. A host states that
/// crate's wildcard ([`UNKNOWN_MODEL_ID`]) for a request that names no
/// model, and for one whose body it does not read. The wildcard names
/// every worker, so its decision is made over the registry's lists of them
/// all. Any other name is read as written, an alias with it, and a name
/// nobody serves reads as none: its decision is one over no list.
fn generation_of(objects: &Objects<Members>, model: &str) -> Option<Arc<Members>> {
    let registry = objects.registry();
    if model == UNKNOWN_MODEL_ID {
        return Some(registry.global_generation());
    }
    registry.model_generation(model)
}

/// Counts in `own` the workers the asking gateway's wires took at the last
/// ask of `places`. In line: one text for the two ends of a single
/// request's decision.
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

/// What `asking` may take of one list, its `reach` and its `records`, under
/// the gateway's `vetoes` as the decision's world lends them: read at `now`
/// through the thread's join of them to the list, kept in `joins`; the
/// list is of the generation `of` ([`GatewayPlaces::taken_under`]). `leaving`
/// is what a decision holds that read a write of the holder between a
/// row's leave and its object's end: it takes the list's members alone
/// ([`taken_of_members`]), under the vetoes joined for it alone. In line:
/// a decision that read none pays one test a taking.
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

/// [`GatewayPlaces::taken`] for a decision made while a write of the holder
/// stands between a row's leave and its object's end
/// ([`Objects::leaving`]). Every worker of the list that is no member is
/// held back, as by a veto no rule lifts. A member is a worker the
/// decision's world lists, or the store's standing world does
/// ([`MemoryStore::lists`]): one that joined behind the decision's world
/// is taken as before.
///
/// Such a write is a removal, a key's next life, or a cut laid whole. It
/// takes the row out, the store publishes a world with no veto on the
/// row's worker, and only then does the object end. Until that end the
/// lists lend the worker as its object states it. Each worker an answer
/// names comes off a taking: a pick's targets, a pair's decodes, a decode
/// call's, and an encode request's encoders. So a decision under that
/// world, or a later one, names no worker whose row such a write took out.
///
/// The order of the reads holds that. The holder counts the write, the
/// store publishes, the object ends, and the count is let go. A decider
/// loads its world, reads the count, and then reads its lists and their
/// workers. Under the published world it reads the count behind the
/// holder's step up. Where it reads none, the object's end returned ahead
/// of that read: the registry made the worker not ready there, and the
/// decision's own reads of the worker come behind. Where it reads one, the
/// worker is held back here. A decision under an older world takes the
/// worker under the vetoes that world holds on it.
///
/// No place is stated twice: a count of the places held back reads one
/// entry a place. A world's run of vetoes names that world's members
/// alone: a veto is written for a worker with a row, a row's write lists
/// its worker in the world it publishes, and a leave takes the worker's
/// vetoes out in the world that lists it no more. So no veto states a
/// place the hold does, and each worker is asked once whether it is a
/// member. Out of line and cold: a decision that read no such write holds
/// no part of it. This road pays one lookup, or two, a worker of the
/// list.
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
///
/// In line: a frame that names no worker states the word as written, and
/// its decision reads no test of it.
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

/// The decision of a frame whose request names its worker by a number
/// (`DecideRequest.named_worker`), over the one list `maker` is made over,
/// which its gateway may take as `named.held` states: the request goes to
/// the worker the number reaches or to none. The answer is the decision
/// with what its pick's lease takes of the frame ([`booked`]).
///
/// The number counts as the one call counts it in a host's own process,
/// by the same function ([`named_worker::reached`]): from 0 and in the
/// list's order, over the workers the asking gateway can be sent to. A
/// controller's tests are its own: a place the gateway may take, that none
/// of its standing vetoes holds back, whose worker object is available by
/// its own test. The route's rule is the gateway's own code, and is not
/// asked here. The widest number is a text that was no number
/// ([`Checked::named_worker`]): no list holds that many workers, so it
/// reaches none.
///
/// A worker that fails a hard demand the frame states takes no number
/// either, as in a host's own process: the request cannot be sent to it.
/// The list is judged as its decision judges it, by what the role of the
/// frame's phase is held to
/// ([`Demands::held_by`](crate::engine::demands::Demands::held_by)). A
/// frame that states no demand reads no record for it.
///
/// - **A worker reached.** The frame's one decision is held to that
///   worker's place ([`FrameRequest::held_to`]), and answers as the
///   decision of any request held to places does. A shed of it with no
///   endpoint, or for workers over their thresholds, is the request's shed
///   under `target-worker` ([`named_worker::held_answer`]).
/// - **No worker reached.** Where the gateway can be sent to a worker of
///   the list and the number reaches none, the request is shed with no
///   endpoint, under `target-worker`, and the engine is asked nothing.
/// - **None to count.** Where the gateway can be sent to no worker of the
///   list, the request leaves its worker's hold: it is decided as one that
///   names no worker and carries neither its session key nor its client's
///   key ([`FrameRequest::unkeyed`]), and its pick's lease counts for no
///   session.
///
/// Only a frame whose number holds it comes here ([`held_alone`]): the
/// spec names a target source, a binding takes the frame, and the
/// profile that decides it is the plain hash ring.
///
/// Out of line and cold: a frame that names no worker holds no part of it.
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

/// Whether a frame's request is given the load monitor's snapshot under
/// `spec`: its document reads load reports or a named signal, whose values
/// the same reports state, and no stage of it keeps reports.
///
/// A stage that keeps reports is told each one by its engine's own task,
/// ahead of the snapshot that task keeps, and a snapshot a request gives is
/// outside that order ([`RequestMaker::loads`]). A controller runs no such
/// task yet: a document that holds such a stage is given none here, and its
/// decisions read no report. No stage of this build keeps reports: such a
/// stage is one a host registers.
///
/// [`RequestMaker::loads`]: crate::engine::RequestMaker::loads
fn hands_reports(spec: &AppliedSpec) -> bool {
    let needs = spec.needs();
    (needs.loads || needs.signal_cells) && !spec.engine().keeps_loads()
}

/// The decision of a pair's frame at its prefill, in the world of one load
/// as [`decide`] takes it: over the two lists the worker objects' registry
/// holds for the frame's model, its prefills and its decodes, with their
/// pair classes under the document's pairing. Each side's list is the
/// asking gateway's to take as that side's own reach, wires and vetoes
/// state it ([`GatewayPlaces::taken`], once a side). Both sides read the
/// reports of `loads`, where a single request's decision is given it
/// ([`hands_reports`]). The pair's admission is open: a controller keeps no
/// gate of its own.
///
/// The answers come in one order. A model the registry holds no worker of,
/// and a side with no worker at all, are decided over no worker: one side
/// alone is no pair. Else a side the gateway dials and can take nothing of
/// sheds the frame under that stage. Else a side the gateway dials no
/// worker of is decided over no worker.
///
/// A pair either of whose profiles holds a stage that may refuse by a
/// report of leases is decided behind an apply of what waits at the files
/// of leases, where the decider lent its place. The engine keeps that word
/// by phase.
///
/// A hard demand the frame states holds each side's list as that side's
/// role is held to it
/// ([`Demands::held_by`](crate::engine::demands::Demands::held_by)): the
/// engine's pair decision judges them, a side at a time.
///
/// A frame whose request names its worker is decided for the workers its
/// number reaches ([`decide_named_pair`]). A frame that names none pays one
/// test of the number for it.
///
/// # Errors
///
/// [`DecisionRefused::Faulted`] where the decision panicked: the engine
/// caught it and counted it.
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

/// The decision of an encode request's frame, in the world of one load as
/// [`decide_pair`] takes it: the pair and each item's encoder, over the
/// three lists the worker objects' registry holds for the frame's model,
/// with the pair's classes and the holder's encode columns
/// ([`Objects::encode_columns`]). The engine's entry for the three lists
/// decides it ([`Loaded::decide_encode_without_lease`]), the one a
/// gateway's own engine runs under its leasing entry. One frame is its
/// pair's instead: a frame that names its worker, under a binding one of
/// whose sides reads the number, and that the encode pass is not laid for
/// is decided by the pair's entry ([`decide_named_pair`]). Where the
/// decision puts the items stays in `buffers` for the frame's answer
/// ([`FrameBuffers::answered`]). That entry is lent the booking's room for
/// what the pair's sides' shadows say, as a pair's decision is, and
/// [`issue_pair`] counts the two.
///
/// The answers come in a pair's order, and a request with a key takes its
/// encoders' list as a third list in it: what the asking gateway may take
/// of the encoders is stated by their own reach, wires and vetoes
/// ([`GatewayPlaces::taken`]). A model the registry holds no worker of, and
/// a side of the pair with no worker at all, are decided over no worker.
/// Else a list the gateway dials and can take nothing of sheds the frame
/// under that stage. Else a list the gateway dials no worker of is decided
/// over no worker. Only then is the engine asked. A model with no encoder
/// at all is the engine's to answer, under the encode side's own name for
/// it. A request with no key takes no encoder, so nothing is read of the
/// encoders' reach for it.
///
/// Each of the three profiles that holds a stage that may refuse by a
/// report of leases asks the apply a pair's frame asks.
///
/// A hard demand the frame states is held by the engine's entry. The
/// encoders of a request with an item are held to its runtime and its
/// media's parts
/// ([`Demands::beside_pair`](crate::engine::demands::Demands::beside_pair)),
/// and the pair's sides to every part but the media's
/// ([`Demands::beside_encoders`](crate::engine::demands::Demands::beside_encoders)).
/// A request with no item takes no encoder, and its pair is held as a
/// pair's own.
///
/// An encode request's frame whose request names its worker is decided
/// for the workers its number reaches, as a pair's frame is
/// ([`decide_named_pair`]). A frame that names none pays one test of the
/// number for it.
///
/// Out of line: a pair's decision holds no part of it.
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
    // Read once, behind the world and ahead of every read of a list or a
    // worker below: the order [`taken_of_members`] holds a decision by.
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
                // Under a document whose admission may put a placed request
                // out, the thread decides in the place of the pair's host,
                // as for a single request ([`decide_apart`]). The word is
                // said ahead of the decision and ended behind it, each out
                // of line and around the whole of it: the decision's own
                // rows stand as they stood, and under any other document
                // it pays the two tests of that word. The pair that the
                // admission step passed waits with the thread for the
                // pair's filing, which keeps it under the pair's one lease
                // ([`rebooked`]). A decision that places nothing leaves
                // none.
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
                        // A key's text is placed on the replica's ring
                        // where the encode profile's word is a value's own
                        // place: its frame carries the text, and the engine
                        // asks the ring for it.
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
    // What the leases of a pick take of its request, read where the frame's
    // lists still stand: the decode side's session is the request's under
    // the decode phase. What the sides' shadows said goes with a pick and
    // with a shed alike.
    let booked = match decision.pick() {
        Some(pick) => {
            let facts = frame.facts(&read, 0, 0);
            let decode = RequestFacts {
                phase: Phase::Decode,
                ..facts
            };
            // A pair whose decode is asked for later takes a decode call.
            // Its lease keeps the word of its prefill's row, read of the
            // object this decision's own generation lends at the place
            // the pick names: every target of a pair's pick names the one
            // prefill. A row that is not read so had moved under the
            // decision, and is filed as one no row equals, never as no
            // word.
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

/// The decision of a pair's frame whose request names its worker by a
/// number (`DecideRequest.named_worker`), over `pair`: the two lists
/// `maker` is made over, with what the asking gateway may take of each.
/// The frame states one number for its two sides, as one header gives a
/// host's own process one. It is counted as the one call counts a pair's
/// in that process, by the same functions
/// ([`named_worker::reached_pair`], [`named_worker::opened`]), with a
/// controller's own tests of a worker, as a single request's count has
/// them ([`decide_named`]), and with no route's rule. The widest number
/// is a text that was no number: it reaches no worker.
///
/// A worker that fails a hard demand the frame states is counted on
/// neither side, as in a host's own process. Each side is judged by its
/// own records (`records`, the prefills' and then the decodes'), by what
/// its role is held to
/// ([`Demands::held_by`](crate::engine::demands::Demands::held_by)). A
/// frame that states no demand reads no record for the count. Neither
/// does the count read a side whose role is held to no part of the
/// demand: by its own records the demand leaves no worker of it out. A
/// prefill none of whose partners meets the decodes' part takes no number
/// all the same.
///
/// The sides that read the number are the binding's ([`sides_named`]):
///
/// - **The prefill's side.** The frame's one decision is held to the place
///   of the prefill the number reaches, and to the place of the decode it
///   reaches among that prefill's partners where the decode's side reads
///   it too. A shed of that decision with no endpoint, or for workers over
///   their thresholds, is the pair's shed under `target-worker`
///   ([`named_worker::held_answer`]). A number that reaches no worker on a
///   side sheds the pair so, on that side, and the engine is asked nothing.
///   The side stays in this process: the answer's message has no field for
///   it. Where every
///   decode is over its thresholds and the binding steers such a pool, the
///   decision is held to the prefill alone and takes its decode by load.
/// - **The decode's side alone.** The prefill is the decision's own pick.
///   The decision is lent the places of the decodes the gateway can be
///   sent to and is stated the number ([`FrameRequest::naming_decode`]):
///   it counts the number among the partners there of the prefill it
///   picks, and sheds the pair under `target-worker` itself.
/// - **Neither side.** The number is not read, and the frame is decided
///   as one that names no worker: that decision holds its demand. The
///   binding is read ahead of the count's reads of the records, so the
///   count reads none here.
///
/// Where no prefill is counted, or none opens the pair, the frame is
/// decided as one that names no worker. It keeps its keys there, unlike a
/// single request's frame: under the plain ring a pair's key keeps no
/// prefill over a veto.
///
/// **An encode request's frame** (`three`) is its pair's one request, and
/// its number is counted as a pair's, over the pair's two lists: no
/// encoder takes a number. A frame the encode pass is not laid for
/// states no item and holds its decode to no images: it is its pair's
/// alone, and is decided as a pair's frame that names that worker. Its
/// entry is the pair's: what the entry for three lists alone declines
/// does not apply to it. Where a side reads its number, a spec that binds
/// its model no encode plan decides it as that pair. For any other, where
/// its items carry a key the count holds each side to every part of a
/// demand but the media's, as that request's decision holds its pair
/// ([`Demands::beside_encoders`](crate::engine::demands::Demands::beside_encoders)).
/// Its one decision is the engine's entry for three lists
/// ([`Loaded::decide_encode_without_lease`]), held to the places the
/// count reaches. What that decision answers for its encoders, or over
/// its lists whole, stands as it is: the number names no encoder
/// ([`named_worker::held_encode_answer`]). Any other shed of it with no
/// endpoint, or for workers over their thresholds, is the pair's shed
/// under `target-worker`. Where the decode's side alone reads the number
/// its one decision is lent the decodes the gateway can be sent to and is
/// stated the number, as a pair's frame's is. It counts the number among
/// the lent decodes its encode pass admits, behind the prefill it picks,
/// and its answer stands as it is, but one: the pass's refusal of the
/// lent decodes is the pair's shed under `target-worker`, for the
/// decode's side ([`named_worker::decode_alone_answer`]). A host's own
/// process that states no rule of its route answers
/// each the same way for a frame that states no later decode
/// ([`InProcess::place`](crate::engine::in_process::InProcess::place)).
///
/// The frame's word of its later decode stands
/// (`DecideRequest.decode_later`): [`issue_pair`] then files the decode
/// side chosen, with the one decode a held decision named. A host's own
/// call states no later decode for a request that names its decode, and
/// books that decode at once. A frame that states the word and holds its
/// decode to images, or leaves a part of its demand to its encoders, is
/// declined under `decode-later` by the engine's entry, as a frame that
/// names no worker is.
///
/// A decision the engine makes here is lent `room` for what its sides'
/// shadows say, as the frame that names no worker lends it.
///
/// Each decision the frame is given states `asker`, what its gateway says
/// of the admission step, as the decision of a frame that names no worker
/// does. A frame the encode pass is not laid for is asked of its
/// admission as a pair, over the pair's two lists, where its number is
/// left unread too. A number that reaches no worker sheds the pair ahead
/// of that step.
///
/// Out of line and cold: a frame that names no worker holds no part of
/// it.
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
    // An encode request's frame the encode pass is not laid for is its
    // pair's alone from here on: its request is made over the pair's two
    // lists, and each decision below is a pair's. The engine's entry asks
    // a pair of its admission, and a request that hands three lists of
    // none: the entry for three lists asks that one
    // ([`Loaded::decide_without_lease_beside`]). So the frame is asked of
    // its admission on every road below, those that leave its number
    // unread too. A pair's decision writes nothing where the thread keeps
    // its last encode decision's items, and the frame's answer reads that
    // room: it is emptied here, so the answer names no encoder of an
    // earlier frame.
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
    // The places of each side the gateway may take whose worker meets the
    // frame's hard demands, where a demand leaves a worker out: the count
    // reads those. Items with a key leave the media's parts to their
    // encoders.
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
        // The decode's side alone: a pair that reads the number on neither
        // side left above. The decision is lent the decodes the count
        // reads and is stated the number, a pair's and an encode
        // request's alike.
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

/// The one decision of a frame that names its worker, over the lists
/// `maker` is made over, with no lease: a pair's, and with `three` an
/// encode request's, by the engine's entry for its three lists. Each is
/// stated `asker` and lent `room`, as the decision of a frame that names
/// no worker is. `NAMES` is the maker's word of the decode's number
/// ([`FrameRequest::naming_decode`]).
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

/// Which sides of the pair of `frame`'s request read the number the frame
/// names its worker by under `spec`, the prefill's and then the decode's:
/// those whose profile is the plain hash ring
/// ([`Engine::names_worker_on`](crate::engine::framework::Engine::names_worker_on)).
/// Neither if the spec names no target source or no binding takes the
/// frame. Its host may have read the number under another spec. The
/// pair's count also needs the binding's place when the frame's own
/// facts find it. [`taker_sources`] returns that place beside the sources.
/// `find` supplies the lookup.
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

/// Whether the number that a frame of one list states holds its request
/// under `spec`: the spec names a target source, a binding takes the
/// frame, and the profile that reads the number for the frame at `phase`
/// is the plain hash ring
/// ([`Engine::names_worker_alone_at`](crate::engine::framework::Engine::names_worker_alone_at)).
/// Where that is a canary's profile alone, the canary is asked of the
/// frame's own facts, which its decision asks it by too: no spec that a
/// controller serves reaches that arm, since its check refuses a canary
/// that reads a ring by a place of its own. It is the word
/// of a pair's sides ([`sides_named`]) for a frame of one list, and a
/// host's own call asks its request the same. A frame that it does not
/// hold is decided as one that states no number: it names its entry and
/// takes its estimate. Its host states the number as the request carries
/// it, and may have read it under another spec. The frame finds its
/// binding by its model or, where a binding matches by a fact of the
/// request, by the frame's own facts ([`taker_sources`]).
///
/// Out of line and cold: a frame that states no number asks nothing.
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

/// The key sources of the binding that takes `frame`'s request at `phase`
/// under `spec`, which a number the frame states was read off: by the
/// lookup its asking host read it by
/// ([`InProcess::place_asked`](crate::engine::in_process::InProcess::place_asked)).
/// The model's own lookup answers first, and reads no list of the frame.
/// Where it finds no one binding, under a document a binding of which
/// matches by a fact of the request, the frame's own facts find the
/// binding ([`found_by`], which `find` asks), and its place is answered
/// beside its sources. That lookup by the frame runs only if the spec
/// names a target source. It uses the whole prompt. A request that finds
/// no binding reads no source.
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

/// Whether the decode call `taken` asks again a decode its request names:
/// its frame names its worker (`DecideRequest.named_worker`), and the
/// decode side of the pair's binding reads that number under the spec the
/// call is decided under ([`sides_named`]). Such a call is refused as one
/// whose decode never stood chosen, and its gateway sends the decode the
/// pair's first decision named. A decode decided again is picked by the
/// pair's routing value, off the worker the request names: a host's own
/// process refuses the same call
/// ([`Placement::decode_again`](crate::tracking::Placement::decode_again)).
///
/// The call is judged by the spec that decides it at the call
/// ([`deciding`]), whatever spec decided the pair's first frame and
/// whatever that decision counted: the lease on file keeps no word of
/// either. That spec is `world`'s own, and for a frame that names a
/// profile the one `world`'s engine holds for the name: a pair's first
/// frame is held to its number by the named profile's sides, and its
/// decode call is judged by the same sides. A name the frame's binding
/// cannot take names no decode here: the call is declined where it is
/// decided. A call whose frame leaves the number out is decided again as
/// any pair's decode.
///
/// The binding is the one that takes the call's own request under that
/// spec ([`sides_named`]). A call that finds no binding reads no source.
/// If its spec names no target or its decode side does not use the plain
/// hash ring, it is decided again as a call that leaves the number out.
/// Its pair's first frame may have named a worker. Under a spec that
/// matches by a fact of the request, a host's own asking call sends no
/// later decode when its pair names the decode
/// ([`InProcess::place_asked`](crate::engine::in_process::InProcess::place_asked)).
/// The frame's lists are read onto `buffers` for that find alone: a call
/// whose model one binding answers for reads none of them here.
///
/// A frame that names no worker pays one test of the number.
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

/// The record of the lease a pick asks on `side`, as the store takes it: a
/// credit on the pick's first target, dated on the engine's own clock at
/// the decision's first read, with the dispatch span that runs from it.
/// The store mints its id, and writes the mark of a pair's lease where it
/// files one.
///
/// The record keeps what the pick states of its first target
/// ([`Pick::overlap`]) where a count of sends of the decision's document
/// credits a send's remainder: the dispatch the file tells later is lent
/// it, and a single's end behind that dispatch. The count takes that send
/// less what the worker holds, and its end gives the same back, as under
/// a host that holds its decisions. Under any other document it keeps
/// none, and a dispatch is lent the pick it always was. A lease issued
/// under a document that credits nothing is told whole, also behind a
/// later document that credits.
///
/// Inline in both issues: a single's issue stays the code it was before a
/// pair's shared the record with it.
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

/// Files the lease of `decision`'s pick, one a decision, ahead of the read
/// that lets its answer leave: a credit on the pick's first target, minted
/// and filed by the store under `term`, the fence's at the decision's
/// first read, at that read's instant. The lease books its target's count
/// of the leases on file, and the document's stages are told of it under
/// the store's hold of the file's turn. `None` for a shed, which files
/// none.
///
/// A keyed pick files a lease that counts for its key
/// ([`MemoryStore::issue_keyed`]), under any sessions rule and under
/// none: one request more of its session stands on its target until the
/// lease leaves the file. The store moves that count onto the target's
/// worker object, as a gateway's load guard counts every request that
/// carries a key. A decision reads it there: the key's own requests under
/// an in-flight cap, and the keys with a request in flight where a rule
/// or a scorer places by the fewest.
///
/// The binding's shadow is counted behind a filing that stands, and behind
/// a shed all the same. A filing the store refuses counts none.
///
/// A pick the binding's sessions rule keeps from the profile is filed under
/// that word ([`LeaseRecord::untold`]), read off the decision in hand
/// ([`lease_events::stages_hear`]). No stage hears its issue, and the store
/// reads the word where it tells the lease's dispatch.
///
/// What the decision left for its filing stands under the lease's number
/// from the filing on ([`refiled`]): the booking of a request that an
/// admission holds, which the decision kept under the request's seed, and
/// under a document that states a limit of tokens the word of its charge,
/// which waited with the deciding thread. Such a document asks every pick
/// for a word. A pick that booked nothing under any other document pays
/// the test of that alone: one test where the document turns no admission
/// on, and two where one is on.
///
/// A decision is tested and filed under the world it took: a pick that
/// world lists is filed with no further test, whatever a leave wrote
/// since, and its lease ends as any lease ends.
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
    // The stages hear of every pick but one the binding's sessions rule
    // keeps from the profile: that one's lease is filed under the word.
    let hears = lease_events::stages_hear(decision, Side::Single);
    let record = LeaseRecord {
        untold: !hears,
        ..record_of(front, taken, term, (pick, first), Side::Single, sized)
    };
    // A request that booked its part on an admission's load limits keeps the
    // booking under its seed until its lease is filed ([`rebooked`]).
    // Under a document that states a limit of tokens, the word of a
    // request's charge waits with this thread until then ([`refiled`]).
    // No word of a pick says that a limit charged its request: under such
    // a document every pick is asked for one. The document's word is read
    // where the store tells the lease, and at a refusal: a pick that
    // booked nothing keeps no byte for it.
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
    // A pick the decision's world does not list takes the slower road
    // ([`filed_side`]): a member that joined behind that world is found
    // there, and a pick that is no member of the store is filed no lease.
    let listed = if world.lists(first.id) {
        Ok(())
    } else {
        filed_side(store, first.id, record.term)
    };
    // A keyed pick's lease counts for its key, whatever rule placed it and
    // whatever the rule did with the pin: one more of the key's requests
    // on the worker it lands on. A pick with no key reads no session.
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

/// At the filing of a pick that keeps something for it, a single
/// request's or a pair's: a booking on an admission's load limits, where
/// `booked`, and under a document that states a rate limit of tokens the word
/// of what the rate limits charged the request. A pair's pick comes here at
/// its first side told ([`issue_pair`]).
///
/// The booking moves as behind any booked pick ([`rebooked`]). The word
/// waited with the thread that decided the request, this one, and under
/// no key ([`in_process::take_unfiled`]): a request's seed is its
/// gateway's to state, and two requests of one seed, decided on two
/// threads, would meet under it. It is taken here, once, whether or not a
/// lease stands. The engine keeps it under the number of the lease
/// `filed` from here
/// ([`Admitted::charged`](crate::engine::framework::admission::Admitted::charged)):
/// the end that the file tells of that lease trues the limits up by it,
/// and a release takes it untrued ([`lease_words`]). The word of a pick
/// that is filed no lease ends here: its request keeps its charge.
///
/// So the thread holds no word behind a filing, and a pick whose decision
/// left none finds none. A frame that faults ahead of its filing leaves
/// none either: its deciding thread takes the word where it counts the
/// fault ([`faulted`]).
///
/// The file tells the lease here first, ahead of its stages. So a stage's
/// call that unwinds the filing leaves the word under a lease on file,
/// and that lease's release ends it.
///
/// Out of line and cold: a pick that keeps neither holds no part of it.
///
/// [`lease_words`]: super::lease_words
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

/// At the filing of a pick whose request booked its part on an
/// admission's load limits. The decision kept that booking under the request's
/// seed. It stands under the number of the lease `filed` from here, where
/// the words the file tells of the lease end it ([`lease_words`]). A pick
/// that was filed no lease books no part from here, on either pool of a
/// pair's.
///
/// The file tells the lease here first, ahead of its stages. So a stage's
/// call that unwinds the filing leaves the booking under a lease on file,
/// and that lease's release ends it.
///
/// Under a document whose admission may put a placed request out, the
/// request that the admission step passed waited with this thread for the
/// filing ([`in_process::take_offered`]). It is taken here, once, whether
/// or not a lease stands, and the engine keeps it under the lease's number
/// from here: the word of the lease's send lists it ([`lease_words`]). Such
/// a request stands booked, so its pick comes here. A booked pick under any
/// other document pays one test of the word.
///
/// Out of line and cold: a pick that booked nothing holds no part of it.
///
/// [`lease_words`]: super::lease_words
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

/// The test of `target`, a side of a decision's pick that the decision's
/// world does not list, by the store's lookup
/// ([`MemoryStore::lists`]): the world that stands. A member that joined
/// behind the decision's world is found there, and its lease books its
/// count as any other's does. A target that lookup does not
/// list either is no member of the store. The worker objects list such a
/// target inside a removal, behind the store's write and ahead of the
/// object's end. A decision that read the world of that write takes no
/// such target ([`taken_of_members`]). An issuer meets one under an older
/// world that did not list the worker yet, and where the store's table
/// was written around the holder.
///
/// A side that is issued on no member is refused ([`no_member`]), and
/// nothing is filed for it. A pair's decode that is filed chosen books
/// nothing, and its issuer asks no test of it.
///
/// Out of line and cold: a side the decision's world lists holds no part
/// of it. Its issuer tests that world's answer and nothing more, and
/// reads the term off the record it built on this road alone.
#[cold]
#[inline(never)]
fn filed_side(store: &MemoryStore, target: WorkerId, term: u64) -> Result<(), LeaseRefused> {
    if store.lists(target) {
        Ok(())
    } else {
        Err(no_member(store, term))
    }
}

/// The refusal of a single's or a pair's side that is issued on no member
/// of the store ([`filed_side`]). The store's word on `term`, the
/// record's, comes first, read where an issue of this decider reads it:
/// under the turn of the decider's own file
/// ([`MemoryStore::acting_term`]). A store that stands under another term
/// refuses the pick by that, as it refuses a member's. Under the store's
/// own term the answer is [`LeaseRefused::NoMember`]. No id is minted for
/// the pick, so a term whose ids are spent is not told of it.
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

/// Files the two leases of a pair's pick, as [`issue`] files a single's:
/// a lease a side under the one id the store mints, one record and one
/// write of the file. The prefill side's is a single's but for its side,
/// and the decode side's stands beside it on the first target's decode,
/// under the request's session of the decode phase. Each side that is
/// issued books its own worker's count as a single's lease books its
/// target's, and the document's stages are told once a side that is
/// issued, the prefill's first. `Ok` is the prefill side's lease, then the
/// decode side's where it was issued; `None` for a shed, which files none.
///
/// A side the binding's sessions rule keeps from the profile is filed under
/// that word, as a single's pick is ([`issue`]): the prefill side's on the
/// record ([`LeaseRecord::untold`]), the decode side's with that side
/// ([`DecodeSide::untold`]), each read off the decision in hand
/// ([`lease_events::stages_hear`]). No stage hears such a side's issue, and
/// the other side of the pair is told whole.
///
/// A frame that states that its decode is sent later
/// (`DecideRequest.decode_later`) files the decode side chosen: the side
/// holds the pick's decodes and books nothing, and no stage hears of it
/// until a decode call issues it ([`issue_decode`]) or a dispatch names it.
/// Its answer carries the prefill side's lease alone.
///
/// What each side's shadow said beside the pair is counted as a single's
/// shadow is ([`issue`]): behind a filing that stands, and behind a shed
/// all the same. A filing the store refuses counts none. Each side's lease
/// states its own session verdict: the
/// prefill's the pick's, and the decode's the one the pick's first target
/// states of its decode, which the store keeps with the side.
///
/// A pair's lease counts for each side's key
/// ([`MemoryStore::issue_decided_pair`]), under any sessions rule and under
/// none, as a single's keyed pick does ([`issue`]): one request more of a
/// side's session stands on the side's worker while the side lives. A
/// rule or a scorer that places by the fewest keys reads a pair's keys
/// there. A decode call's side counts the key its own frame states
/// ([`issue_decode`]), whatever the pair's first frame stated.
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
    // The stages hear of each side but one the binding's sessions rule
    // keeps from the profile: that side is filed under the word.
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
    // Each side is tested as a single's pick is, and a side that is
    // issued on no member is refused as that one is ([`filed_side`]):
    // nothing is filed for either side. The store books none for a side
    // filed chosen, and no test is asked of it: the dispatch that names it
    // books its worker.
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
    // Each side's issue is told where its own word, as filed above, says
    // that its stages hear: the decision is asked once a side. The counts
    // of sends take a decode side there too, ahead of the stages
    // ([`Engine::decode_issued`]): its dispatch frame counts no more. A
    // count enters a rank it does not know where the standing world lists
    // the worker, so an issue behind a removal enters none.
    let (prefill_untold, decode_untold) = (record.untold, side.untold);
    // A held pair's booking stands under its request's seed until its
    // lease is filed ([`rebooked`]). Under a document that states a limit
    // of tokens, the word of a pair's charge waits with this thread until
    // then ([`refiled`]). The document's word is read where the store
    // tells the lease, and at a refusal, as for a single's pick
    // ([`issue`]).
    let booked = pick.targets.booked();
    let keeps = || booked || stages.admitted().is_some_and(|on| on.trues_up());
    let told = |lease: &Lease| {
        if lease.side != Side::Decode && keeps() {
            // Ahead of every stage, at the first side told. The second
            // finds the booking moved and the word taken, and asks for
            // neither: a booking it found under the seed would be another
            // request's.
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
                    // The counts of sends hold the decode from here, so
                    // its part of the booking ends behind them: a load limit
                    // reads the decode twice for an instant, and never in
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

/// The decision of a decode call's frame, in the world of one load as
/// [`decide_pair`] takes it: the pair's decode decided again behind the
/// prefill its lease holds. `held` is the store's answer for the lease the
/// call names ([`MemoryStore::held_pair`]): the held prefill's worker, then
/// the decode the lease's first decision chose for the target that
/// prefill's dispatch took. A decode profile that keeps its pick answers
/// that decode again while its filters keep it.
///
/// Then comes the claim that first decision made for the decode side: its
/// key and its worker. A call that claims another decode under that key
/// takes the key with it at its dispatch.
///
/// Then comes the instant the lease was issued at. A claim the call makes
/// for its key is dated by it, as each word of the side it issues is.
///
/// Then comes the word that first decision filed of the decode side:
/// whether its sessions rule keeps the side from the profile. The call's
/// decision keeps that word where it names the same decode.
///
/// Then comes whether the binding's canary decided the pair, as that first
/// decision said it. The call's decode follows it and asks the canary
/// nothing, whatever the call's own frame states: a pair its canary took
/// runs the canary's decode profile, as the document in force names it,
/// and a pair the canary left runs the binding's own.
///
/// Last in `held` comes that first decision's word of the row of the held
/// prefill ([`row_word`]), `0` where the lease says none. Where the engine
/// would be asked and the prefill list lends that prefill under another
/// word, the row was written again since the prefill was sent: a patch of
/// its labels, or a registration that moved a fact. Its pair classes are
/// then no more the ones the pair's first decision paired by. The call
/// takes no worker and asks no stage. It is shed under the engine's own
/// name for a held prefill that left its list, and its gateway sends the
/// decode that first decision named. A lease that says no word is shed
/// the same way, whatever the row reads. A pair that a new leader laid
/// from its gateway's page is one: a page states no word of a row, so
/// nothing says by which facts the pair's first decision paired it.
///
/// The decode side's list alone is the asking gateway's to take, by its
/// reach, wires and standing vetoes: the held prefill was sent already, and
/// the engine finds it in its list wherever it stands. The answers come in
/// a pair's order, for the one side. A model the registry holds no worker
/// of, and one with no decode, are decided over no worker. Else a gateway
/// whose wires or whose subset hint of 0 take every decode it dials is shed
/// under that stage. Else a gateway that dials no decode is decided over no
/// worker. Only then is the engine asked, and it alone looks for the held
/// prefill: a call whose prefill left its list is shed under one of the
/// answers above where one holds, and under the engine's own name for it
/// otherwise. The request reads the reports of `loads` where a pair's
/// first decision is given it ([`hands_reports`]).
///
/// A decode profile with a stage that may refuse by a report of leases is
/// decided behind an apply of what waits at the files of leases, where the
/// decider lent its place. The word asked is the decode phase's, which
/// holds the pair's decode profile's: no stage of the prefill's profile
/// runs at the call, so none of its can refuse.
///
/// A hard demand the call's frame states holds the decodes, whole: the
/// engine's decision judges them, and no prefill. The lease keeps no
/// demand, so a call states its request's again.
///
/// `Ok` is the decision with what its side's lease takes of the frame
/// ([`DecodeBooked`]).
///
/// The decode side's shadow is asked where the engine is asked over the
/// decodes the gateway dials, and nowhere else: a call answered ahead of
/// that lends no room, and its words stand empty.
///
/// # Errors
///
/// [`DecisionRefused::Faulted`] where the decision panicked: the engine
/// caught it and counted it.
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
    // The call states its request's name again: its lease keeps none. The
    // pair's binding is found at its prefill, as at its first frame. A
    // name that binding cannot take declines the call, and the decode its
    // first decision chose stands.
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
    // The target the pair holds: its prefill, and the decode its first
    // decision chose for it, under that decision's word of the side. A
    // decode decided again keeps the word where it names that decode,
    // and follows the decision's word of the canary.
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
    // Read once, behind the world and ahead of every read of a list or a
    // worker below: the order [`taken_of_members`] holds a decision by.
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
            // list's records index its id: the test of its row walks no
            // list.
            let placed = |lent: LentList<'_>| {
                let prefills = front.members_of(lent).records(spec, front.clock());
                prefills.place_of(prefill)
            };
            let decided = match taken_of(decode_places, joins, leaving, list, asking, vetoes) {
                // The engine would be asked, and the held prefill's row was
                // written again since the prefill was sent, or the lease
                // says no word of it. The answer is the engine's own for a
                // held prefill that left its list, and no stage is asked.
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
    /// The pick is no member of the store ([`filed_decode`]). That is no
    /// refusal of the call: the pick goes on with no lease, as a single's
    /// does ([`LeaseRefused::NoMember`]).
    NoMember,
}

/// [`filed_side`] for a decode call's pick: the test of `target`, a
/// decode the decision's world does not list, by the store's slower
/// lookup. A decode that lookup does not list either is no member of the
/// store, and nothing is issued for it. The lease's own test is run
/// again first ([`MemoryStore::decode_refused`]), as the file runs it at
/// an issue: a lease that moved under the decision refuses the call under
/// its own reason, whatever was picked.
///
/// Out of line and cold: a decode the decision's world lists holds no
/// part of it.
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

/// Files a decode call's pick under `lease`, the pair's own lease, and
/// tells the engine, under one hold of the file: the decode side on the
/// pick's first decode, under the request's session of the decode phase,
/// booking that decode's count. The side keeps the call's own session
/// verdict, in place of the one its first decision stated, and the call's
/// own word of whether its stages hear of it ([`DecodeSide::untold`]): a
/// side the rule keeps from the profile is filed and no stage is told.
/// The side's lease comes with its issue's count, for an answer that does
/// not leave ([`MemoryStore::unissue_decode`]). `None` for a shed, which
/// files none.
///
/// A pick that is no member of the store is issued nothing, as a single's
/// is filed nothing ([`issue`]), behind the lease's own test
/// ([`filed_decode`]).
///
/// The engine told is the one of the lease's own generation ([`issuing`]):
/// behind a reload the engine of this instant decided the side, and of
/// its stages the ones it kept hear of the lease. The issue is dated at
/// this call
/// ([`issued_later`]). A stage that panics there is held and counted, as
/// under a report, and the caller still gets the pick the file holds.
///
/// What the decode side's shadow said beside the decode decided again is
/// counted as a pair's two words are ([`issue_pair`]): behind an issue of
/// the side that stands, and behind a shed all the same. An issue that is
/// refused counts none.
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
    // The decode is tested as a single's pick is. A decode that is no
    // member of the store is issued nothing, behind the lease's own test
    // ([`filed_decode`]).
    if !world.lists(chosen.decode_id) {
        filed_decode(store, taken, lease, chosen.decode_id)?;
    }
    let told = |lease: &Lease| {
        if !hears {
            return;
        }
        // The counts of sends of the engine in force take the side where
        // its issue is told, dated as that issue is and whatever stages
        // stand to hear it ([`Engine::decode_issued`]): its dispatch frame
        // counts no more. A rank the count does not know is entered as a
        // pair's first issue enters it ([`issue_pair`]).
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
    // A count of sends took the side at this issue where its stages hear
    // of it, and there alone the decodes' part ends behind it. A side its
    // sessions rule keeps from the profile is counted at its dispatch: its
    // part books on until the file tells that word. The side's word is
    // asked last: a document with no admission asks what it asked before.
    if let Some(admitted) = stages.admitted().filter(|_| issued.is_ok()) {
        if hears {
            decode_taken(stages, lease);
        }
        // The call issued the chosen decode. Under a document that states
        // a limit of tokens the word of the pair's charge waits from here
        // for the pair's next word: the decode's own end takes it and
        // trues the limits up, and a call whose issue is taken back
        // leaves it with the decode, chosen again ([`decode_unasked`]).
        // No word of the lease is told between the issue and this move:
        // a served controller hands a decode call to the decider of its
        // lease's file, and while that thread is at work there no other
        // thread applies a report at the file.
        if admitted.trues_up() {
            admitted.asked(Key::Lease(lease.0));
        }
    }
    let issued = issued.map_err(DecodeUnissued::Lease)?;
    front.count_sides(said, true);
    Ok(Some(issued))
}

/// Behind the issue of a pair's decode side that its stages hear of,
/// under a document with an admission: the booking the pair's lease keeps
/// ends on the decodes' load limits. The issue is where a count of sends takes
/// the decode.
///
/// A decode issued with its prefill is taken at the pair's filing, behind
/// the counts ([`issue_pair`]). A pair that sends its decode later books
/// that part while the decode stands chosen, and its decode call's issue
/// ends it ([`issue_decode`]). A side that its sessions rule keeps from
/// the profile is not taken here, at either issue: no count of sends
/// holds it yet. Its part books on to its dispatch, where the admissions'
/// own count takes the send and the file's teller ends the part behind
/// that word ([`lease_words`]). A lease that keeps no booking ends
/// nothing.
///
/// An issue that is taken back, where its answer does not leave, books
/// that part no more. The file tells the take-back as the side's release,
/// which ends what a kept side's issue left booked. A decider that takes
/// its own issue back tells no word through the file, and ends that part
/// by this function (`decision_slots::take_back`): the lease may leave
/// the file at that write. The decodes' load limits read one decode too few
/// from there. Where the side's stages hear its issue, they do so until
/// the pair's next decode call or its end. A kept side's next issue is
/// counted nowhere and books nothing again: its load limits read one too few
/// until that side's dispatch, or the pair's end.
///
/// [`lease_words`]: super::lease_words
///
/// Out of line and cold: an issue under a document with no admission
/// holds no part of it.
#[cold]
#[inline(never)]
pub(super) fn decode_taken(stages: &Engine, lease: LeaseId) {
    if let Some(admitted) = stages.admitted().filter(|admitted| admitted.holds()) {
        admitted.unbook(Key::Lease(lease.0), lease_events::DECODE_POOL);
    }
}

/// Behind the filing of a pair whose decode stands chosen, under a
/// document that states a limit of tokens: the word of the pair's charge,
/// which the filing moved under the lease's number ([`rebooked`]), stands
/// apart from here ([`Admitted::stands_chosen`]). The side goes by its own
/// dispatch or by a decode call, and the prefill's last word ends the word
/// of a pair whose decode never went. A document that states no limit of
/// tokens keeps no word, and nothing moves.
///
/// Out of line and cold: a pair that keeps neither a booking nor a word
/// holds no part of it.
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
