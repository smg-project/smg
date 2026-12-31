//! One `Decide` frame decided by the engine's in-process front, under the document of the world it
//! read, whatever document the store applies meanwhile.

pub(super) mod filing;

use std::{
    cell::Cell,
    mem,
    sync::{
        atomic::{fence, Ordering},
        Arc,
    },
    time::Instant,
};

use rustc_hash::FxHashMap;
use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot, UNKNOWN_MODEL_ID};

use super::{
    decision_slots::{DecisionCall, Part},
    frame_request::{EntryRequest, FrameRequest},
    gateway_places::{
        Asking, GatewayPlaces, Held, Joins, Listed, StalledDigest, StalledEngineLookup,
        StalledTrack, Taken,
    },
    wire::{spent_keys, Checked, FrameLists, ItemsPlaced, Lists},
};
use crate::{
    document::{spec::AppliedSpec, KeySources},
    engine::{
        decision::{
            shed, Decision, DecodePlacing, Pair, PairSide, Pick, ShedReason, Target, PREFILL_GONE,
            PROFILE_OVERRIDE, TARGET_WORKER,
        },
        decision_engine::DecisionRefused,
        explain::shadow::Shadowed,
        framework::{EncodeItems, EncodePlaced, HardRetryNeeds, NumberHolds},
        in_process::{
            self,
            named_worker::{self, Reached, ReachedPair},
            Asker, Loaded, PoolMembers, WorkerLists,
        },
        records::PoolRecords,
        view::{
            contains_sorted_u32, EngineIndex, HardExclusions, Identity, KeyedDigest, MaskDigest,
            Phase, RequestFacts, Role, Session, WorkerId,
        },
        EncodeLists, LentList, PairLists,
    },
    policies::consistent_hashing::LentRing,
    stages::lifecycle::Lifecycle,
    store::{
        memory::HeldPair,
        snapshot::{GatewayVetoes, StandingVeto},
        MemoryStore, StoreSnapshot,
    },
    worker_host::{reach::ListReach, Members, Objects, OpenAdmission, RowLent},
};

#[derive(Debug, Default)]
pub(crate) struct FrameBuffers {
    lists: Lists,
    /// Empty between frames: an item's key borrows its frame.
    keys: Vec<Identity<'static>>,
    placement: PlacementBuffers,
}

#[derive(Debug, Default)]
struct IndexModels([String; 2], u8);

impl IndexModels {
    #[inline(always)]
    fn clear(&mut self) {
        self.1 = 0;
        self.0[0].clear();
        self.0[1].clear();
    }

    #[inline(always)]
    fn note(&mut self, frame: &Checked, a: Option<&Arc<dyn Worker>>, b: Option<&Arc<dyn Worker>>) {
        if frame.token_block_size() == 0 {
            return;
        }
        let req = frame.model();
        let first = a.map(|w| w.model_id());
        let second = b.map(|w| w.model_id()).filter(|&m| Some(m) != first);
        for model in first.into_iter().chain(second) {
            if model != req {
                self.0[usize::from(self.1)].push_str(model);
            }
            self.1 += 1;
        }
    }
}

#[derive(Debug, Default)]
struct PlacementBuffers {
    places: GatewayPlaces,
    decode_places: GatewayPlaces,
    encoder_places: GatewayPlaces,
    joins: Joins,
    placed: EncodePlaced,
    index_models: IndexModels,
    excluded_places: Vec<u32>,
    excluded_engines: Vec<u32>,
    stalled_by_engine: FxHashMap<u32, MaskDigest>,
    stalled_places_by_engine: FxHashMap<u32, Vec<u32>>,
}

type Deciding<'w> = (Loaded<'w, 'w>, &'w AppliedSpec, Option<u32>, bool);

impl FrameBuffers {
    #[inline(always)]
    pub(crate) fn index_models<'a>(&'a self, requested: &'a str) -> (&'a str, Option<&'a str>) {
        let IndexModels(names, count) = &self.placement.index_models;
        let at = |i: usize| {
            if names[i].is_empty() {
                requested
            } else {
                &names[i]
            }
        };
        (at(0), (*count == 2).then(|| at(1)))
    }

    #[inline(always)]
    fn deciding<'w>(
        &mut self,
        world: &'w StoreSnapshot,
        objects: &Objects<Members>,
        taken: &DecisionCall<'_, Checked>,
        (phase, paired): (Phase, bool),
        known_held_tokens: Option<u32>,
    ) -> Option<Deciding<'w>> {
        self.placement.index_models.clear();
        let front = world.front();
        if !taken.request.names_profile() {
            return Some((front, world.spec(), None, false));
        }
        named_front(
            front,
            objects,
            taken,
            (phase, paired),
            known_held_tokens,
            &mut self.lists,
        )
    }

    fn read<'a>(&'a mut self, frame: &'a Checked) -> (FrameLists<'a>, &'a mut PlacementBuffers) {
        (self.lists.of(frame), &mut self.placement)
    }

    fn with_items<T>(
        &mut self,
        frame: &Checked,
        decide: impl FnOnce(EncodeItems<'_>, &mut Self) -> T,
    ) -> T {
        let keys = frame.item_keys(mem::take(&mut self.keys));
        let decided = decide(frame.items(&keys), self);
        self.keys = spent_keys(keys);
        decided
    }

    pub(crate) fn answered(
        &self,
        request: Box<Checked>,
        decision: &Decision,
    ) -> (Vec<u8>, Option<ItemsPlaced>) {
        request.into_answer(decision, &self.placement.placed)
    }
}

#[derive(Debug)]
pub(crate) struct Booked {
    session: Session,
    tokens: u32,
    said: Option<Shadowed>,
}

#[derive(Debug)]
pub(crate) struct PairBooked {
    said: [Option<Shadowed>; 2],
    session: Session,
    decode_session: Session,
    tokens: u32,
    prefill_row: u64,
    held_tokens: u32,
    named: bool,
}

/// No row's word equals it, so the pair's decode call is refused.
const ROW_MOVED: u64 = u64::MAX;

/// The word is the row's revision plus one, so no word is `0`, a lease's "none"; [`ROW_MOVED`]
/// where another object stands for the row; `None` where the list lends no worker under the id.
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

/// A lease that says no word is refused too; a prefill the list lends no more is not refused here:
/// the engine answers it.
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

#[cold]
#[inline(never)]
fn named_front<'w>(
    front: Loaded<'w, 'w>,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    (phase, paired): (Phase, bool),
    known_held_tokens: Option<u32>,
    lists: &mut Lists,
) -> Option<Deciding<'w>> {
    let frame = taken.request;
    let read = lists.of(frame);
    let mut maker = FrameRequest::new(frame, &read, taken.left, WorkerLists::None);
    let mut estimated = None;
    let spec = front.deciding_spec();
    if spec.engine().matches_by_estimate() {
        let target_honored = || {
            frame.named_worker().is_some()
                && if paired {
                    let find = || found_by(spec, frame, &read, Phase::Prefill);
                    sides_named(spec, frame, find).0 != [false; 2]
                } else {
                    held_alone(spec, frame, &read, phase)
                }
        };
        let held_tokens = if let Some(known) = known_held_tokens {
            known
        } else if target_honored() {
            0
        } else if let Some(generation) = ready_generation_of(objects, frame.model()) {
            let role = phase.role();
            let lent = objects.lent(&generation, role);
            let members = front.members_of(lent);
            let depth = frame.hashes_read(spec);
            let asker = taken.asker();
            estimate_held(front, members, (frame, &read, depth), &asker, taken.now)
        } else {
            0
        };
        estimated = Some(held_tokens);
        maker = maker.estimated(held_tokens);
    }
    let (named, accepted) = front.naming(&maker, phase, frame.named_profile())?;
    if let Some(generation) = ready_generation_of(objects, frame.model()) {
        for role in [Role::Single, Role::Prefill, Role::Decode, Role::Encode] {
            front.members_of(objects.lent(&generation, role));
        }
    }
    Some((named, named.deciding_spec(), estimated, accepted))
}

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
    let under = buffers.deciding(world, objects, taken, (phase, false), None);
    let Some((front, spec, mut already_estimated, _)) = under else {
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
    let (read, placement) = buffers.read(frame);
    let PlacementBuffers {
        places,
        joins,
        index_models,
        excluded_places,
        excluded_engines,
        stalled_by_engine,
        stalled_places_by_engine,
        ..
    } = placement;
    let over_none = || FrameRequest::new(frame, &read, left, WorkerLists::None);
    let has_native_exclusions =
        frame.native_realtime() && (!frame.tried().is_empty() || !frame.tried_engines().is_empty());
    let check_rank_totals = has_native_exclusions && !world.gateway_vetoes(gateway).is_none();
    let (leaving, generation, list_rev, rank_mismatch) = leaving_then_generation(
        (store, world),
        objects,
        model,
        spec.engine().keeps_loads(),
        check_rank_totals,
    );
    #[cfg(test)]
    tests::after_pinned_generation();
    let (decision, said) = match generation.as_ref() {
        Some(generation) => {
            let lent = objects.lent(generation, role);
            index_models.note(frame, lent.workers.first(), None);
            let members = front.members_of(lent);
            let records = members.records(spec, front.clock());
            let reach = objects.reach(generation, role);
            let vetoes = (world.gateway_vetoes(gateway), generation, now);
            let asking = Asking::of(gateway, frame);
            let list = (reach, records);
            let named_honored = frame
                .named_worker()
                .filter(|_| held_alone(spec, frame, &read, phase));
            let mut cached_retry_needs = None;
            let mut resolve_retry_needs = || {
                *cached_retry_needs.get_or_insert_with(|| {
                    if !has_native_exclusions || named_honored.is_some() {
                        return HardRetryNeeds::default();
                    }
                    let initial_estimated = already_estimated;
                    spec.engine().hard_retry_needs_for(
                        model,
                        phase,
                        || {
                            let mut facts = frame.facts(&read, 0, 0);
                            if let Some(held) = initial_estimated {
                                facts.held_tokens = held;
                            }
                            facts
                        },
                        |_| {
                            let asker = taken.asker();
                            *already_estimated.get_or_insert_with(|| {
                                estimate_held(front, members, (frame, &read, depth), &asker, now)
                            })
                        },
                    )
                })
            };
            let (projected, stalled_digest) = taken_of_digest(
                places,
                joins,
                leaving,
                rank_mismatch,
                list,
                asking,
                vetoes,
                || {
                    let place_engines = records.place_engines();
                    let need_named_engines = named_honored.is_some()
                        && has_native_exclusions
                        && !frame.tried_engines().is_empty()
                        && !place_engines.is_empty();
                    let need_stalled_digest = resolve_retry_needs().stalled_digest;
                    if !need_stalled_digest && !need_named_engines {
                        return None;
                    }
                    let fixed = records.fixed();
                    if !frame.tried_engines().is_empty() && !place_engines.is_empty() {
                        Some(StalledTrack::ByEngine {
                            fixed,
                            place_engines,
                            by_engine: stalled_by_engine,
                            places_by_engine: need_named_engines
                                .then_some(stalled_places_by_engine),
                        })
                    } else {
                        Some(StalledTrack::TotalOnly { fixed })
                    }
                },
            );
            let decided = match projected {
                Taken::Held(held) => {
                    let list = WorkerLists::Single(lent);
                    let maker = FrameRequest::new(frame, &read, left, list);
                    let maker = maker.held_to(held.places, held.stalled, held.held);
                    let excluded = has_native_exclusions
                        .then(|| {
                            let retry_needs = resolve_retry_needs();
                            resolve_native_exclusions(
                                records,
                                joins,
                                held.places,
                                held.places_digest,
                                held.places_engines,
                                retry_needs,
                                now,
                                held.stalled,
                                retry_needs
                                    .stalled_digest
                                    .then_some(stalled_digest)
                                    .flatten(),
                                stalled_by_engine,
                                frame.tried(),
                                frame.tried_engines(),
                                excluded_places,
                                excluded_engines,
                            )
                        })
                        .flatten();
                    let maker = if excluded.is_some() {
                        maker.excluding(excluded.as_ref())
                    } else {
                        maker
                    };
                    let ring = lent_ring(
                        world,
                        (frame, &read),
                        objects,
                        generation,
                        spec,
                        (phase, already_estimated.unwrap_or(0)),
                    );
                    let has_canary = !frame.canary_ring_places().is_empty()
                        && spec.engine().canary_places_apart();
                    let canary_ring =
                        has_canary.then(|| objects.ring(generation, model) as &dyn LentRing);
                    let maker = maker.lending(ring).lending_canary(canary_ring);
                    let maker = if hands_reports(spec) {
                        maker.reading(loads)
                    } else {
                        maker
                    };
                    let asker = taken.asker();
                    let front = front
                        .for_ticket(asker.ticket, asker.gateway)
                        .for_list_revision(list_rev);
                    match named_honored {
                        None => {
                            let maker = maker.naming_entry(depth, spec.block_size());
                            if spec.engine().decides_apart() {
                                let asked = (frame, &read, depth);
                                decide_apart(
                                    front,
                                    members,
                                    asked,
                                    maker,
                                    &asker,
                                    now,
                                    already_estimated,
                                )
                            } else {
                                front.decide_without_lease_asked(&maker, &asker, now)
                            }
                        }
                        Some(number) => {
                            let named = Named {
                                number,
                                phase,
                                workers: &lent.workers[..],
                                records,
                                held,
                                hard_excluded: excluded.as_ref(),
                                joins,
                                stalled_digest,
                                stalled_places_by_engine,
                                read: &read,
                                asker,
                            };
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
    /// `0` where no decision of this thread took an estimate since the last [`estimate_taken`].
    static HELD_TOKENS: Cell<u32> = const { Cell::new(0) };
}

#[cold]
#[inline(never)]
fn estimate_held(
    front: Loaded<'_, '_>,
    members: &PoolMembers,
    (frame, read, depth): (&Checked, &FrameLists<'_>, usize),
    asker: &Asker,
    now: Instant,
) -> u32 {
    let mut facts = frame.facts(read, depth, 0);
    facts.now_micros = front.clock().micros(now);
    // A frame that states no block size reads the document's; the lookup counts by it, so it is
    // stated first.
    facts.block_size = facts.block_size_or(front.deciding_spec().block_size());
    let held = front.held_tokens_of_frame(members, &facts, asker);
    HELD_TOKENS.set(held);
    held
}

/// A deciding thread that keeps a sample takes it twice: ahead of the decision, so nothing of an
/// earlier frame waits, and behind it.
pub(super) fn estimate_taken() -> u32 {
    HELD_TOKENS.replace(0)
}

#[cold]
#[inline(never)]
fn decide_apart(
    front: Loaded<'_, '_>,
    members: &PoolMembers,
    asked: (&Checked, &FrameLists<'_>, usize),
    maker: EntryRequest<'_>,
    asker: &Asker,
    now: Instant,
    already_estimated: Option<u32>,
) -> Result<(Decision, Option<Shadowed>), DecisionRefused> {
    let engine = front.deciding_spec().engine();
    let decide = || {
        if engine.matches_by_estimate() {
            let estimate = || estimate_held(front, members, asked, asker, now);
            let held = already_estimated.unwrap_or_else(estimate);
            front.decide_without_lease_asked(&maker.estimated(held), asker, now)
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

fn files_booked<T>(decided: &Result<(Decision, T), DecisionRefused>) -> Option<u64> {
    let booked = |pick: &Pick| pick.targets.booked() && pick.targets.first().is_some();
    let (decision, _) = decided.as_ref().ok()?;
    let files = decision.pick().is_some_and(booked);
    files.then(|| decision.trace().seed)
}

#[inline(never)]
fn ring_under<'a, const HEADS: bool>(
    objects: &Objects<Members>,
    generation: &'a Members,
    spec: &AppliedSpec,
    (frame, read): (&Checked, &FrameLists<'_>),
    (phase, held_tokens): (Phase, u32),
) -> Option<&'a dyn LentRing> {
    let engine = spec.engine();
    let profiles = engine.ring_profiles_of(frame.model(), phase, || {
        let mut facts = frame.facts(read, 0, 0);
        facts.held_tokens = held_tokens;
        facts
    });
    let by_heads = || HEADS && engine.head_rule_of(profiles).is_some();
    if !engine.key_place_of(profiles) && !by_heads() {
        return None;
    }
    let ring: &dyn LentRing = objects.ring(generation, frame.model());
    Some(ring)
}

#[inline(always)]
fn lent_ring<'a>(
    world: &StoreSnapshot,
    (frame, read): (&Checked, &FrameLists<'_>),
    objects: &Objects<Members>,
    generation: &'a Members,
    spec: &AppliedSpec,
    at: (Phase, u32),
) -> Option<&'a dyn LentRing> {
    if frame.ring_places().is_empty() {
        return None;
    }
    let asked = (frame, read);
    if frame.names_profile() {
        return named_ring(world, objects, generation, spec, asked, at);
    }
    ring_under::<true>(objects, generation, spec, asked, at)
}

#[cold]
#[inline(never)]
fn named_ring<'a>(
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    generation: &'a Members,
    spec: &AppliedSpec,
    asked: (&Checked, &FrameLists<'_>),
    (phase, held_tokens): (Phase, u32),
) -> Option<&'a dyn LentRing> {
    let own = world.spec().engine();
    let (frame, read) = asked;
    let model = frame.model();
    let profiles = own.ring_profiles_of(model, phase, || frame.facts(read, 0, 0));
    if own.key_place_of(profiles) {
        return ring_under::<false>(objects, generation, spec, asked, (phase, held_tokens));
    }
    if own.matches_by_estimate() && own.estimates_binding(&frame.facts(read, 0, 0), phase) {
        if let Some(own_rule) = own.head_rule_of(profiles) {
            let engine = spec.engine();
            let chosen = engine.ring_profiles_of(model, phase, || {
                let mut facts = frame.facts(read, 0, 0);
                facts.held_tokens = held_tokens;
                facts
            });
            let ring: &dyn LentRing = objects.ring(generation, model);
            return (engine.head_rule_of(chosen) == Some(own_rule)).then_some(ring);
        }
    }
    ring_under::<true>(objects, generation, spec, asked, (phase, held_tokens))
}

#[cold]
#[inline(never)]
fn ignored_name_ring_matches(
    world: &StoreSnapshot,
    (frame, read): (&Checked, &FrameLists<'_>),
    over_none: &FrameRequest<'_>,
    est: u32,
) -> bool {
    let (own, model) = (world.spec().engine(), frame.model());
    let mut facts = frame.facts(read, 0, 0);
    let profiles = own.ring_profiles_of(model, Phase::Prefill, || facts);
    if own.key_place_of(profiles)
        || (own.matches_by_estimate() && own.estimates_binding(&facts, Phase::Prefill))
    {
        return true;
    }
    facts.held_tokens = est;
    let base = own.head_rule_of(own.ring_profiles_of(model, Phase::Prefill, || facts));
    let named = world
        .front()
        .naming(over_none, Phase::Prefill, frame.named_profile());
    let (Some(base), Some((named, _))) = (base, named) else {
        return false;
    };
    let named = named.deciding_spec().engine();
    let chosen = named.ring_profiles_of(model, Phase::Prefill, || facts);
    let (false, Some(rule)) = (named.key_place_of(chosen), named.head_rule_of(chosen)) else {
        return false;
    };
    let places = frame.ring_places().len();
    (!facts.session_key.is_none() && !facts.session_key_from_rid)
        || base.cuts_alike(rule, facts.prompt_tokens, facts.hash_kind, places)
}

fn generation_of(objects: &Objects<Members>, model: &str) -> Option<Arc<Members>> {
    let registry = objects.registry();
    if model == UNKNOWN_MODEL_ID {
        return Some(registry.global_generation());
    }
    registry.model_generation(model)
}

fn ready_generation_of(objects: &Objects<Members>, model: &str) -> Option<Arc<Members>> {
    let generation = generation_of(objects, model)?;
    objects.ready_generation(generation, || generation_of(objects, model))
}

/// The leaving count, then `model`'s generation: the other way round, a list could lend a worker
/// whose leave the count no longer shows. [`named_front`]'s earlier read decides nothing.
#[inline(always)]
fn leaving_then_generation<'a>(
    (store, world): Leaving<'a>,
    objects: &Objects<Members>,
    model: &str,
    keeps_loads: bool,
    check_rank: bool,
) -> (
    Option<Leaving<'a>>,
    Option<Arc<Members>>,
    Option<u64>,
    Option<WorkerId>,
) {
    let rank_mismatch_for = |r1: u64, r2: u64| -> Option<WorkerId> {
        if r1 == r2 && r1 & 1 == 0 {
            let epoch = r1 >> 1;
            let world_epoch = world.rank_epoch();
            if epoch == world_epoch {
                return None;
            }
            if epoch == world_epoch.saturating_add(1) {
                let wid = objects.last_resized_worker();
                if wid != 0 && objects.rank_epoch() == r1 {
                    return Some(WorkerId(wid));
                }
            }
        }
        Some(WorkerId(0))
    };
    if !keeps_loads && !check_rank {
        let mut leaving = objects.leaving().then_some((store, world));
        let Some(generation) = generation_of(objects, model) else {
            return (leaving, None, None, None);
        };
        let generation = objects.ready_generation(generation, || {
            leaving = objects.leaving().then_some((store, world));
            generation_of(objects, model)
        });
        return (leaving, generation, None, None);
    }
    let load = || {
        let leaving = objects.leaving().then_some((store, world));
        let r1 = check_rank.then(|| objects.rank_epoch());
        let rev1 = keeps_loads.then(|| objects.list_revision());
        let generation = generation_of(objects, model);
        if keeps_loads {
            fence(Ordering::SeqCst);
        }
        let rank_mismatch = r1.and_then(|r1| rank_mismatch_for(r1, objects.rank_epoch()));
        let list_rev = rev1.and_then(|rev1| {
            let rev2 = objects.list_revision();
            (rev1 == rev2 && rev1 & 1 == 0).then_some(rev1)
        });
        (leaving, generation, list_rev, rank_mismatch)
    };
    let (mut leaving, generation, mut list_rev, mut rank_mismatch) = load();
    let Some(generation) = generation else {
        return (leaving, None, list_rev, rank_mismatch);
    };
    let generation = objects.ready_generation(generation, || {
        let (next_leaving, next_gen, next_rev, next_rank) = load();
        leaving = next_leaving;
        list_rev = next_rev;
        rank_mismatch = next_rank;
        next_gen
    });
    (leaving, generation, list_rev, rank_mismatch)
}

#[inline(always)]
fn count_undialed(places: &GatewayPlaces, own: &Part) {
    let undialed = places.undialed();
    if undialed > 0 {
        own.undialed.fetch_add(undialed, Ordering::Relaxed);
    }
}

type Leaving<'a> = (&'a MemoryStore, &'a StoreSnapshot);

#[inline(always)]
fn taken_of<'a>(
    places: &'a mut GatewayPlaces,
    joins: &mut Joins,
    leaving: Option<Leaving<'_>>,
    (reach, records): (&'a ListReach, &PoolRecords),
    asking: Asking,
    (vetoes, of, now): (GatewayVetoes<'_>, &Arc<Members>, Instant),
) -> Taken<'a> {
    taken_of_digest(
        places,
        joins,
        leaving,
        None,
        (reach, records),
        asking,
        (vetoes, of, now),
        || None,
    )
    .0
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "routes gateway veto projection with separate departure and rank-digest mismatch guards"
)]
fn taken_of_digest<'a, 'b>(
    places: &'a mut GatewayPlaces,
    joins: &mut Joins,
    leaving: Option<Leaving<'_>>,
    rank_mismatch: Option<WorkerId>,
    (reach, records): (&'a ListReach, &PoolRecords),
    asking: Asking,
    (vetoes, of, now): (GatewayVetoes<'_>, &Arc<Members>, Instant),
    track_stalled: impl FnOnce() -> Option<StalledTrack<'b>>,
) -> (Taken<'a>, Option<StalledDigest>) {
    debug_assert_eq!(reach.worker_count(), records.len(), "one list");
    let ids = records.by_id();
    match leaving {
        None => places.taken_under_digest_with(
            joins,
            reach,
            asking,
            vetoes,
            Listed { of, ids },
            now,
            rank_mismatch,
            track_stalled,
        ),
        Some(leaving) => {
            let vetoes = vetoes.standing_among(ids, now);
            taken_of_members(
                places,
                leaving,
                (reach, records),
                asking,
                vetoes,
                track_stalled,
            )
        }
    }
}

#[cold]
#[expect(
    clippy::too_many_arguments,
    reason = "resolves compact tried place/engine ids and published projection/veto digests against the pool records"
)]
#[inline(never)]
fn resolve_native_exclusions<'a>(
    records: &'a PoolRecords,
    joins: &mut Joins,
    held_places: Option<&[u32]>,
    held_places_digest: Option<MaskDigest>,
    held_places_engines: Option<EngineIndex<'a>>,
    retry_needs: HardRetryNeeds,
    now: Instant,
    stalled: &[u32],
    stalled_digest: Option<StalledDigest>,
    stalled_by_engine: &FxHashMap<u32, MaskDigest>,
    tried: &[u64],
    tried_engines: &[u64],
    places: &'a mut Vec<u32>,
    engines: &'a mut Vec<u32>,
) -> Option<HardExclusions<'a>> {
    records.resolve_hard_exclusions(
        tried.iter().copied().map(WorkerId),
        tried_engines.iter().copied().map(WorkerId),
        places,
        engines,
    );
    // Keep `HardExclusions` present (even when empty) when either tried list was non-empty so a
    // stale retry at `attempt = 0` routes to `hard_retry_turns` without altering `attempt` (which
    // gates admission charging) or consuming a first-attempt round-robin pool turn.
    if places.is_empty() && engines.is_empty() && tried.is_empty() && tried_engines.is_empty() {
        return None;
    }
    let list_digest = retry_needs.turn_key.then_some(()).and_then(|()| {
        let digest = match held_places {
            Some(slice) => held_places_digest.or_else(|| records.hard_places_digest(slice))?,
            None => records.whole_digest(),
        };
        #[cfg(debug_assertions)]
        debug_assert_eq!(
            digest,
            match held_places {
                Some(slice) => MaskDigest::snapshot_places(records.fixed(), slice),
                None => MaskDigest::snapshot_all(records.fixed()),
            },
            "published projection digest must match fixed worker names"
        );
        Some(KeyedDigest::of(held_places, digest))
    });
    let excluded_digest = retry_needs
        .turn_key
        .then(|| records.excluded_digest(held_places, held_places_engines, places, engines));
    let stalled_digest = stalled_digest.map(|tracked| {
        if stalled.is_empty() {
            return KeyedDigest::of(held_places, MaskDigest::EMPTY);
        }
        let fixed = records.fixed();
        let place_engines = records.place_engines();
        let digest = match tracked {
            StalledDigest::Cached(key) => joins
                .stalled_digest_excluding(key, fixed, place_engines, stalled, places, engines, now)
                .unwrap_or_else(|| {
                    let hard = HardExclusions {
                        places,
                        engines,
                        ..HardExclusions::default()
                    };
                    match held_places {
                        Some(slice) => {
                            MaskDigest::from_admitted_places(fixed, slice, stalled, hard)
                        }
                        None => MaskDigest::from_admitted(fixed, stalled, hard),
                    }
                }),
            StalledDigest::Inline(mut digest) => {
                let single_rank = place_engines.is_empty();
                for &engine in engines.iter() {
                    if single_rank {
                        if stalled.binary_search(&engine).is_ok() {
                            if let Some(row) = fixed.get(engine as usize) {
                                digest.sub_row(row);
                            }
                        }
                    } else if let Some(&contrib) = stalled_by_engine.get(&engine) {
                        digest.sub_digest(contrib);
                    }
                }
                if !digest.is_empty() {
                    for &place in places.iter() {
                        let by_engine = if engines.is_empty() {
                            false
                        } else if single_rank {
                            contains_sorted_u32(engines, place)
                        } else {
                            place_engines
                                .get(place as usize)
                                .is_some_and(|engine| contains_sorted_u32(engines, *engine))
                        };
                        if !by_engine && stalled.binary_search(&place).is_ok() {
                            if let Some(row) = fixed.get(place as usize) {
                                digest.sub_row(row);
                            }
                        }
                    }
                }
                digest
            }
        };
        #[cfg(debug_assertions)]
        {
            let hard = HardExclusions {
                places,
                engines,
                ..HardExclusions::default()
            };
            let expected = match held_places {
                Some(slice) => {
                    MaskDigest::from_admitted_places_unchecked(fixed, slice, stalled, hard)
                }
                None => MaskDigest::from_admitted_unchecked(fixed, stalled, hard),
            };
            debug_assert_eq!(
                digest, expected,
                "adjusted stalled digest must match admitted stalled slice"
            );
        }
        KeyedDigest::of(held_places, digest)
    });
    let engine_slots = (!engines.is_empty())
        .then(|| records.engine_slots(held_places, held_places_engines))
        .flatten();
    Some(HardExclusions {
        places,
        engines,
        list_digest,
        engine_slots,
        excluded_digest,
        stalled_digest,
        written_stalled: false,
    })
}

#[cfg(test)]
thread_local! {
    pub(crate) static TAKEN_OF_MEMBERS_CALLS: Cell<usize> = const { Cell::new(0) };
}

/// The order holds: the holder counts the write, the store publishes, the object ends, the count is
/// let go; a decider loads its world, then reads in [`leaving_then_generation`]'s order.
#[cold]
#[inline(never)]
fn taken_of_members<'a, 'b>(
    places: &'a mut GatewayPlaces,
    (store, world): Leaving<'_>,
    (reach, records): (&'a ListReach, &PoolRecords),
    asking: Asking,
    vetoes: impl Iterator<Item = StandingVeto>,
    track_stalled: impl FnOnce() -> Option<StalledTrack<'b>>,
) -> (Taken<'a>, Option<StalledDigest>) {
    #[cfg(test)]
    TAKEN_OF_MEMBERS_CALLS.with(|n| n.set(n.get() + 1));
    let member = |id| world.lists(id) || store.lists(id);
    let vetoes = vetoes.inspect(|veto| {
        let id = records.ids().get(veto.place as usize);
        let listed = id.is_some_and(|&id| world.lists(id));
        debug_assert!(listed, "a veto names a member");
    });
    // The places of the workers that are no member. The ids go by place: the places rise.
    let left = (0_u32..).zip(records.ids()).filter(|&(_, &id)| !member(id));
    let hold = left.map(|(place, _)| StandingVeto { place, held: true });
    places.taken_digest_with(reach, asking, vetoes.chain(hold), track_stalled)
}

/// A request made with no keys (`keyed` false) books under no session, and its lease counts for
/// none.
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

struct Named<'a> {
    number: u32,
    phase: Phase,
    workers: &'a [Arc<dyn Worker>],
    records: &'a PoolRecords,
    held: Held<'a>,
    hard_excluded: Option<&'a HardExclusions<'a>>,
    joins: &'a mut Joins,
    stalled_digest: Option<StalledDigest>,
    stalled_places_by_engine: &'a FxHashMap<u32, Vec<u32>>,
    read: &'a FrameLists<'a>,
    asker: Asker,
}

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
        hard_excluded,
        joins,
        stalled_digest,
        stalled_places_by_engine,
        read,
        asker,
    } = named;
    let mut meeting = Vec::new();
    let demands = frame.demands().held_by(phase.role());
    let mut cut_engines = None;
    let cached_meeting = if !demands.is_none() && held.places.is_none() {
        let (unmet, cut) = records.held_to_cached(demands);
        unmet.map(|_| {
            cut.map(|(places, _, engines)| {
                cut_engines = engines;
                places
            })
        })
    } else {
        None
    };
    let (narrowed, counted) = if let Some(cut) = &cached_meeting {
        (true, Some(cut.as_deref().unwrap_or(&[])))
    } else if !demands.is_none()
        && held.places.is_some()
        && records
            .meeting(demands, held.places, &mut meeting)
            .is_some()
    {
        (true, Some(&meeting[..]))
    } else {
        (false, held.places)
    };
    let reached = if records.stands() {
        let proj_engines = if narrowed {
            cut_engines.or_else(|| counted.and_then(|c| records.hard_places_engines(c)))
        } else {
            held.places_engines
        };
        let need_stalled_engines = !narrowed
            && !held.stalled.is_empty()
            && hard_excluded.is_some_and(|h| !h.engines.is_empty())
            && !records.place_engines().is_empty();
        let stalled_engines = if need_stalled_engines {
            match stalled_digest {
                Some(StalledDigest::Cached(key)) => joins
                    .stalled_engine_places(key, records.fixed(), records.place_engines(), now)
                    .map(StalledEngineLookup::Tree),
                Some(StalledDigest::Inline(_)) => {
                    Some(StalledEngineLookup::Sorted(stalled_places_by_engine))
                }
                None => None,
            }
        } else {
            None
        };
        named_worker::reached_standing_with_hint(
            records,
            counted,
            proj_engines,
            Some(number),
            held.stalled,
            stalled_engines,
            hard_excluded,
            !narrowed,
        )
    } else {
        let hard = hard_excluded.copied().unwrap_or_default();
        let has_hard = hard_excluded.is_some();
        let place_engines = records.place_engines();
        let mut may = counted.map(|places| places.iter().copied().peekable());
        let mut stalls = held.stalled.iter().copied().peekable();
        named_worker::reached(workers, Some(number), |place, worker| {
            let taken = may
                .as_mut()
                .is_none_or(|may| may.next_if_eq(&place).is_some());
            let stalled = stalls.next_if_eq(&place).is_some();
            taken
                && !stalled
                && worker.is_available()
                && (!has_hard || {
                    let eng = place_engines.get(place as usize).copied().unwrap_or(place);
                    hard.admits(place, eng)
                })
        })
    };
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

/// Decisions under a stage that keeps reports read the snapshot kept on the engine after
/// `frame_loads::tell_engine` tells those stages, never the channel's newer snapshot directly.
fn hands_reports(spec: &AppliedSpec) -> bool {
    let needs = spec.needs();
    (needs.loads || needs.signal_cells) && !spec.engine().keeps_loads()
}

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
    buffers.with_items(taken.request, |items, room| {
        decide_sides(Some(items), store, world, objects, taken, room, loads, own)
    })
}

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
    let under = buffers.deciding(world, objects, taken, (Phase::Prefill, true), None);
    let Some((front, spec, already_estimated, accepted_name)) = under else {
        let none = PairBooked {
            said: [None; 2],
            session: Session::NONE,
            decode_session: Session::NONE,
            tokens: 0,
            prefill_row: 0,
            held_tokens: 0,
            named: false,
        };
        return Ok((declined(frame, world), none));
    };
    let model = frame.model();
    let depth = frame.hashes_read(spec);
    if frame.hashes() > depth {
        own.hashes_cut.fetch_add(1, Ordering::Relaxed);
    }
    let refuses = |phase| spec.engine().refuses_by_reports(model, phase);
    let by_reports = [Phase::Prefill, Phase::Decode].into_iter().any(refuses)
        || (items.is_some() && refuses(Phase::Encode));
    if let Some(place) = place.filter(|_| by_reports) {
        place.apply_waiting();
    }
    let keyed = items.is_some_and(|items| !items.keys.is_empty());
    let (read, placement) = buffers.read(frame);
    let PlacementBuffers {
        places,
        decode_places,
        encoder_places,
        joins,
        placed,
        index_models,
        ..
    } = placement;
    let over_none = || FrameRequest::new(frame, &read, left, WorkerLists::None);
    let (leaving, generation, list_rev, _) = leaving_then_generation(
        (store, world),
        objects,
        model,
        spec.engine().keeps_loads(),
        false,
    );
    let mut said = [None; 2];
    let mut held_tokens = 0;
    let (decision, _) = match generation.as_ref() {
        Some(generation) => {
            let side = |role| {
                let lent = objects.lent(generation, role);
                let records = front.members_of(lent).records(spec, front.clock());
                (lent, records, objects.reach(generation, role))
            };
            let (prefill, prefill_records, prefill_reach) = side(Role::Prefill);
            let (decode, decode_records, decode_reach) = side(Role::Decode);
            index_models.note(frame, prefill.workers.first(), decode.workers.first());
            if prefill_records.is_empty() || decode_records.is_empty() {
                front.decide_without_lease(&over_none(), now)?
            } else {
                let asking = Asking::of(gateway, frame);
                let vetoes = (world.gateway_vetoes(gateway), generation, now);
                let list = (prefill_reach, prefill_records);
                let prefills = taken_of(places, joins, leaving, list, asking, vetoes);
                let list = (decode_reach, decode_records);
                let decodes = taken_of(decode_places, joins, leaving, list, asking, vetoes);
                let encoders = if keyed {
                    let (_, records, reach) = side(Role::Encode);
                    let list = (reach, records);
                    taken_of(encoder_places, joins, leaving, list, asking, vetoes)
                } else {
                    Taken::Held(Held {
                        places: None,
                        places_digest: None,
                        places_engines: None,
                        stalled: &[],
                        held: &[],
                    })
                };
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
                                prepared_input: columns.prepared_input(),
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
                        let ring = lent_ring(
                            world,
                            (frame, &read),
                            objects,
                            generation,
                            spec,
                            (Phase::Prefill, already_estimated.unwrap_or(0)),
                        );
                        let maker = maker.lending(ring);
                        let maker = if hands_reports(spec) {
                            maker.reading(loads)
                        } else {
                            maker
                        };
                        let (asker, mut maker) = (taken.asker(), maker);
                        let front = front
                            .for_ticket(asker.ticket, asker.gateway)
                            .for_list_revision(list_rev);
                        let named = || {
                            let f = || found_by(spec, frame, &read, Phase::Prefill);
                            sides_named(spec, frame, f).0 == [false; 2]
                        };
                        if spec.engine().matches_by_estimate()
                            && frame.named_worker().is_none_or(|_| named())
                        {
                            held_tokens = if let Some(est) = already_estimated {
                                est
                            } else {
                                let m = front.members_of(prefill);
                                estimate_held(front, m, (frame, &read, depth), &asker, now)
                            };
                            maker = maker.estimated(held_tokens);
                        }
                        let three = three.map(|three| {
                            let of = (frame, &read);
                            let ring = keyed
                                .then(|| {
                                    let at = (Phase::Encode, held_tokens);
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
    let booked = match decision.pick() {
        Some(pick) => {
            let facts = frame.facts(&read, 0, 0);
            let decode = RequestFacts {
                phase: Phase::Decode,
                ..facts
            };
            // A row not read at the place the pick names had moved under the decision: filed as
            // [`ROW_MOVED`], never as `0`.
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
                held_tokens,
                named: accepted_name,
            }
        }
        None => PairBooked {
            said,
            session: Session::NONE,
            decode_session: Session::NONE,
            tokens: 0,
            prefill_row: 0,
            held_tokens: 0,
            named: false,
        },
    };
    Ok((decision, booked))
}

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
    let find = || found_by(spec, frame, read, Phase::Prefill);
    let (sides, taken) = sides_named(spec, frame, find);
    if sides == [false; 2] {
        return decided(front, &maker, three, &asker, now, room);
    }
    // A pair's decision writes no items, so the room the answer reads is emptied and names no
    // encoder of an earlier frame.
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
    let missed = |side| {
        let (seed, generation) = (frame.seed(), spec.generation());
        shed(ShedReason::NoEndpoints, TARGET_WORKER, seed, generation).of_side(side)
    };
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
        [true, decode_named] => {
            let steers = || match taken {
                None => spec.engine().steers_all_vetoed(model),
                Some(at) => spec.engine().steers_all_vetoed_at(at),
            };
            let named = (Some(number), decode_named);
            named_worker::reached_pair(&pair, counted, named, None, steers)
        }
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
            let answer: fn(Decision) -> Decision = match three {
                Some(_) => named_worker::decode_alone_answer,
                None => |decision| decision,
            };
            let (decision, said) = decided(front, &maker, three, &asker, now, room)?;
            return Ok((answer(decision), said));
        }
    };
    match reached {
        ReachedPair::Places(places) => {
            let held_to = pair.held_to(&places);
            let lists = match &three {
                Some(three) => WorkerLists::Encode(EncodeLists {
                    pair: held_to,
                    ..three.lists
                }),
                None => WorkerLists::Pair(held_to),
            };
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

struct Three<'a, 'p> {
    lists: EncodeLists<'a>,
    items: EncodeItems<'a>,
    placed: &'p mut EncodePlaced,
}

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

fn found_by(
    spec: &AppliedSpec,
    frame: &Checked,
    read: &FrameLists<'_>,
    phase: Phase,
) -> Option<u32> {
    let facts = frame.facts(read, 0, 0);
    spec.engine().binding_position_of(&facts, phase)
}

/// Returns `true` where the call is refused as one whose decode never stood chosen; its gateway
/// sends the decode the first decision named.
#[inline]
pub(crate) fn names_decode(
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    (held_tokens, held_named): (u32, bool),
    buffers: &mut FrameBuffers,
) -> bool {
    let frame = taken.request;
    if frame.named_worker().is_none() {
        return false;
    }
    let spec = if held_named {
        let under = buffers.deciding(
            world,
            objects,
            taken,
            (Phase::Prefill, true),
            Some(held_tokens),
        );
        let Some((_, spec, ..)) = under else {
            return false;
        };
        spec
    } else {
        world.spec()
    };
    let find = || {
        let (read, _) = buffers.read(frame);
        let mut facts = frame.facts(&read, 0, 0);
        facts.held_tokens = held_tokens;
        spec.engine().binding_position_of(&facts, Phase::Prefill)
    };
    sides_named(spec, frame, find).0[1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "a decider's seven, and what the call's lease holds"
)]
pub(crate) fn decide_decode(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    held_pair: HeldPair,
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
    // The binding is found at the pair's prefill, as at its first frame; a name it cannot take
    // declines the call, and the decode its first decision chose stands.
    let est = held_pair.held_tokens;
    if est != 0 {
        HELD_TOKENS.set(est);
    }
    let (front, spec) = if held_pair.named {
        let under = buffers.deciding(world, objects, taken, (Phase::Prefill, true), Some(est));
        let Some((front, spec, ..)) = under else {
            return Ok((declined(frame, world), (Session::NONE, 0, [None; 2])));
        };
        (front, spec)
    } else {
        buffers.placement.index_models.clear();
        (world.front(), world.spec())
    };
    let model = frame.model();
    if frame.hashes() > frame.hashes_read(spec) {
        own.hashes_cut.fetch_add(1, Ordering::Relaxed);
    }
    let by_reports = spec.engine().refuses_by_reports(model, Phase::Decode);
    if let Some(place) = place.filter(|_| by_reports) {
        place.apply_waiting();
    }
    let (read, placement) = buffers.read(frame);
    let PlacementBuffers {
        decode_places,
        joins,
        index_models,
        ..
    } = placement;
    let (prefill, prefill_row) = (held_pair.prefill, held_pair.prefill_row);
    let (claimed, issued_micros) = (held_pair.claimed, held_pair.issued_micros);
    let decode_placing = if held_pair.untold {
        DecodePlacing::RULE_UNTOLD
    } else {
        DecodePlacing::STAGES
    };
    let decode_placing = decode_placing.decided_under(held_pair.canary);
    let mut held = Target {
        id: prefill,
        pair: held_pair.decode.map(|(decode_id, decode_dp_rank)| Pair {
            decode_id,
            decode_dp_rank,
            decode_placing,
            ..Pair::default()
        }),
        ..Target::default()
    };
    let over_none = || FrameRequest::new(frame, &read, left, WorkerLists::None).estimated(est);
    let (leaving, generation, list_rev, _) = leaving_then_generation(
        (store, world),
        objects,
        model,
        spec.engine().keeps_loads(),
        false,
    );
    let listed = generation.as_ref().map(|generation| {
        let lent = objects.lent(generation, Role::Decode);
        index_models.note(frame, lent.workers.first(), None);
        let records = front.members_of(lent).records(spec, front.clock());
        (generation, lent, records)
    });
    let mut said = [None; 2];
    let decision = match listed.filter(|(.., records)| !records.is_empty()) {
        Some((generation, decode, records)) => {
            let reach = objects.reach(generation, Role::Decode);
            let vetoes = (world.gateway_vetoes(gateway), generation, now);
            let asking = Asking::of(gateway, frame);
            let list = (reach, records);
            let mut prefill_position = 0;
            let mut prefill_moved = || {
                let lent = objects.lent(generation, Role::Prefill);
                let prefills = front.members_of(lent).records(spec, front.clock());
                // `held_place` returns `None` only when no row carries `prefill`.
                let Some(at) = prefills.held_place(prefill, 0) else {
                    return false;
                };
                prefill_position = at;
                row_moved(objects, generation, prefill, prefill_row, |_| Some(at))
            };
            let decided = match taken_of(decode_places, joins, leaving, list, asking, vetoes) {
                Taken::Held(_) if prefill_moved() => {
                    let (seed, generation) = (frame.seed(), spec.generation());
                    let gone = shed(ShedReason::NoEndpoints, PREFILL_GONE, seed, generation);
                    Ok(gone.of_side(PairSide::Prefill))
                }
                Taken::Held(decodes) => {
                    held.position = prefill_position;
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
                    let maker = FrameRequest::new(frame, &read, left, WorkerLists::Pair(pair))
                        .estimated(est);
                    // The call states its pair's one place again, and the
                    // word asked is the pair's, at its prefill.
                    let mut ring = lent_ring(
                        world,
                        (frame, &read),
                        objects,
                        generation,
                        spec,
                        (Phase::Prefill, est),
                    );
                    // Prefill ignored the name; drop the ring only if the gateway could
                    // have cut a different effective head after reload.
                    if !held_pair.named
                        && frame.names_profile()
                        && ring.is_some()
                        && !ignored_name_ring_matches(world, (frame, &read), &over_none(), est)
                    {
                        ring = None;
                    }
                    let maker = maker.lending(ring);
                    let maker = if hands_reports(spec) {
                        maker.reading(loads)
                    } else {
                        maker
                    };
                    front
                        .for_list_revision(list_rev)
                        .decide_decode_without_lease_beside(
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
            let undialed = decode_places.undialed();
            if undialed > 0 {
                own.undialed.fetch_add(undialed, Ordering::Relaxed);
            }
            decided?
        }
        None => {
            front.decide_decode_without_lease(&over_none(), &held, claimed, issued_micros, now)?
        }
    };
    let booked = match decision.pick() {
        Some(_) => {
            let facts = frame.facts(&read, 0, 0);
            (facts.session(), facts.prompt_tokens, said)
        }
        None => (Session::NONE, 0, said),
    };
    Ok((decision, booked))
}

pub(crate) type DecodeBooked = (Session, u32, [Option<Shadowed>; 2]);

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/frame_decision/tests/mod.rs"]
pub(super) mod tests;
