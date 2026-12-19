//! File the leases of a frame's pick under the decision's snapshot.

use std::panic::{catch_unwind, AssertUnwindSafe};

use tracing::error;

use super::{
    super::{
        decision_slots::DecisionCall,
        lease_words::{issued_later, issuing},
        wire::Checked,
    },
    Booked, DecodeBooked, PairBooked,
};
use crate::{
    engine::{
        decision::{Decision, Overlap, Pick, Target},
        decision_engine::DecodeRefused,
        framework::{admission::booked::Key, release, Engine},
        in_process::{self, Loaded},
        lease_events,
        view::{fingerprint, Session, WorkerId},
    },
    stages::lifecycle::Lifecycle,
    store::{
        DecodeIssue, DecodeSide, LeaseRecord, LeaseRefused, LeaseState, MemoryStore, PickRecord,
        StoreSnapshot,
    },
    tracking::lease::{Lease, LeaseId, LeaseKind, Side},
    worker_host::{Members, Objects},
};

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
/// - Under a document whose admission states no load limit and that still stands, the counts of
///   sends take a pick their stages hear in the hold that files it, ahead of every stage
///   ([`Engine::single_issued`]), and the record says so ([`PickRecord::issue_counted`]): its
///   dispatch to that target counts nothing. A superseded decision falls back to dispatch.
///   This covers single requests and standalone prefill or decode frames filed as single leases.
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
    objects: &Objects<Members>,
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
    // The counts of sends take the single at its issue where the document lets them
    // ([`Engine::counts_issued_singles`]), and the record keeps that word for the dispatch.
    let counted = hears && stages.counts_issued_singles() && front.still_in_force();
    let filed = record_of(front, taken, term, (pick, first), Side::Single, sized);
    let record = LeaseRecord {
        untold: !hears,
        picked: filed.picked.counting_issue(counted),
        ..filed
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
            if counted {
                // The counts first, ahead of every stage, as for a pair's decode: a stage that
                // unwinds below leaves the send counted. A rank they do not know is entered only
                // where the holder still lists the worker at that rank: not behind a removal or
                // resize.
                let target = Target {
                    id: first.id,
                    dp_rank: first.dp_rank,
                    ..Target::default()
                };
                let listed = || objects.lists_rank(first.id, first.dp_rank);
                let held = || lease_events::holding(decision, lease);
                stages.single_issued(lease, &target, listed, held);
            }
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
/// words of the lease end it ([`lease_words`]); with no lease it ends, on both
/// of a pair's pools. Under an admission that may put a placed request out, the request it passed
/// ([`in_process::take_offered`]) is kept under that number too, and the send's word lists it.
///
/// [`lease_words`]: super::super::lease_words
#[cold]
#[inline(never)]
fn rebooked(stages: &Engine, seed: u64, filed: Option<&Lease>) {
    let Some(admitted) = stages.admitted() else {
        return;
    };
    match filed {
        Some(lease) => admitted.active().rekey(lease.generation, seed, lease.id.0),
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
    objects: &Objects<Members>,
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
    // they do not know only where the holder still lists the worker at that rank: not behind a
    // removal or resize.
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
                stages.decode_issued(lease, &target, || {
                    objects.lists_rank(target.id, target.dp_rank)
                });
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
    objects: &Objects<Members>,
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
            counts.decode_issued(&issued, &target, || {
                objects.lists_rank(target.id, target.dp_rank)
            });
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
    if let Ok((issued_lease, _)) = &issued {
        if hears {
            let key = (issued_lease.generation, Key::Lease(lease.0));
            front.unbook(key, lease_events::DECODE_POOL);
        }
    }
    if let Some(admitted) = stages.admitted().filter(|_| issued.is_ok()) {
        if hears && stages.puts_out() {
            admitted.counted_side(lease.0, Side::Decode, Some((tokens, 0)));
        }
        // Under a limit of tokens the charge waits for the pair's next word.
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
/// call's issue for a later decode ([`issue_decode`]).
///
/// [`lease_words`]: super::super::lease_words
///
/// # Invariants
///
/// - A side its sessions rule keeps from the profile is not ended at either issue: it books on to
///   its dispatch, where a count takes the send and the file's teller ends it ([`lease_words`]).
/// - An issue taken back, its answer not leaving, books no more: the file tells it as the side's
///   release, which ends what a kept side's issue left booked.
/// - From there, where the side's stages heard its issue, the decodes' load limits read one decode
///   too few until the pair's next decode call or its end.
/// - A kept side's next issue is counted nowhere and books nothing again: its load limits read one
///   too few until that side's dispatch, or the pair's end.
#[cold]
#[inline(never)]
fn decode_taken(stages: &Engine, lease: LeaseId) {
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
