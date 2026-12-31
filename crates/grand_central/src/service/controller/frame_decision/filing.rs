use std::panic::{catch_unwind, AssertUnwindSafe};

use tracing::error;

use super::{
    super::{
        decision_slots::DecisionCall,
        lease_words::{issued_later, issuing, WakeOwed},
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
        issued_micros: front.clock().micros(taken.now),
        tokens,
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
        untold: false,
        term,
        issued_at: taken.now,
        dispatch_deadline: taken.due(),
        state: LeaseState::ISSUED,
    }
}

/// Files the lease of `decision`'s pick ahead of the read that lets its answer leave; `None` for a
/// shed.
pub(crate) fn issue(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    taken: &DecisionCall<'_, Checked>,
    term: u64,
    decision: &Decision,
    booked: Booked,
) -> Result<Option<Lease>, LeaseRefused> {
    issue_as::<false>(store, world, objects, taken, term, decision, booked)
}

pub(crate) fn issue_as<const MIRROR: bool>(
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
    let counted = hears && stages.counts_issued_singles() && front.still_in_force();
    let filed = record_of(front, taken, term, (pick, first), Side::Single, sized);
    let picked = filed.picked.counting_issue(counted);
    let record = LeaseRecord {
        untold: !hears,
        picked: if MIRROR { picked.as_mirror() } else { picked },
        ..filed
    };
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
                // The counts first, ahead of every stage: a stage that unwinds below leaves the
                // send counted. A rank is entered only where the holder still lists the worker at
                // that rank.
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
    let listed = if world.lists(first.id) {
        Ok(())
    } else {
        filed_side(store, first.id, record.term)
    };
    let _wake = booked.then(|| WakeOwed(world));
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

/// The frame's filing may not have run, and no filing of a later frame may find the word; its
/// request keeps its charge.
#[cold]
pub(crate) fn faulted() {
    in_process::take_unfiled();
    drop(in_process::take_offered());
}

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

#[cold]
#[inline(never)]
fn filed_side(store: &MemoryStore, target: WorkerId, term: u64) -> Result<(), LeaseRefused> {
    if store.lists(target) {
        Ok(())
    } else {
        Err(no_member(store, term))
    }
}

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

/// `Ok` is the prefill side's lease, then the decode side's where it was issued; `None` for a shed.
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
        held_tokens,
        named: named_profile,
    } = booked;
    let named = decision.pick().and_then(|pick| {
        let first = pick.targets.first()?;
        Some((pick, first, first.pair?))
    });
    let Some((pick, first, chosen)) = named else {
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
    // The counts of sends take a decode side ahead of the stages, and enter a rank they do not know
    // only where the holder still lists the worker at that rank.
    let (prefill_untold, decode_untold) = (record.untold, side.untold);
    let booked = pick.targets.booked();
    let keeps = || booked || stages.admitted().is_some_and(|on| on.trues_up());
    let told = |lease: &Lease| {
        if lease.side != Side::Decode && keeps() {
            // Ahead of every stage, at the first side told. The second asks for neither: a booking
            // it found under the seed would be another request's.
            refiled(stages, booked, pick.trace.seed, Some(lease));
            if later {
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
                let present = || objects.lists_rank(target.id, target.dp_rank);
                if booked {
                    let key = (lease.generation, Key::Lease(lease.id.0));
                    stages.decode_issued_booked(lease, &target, present, key);
                    decode_taken(front, lease);
                } else {
                    stages.decode_issued(lease, &target, present);
                }
            }
        }
        stages.on_decision_issued(lease, decision);
    };
    let _wake = stages.ends_sends().then(|| WakeOwed(world));
    let words = (
        chosen.decode_placing.under_canary(),
        prefill_row,
        held_tokens,
        named_profile,
    );
    let filed = both.and_then(|()| store.issue_decided_pair(record, side, words, told));
    if filed.is_err() && keeps() {
        refiled(stages, booked, pick.trace.seed, None);
    }
    let lease = filed?;
    front.count_sides(said, false);
    Ok(Some((lease, (!later).then(|| side.lease(&lease)))))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodeUnissued {
    Lease(DecodeRefused),
    /// The pick is no member of the store ([`filed_decode`]): no refusal of the call, as the pick
    /// goes on with no lease, as a single's does ([`LeaseRefused::NoMember`]).
    NoMember,
}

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

/// `None` for a shed; a stage that panics at the issue is held and counted, and the caller still
/// gets the pick the file holds.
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
    let named = decision.pick().and_then(|pick| {
        let first = pick.targets.first()?;
        Some((pick, first, first.pair?))
    });
    let Some((pick, first, chosen)) = named else {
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
        if let Some(target) = lease_events::decode_target(decision) {
            let issued = Lease {
                issued_micros: world.micros(taken.now),
                ..*lease
            };
            let counts = world.spec().engine();
            let key = (issued.generation, Key::Lease(issued.id.0));
            let present = || objects.lists_rank(target.id, target.dp_rank);
            counts.decode_issued_booked(&issued, &target, present, key);
        }
        let Some(engine) = issuing(world, lease) else {
            return;
        };
        let heard = || issued_later(world, engine, lease, decision, taken.now);
        match catch_unwind(AssertUnwindSafe(heard)) {
            Ok(()) => store.call_returned(),
            Err(payload) => {
                release(payload);
                // The first fault of a streak writes its line.
                if store.call_faulted() {
                    error!(
                        lease = lease.id.0,
                        "a stage's call panicked at a decode call's issue: held, and the side stands as issued"
                    );
                }
            }
        }
    };
    let stages = world.spec().engine();
    let _wake = stages.ends_sends().then(|| WakeOwed(world));
    let issued = store.issue_decided_decode(taken.gateway, lease, side, taken.now, told);
    // A count of sends took the side here where its stages hear of it, and there alone the
    // decodes' part ends behind it; a side its sessions rule keeps books on to its dispatch
    // ([`decode_taken`]).
    if let (true, Ok((decode, _))) = (hears, &issued) {
        decode_taken(front, decode);
    }
    if let Some(admitted) = stages.admitted().filter(|_| issued.is_ok()) {
        if hears && stages.puts_out() {
            admitted.counted_decode(lease.0, first, tokens);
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
/// call's issue for a later decode ([`issue_decode`]), in the document of `lease`'s generation.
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
fn decode_taken(front: Loaded<'_, '_>, lease: &Lease) {
    front.booked_under(lease.generation, |on| {
        on.unbook(Key::Lease(lease.id.0), lease_events::DECODE_POOL);
    });
}

#[cold]
#[inline(never)]
fn stands_chosen(stages: &Engine, lease: LeaseId) {
    if let Some(admitted) = stages.admitted().filter(|on| on.trues_up()) {
        admitted.stands_chosen(Key::Lease(lease.0));
    }
}
