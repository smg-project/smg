use std::{sync::Arc, time::Instant};

use smg_worker::load::state::LoadSnapshot;

use super::{splits, EncodeLists};
use crate::engine::{
    decision::{Decision, Target, DECODE_LATER, WIRES},
    decision_engine::{DecideOutcome, Request},
    demands::Demands,
    framework::{
        admission::{LoadLimits, DECODES, ENCODERS, FIRST},
        limits::Charged,
        written, EncodeItems, EncodePlaced, VisionPlaces, UNWRITTEN_ROOM,
    },
    in_process::{
        hold::Step,
        made::AskFlags,
        overlap,
        overlap::Column,
        pair::{
            count_sides, issued, not_decided, undecided, NoStep, PairStep, Room, SidesSaid, StepBy,
        },
        single, Loaded, PoolMembers,
    },
    records::with_shadow::Lends,
    view::{Constraints, RequestFacts, SessionCountedUnder},
};

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "an encode request's inputs, where its caller sends it, its admission's step and its room"
)]
pub(super) fn decide<'p>(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'_>,
    request: &mut Request<'_>,
    items: EncodeItems<'_>,
    vision_places: Option<&VisionPlaces<'_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    placed: &mut EncodePlaced,
    now: Instant,
    token_key: impl overlap::SideKeys<'p>,
    sends_to: impl Fn(&Target) -> bool,
    sends_to_encoder: impl Fn(u32) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    room: Option<Room<'_, '_>>,
    late: Option<&super::super::made::Made<'_, '_>>,
    stepped: impl PairStep,
    into: &mut Decision,
) {
    let sides = lists.asked(own);
    let mut encoders = None;
    if !request.constraints.wire_modes.is_empty() {
        let (on_wires, asked) = on_its_wires(own, lists, sides, &items, &request.constraints);
        encoders = asked;
        if !on_wires {
            placed.clear();
            *into = single::declined(own, request, WIRES);
            return;
        }
    }
    if held_from_a_later_decode(request, &items) {
        placed.clear();
        *into = single::declined(own, request, DECODE_LATER);
        return;
    }
    let (prefill, decode) = (sides.0.affinity(), sides.1.affinity());
    let kind = request.facts.hash_kind;
    let flags = late.map_or(AskFlags::NONE, super::super::made::Made::flags);
    if overlap::PoolAffinity::sides_may_walk(&own.document.spec, kind, prefill, decode) {
        lists.decide_over_vision::<true>(
            own,
            sides,
            encoders,
            loads,
            now,
            request,
            items,
            vision_places,
            placed,
            token_key,
            sends_to,
            sends_to_encoder,
            counted,
            room,
            flags,
            stepped,
            into,
        );
        return;
    }
    lists.decide_over_vision::<false>(
        own,
        sides,
        encoders,
        loads,
        now,
        request,
        items,
        vision_places,
        placed,
        token_key,
        sends_to,
        sends_to_encoder,
        counted,
        room,
        flags,
        stepped,
        into,
    );
}

#[inline(always)]
pub(super) fn left_to_its_pair(cx: &Constraints<'_>) -> bool {
    if not_decided(cx).is_none() {
        return false;
    }
    let undemanding = Constraints {
        demands: Demands::default(),
        ..*cx
    };
    cx.demands.is_none() || not_decided(&undemanding).is_some()
}

#[inline(always)]
fn on_its_wires<'m>(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'m>,
    (prefill, decode): (&PoolMembers, &PoolMembers),
    items: &EncodeItems<'_>,
    cx: &Constraints<'_>,
) -> (bool, Option<&'m PoolMembers>) {
    let wires = cx.wire_modes;
    let on_wires = wires.contains(prefill.wires().union(decode.wires()));
    if !on_wires || items.keys.is_empty() {
        return (on_wires, None);
    }
    // Encoders are held to less: the decision leaves out each one off the stated wires, so one
    // on them is enough. A list of no encoder is the encode side's own gap.
    let asked = own.members_of(lists.encoders);
    let theirs = asked.wires();
    (theirs.is_empty() || theirs.intersects(wires), Some(asked))
}

#[inline(always)]
fn held_from_a_later_decode(request: &Request<'_>, items: &EncodeItems<'_>) -> bool {
    // A decode asked again takes no items: it reads no image fact, and it holds the decode to
    // the whole demand, the media's part with it.
    let images = items.holds_decode_to_images(request.facts.media.holds_pixels());
    let cx = &request.constraints;
    cx.decode_later && (images || splits(items, cx.demands))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Entry {
    Lists,
    Unleased,
    Leased,
    Settling,
    SettlingBeside,
}

/// A request declined here is its host's to place: the ask and the limits' step ahead of it skip
/// it.
#[inline(always)]
fn declined_ahead(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'_>,
    sides: (&PoolMembers, &PoolMembers),
    request: &Request<'_>,
    items: &EncodeItems<'_>,
) -> bool {
    let cx = &request.constraints;
    let stated = !cx.wire_modes.is_empty();
    let off_wires = stated && !on_its_wires(own, lists, sides, items, cx).0;
    off_wires || held_from_a_later_decode(request, items)
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the asker's word stands beside the request as its call made it"
)]
pub(super) fn asked_of_its_admission<'m>(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'m>,
    request: &Request<'_>,
    asked: (&EncodeItems<'_>, Entry),
    loads: Option<&Arc<LoadSnapshot>>,
    late: Option<&super::super::made::Made<'_, '_>>,
    asker: Option<&super::super::hold::Asker>,
    now: Instant,
) -> Step<'m> {
    asked_or_sized(own, lists, request, asked, loads, late, asker, now, None)
}

/// `sized` is an out-parameter, not part of the returned [`Step`]: a value holding both would be
/// copied whole at each ask.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the ask's inputs, with the room for a sized request's road"
)]
pub(super) fn asked_sizing<'m>(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'m>,
    request: &Request<'_>,
    asked: (&EncodeItems<'_>, Entry),
    loads: Option<&Arc<LoadSnapshot>>,
    late: Option<&super::super::made::Made<'_, '_>>,
    now: Instant,
    sized: &mut Option<SizedRoad<'m>>,
) -> Step<'m> {
    let room = Some(sized);
    asked_or_sized(own, lists, request, asked, loads, late, None, now, room)
}

#[cold]
#[inline(never)]
pub(super) fn sized_unleased<'m>(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'m>,
    (request, items): (&Request<'_>, &EncodeItems<'_>),
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<SizedRoad<'m>> {
    let pair = lists.asked(own);
    if left_to_its_pair(&request.constraints) || declined_ahead(own, lists, pair, request, items) {
        return None;
    }
    let gated = own.document.load_limits_encoders && pair.0.may_gate_encoders();
    let item = !items.keys.is_empty();
    let encoders = gated.then_some(lists.encoders);
    let third = item && encoders.is_some_and(|e| own.members_kept(e).is_none_or(|m| m.may_size(2)));
    if !(pair.0.may_size(0) || pair.1.may_size(1) || third) {
        return None;
    }
    let sides = [pair.0, pair.1];
    let booked_on = FIRST | DECODES | if gated && item { ENCODERS } else { 0 };
    sized_over(
        own,
        &request.facts,
        ((&sides[..], encoders), booked_on),
        None,
        loads,
        now,
    )
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the ask's inputs, with the room of the entry that can size its request"
)]
fn asked_or_sized<'m>(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'m>,
    request: &Request<'_>,
    (items, by): (&EncodeItems<'_>, Entry),
    loads: Option<&Arc<LoadSnapshot>>,
    late: Option<&super::super::made::Made<'_, '_>>,
    asker: Option<&super::super::hold::Asker>,
    now: Instant,
    sized: Option<&mut Option<SizedRoad<'m>>>,
) -> Step<'m> {
    use super::super::admitted;

    let cx = &request.constraints;
    if !super::super::made::first_ask(late) {
        return Step::Go;
    }
    let facts = &request.facts;
    let load_limited = own.document.load_limits_encoders;
    if left_to_its_pair(cx) {
        return Step::Go;
    }
    let (prefill, decode) = lists.asked(own);
    if by != Entry::Lists && declined_ahead(own, lists, (prefill, decode), request, items) {
        return Step::Go;
    }
    let (pair, entry) = ([prefill, decode], (late, asker, by));
    let gated = load_limited && prefill.may_gate_encoders();
    let item = !items.keys.is_empty();
    let encoders = gated.then_some(lists.encoders);
    let booked_on = FIRST | DECODES | if gated && item { ENCODERS } else { 0 };
    let pools = ((&pair[..], encoders), booked_on);
    if let Some(found) = sized {
        if own.document.sizes_encode {
            let third =
                item && encoders.is_some_and(|e| own.members_kept(e).is_none_or(|m| m.may_size(2)));
            if prefill.may_size(0) || decode.may_size(1) || third {
                if by != Entry::Settling {
                    if let Some(r) = admitted::charged_first(own, facts, late, None, now) {
                        return Step::Answer(r);
                    }
                }
                *found = sized_over(own, facts, pools, late, loads, now);
                if found.is_some() {
                    return Step::Go;
                }
                if by == Entry::Lists {
                    let _ = admitted::unleased(own, facts, pools, (late, true), None, loads, now);
                    return Step::Go;
                }
                return admitted::leased_charged(own, facts, pools, late, None, loads, now);
            }
        }
    }
    asked_over(own, facts, pools, entry, loads, now)
}

#[inline]
pub(super) fn asks_its_admission(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'_>,
    facts: &RequestFacts<'_>,
) -> bool {
    own.document.admits && {
        let prefills = own.members_of(lists.pair.prefill);
        prefills.admits_ahead(&own.document.spec, facts.model, facts.phase)
    }
}

#[inline(always)]
fn asked_over<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    pools: (super::super::admitted::Pools<'m, '_>, u8),
    (late, asker, by): (
        Option<&super::super::made::Made<'_, '_>>,
        Option<&super::super::hold::Asker>,
        Entry,
    ),
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Step<'m> {
    if by == Entry::Leased {
        debug_assert!(
            asker.is_none(),
            "the entry that issues a lease hands no asker's word"
        );
        return super::super::admitted::leased(own, facts, pools, late, None, loads, now);
    }
    if by == Entry::Settling {
        return super::super::admitted::leased_charged(own, facts, pools, late, None, loads, now);
    }
    if asker.is_some() {
        debug_assert!(
            matches!(by, Entry::Unleased | Entry::SettlingBeside),
            "only controller unleased entries pass an asker"
        );
        return super::super::admitted::leased_charged(own, facts, pools, late, asker, loads, now);
    }
    debug_assert!(
        by != Entry::SettlingBeside,
        "a controller's entry that charged its request hands an asker's word"
    );
    let charged = by == Entry::Unleased;
    match super::super::admitted::unleased(own, facts, pools, (late, charged), None, loads, now) {
        Some(refused) => Step::Answer(refused),
        None => Step::Go,
    }
}

pub(super) type SizedRoad<'m> = (&'m Arc<LoadLimits>, u8);

#[cold]
#[inline(never)]
fn sized_over<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    (pools, booked_on): (super::super::admitted::Pools<'m, '_>, u8),
    late: Option<&super::super::made::Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<SizedRoad<'m>> {
    let held = super::super::hold::pair_inside(own, facts, pools, late, loads, now)?;
    // The hold is for a request that its decision can place.
    if !own.document.spec.engine().binds_epd(facts) {
        return None;
    }
    Some((held, booked_on))
}

/// Taken at every ask, not the first alone.
#[cold]
#[inline(never)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the request's decision, and a boxed one would allocate at each refused request"
)]
fn charged_keeping(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'_>,
    request: &Request<'_>,
    items: &EncodeItems<'_>,
    late: Option<&super::super::made::Made<'_, '_>>,
    now: Instant,
) -> Result<Charged, Decision> {
    if left_to_its_pair(&request.constraints)
        || declined_ahead(own, lists, lists.asked(own), request, items)
    {
        return Ok(Charged::NONE);
    }
    let stated = super::super::made::body_tokens(late);
    super::super::admitted::charge_keeping(
        own,
        &request.facts,
        stated,
        FIRST | DECODES,
        late,
        None,
        now,
    )
}

#[cold]
#[inline(never)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the request's decision, and a boxed one would allocate at each refused request"
)]
pub(super) fn charge_unleased(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'_>,
    request: &Request<'_>,
    items: &EncodeItems<'_>,
    asker: Option<&super::super::hold::Asker>,
    now: Instant,
) -> Result<Option<Charged>, Decision> {
    if left_to_its_pair(&request.constraints)
        || declined_ahead(own, lists, lists.asked(own), request, items)
    {
        return Ok(None);
    }
    super::super::admitted::charge_unleased(own, &request.facts, true, asker, now)
}

#[cold]
#[inline(never)]
pub(super) fn decided_unfiled<'p>(
    (own, lists, loads, now): (
        Loaded<'_, '_>,
        &EncodeLists<'_>,
        Option<&Arc<LoadSnapshot>>,
        Instant,
    ),
    (request, items, vision_places, placed, room): (
        &mut Request<'_>,
        EncodeItems<'_>,
        Option<&VisionPlaces<'_>>,
        &mut EncodePlaced,
        Option<Room<'_, '_>>,
    ),
    (token_key, sends_to, sends_to_encoder, counted): (
        impl overlap::SideKeys<'p>,
        impl Fn(&Target) -> bool,
        impl Fn(u32) -> bool,
        impl FnOnce() -> SessionCountedUnder,
    ),
    booking: super::super::hold::Booking<'_>,
) -> Decision {
    let own = booking.loaded(own);
    let counted = move || counted();
    let mut decision = undecided();
    decide(
        own,
        lists,
        request,
        items,
        vision_places,
        loads,
        placed,
        now,
        token_key,
        sends_to,
        sends_to_encoder,
        counted,
        room,
        None,
        NoStep,
        &mut decision,
    );
    debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
    booking.keep_unfiled(own, &mut decision);
    decision
}

#[cold]
#[inline(never)]
pub(super) fn decided_keeping<'p>(
    (own, lists, loads, now): (
        Loaded<'_, '_>,
        &EncodeLists<'_>,
        Option<&Arc<LoadSnapshot>>,
        Instant,
    ),
    (request, items, vision_places, placed, room): (
        &mut Request<'_>,
        EncodeItems<'_>,
        Option<&VisionPlaces<'_>>,
        &mut EncodePlaced,
        Option<Room<'_, '_>>,
    ),
    (token_key, sends_to, sends_to_encoder, counted): (
        impl overlap::SideKeys<'p>,
        impl Fn(&Target) -> bool,
        impl Fn(u32) -> bool,
        impl FnOnce() -> SessionCountedUnder,
    ),
    (asker, word): (&super::super::hold::Asker, Charged),
) -> Decision {
    let copy = items;
    let asked = (&copy, Entry::SettlingBeside);
    let step = asked_of_its_admission(own, lists, request, asked, loads, None, Some(asker), now);
    let booking = match step {
        Step::Go => None,
        Step::Answer(answer) => {
            placed.clear();
            return answer;
        }
        Step::Booked(booked) => Some(booked),
    };
    let own = booking.as_ref().map_or(own, |booking| booking.loaded(own));
    let counted = move || counted();
    let mut decision = undecided();
    decide(
        own,
        lists,
        request,
        items,
        vision_places,
        loads,
        placed,
        now,
        token_key,
        sends_to,
        sends_to_encoder,
        counted,
        room,
        None,
        NoStep,
        &mut decision,
    );
    debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
    if let Some(unfiled) = super::super::hold::Unfiled::of(booking, Some(word)) {
        unfiled.keep(own, &mut decision);
    }
    decision
}

/// Its inputs come in four values: handed one by one, they cost a request that books nothing more
/// instructions.
#[cold]
#[inline(never)]
fn decided_booked<'p>(
    (own, lists, loads, now): (
        Loaded<'_, '_>,
        &EncodeLists<'_>,
        Option<&Arc<LoadSnapshot>>,
        Instant,
    ),
    (request, items, vision_places, placed, lends): (
        &mut Request<'_>,
        EncodeItems<'_>,
        Option<&VisionPlaces<'_>>,
        &mut EncodePlaced,
        Lends<'_>,
    ),
    (token_key, sends_to, sends_to_encoder, counted): (
        impl overlap::SideKeys<'p>,
        impl Fn(&Target) -> bool,
        impl Fn(u32) -> bool,
        impl FnOnce() -> SessionCountedUnder,
    ),
    (late, booking, answer): (
        Option<&super::super::made::Made<'_, '_>>,
        super::super::hold::Booking<'_>,
        &mut DecideOutcome,
    ),
) {
    let own = booking.loaded(own);
    let shadowed = own.document.any_shadow;
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    let counted = move || counted();
    decide(
        own,
        lists,
        request,
        items,
        vision_places,
        loads,
        placed,
        now,
        token_key,
        sends_to,
        sends_to_encoder,
        counted,
        room,
        late,
        NoStep,
        &mut answer.decision,
    );
    if shadowed {
        count_sides(own, &said, false);
    }
    issued(own, request, answer, None, now, true);
    let later = request.constraints.decode_later;
    booking.keep_pair(own, later, answer);
    own.wake_owed(own.document);
}

#[cold]
#[inline(never)]
fn decided_settling<'p>(
    (own, lists, loads, now): (
        Loaded<'_, '_>,
        &EncodeLists<'_>,
        Option<&Arc<LoadSnapshot>>,
        Instant,
    ),
    (request, items, vision_places, placed, lends): (
        &mut Request<'_>,
        EncodeItems<'_>,
        Option<&VisionPlaces<'_>>,
        &mut EncodePlaced,
        Lends<'_>,
    ),
    (token_key, sends_to, sends_to_encoder, counted): (
        impl overlap::SideKeys<'p>,
        impl Fn(&Target) -> bool,
        impl Fn(u32) -> bool,
        impl FnOnce() -> SessionCountedUnder,
    ),
    (late, word, answer): (
        Option<&super::super::made::Made<'_, '_>>,
        Charged,
        &mut DecideOutcome,
    ),
) {
    let copy = items;
    let asked = (&copy, Entry::Settling);
    let mut sized = None;
    let booking = match asked_sizing(own, lists, request, asked, loads, late, now, &mut sized) {
        Step::Go => None,
        Step::Answer(refused) => {
            placed.clear();
            answer.decision = refused;
            issued(own, request, answer, None, now, false);
            return;
        }
        Step::Booked(booked) => Some(booked),
    };
    if let Some(sized) = sized {
        let by = (own, lists, loads, now);
        let of = (request, items, vision_places, placed, lends);
        let calls = (token_key, sends_to, sends_to_encoder, counted);
        decided_sizing(by, of, calls, (late, sized, Some(word), answer));
        return;
    }
    let own = booking.as_ref().map_or(own, |booking| booking.loaded(own));
    let shadowed = own.document.any_shadow;
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    let counted = move || counted();
    decide(
        own,
        lists,
        request,
        items,
        vision_places,
        loads,
        placed,
        now,
        token_key,
        sends_to,
        sends_to_encoder,
        counted,
        room,
        late,
        NoStep,
        &mut answer.decision,
    );
    if shadowed {
        count_sides(own, &said, false);
    }
    issued(own, request, answer, None, now, true);
    let later = request.constraints.decode_later;
    super::super::hold::keep_pair_charged(own, booking, later, answer, word);
    own.wake_owed(own.document);
}

#[cold]
#[inline(never)]
fn decided_sizing<'p>(
    (own, lists, loads, now): (
        Loaded<'_, '_>,
        &EncodeLists<'_>,
        Option<&Arc<LoadSnapshot>>,
        Instant,
    ),
    (request, items, vision_places, placed, lends): (
        &mut Request<'_>,
        EncodeItems<'_>,
        Option<&VisionPlaces<'_>>,
        &mut EncodePlaced,
        Lends<'_>,
    ),
    (token_key, sends_to, sends_to_encoder, counted): (
        impl overlap::SideKeys<'p>,
        impl Fn(&Target) -> bool,
        impl Fn(u32) -> bool,
        impl FnOnce() -> SessionCountedUnder,
    ),
    (late, (load_limits, road), charged, answer): (
        Option<&super::super::made::Made<'_, '_>>,
        SizedRoad<'_>,
        Option<Charged>,
        &mut DecideOutcome,
    ),
) {
    let word = charged.unwrap_or(Charged::NONE);
    let own = match super::super::hold::prepare_ticket(
        own,
        load_limits,
        &request.facts,
        road,
        late,
        None,
        now,
    ) {
        Ok(own) => own,
        Err(decision) => {
            placed.clear();
            answer.decision = decision;
            issued(own, request, answer, None, now, false);
            return;
        }
    };
    let shadowed = own.document.any_shadow;
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    let counted = move || counted();
    let mut taken = None;
    let stepped = StepBy(
        |facts: &RequestFacts<'_>, prefills: &Column, _: &Constraints<'_>| {
            super::super::hold::once(&mut taken, || {
                let left = super::super::hold::pair_estimate(own, load_limits, facts, prefills);
                super::super::hold::sized_step(own, load_limits, facts, road, late, now, left)
            })
        },
    );
    decide(
        own,
        lists,
        request,
        items,
        vision_places,
        loads,
        placed,
        now,
        token_key,
        sends_to,
        sends_to_encoder,
        counted,
        room,
        late,
        stepped,
        &mut answer.decision,
    );
    // A decision that reached no column was declined ahead of it.
    let facts = &request.facts;
    let step = taken.unwrap_or_else(|| {
        let whole = load_limits.left(facts.prompt_size(), 0);
        super::super::hold::sized_step(own, load_limits, facts, road, late, now, whole)
    });
    let booking = match step {
        Step::Answer(decision) => {
            placed.clear();
            answer.decision = decision;
            issued(own, request, answer, None, now, false);
            return;
        }
        Step::Go => None,
        Step::Booked(booked) => Some(booked),
    };
    if shadowed {
        count_sides(own, &said, false);
    }
    issued(own, request, answer, None, now, true);
    let later = request.constraints.decode_later;
    if word.any() {
        super::super::hold::keep_pair_charged(own, booking, later, answer, word);
    } else if let Some(booking) = booking {
        booking.keep_pair(own, later, answer);
    }
    own.wake_owed(own.document);
}

#[expect(
    clippy::too_many_arguments,
    reason = "an encode request's inputs, where its caller sends it, its call's request and its answer's room"
)]
pub(in crate::engine::in_process) fn decided<'p>(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'_>,
    request: &mut Request<'_>,
    items: EncodeItems<'_>,
    vision_places: Option<&VisionPlaces<'_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    placed: &mut EncodePlaced,
    now: Instant,
    token_key: impl overlap::SideKeys<'p>,
    sends_to: impl Fn(&Target) -> bool,
    sends_to_encoder: impl Fn(u32) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    lends: Lends<'_>,
    late: Option<&super::super::made::Made<'_, '_>>,
    answer: &mut DecideOutcome,
) {
    if asks_its_admission(own, lists, &request.facts) {
        // The ask reads a copy: the decision's own items are lent to no call, and stay where the
        // pass keeps them.
        let copy = items;
        let mut sized = None;
        let step = if own.document.settles {
            match charged_keeping(own, lists, request, &copy, late, now) {
                Ok(word) if word.any() => {
                    let calls = (token_key, sends_to, sends_to_encoder, counted);
                    let by = (own, lists, loads, now);
                    let of = (request, items, vision_places, placed, lends);
                    decided_settling(by, of, calls, (late, word, answer));
                    return;
                }
                Ok(_) => {
                    // Charged above, so this ask must ask no limit again.
                    let asked = (&copy, Entry::Settling);
                    asked_sizing(own, lists, request, asked, loads, late, now, &mut sized)
                }
                Err(refused) => Step::Answer(refused),
            }
        } else {
            let asked = (&copy, Entry::Leased);
            asked_sizing(own, lists, request, asked, loads, late, now, &mut sized)
        };
        match step {
            Step::Go => {
                if let Some(sized) = sized {
                    let calls = (token_key, sends_to, sends_to_encoder, counted);
                    let by = (own, lists, loads, now);
                    let of = (request, items, vision_places, placed, lends);
                    decided_sizing(by, of, calls, (late, sized, None, answer));
                    return;
                }
            }
            Step::Answer(refused) => {
                placed.clear();
                answer.decision = refused;
                issued(own, request, answer, None, now, false);
                return;
            }
            Step::Booked(booked) => {
                let calls = (token_key, sends_to, sends_to_encoder, counted);
                let by = (own, lists, loads, now);
                let of = (request, items, vision_places, placed, lends);
                decided_booked(by, of, calls, (late, booked, answer));
                return;
            }
        }
    }
    let shadowed = own.document.any_shadow;
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    decide(
        own,
        lists,
        request,
        items,
        vision_places,
        loads,
        placed,
        now,
        token_key,
        sends_to,
        sends_to_encoder,
        counted,
        room,
        late,
        NoStep,
        &mut answer.decision,
    );
    if shadowed {
        count_sides(own, &said, false);
    }
    issued(own, request, answer, None, now, true);
    if own.document.admits {
        own.wake_owed(own.document);
    }
}
