//! The steps of an encode request's decision. The types of a decision's
//! answer stand in [`crate::engine::decision`], and this module holds
//! none of them: it holds the steps that fill one for an encode request.
//!
//! [`decide`] is one decision over the three lists, and issues no lease.
//! [`decided`] is that decision with the lease a pick issues, as the
//! engine of a gateway's own process takes it. Under a document that
//! turns an admission on, every entry asks a request its admission ahead
//! of its decision ([`asked_of_its_admission`]), where a binding of the
//! request's model names one that is on: its prefills' list says so
//! ([`asks_its_admission`]). A request of a model whose bindings name
//! none is asked nothing.
//!
//! The lists a host hands for such a request, and the entries that take
//! these steps, stand in the parent.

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
        written, EncodeItems, EncodePlaced, UNWRITTEN_ROOM,
    },
    in_process::{
        hold::Step,
        overlap,
        pair::{
            count_sides, issued, not_decided, undecided, NoStep, PairStep, Room, SidesSaid, StepBy,
        },
        single, Loaded, PoolMembers,
    },
    records::with_shadow::Lends,
    view::{AffinityFacts, Constraints, RequestFacts, SessionCountedUnder},
    TokenKey,
};

/// One decision of an encode request over the `lists` its host handed: no lease is issued, no id is
/// taken and no stage is told. The request is declined, `placed` cleared, under [`WIRES`] where it
/// states wires and fails [`on_its_wires`], and under [`DECODE_LATER`] where
/// [`held_from_a_later_decode`] holds. The decision, not its host, narrows encoders: the host lays
/// its facts by place in the whole lists ([`EncodeLists::facts`],
/// [`EncodeLists::prefill_classes`]). Under stated wires an item's encoder is one dialed on a
/// stated wire, and a prefill only other encoders hand to is not its pair's. A request with no item
/// takes none. `sends_to`
/// ([`RequestMaker::sends_to`](crate::engine::decision_engine::RequestMaker::sends_to)) says
/// whether the caller sends to a target of the pick: each side's record of sent prefixes is written
/// for the first one, none where `sends_to_encoder` says it skips the placed encoder. `stepped`
/// steps a request sized by its prefills' column ([`asked_sizing`]); any other hands [`NoStep`].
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
    loads: Option<&Arc<LoadSnapshot>>,
    placed: &mut EncodePlaced,
    now: Instant,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    sends_to: impl Fn(&Target) -> bool,
    sends_to_encoder: impl Fn(u32) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    room: Option<Room<'_, '_>>,
    late: Option<&super::super::made::Made<'_, '_>>,
    stepped: impl PairStep,
    into: &mut Decision,
) {
    // The engine's own value of each of the pair's lists, asked of its cell
    // once. The encoders' is asked where it is read: by the wires' test, or
    // where their rows are written.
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
    // The pair's side that may be decided inside a token tree its host
    // lends is asked for its tree on a road of its own, as a pair's is.
    let (prefill, decode) = (sides.0.affinity(), sides.1.affinity());
    let kind = request.facts.hash_kind;
    let passed = late.is_some_and(|made| made.passed());
    if overlap::PoolAffinity::sides_may_walk(&own.document.spec, kind, prefill, decode) {
        lists.decide_over::<true>(
            own,
            sides,
            encoders,
            loads,
            now,
            request,
            items,
            placed,
            token_key,
            sends_to,
            sends_to_encoder,
            counted,
            room,
            passed,
            stepped,
            into,
        );
        return;
    }
    lists.decide_over::<false>(
        own,
        sides,
        encoders,
        loads,
        now,
        request,
        items,
        placed,
        token_key,
        sends_to,
        sends_to_encoder,
        counted,
        room,
        passed,
        stepped,
        into,
    );
}

/// Whether these lists leave a request of `cx` to its pair: it states a
/// subset hint, or places or a mask of its own, with no hard demand that
/// these lists decide beside them. Its pair's own decision answers such a
/// request ([`PairLists::decide_over`]), and asks its admission too.
///
/// In line at its callers: the decision's pass keeps the rows it had.
///
/// [`PairLists::decide_over`]: crate::engine::in_process::pair::PairLists::decide_over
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

/// The wires' test of an encode request whose constraints `cx` state wires: every worker of its
/// pair's two lists is dialed on one of them and, where it carries an item, its encoders' list
/// holds no encoder or one dialed on a stated wire. Also answers the encoders' list where the test
/// asked its cell. A request that [`decide`] declines for failing it is asked nothing of its
/// admission ([`declined_ahead`]).
#[inline(always)]
fn on_its_wires<'m>(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'m>,
    (prefill, decode): (&PoolMembers, &PoolMembers),
    items: &EncodeItems<'_>,
    cx: &Constraints<'_>,
) -> (bool, Option<&'m PoolMembers>) {
    let wires = cx.wire_modes;
    // The pair's two lists are their host's to hand on the request's
    // wires: every worker of both is dialed on one.
    let on_wires = wires.contains(prefill.wires().union(decode.wires()));
    if !on_wires || items.keys.is_empty() {
        return (on_wires, None);
    }
    // The encoders are held to less: the decision leaves out each one off
    // the stated wires, so one on them is enough. A list of no encoder is
    // the encode side's own gap.
    let asked = own.members_of(lists.encoders);
    let theirs = asked.wires();
    (theirs.is_empty() || theirs.intersects(wires), Some(asked))
}

/// Whether an encode request that states the later decode is declined for it ([`DECODE_LATER`]):
/// its items hold its decode to the ones that take images, or its hard demand names its media
/// ([`splits`]). It reads the request's own facts and no list, so it holds also where no decode
/// takes images. A request it declines is asked nothing of its admission ([`declined_ahead`]).
#[inline(always)]
fn held_from_a_later_decode(request: &Request<'_>, items: &EncodeItems<'_>) -> bool {
    // A decode asked again takes no items: it reads no image fact, and it
    // holds the decode to the whole demand, the media's part with it.
    let images = items.holds_decode_to_images(request.facts.media.holds_pixels());
    let cx = &request.constraints;
    cx.decode_later && (images || splits(items, cx.demands))
}

/// The entry of an encode request that asks its admission
/// ([`asked_of_its_admission`]).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Entry {
    /// The lists' own decision ([`EncodeLists::decide`]): it declines no
    /// request ahead of its pass, and issues no lease.
    Lists,
    /// The decision that issues no lease
    /// ([`Loaded::decide_encode_without_lease`]).
    Unleased,
    /// The decision that issues a lease ([`decided`]). Its ask keeps a booking, as
    /// [`Self::Unleased`]'s does where that entry is handed an asker's word.
    Leased,
    /// [`Self::Leased`] under a document that states a limit of tokens: [`charged_keeping`]
    /// charged the request ahead, so the ask judges it and keeps a booking, and asks no limit.
    Settling,
    /// [`Self::Unleased`] with an asker's word under a document that states a limit of tokens:
    /// [`charged_beside`] charged it ahead; the ask judges, books by that word, asks no limit.
    SettlingBeside,
}

/// Whether an entry's decision declines the request ahead of its pass, for its wires
/// ([`on_its_wires`]) or the later decode ([`held_from_a_later_decode`]); `sides` are the engine's
/// values of its pair's two lists. Such a request is its host's to place: the ask
/// ([`asked_of_its_admission`]) and the limits' step ahead of it ([`charged_keeping`]) skip it.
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

/// The admission ask of an encode request ahead of its decision, at its call's first ask only.
/// Every entry makes it, here or through [`asked_sizing`], behind [`asks_its_admission`]:
/// [`decided`], [`Loaded::decide_encode_without_lease`] and [`EncodeLists::decide`]. So a request
/// is charged and judged once by whichever call decides it, one whose binding is of another plan
/// included ([`admitted::leased`](super::super::admitted::leased)).
///
/// A request these lists leave to its pair ([`left_to_its_pair`]) is asked by its pair's
/// decision; here only its encoders' list is asked its word, where its own model's load limits may
/// read that pool. At every entry but [`Entry::Lists`], one its decision declines ahead
/// ([`declined_ahead`]) is asked nothing. Any other is asked over the lists of its own road
/// ([`asked_with_encoders`], [`asked_over`]). A limit of tokens charges the size `asker` states,
/// else the placing call's (`late`).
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

/// [`asked_of_its_admission`] at an entry whose decision can take the request's admission step
/// inside it: [`decided`] and the lists' own decision. A request sized by its prefills' column is
/// asked nothing here: `sized` is filled with its load limits and road ([`SizedRoad`]), no limit
/// charged it here, no part of it is booked, and the step answered is of no use. Every other
/// request is asked as ever, at its whole prompt under such load limits too, and `sized` stands
/// as it was handed.
///
/// A request is sized only under a document whose `epd` bindings name an admission that reads the
/// tokens left to prefill (`sizes_encode`), and only where its lists found such load limits at
/// their first asks ([`PoolMembers::may_size`]).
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

/// The one body of [`asked_of_its_admission`] and of [`asked_sizing`], in
/// line in each. `sized` is the room that the second hands for the load
/// limits and the road of a request that takes its step inside its
/// decision. The first hands no room, and its copy holds no row of that
/// road.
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
    let cx = &request.constraints;
    if !super::super::made::first_ask(late) {
        return Step::Go;
    }
    let facts = &request.facts;
    // Whether a load limit of the document reads the encoders' pool. Under a
    // document with none no list of theirs is asked.
    let load_limited = own.document.load_limits_encoders;
    if left_to_its_pair(cx) {
        // The pair's own decision asks its two lists alone: the encoders'
        // list is asked its word here, by the snapshot this request reads,
        // where the load limits of the request's own model may read their pool.
        if load_limited && own.members_of(lists.pair.prefill).may_gate_encoders() {
            let encoders = own.members_of(lists.encoders);
            let place = (facts.model, facts.phase);
            super::super::admitted::encoders_asked_over(own, encoders, place, loads, now);
        }
        return Step::Go;
    }
    let (prefill, decode) = lists.asked(own);
    if by != Entry::Lists && declined_ahead(own, lists, (prefill, decode), request, items) {
        return Step::Go;
    }
    let (pair, entry) = ([prefill, decode], (late, asker, by));
    // Under a document whose `epd` bindings name an admission reading tokens
    // left to prefill, the road's lists say what each kept of its first ask;
    // where every list was asked and none found such limits, it is asked as ever.
    if let Some(found) = sized {
        if own.document.sizes_encode {
            let gated = load_limited && prefill.may_gate_encoders();
            let item = !items.keys.is_empty();
            let third = gated && item && own.members_of(lists.encoders).may_size(2);
            if prefill.may_size(0) || decode.may_size(1) || third {
                *found = sized_over(own, lists, request, (pair, gated, item), late, loads, now);
                if found.is_some() {
                    return Step::Go;
                }
            }
        }
    }
    // The encoders' list is asked only where the request's own model's load
    // limits may read their pool, whatever another admission writes.
    if load_limited && prefill.may_gate_encoders() {
        let item = !items.keys.is_empty();
        return asked_with_encoders(own, lists, facts, (&pair, item), loads, entry, now);
    }
    asked_over(own, facts, &pair, entry, loads, now)
}

/// Whether an encode request is asked its admission at its entry ([`asked_of_its_admission`]):
/// the document turns an admission on, and a binding that the request's model can take names one
/// that is on, by the word of the request's prefills' list
/// ([`PoolMembers::admits_ahead`](super::super::PoolMembers::admits_ahead)). The list is asked by
/// the phase the request's facts state, which is the phase its limits and its judge find its
/// binding by.
///
/// A request of a model whose bindings name no admission is charged nothing and held by nothing,
/// whatever another model's admission writes.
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

/// The encoders' road of [`asked_of_its_admission`], where the request's own model's load limits
/// may read the encoders' pool. With an `item` it is asked over its three lists, the encoders'
/// third; with none it needs no encoder, so their list is asked its word and the request is asked
/// over its `pair`'s two. Out of line so that a request whose load limits read no encoders' pool
/// pays only the tests ahead of the call.
#[inline(never)]
fn asked_with_encoders<'m>(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'m>,
    facts: &RequestFacts<'_>,
    (pair, item): (&[&'m PoolMembers; 2], bool),
    loads: Option<&Arc<LoadSnapshot>>,
    entry: (
        Option<&super::super::made::Made<'_, '_>>,
        Option<&super::super::hold::Asker>,
        Entry,
    ),
    now: Instant,
) -> Step<'m> {
    let encoders = own.members_of(lists.encoders);
    if item {
        let three = [pair[0], pair[1], encoders];
        return asked_over(own, facts, &three, entry, loads, now);
    }
    let place = (facts.model, facts.phase);
    super::super::admitted::encoders_asked_over(own, encoders, place, loads, now);
    asked_over(own, facts, pair, entry, loads, now)
}

/// [`asked_of_its_admission`] over `pools`, the lists of the request's own road, by entry `by`:
/// [`Entry::Leased`] by [`admitted::leased`](super::super::admitted::leased), [`Entry::Settling`]
/// by [`admitted::leased_charged`](super::super::admitted::leased_charged), which asks no limit
/// again, an entry handed an `asker` out of line ([`asked_beside`]), and any other by
/// [`admitted::unleased`](super::super::admitted::unleased).
#[inline(always)]
fn asked_over<'m, const N: usize>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    pools: &[&'m PoolMembers; N],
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
        let charged = by == Entry::SettlingBeside;
        return asked_beside(own, facts, pools, (late, asker), charged, loads, now);
    }
    debug_assert!(
        by != Entry::SettlingBeside,
        "a controller's entry that charged its request hands an asker's word"
    );
    // No lease's word would end a booking here.
    match super::super::admitted::unleased(own, facts, pools, late, None, loads, now) {
        Some(refused) => Step::Answer(refused),
        None => Step::Go,
    }
}

/// [`asked_over`] at a controller's entry, handed its asker's word: the ask that keeps a booking
/// ([`admitted::leased`](super::super::admitted::leased)), or for a request the limits `charged`
/// ahead, [`admitted::leased_charged`](super::super::admitted::leased_charged), which asks no
/// limit again. Out of line and cold, so the entry that issues a lease reads no asker's word.
#[cold]
#[inline(never)]
fn asked_beside<'m, const N: usize>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    pools: &[&'m PoolMembers; N],
    (late, asker): (
        Option<&super::super::made::Made<'_, '_>>,
        Option<&super::super::hold::Asker>,
    ),
    charged: bool,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Step<'m> {
    if charged {
        return super::super::admitted::leased_charged(own, facts, pools, late, asker, loads, now);
    }
    super::super::admitted::leased(own, facts, pools, late, asker, loads, now)
}

/// What [`asked_sizing`] fills for a sized request: the load limits, and
/// the pools of the request's own road as the admission's step reads them.
pub(super) type SizedRoad<'m> = (&'m Arc<LoadLimits>, u8);

/// The load limits and road under which an encode request takes its admission step inside its
/// decision, sized by its prefills' column as a pair is
/// ([`pair_inside`](super::super::hold::pair_inside)): its estimate on the prefills, its whole
/// prompt on the decodes, the encoders' pool behind them where `gated` and `item` both hold.
/// `None` for any other request, such as one of a non-`epd` binding: it is asked as ever.
#[cold]
#[inline(never)]
fn sized_over<'m>(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'m>,
    request: &Request<'_>,
    (pair, gated, item): ([&'m PoolMembers; 2], bool, bool),
    late: Option<&super::super::made::Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<SizedRoad<'m>> {
    let facts = &request.facts;
    let sized = if gated && item {
        let three = [pair[0], pair[1], own.members_of(lists.encoders)];
        let held = super::super::hold::pair_inside(own, facts, three, late, loads, now)?;
        (held, FIRST | DECODES | ENCODERS)
    } else {
        let held = super::super::hold::pair_inside(own, facts, pair, late, loads, now)?;
        (held, FIRST | DECODES)
    };
    // The hold is for a request that its decision can place.
    if !own.document.spec.engine().binds_epd(facts) {
        return None;
    }
    if gated && !item {
        let place = (facts.model, facts.phase);
        let encoders = own.members_of(lists.encoders);
        super::super::admitted::encoders_asked_over(own, encoders, place, loads, now);
    }
    Some(sized)
}

/// The limits' step at the entry that issues a lease ([`decided`]), under a document that states
/// a limit of tokens: [`admitted::charge_keeping`](super::super::admitted::charge_keeping) charges
/// the placing call's size on the prefills and decodes; its word, kept under the pair's lease where
/// it names a limit ([`decided_settling`]), is the answer. Taken at every ask, not the first alone.
///
/// # Errors
///
/// The shed of a request that a limit in `enforce` refuses: its judge is
/// not asked, and its entry answers the shed in the place of its decision.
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

/// [`charged_keeping`] at a controller's entry, by the asker's word: it charges the size the
/// frame states (`DecideRequest.body_tokens`) and reads the frame's ticket and gateway, as
/// [`admitted::pair_unleased_keeping`](super::super::admitted::pair_unleased_keeping) does for a
/// pair. A word that names a limit waits behind the decision ([`decided_keeping`]).
///
/// # Errors
///
/// The shed of a request that a limit in `enforce` refuses: its judge is
/// not asked, and its entry answers the shed in the place of its decision.
#[cold]
#[inline(never)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the request's decision, and a boxed one would allocate at each refused request"
)]
fn charged_beside(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'_>,
    request: &Request<'_>,
    items: &EncodeItems<'_>,
    asker: &super::super::hold::Asker,
    now: Instant,
) -> Result<Charged, Decision> {
    if left_to_its_pair(&request.constraints)
        || declined_ahead(own, lists, lists.asked(own), request, items)
    {
        return Ok(Charged::NONE);
    }
    let (facts, stated) = (&request.facts, asker.body_tokens);
    let pools = FIRST | DECODES;
    super::super::admitted::charge_keeping(own, facts, stated, pools, None, Some(asker), now)
}

/// [`Loaded::decide_encode_without_lease`] for a request whose admission's step booked its part
/// beside an asker's word ([`asked_of_its_admission`]): the decision, then `booking` is kept under
/// the request's seed ([`Booking::keep_unfiled`](super::super::hold::Booking::keep_unfiled)). The
/// controller files the pick's lease and moves the booking under it. A decision that picks no
/// pair ends the booking here.
///
/// Out of line and cold: a request that booked no part runs none of it, and its pass keeps no
/// place for a booking across its decision. Its closure is its own, as at [`decided_booked`].
#[cold]
#[inline(never)]
pub(super) fn decided_unfiled<'p>(
    (own, lists, loads, now): (
        Loaded<'_, '_>,
        &EncodeLists<'_>,
        Option<&Arc<LoadSnapshot>>,
        Instant,
    ),
    (request, items, placed, room): (
        &mut Request<'_>,
        EncodeItems<'_>,
        &mut EncodePlaced,
        Option<Room<'_, '_>>,
    ),
    (token_key, sends_to, sends_to_encoder, counted): (
        impl FnOnce(usize) -> Option<TokenKey<'p>>,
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

/// [`Loaded::decide_encode_without_lease`] under a document that states a limit of tokens, for a
/// request a controller decides: [`charged_beside`] first, then the ask, which asks no limit again
/// ([`Entry::SettlingBeside`]), then the decision. A part the step booked is kept under the
/// request's seed, and the charge's word with the calling thread under no seed
/// ([`Unfiled`](super::super::hold::Unfiled)). The controller's filing of the pick's pair moves
/// the booking and takes the word under the pair's lease, and the good end of the pair's decode
/// trues the limits up by it. A decision that picks no pair leaves no word.
///
/// A shed, or the step's ticket or refusal, is the answer, with no encoder placed. A request the
/// step answers was charged, and keeps its charge. Out of line and cold, as [`decided_unfiled`] is.
#[cold]
#[inline(never)]
pub(super) fn decided_keeping<'p>(
    (own, lists, loads, now): (
        Loaded<'_, '_>,
        &EncodeLists<'_>,
        Option<&Arc<LoadSnapshot>>,
        Instant,
    ),
    (request, items, placed, room): (
        &mut Request<'_>,
        EncodeItems<'_>,
        &mut EncodePlaced,
        Option<Room<'_, '_>>,
    ),
    (token_key, sends_to, sends_to_encoder, counted): (
        impl FnOnce(usize) -> Option<TokenKey<'p>>,
        impl Fn(&Target) -> bool,
        impl Fn(u32) -> bool,
        impl FnOnce() -> SessionCountedUnder,
    ),
    asker: &super::super::hold::Asker,
) -> Decision {
    // The ask reads a copy, as at the entry.
    let copy = items;
    let word = match charged_beside(own, lists, request, &copy, asker, now) {
        Ok(word) => word,
        // Answered as a pair is: no encoder is placed.
        Err(refused) => {
            placed.clear();
            return refused;
        }
    };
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
    // The closure is this road's own, as at [`decided_unfiled`].
    let counted = move || counted();
    let mut decision = undecided();
    decide(
        own,
        lists,
        request,
        items,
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

/// [`decided`] for a request whose admission's step booked its part: the decision, shadows' words
/// and issue as there, then `booking` is kept under its pair's lease
/// ([`Booking::keep_pair`](super::super::hold::Booking::keep_pair)). Out of line and cold, with a
/// closure of its own so the decision is compiled for it apart. Its inputs come in four values:
/// handed one by one, they cost a request that books nothing 11 to 16 instructions more.
#[cold]
#[inline(never)]
fn decided_booked<'p>(
    (own, lists, loads, now): (
        Loaded<'_, '_>,
        &EncodeLists<'_>,
        Option<&Arc<LoadSnapshot>>,
        Instant,
    ),
    (request, items, placed, lends): (
        &mut Request<'_>,
        EncodeItems<'_>,
        &mut EncodePlaced,
        Lends<'_>,
    ),
    (token_key, sends_to, sends_to_encoder, counted): (
        impl FnOnce(usize) -> Option<TokenKey<'p>>,
        impl Fn(&Target) -> bool,
        impl Fn(u32) -> bool,
        impl FnOnce() -> SessionCountedUnder,
    ),
    (booking, answer): (super::super::hold::Booking<'_>, &mut DecideOutcome),
) {
    let own = booking.loaded(own);
    let shadowed = own.document.any_shadow;
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    // The closure is this road's own: its type makes the decision behind
    // it a copy no other encode request runs.
    let counted = move || counted();
    decide(
        own,
        lists,
        request,
        items,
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
        &mut answer.decision,
    );
    if shadowed {
        count_sides(own, &said, false);
    }
    // An encode request's pair always takes its lease.
    issued(own, request, answer, None, now, true);
    let later = request.constraints.decode_later;
    booking.keep_pair(own, later, answer);
}

/// [`decided`] for a request that a limit of tokens charged ahead ([`charged_keeping`]): the ask
/// with no limit asked again ([`Entry::Settling`]), the decision, then `word` is kept under its
/// pair's lease with any booking, under one lock
/// ([`keep_pair_charged`](super::super::hold::keep_pair_charged)). A request answered there with
/// a ticket or a refusal keeps its charge. Inputs and closure as at [`decided_booked`].
#[cold]
#[inline(never)]
fn decided_settling<'p>(
    (own, lists, loads, now): (
        Loaded<'_, '_>,
        &EncodeLists<'_>,
        Option<&Arc<LoadSnapshot>>,
        Instant,
    ),
    (request, items, placed, lends): (
        &mut Request<'_>,
        EncodeItems<'_>,
        &mut EncodePlaced,
        Lends<'_>,
    ),
    (token_key, sends_to, sends_to_encoder, counted): (
        impl FnOnce(usize) -> Option<TokenKey<'p>>,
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
    // The ask reads a copy, as at [`decided`].
    let copy = items;
    let asked = (&copy, Entry::Settling);
    let mut sized = None;
    let booking = match asked_sizing(own, lists, request, asked, loads, late, now, &mut sized) {
        Step::Go => None,
        Step::Answer(refused) => {
            // Answered as a pair is: no lease, and no encoder.
            placed.clear();
            answer.decision = refused;
            issued(own, request, answer, None, now, false);
            return;
        }
        Step::Booked(booked) => Some(booked),
    };
    // The request takes its step inside its decision, and the word of its
    // charge is kept with what that step books.
    if let Some(sized) = sized {
        let (by, of) = ((own, lists, loads, now), (request, items, placed, lends));
        let calls = (token_key, sends_to, sends_to_encoder, counted);
        decided_sizing(by, of, calls, (late, sized, Some(word), answer));
        return;
    }
    let own = booking.as_ref().map_or(own, |booking| booking.loaded(own));
    let shadowed = own.document.any_shadow;
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    // The closure is this road's own, as at [`decided_booked`].
    let counted = move || counted();
    decide(
        own,
        lists,
        request,
        items,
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
    // An encode request's pair always takes its lease.
    issued(own, request, answer, None, now, true);
    let later = request.constraints.decode_later;
    super::super::hold::keep_pair_charged(own, booking, later, answer, word);
}

/// [`decided`] for a request that takes its admission step inside its decision, under `sized`'s
/// load limits and road ([`asked_sizing`]). The limits charge it first, but under a document that
/// states a limit of tokens [`charged_keeping`] charged it ahead and [`decided_settling`] hands
/// `charged` where a limit was named. The step is taken once ([`once`](super::super::hold::once)),
/// at the prefills' estimate, or at the whole prompt behind a decision declined before its columns.
#[cold]
#[inline(never)]
fn decided_sizing<'p>(
    (own, lists, loads, now): (
        Loaded<'_, '_>,
        &EncodeLists<'_>,
        Option<&Arc<LoadSnapshot>>,
        Instant,
    ),
    (request, items, placed, lends): (
        &mut Request<'_>,
        EncodeItems<'_>,
        &mut EncodePlaced,
        Lends<'_>,
    ),
    (token_key, sends_to, sends_to_encoder, counted): (
        impl FnOnce(usize) -> Option<TokenKey<'p>>,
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
    // Under a document that states a limit of tokens the entry's own step
    // charged the request ahead of its ask: a word that names a limit comes
    // with the road that keeps it, and a word of none charged nothing.
    let charged = charged.or_else(|| own.document.settles.then_some(Charged::NONE));
    let word = match charged {
        Some(word) => word,
        None => match super::super::admitted::charged_first(own, &request.facts, late, None, now) {
            None => Charged::NONE,
            Some(refused) => {
                // Answered as a pair is: no lease, and no encoder.
                placed.clear();
                answer.decision = refused;
                issued(own, request, answer, None, now, false);
                return;
            }
        },
    };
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
    // The closure is this road's own, as at [`decided_booked`].
    let counted = move || counted();
    let mut taken = None;
    let stepped = StepBy(
        |facts: &RequestFacts<'_>, prefills: &[AffinityFacts], cx: &Constraints<'_>| {
            super::super::hold::once(&mut taken, || {
                let left = super::super::hold::pair_estimate(own, load_limits, facts, prefills, cx);
                super::super::hold::sized_step(own, load_limits, facts, road, late, now, left)
            })
        },
    );
    decide(
        own,
        lists,
        request,
        items,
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
            // Answered as a pair is: no lease, and no encoder.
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
    // An encode request's pair always takes its lease.
    issued(own, request, answer, None, now, true);
    let later = request.constraints.decode_later;
    if word.any() {
        super::super::hold::keep_pair_charged(own, booking, later, answer, word);
    } else if let Some(booking) = booking {
        booking.keep_pair(own, later, answer);
    }
}

/// One decision of an encode request by `own`, the engine of a gateway's own process, over the
/// `lists` its host handed: [`decide`] with the lease a pick issues, its pair's two sides as a
/// pair's first decision ([`issued`]) and nothing for an encoder. A decision that picks no pair
/// issues nothing. Under a document that names a shadow, each side's shadow word is counted ahead
/// of the issue ([`count_sides`]).
///
/// Where [`asks_its_admission`], the request is asked first ([`asked_of_its_admission`]); one it
/// refuses is answered ahead of its shadows, none asked or counted. Under a document that states
/// a limit of tokens the limits are asked ahead of that ([`charged_keeping`]). A request that
/// booked, was charged by such a limit or is sized is decided out of line ([`decided_booked`],
/// [`decided_settling`], [`decided_sizing`]). `late` is the request as the engine's call made it.
#[expect(
    clippy::too_many_arguments,
    reason = "an encode request's inputs, where its caller sends it, its call's request and its answer's room"
)]
pub(in crate::engine::in_process) fn decided<'p>(
    own: Loaded<'_, '_>,
    lists: &EncodeLists<'_>,
    request: &mut Request<'_>,
    items: EncodeItems<'_>,
    loads: Option<&Arc<LoadSnapshot>>,
    placed: &mut EncodePlaced,
    now: Instant,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    sends_to: impl Fn(&Target) -> bool,
    sends_to_encoder: impl Fn(u32) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    lends: Lends<'_>,
    late: Option<&super::super::made::Made<'_, '_>>,
    answer: &mut DecideOutcome,
) {
    // A request of a model whose bindings name no admission is asked
    // nothing: one test of the document's word and one of its prefills'
    // list stand here for it.
    if asks_its_admission(own, lists, &request.facts) {
        // The ask reads a copy: the decision's own items are lent to no
        // call, and stay where the pass keeps them.
        let copy = items;
        // Under a document that states a limit of tokens the limits are asked
        // first. A request such a limit charged is decided out of line; one none
        // charged goes on, and its ask asks no limit again.
        let mut sized = None;
        let step = if own.document.settles {
            match charged_keeping(own, lists, request, &copy, late, now) {
                Ok(word) if word.any() => {
                    let calls = (token_key, sends_to, sends_to_encoder, counted);
                    let (by, of) = ((own, lists, loads, now), (request, items, placed, lends));
                    decided_settling(by, of, calls, (late, word, answer));
                    return;
                }
                Ok(_) => {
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
            // A request sized by its prefills' column takes its step inside
            // its decision, out of line too; its ask says so in `sized`.
            Step::Go => {
                if let Some(sized) = sized {
                    let calls = (token_key, sends_to, sends_to_encoder, counted);
                    let (by, of) = ((own, lists, loads, now), (request, items, placed, lends));
                    decided_sizing(by, of, calls, (late, sized, None, answer));
                    return;
                }
            }
            Step::Answer(refused) => {
                // Answered as a pair is: no lease, and no encoder.
                placed.clear();
                answer.decision = refused;
                issued(own, request, answer, None, now, false);
                return;
            }
            // A part that booked is kept behind the issue, out of line:
            // this pass keeps no place for it across its decision. The
            // call hands its words in four values, none one by one.
            Step::Booked(booked) => {
                let calls = (token_key, sends_to, sends_to_encoder, counted);
                let (by, of) = ((own, lists, loads, now), (request, items, placed, lends));
                decided_booked(by, of, calls, (booked, answer));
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
    // An encode request's pair always takes its lease.
    issued(own, request, answer, None, now, true);
}
