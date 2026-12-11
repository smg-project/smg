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

/// One decision of an encode request by `own` over the `lists` its host
/// handed, and nothing its host hears of later: no lease is issued, no id
/// is taken and no stage is told. The lists' own decision
/// ([`EncodeLists::decide`]) reads the reports in `loads`, as a pair's
/// first decision reads them ([`super::super::pair::decide`]).
///
/// A request held to wires is its host's to hand a pair's lists for. Where
/// a worker of the pair's two lists is dialed on a wire the request does
/// not state, the request is declined under the wires' name, as a pair is,
/// and no key is placed.
///
/// The encoders are narrowed here, by the decision. An encoder is named by
/// its place in its list, and what its host says of it and of each prefill
/// is laid by that place ([`EncodeLists::facts`],
/// [`EncodeLists::prefill_classes`]), so the host has no narrowed list to
/// hand. A request with items takes each item's encoder among the encoders
/// dialed on a wire it states, and a prefill that only other encoders hand
/// to is not its pair's. Where the list holds encoders and none is dialed
/// on a stated wire, the request is declined under the wires' name too. A
/// request with no item reads the pair's two lists and no encoder's wire:
/// it takes no encoder.
///
/// A request that states the later decode is declined under
/// [`DECODE_LATER`], and no key is placed, where its decode is held to the
/// ones that take images: by its demand ([`EncodeItems::decode_images`]),
/// or by the preference of references beside an image or a video
/// ([`EncodeItems::references`]). The entries that decide a decode again
/// take no items ([`WorkerLists::Encode`]). The decline reads the request's
/// own facts and no list, so it stands also where no decode takes images.
/// A request with items whose hard demand names its media is declined so
/// too ([`splits`]): this decision leaves that part of the demand to the
/// encoders, and a decode asked again would hold the decode to it.
///
/// `sends_to` says whether the request's caller sends it to a target of
/// the pick ([`RequestMaker::sends_to`]): each side's record of sent
/// prefixes is written for the first target it takes, as a pair's is.
/// `sends_to_encoder` says whether it sends to an encoder the decision
/// placed ([`RequestMaker::sends_to_encoder`]): the record is written for
/// no target where it does not. The decision is written into `into`,
/// which the caller lends.
///
/// `stepped` is the admission's step of a request that is sized by its
/// prefills' column ([`asked_sizing`]), handed on to the pass as it
/// stands. Every other request hands [`NoStep`].
///
/// [`WorkerLists::Encode`]: crate::engine::in_process::WorkerLists::Encode
/// [`RequestMaker::sends_to`]: crate::engine::decision_engine::RequestMaker::sends_to
/// [`RequestMaker::sends_to_encoder`]: crate::engine::decision_engine::RequestMaker::sends_to_encoder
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
    stepped: impl PairStep,
    into: &mut Decision,
) {
    // The engine's own value of each of the pair's lists, asked of the
    // list's cell once. The encoders' is asked where it is read: here
    // for the wires of a request with items whose pair's lists are on its
    // wires, and else where their rows are written.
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

/// The wires' test of an encode request whose constraints `cx` state
/// wires, over its lists: whether every worker of its pair's two lists is
/// dialed on one of them and, where it carries an item, its encoders'
/// list holds no encoder at all or one dialed on a stated wire. With the
/// answer comes the engine's value of the encoders' list, where the test
/// asked it of its cell.
///
/// A request that fails the test is declined under the wires' name
/// ([`decide`]), and is asked nothing of its admission
/// ([`asked_of_its_admission`]): one function is both tests. In line at
/// both: the decision lends its items to no call.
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
    // The encoders are held to less: the decision leaves out each one
    // dialed on no stated wire, so the list answers where one of its
    // encoders is dialed on one. A list of no encoder is the encode
    // side's own gap.
    let asked = own.members_of(lists.encoders);
    let theirs = asked.wires();
    (theirs.is_empty() || theirs.intersects(wires), Some(asked))
}

/// Whether an encode request that states the later decode is declined for
/// it ([`DECODE_LATER`]): its items hold its decode to the ones that take
/// images, or its hard demand names its media ([`splits`]). The test
/// reads the request's own facts and no list.
///
/// A request it declines is asked nothing of its admission
/// ([`asked_of_its_admission`]): one function is both tests. In line at
/// both: the decision lends its items to no call.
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
    /// The decision that issues a lease ([`decided`]). Its ask keeps a
    /// booking. So does the ask of [`Self::Unleased`] where that entry is
    /// handed an asker's word.
    Leased,
    /// [`Self::Leased`] under a document that states a limit of tokens: the
    /// limits charged the request ahead of its ask, by the step that keeps
    /// the word of its charge ([`charged_keeping`]). The ask judges it and
    /// keeps a booking, and asks no limit.
    Settling,
    /// [`Self::Unleased`] beside an asker's word, under a document that
    /// states a limit of tokens: the limits charged the request ahead of
    /// its ask, by that word and by the step that keeps the word of its
    /// charge ([`charged_beside`]). The ask judges it and keeps a booking
    /// by the asker's word, and asks no limit.
    SettlingBeside,
}

/// Whether the decision of an entry declines the request ahead of its
/// pass: for its wires ([`on_its_wires`]) or for the later decode
/// ([`held_from_a_later_decode`]). `sides` are the engine's values of its
/// pair's two lists. Such a request is its host's to place, and its
/// admission is asked nothing of it: one function is that test for the ask
/// ([`asked_of_its_admission`]) and for the limits' step that stands ahead
/// of it ([`charged_keeping`]).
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

/// What an encode request is asked of its admission ahead of its decision,
/// at its call's first ask: what a pair is asked there, over its three
/// lists. A request with an item is a request of its binding's admission
/// as its pair is. Every entry of an encode request makes this call ahead
/// of its decision: the one that issues a lease ([`decided`]), the one
/// that issues none ([`Loaded::decide_encode_without_lease`]) and the
/// lists' own ([`EncodeLists::decide`]). So a request is charged and
/// judged once by whichever call decides it. Each makes the call behind
/// one test ([`asks_its_admission`]): a request of a model whose bindings
/// name no admission that is on is asked nothing.
///
/// Two requests are asked nothing here. One is a request that these lists
/// leave to its pair ([`left_to_its_pair`]): the pair's own decision asks
/// it, over its two lists, and the encoders' list is asked its word here
/// ([`admitted::encoders_asked_over`](super::super::admitted::encoders_asked_over)).
/// The other is a request that its entry's decision declines ahead of its
/// pass, for its wires or for the later decode ([`on_its_wires`],
/// [`held_from_a_later_decode`]). Such a request is its host's to place,
/// and is neither charged nor judged, as a pair declined for its wires is
/// not ([`admitted::pair`](super::super::admitted::pair)). `items` are the
/// request's own, and `by` names the entry that asks ([`Entry`]). The
/// decision of every entry but the lists' own makes those two tests
/// ([`decide`]): the lists' own decision declines nobody so.
///
/// A request whose binding is of another plan is asked all the same. The
/// ask reads the admission by the request's model and phase, whatever plan
/// the binding states, as a pair's ask does. Its rate limits charge such a
/// request and its `count-only` load limits count it. Load limits under
/// `enforce` take no step for it, so no hold takes it: the ask that keeps a
/// booking holds a request whose own binding states the plan `epd`, and
/// asks any other as an entry with no lease behind it does
/// ([`admitted::leased`](super::super::admitted::leased)). Its decision then
/// declines it under the binding's name
/// ([`BINDING`](crate::engine::decision::BINDING)). A limit in `enforce`
/// with no room answers it the limits' shed ahead of that decline.
///
/// A request that goes on is asked over the lists of its own road. One
/// with an item is asked over its three lists. One with no item needs no
/// encoder, so their pool is off its road: it is asked over its pair's
/// two lists, with the encoders' list asked its word beside, as the
/// placing call has three lists with no item. So a request with no item
/// counts the same by every entry.
///
/// The encoders' list is asked under a document a load limit of which reads
/// their pool
/// ([`InForce::load_limits_encoders`](super::super::document::InForce::load_limits_encoders)),
/// for a request whose own model's load limits may read it: its prefills'
/// list says so in one byte ([`PoolMembers::may_gate_encoders`]). That road
/// stands out of line ([`asked_with_encoders`]). Every other request is
/// asked here over its pair's two lists, and no list of the encoders is
/// asked for it: it pays the document's test, and under such a document
/// that byte.
///
/// The limits come first
/// ([`admitted::charge`](super::super::admitted::charge)). The answer is the shed
/// of a request that a limit in `enforce` refuses, and its judge is not
/// asked. Under a document that states a limit of tokens, the entry that
/// issues a lease asks the limits ahead of this ask, by the step that
/// keeps the word of the charge ([`charged_keeping`]), and this ask asks
/// none ([`Entry::Settling`]). A controller's entry does so too, by its
/// asker's word ([`charged_beside`], [`Entry::SettlingBeside`]).
///
/// Then the judge ([`admitted::judge`](super::super::admitted::judge)). Under
/// `count-only` at the whole `share` the request is judged and counted, and
/// is decided at once whatever the answer. A load limit of the encoders only
/// gates. No count takes an encoder's send, so the request adds no part
/// to it.
///
/// An admission that keeps a booking, one under `enforce`, at a `share`
/// under 1 or at one that follows the count of hosts, is not judged by
/// that call: the judge answers its load limits, and
/// the request takes the pair's step. At the entry that issues a lease
/// ([`Entry::Leased`]) it takes that step by its own road
/// ([`admitted::leased`](super::super::admitted::leased)): it books on the load limits
/// of its prefills and of its decodes, and with an item its road holds
/// its encoders' pool too. A ticket or a refusal is the request's answer,
/// as a pair's is: no lease, and no encoder placed. A part that books is
/// handed back, and its caller keeps it under the pair's lease behind the
/// issue. The step is the pair's own: no second file of tickets and no
/// second booking stand here.
///
/// At an entry that issues no lease, a lease's word ends a booking only
/// where the entry's host files that lease. A controller does. Its entry
/// hands the asker's word ([`Loaded::decide_encode_without_lease`]), and
/// the request takes the step by that word, as at the entry that issues a
/// lease. A ticket or a refusal is its answer. A part that books is
/// handed back, and that entry keeps it under the request's seed until
/// the controller files the pair's lease ([`decided_unfiled`]). A
/// controller's engine is built at the whole `share`: under `count-only`
/// the judge counts its request, which takes no step.
///
/// An entry that hands no asker's word has no lease behind it: the lists'
/// own decision, and a caller that is no controller. The request is asked
/// there in the one body of a pair's ask at such an entry
/// ([`admitted::unleased`](super::super::admitted::unleased)). Under `count-only`
/// it takes the step and its booking ends at once: it is counted against
/// the room that the kept bookings leave, and no part of it stays booked.
/// Under `enforce` it takes no step there.
///
/// Three lists with no item that the placing call places are not asked
/// here: they are placed as their pair
/// (`place::encode::three`), and the pair's
/// own road keeps such a request's booking under its lease, as a pair's.
///
/// The size a limit of tokens charges is the placing call's own where
/// `late` is that call's request
/// ([`body_tokens`](super::super::made::body_tokens)). Elsewhere it is the size
/// that `asker` states: a controller's deciding thread hands its frame's
/// (`DecideRequest.body_tokens`) beside the ticket that the frame states,
/// and the lists' own decision hands no word. So a controller charges an
/// encode request what a gateway that decides alone charges it.
///
/// Out of line and cold: a document that turns no admission on runs none
/// of it.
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

/// [`asked_of_its_admission`] at an entry whose decision can take the
/// request's admission step inside it: the entry that issues a lease
/// ([`decided`]) and the lists' own decision. A request that is sized by its
/// prefills' column is asked nothing here: `sized` is filled with its load
/// limits and its road ([`SizedRoad`]), no limit charged it, no part of it
/// is booked, and the word answered is of no use. Its pick states what its
/// prefill holds, as every encode request's does where its prefill profile
/// reads who holds the prompt, so its prefill's send counts what that worker
/// leaves. Every other request is asked as ever, at its whole prompt under
/// such load limits too, and `sized` stands as it was handed.
///
/// One test of the document's word for an encode request (`sizes_encode`)
/// stands in this ask for the term, behind the tests that leave a request
/// to its pair or to the decision that declines it. So a request of a
/// document that turns no admission on runs nothing for the term, and one of
/// a document whose `epd` bindings name no admission that reads the tokens
/// left to prefill pays that test. Under any other document the ask reads
/// what the request's lists kept of their first asks
/// ([`PoolMembers::may_size`]), and a request whose lists found no such load
/// limits goes on as ever.
///
/// Out of line and cold, as that ask is. The word is answered into its
/// caller's room as that ask's is, and the road into a room of its own: a
/// value that held either would be copied whole at each ask.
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
    // The entry that can size its request hands room for that word. Under a
    // document where an `epd` binding names an admission that reads the
    // tokens left to prefill, the lists of the request's road say what each
    // kept of its first ask, pool by pool as the admission's judge reads
    // them. Where every list was asked and none found such load limits, none
    // holds the request, and it is asked as ever: so is a request of a model
    // none of whose bindings names such an admission, beside another model's
    // binding that names one.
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
    // The encoders' road, where the load limits of the request's own model may
    // read their pool: its prefills' list says so, in one byte. A request
    // whose load limits read no such pool has no list of theirs asked, whatever
    // another admission of the document writes.
    if load_limited && prefill.may_gate_encoders() {
        let item = !items.keys.is_empty();
        return asked_with_encoders(own, lists, facts, (&pair, item), loads, entry, now);
    }
    asked_over(own, facts, &pair, entry, loads, now)
}

/// Whether an encode request is asked its admission at its entry
/// ([`asked_of_its_admission`]): the document turns an admission on, and a
/// binding that the request's model can take names one that is on, by the
/// word of the request's prefills' list
/// ([`PoolMembers::admits_ahead`](super::super::PoolMembers::admits_ahead)).
/// The list is asked by the phase the request's facts state, which is the
/// phase its limits and its judge find its binding by.
///
/// A request of a model whose bindings name no admission is charged
/// nothing and held by nothing, whatever another model's admission writes.
/// It pays the document's test and the list's word here, and runs neither
/// the limits' step nor the judge: the ask stands out of line behind this
/// test, at each of the three entries.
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

/// The encoders' road of an encode request's ask
/// ([`asked_of_its_admission`]): the request's own model's load limits may read
/// the encoders' pool, so the encoders' list is asked its word. `pair` are
/// the request's prefills and decodes, and `item` says that it states an
/// item. `entry` is the ask's own word of the request and of its entry,
/// handed on as it stands.
///
/// A request with an item is asked over its three lists: the third is the
/// encoders', and it is asked its word as the pair's two are. One with no
/// item needs no encoder, so their pool is off its road. Their list is
/// asked its word, and the request is asked over its pair's two lists, as
/// the placing call has three lists with no item.
///
/// Out of line, so that a request that reads no load limit of the encoders pays
/// the document's test, and under a document that writes such a load limit the
/// list's byte, and no more. In the ask's own body behind those two tests,
/// this road cost such a request 8 instructions, counted with Callgrind.
/// A request whose load limits read the encoders' pool pays for the call.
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

/// [`asked_of_its_admission`] over `pools`, the lists of the request's own
/// road. An entry whose pick takes a lease asks by the ask that keeps a
/// booking ([`admitted::leased`](super::super::admitted::leased)). The entry that
/// issues that lease (`leased`) hands no asker's word: a host's own call
/// carries its ticket (`late`). Its ask stands here in line, and reads no
/// word of an asker. A controller's entry hands what the controller says
/// of the ask (`asker`), its ticket among it, and the controller files the
/// lease: it asks out of line ([`asked_beside`]). Any other entry asks in
/// the one body of a pair's ask at an entry that issues none
/// ([`admitted::unleased`](super::super::admitted::unleased)).
///
/// The entry that issues a lease under a document that states a limit of
/// tokens charged its request ahead of this ask ([`Entry::Settling`]): the
/// request is judged and takes its step, and no limit is asked again
/// ([`admitted::leased_charged`](super::super::admitted::leased_charged)).
/// So did a controller's entry under such a document, by its asker's word
/// ([`Entry::SettlingBeside`]): its ask stands out of line, beside that
/// word's other ask ([`asked_beside`]).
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

/// [`asked_over`] beside an asker's word, at a controller's entry: the ask
/// that keeps a booking, handed that word
/// ([`admitted::leased`](super::super::admitted::leased)). A request that the
/// limits `charged` ahead of this ask, by the step that keeps the word of
/// its charge, is judged and takes its step by the same word, and no limit
/// is asked again
/// ([`admitted::leased_charged`](super::super::admitted::leased_charged)).
///
/// Out of line and cold, so that the entry that issues a lease reads no
/// word of an asker in its own ask. In line beside that ask, the word cost
/// a request under `enforce` at that entry 6 instructions, counted with
/// Callgrind.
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

/// The load limits under which an encode request takes its admission step
/// inside its decision: they read the tokens left to prefill, and the
/// request is sized by its prefills' column, as a pair is
/// ([`pair_inside`](super::super::hold::pair_inside)). Its part is its
/// pair's, with an item as with none: its estimate on the prefills, and
/// its whole prompt on the decodes. Its pick states what its prefill holds,
/// as every encode request's does where its prefill profile reads who
/// holds the prompt, so its prefill's send counts what that worker leaves.
///
/// `None` for every other request, which is asked as ever, at its whole
/// prompt under such load limits too: a request whose own binding is of
/// another plan than `epd`, which its decision declines, and a request of
/// a band that its admission does not hold. Nothing sizes that last one,
/// and its prefill's send counts what that worker leaves all the same, as
/// such a pair's does. An entry that a deciding thread asks does not call
/// here: a host of frames sizes no request of more lists than one.
///
/// `pair` are the request's prefills and decodes as its ask reads them
/// ([`asked_sizing`]). `gated` says that its load limits may read the
/// encoders' pool, and `item` that it states an item: the encoders' list
/// stands behind the pair's two where both hold. A request with no item has
/// that list asked its word beside, once it is known to take its step
/// inside its decision.
///
/// The ask calls here where a list of the request's road may hold load
/// limits that read the tokens left to prefill. A request whose own binding
/// names no such admission, beside a binding of its own model that names
/// one, would run this road down to the judge's test of its own binding.
/// No document brings one here: two bindings of a model are told apart by
/// a fact of the request, a document that matches by one takes no side
/// that reads who holds a prompt, and its word for an encode request is
/// then unset.
///
/// Out of line and cold: a request whose lists found no such load limits
/// runs none of it.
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

/// The limits' step of an encode request at the entry that issues a lease
/// ([`decided`]), under a document that states a limit of tokens: the
/// request is charged by the step that keeps the word of its charge
/// ([`admitted::charge_keeping`](super::super::admitted::charge_keeping)), and the
/// word is the answer. A word that names a limit is kept under the pair's
/// lease, behind the issue ([`decided_settling`]): the end of the pair's
/// decode states the request's tokens, and trues the limits up by it. A
/// word of none leaves the request to the roads of any other document: no
/// limit of tokens charged it.
///
/// The step is asked at each ask of the request, where its admission is
/// asked at the call's first alone ([`asked_of_its_admission`]): a decision
/// that a placing call makes again takes the word made again. The two
/// requests that ask is asked nothing of are charged nothing here either,
/// at each ask: one that these lists leave to its pair
/// ([`left_to_its_pair`]), and one that the decision declines ahead of its
/// pass ([`declined_ahead`]).
///
/// A limit of tokens charges the size the placing call states
/// ([`body_tokens`](super::super::made::body_tokens)), on the pools that a ticket
/// of the request bears: its prefills' and its decodes', with an item as
/// with none.
///
/// Out of line and cold: a document that states no limit of tokens calls
/// it nowhere.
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

/// [`charged_keeping`] at a controller's entry
/// ([`Loaded::decide_encode_without_lease`]), under a document that states
/// a limit of tokens: the limits' step that keeps the word of a charge, by
/// the asker's word. The request is charged the size that its frame states
/// (`DecideRequest.body_tokens`), and the step reads the ticket that the
/// frame states and its gateway, as a pair's does at that host
/// ([`admitted::pair_unleased_keeping`](super::super::admitted::pair_unleased_keeping)).
/// A word that names a limit waits with the deciding thread behind the
/// request's decision ([`decided_keeping`]). The controller keeps it under
/// the pair's lease that it files, and the end of the pair's decode trues
/// the limits up by it.
///
/// The two requests that the ask is asked nothing of are charged nothing
/// here either, as at the entry that issues a lease: one that these lists
/// leave to its pair, and one that the decision declines ahead of its
/// pass.
///
/// Out of line and cold: a document that states no limit of tokens calls
/// it nowhere, and neither does an entry that is handed no asker's word.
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

/// [`Loaded::decide_encode_without_lease`] for an encode request whose
/// admission's step booked its part beside an asker's word
/// ([`asked_of_its_admission`]): the decision as that entry makes it, and
/// then `booking` is kept under the request's seed, as a pair's is at a
/// controller's entry
/// ([`Booking::keep_unfiled`](super::super::hold::Booking::keep_unfiled)). The
/// controller files the pick's lease and moves the booking under it. A
/// decision that picks no pair ends the booking here.
///
/// Out of line and cold: a request that booked no part runs none of it,
/// and its pass keeps no place for a booking across its decision. The
/// closure it hands the decision is this road's own, as at
/// [`decided_booked`]: the decision is compiled for it apart, and the
/// copy that stands in line at that entry keeps its one caller.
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
        NoStep,
        &mut decision,
    );
    debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
    booking.keep_unfiled(own, &mut decision);
    decision
}

/// [`Loaded::decide_encode_without_lease`] under a document that states a
/// limit of tokens, for a request that a controller decides: the limits'
/// step first, by the asker's word and by the step that keeps the word of
/// the charge ([`charged_beside`]). Then the request's ask, which asks no
/// limit again ([`Entry::SettlingBeside`]), and the decision as that entry
/// makes it.
///
/// What the two asks leave is kept behind the decision as a pair's is at
/// that host ([`Unfiled`](super::super::hold::Unfiled)): a part that the
/// hold's step booked, under the request's seed, and the word of the charge
/// with the calling thread, under no seed. The controller files the pick's
/// pair on that thread. Its filing moves the booking and takes the word
/// under the pair's lease, and the good end of the pair's decode trues the
/// limits up by it. A decision that picks no pair leaves no word.
///
/// A request that a limit in `enforce` refuses is answered its shed, and
/// one that the hold's step answers its ticket or its refusal: no encoder
/// is placed for either. The second was charged, and keeps its charge. Its
/// ticket's turn takes the word made again.
///
/// Out of line and cold: a request of a document that states no limit of
/// tokens runs none of it. It decides by a copy of the decision of its
/// own and takes its inputs in four values, as [`decided_unfiled`] does
/// and for its reasons.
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
        NoStep,
        &mut decision,
    );
    debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
    if let Some(unfiled) = super::super::hold::Unfiled::of(booking, Some(word)) {
        unfiled.keep(own, &mut decision);
    }
    decision
}

/// [`decided`] for an encode request whose admission's step booked its
/// part ([`asked_of_its_admission`]): the decision, its shadows' words and
/// its issue as [`decided`] has them, and then `booking` is kept under its
/// pair's lease, as a pair's is kept
/// ([`Booking::keep_pair`](super::super::hold::Booking::keep_pair)).
///
/// Out of line and cold: a request that booked no part runs none of it,
/// and its pass keeps no place for a booking across its decision.
///
/// It decides by a copy of the decision of its own, the form of a pair's
/// road that holds (`decided_holding`). The closure it hands the decision
/// is this road's own, so the decision is compiled for it apart, and the
/// copy that stands in line at [`decided`] keeps its one caller.
///
/// Its inputs come in four values, and the call hands none of them one by
/// one. A call that handed these fourteen words one by one changed how
/// its caller hands the words of its every call: a request that books
/// nothing then paid 11 to 16 instructions more, counted with Callgrind.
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

/// [`decided`] for an encode request that a limit of tokens charged: the
/// decision, its shadows' words and its issue as [`decided`] has them, and
/// then what the limits charged the request, `word`, is kept under its
/// pair's lease, as a pair's is
/// ([`keep_pair_charged`](super::super::hold::keep_pair_charged)).
///
/// The request was charged ahead of this road, by the step that keeps the
/// word ([`charged_keeping`]). Its admission is asked the rest here: the
/// judge and the hold's step, and no limit again ([`Entry::Settling`]). A
/// request that takes a ticket or is refused there was charged, and keeps
/// its charge. The word is kept with the request's booking, under one
/// lock, or alone where it booked none. The end of the pair's decode takes
/// it there, and trues the limits up.
///
/// Out of line and cold: a request that no limit of tokens charged runs
/// none of it. It decides by a copy of the decision of its own and takes
/// its inputs in four values, as [`decided_booked`] does and for its
/// reasons.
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

/// [`decided`] for an encode request that takes its admission step inside
/// its decision, under the load limits and over the road of `sized`
/// ([`asked_sizing`]): the form of a pair's road that sizes
/// (`decided_sizing` of [`super::super::pair`]). The request's part is one
/// request and its estimate of the tokens it leaves to prefill, by its
/// prefills' column
/// ([`pair_estimate`](super::super::hold::pair_estimate)), so its step
/// stands inside its decision, where the pass is handed that column, ahead
/// of every stage. A request that the step answers leaves its ticket or
/// its refusal, and its count: no stage is asked, no shadow is counted,
/// and no encoder is placed.
///
/// The limits come first, as ahead of any ask. Under a document that
/// states a limit of tokens the entry's own step charged the request ahead
/// of its ask ([`charged_keeping`]): `charged` is the word that named a
/// limit, handed by the road that keeps it ([`decided_settling`]), and none
/// where no limit was named. Under any other document the plain step
/// charges the request here. The step
/// is taken once ([`once`](super::super::hold::once)): a side that walks a
/// tree its host lends may ask it again, and reads the first answer. A
/// decision that is declined ahead of its columns takes the step behind
/// it, at the whole prompt, so every first ask is judged and counted once.
/// A part that books is kept under the pair's lease, with the word of the
/// request's charge where a limit of tokens charged it.
///
/// Out of line and cold: a request that is not sized so runs none of it.
/// It decides by a copy of the decision of its own and takes its inputs in
/// four values, as [`decided_booked`] does and for its reasons.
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

/// One decision of an encode request by `own`, the engine of a gateway's
/// own process, over the `lists` its host handed, as the host takes it: the
/// decision ([`decide`]) with the lease a pick issued. A pick issues its
/// pair's two sides as a pair's first decision does ([`issued`]), and
/// nothing for an encoder: no stage is told of one. A decision that picks
/// no pair issues nothing. `sends_to` and `sends_to_encoder` are handed to
/// [`decide`] as they stand.
///
/// Under a document that names a shadow, the decision is lent room for
/// what each side's shadow of its pair says beside it ([`SidesSaid`]),
/// with what the request lends such a shadow (`lends`), and each word is
/// counted under its side ahead of the issue ([`count_sides`]), as beside
/// a pair's first decision ([`super::super::pair::decided`]). A document that
/// names none pays the test of that word here, the hand-on of what the
/// request lends, and one test of the room behind the pass, and no call.
/// The pass itself writes its word of the pair for every request: one
/// byte pair at its start and one where it decides the pair.
///
/// Under a document that names an admission that is on, a request is
/// asked of its admission ahead of the decision
/// ([`asked_of_its_admission`]), where a binding of its model names one
/// that is on. `late` is the request as the engine's own call made it.
/// Two tests stand here for it ([`asks_its_admission`]): the document's
/// word, and behind it the word of the request's prefills' list. A
/// request of a model whose bindings name none pays both and is asked
/// nothing. A document that turns no admission on pays the first alone,
/// and runs no instruction of the ask.
/// Its pass still pays for the place of that call, in the moves that
/// keep its values where a call leaves them. A request its admission
/// refuses is answered ahead of its shadows: none is asked, and none is
/// counted. A request whose step booked its part is decided out of line,
/// with its booking ([`decided_booked`]).
///
/// Under a document that states a limit of tokens the limits are asked
/// first, by the step that keeps the word of the request's charge
/// ([`charged_keeping`]), behind one test of that word inside the
/// admission's arm. A request that such a limit charged is decided out of
/// line too, with the word ([`decided_settling`]): its pair's lease keeps
/// it, and the end of the pair's decode trues the limits up.
///
/// The answer is written into `answer`, the room its caller lends, around
/// the room of its decision, as a pair's is ([`super::super::pair::decided`]).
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
        // Under a document that states a limit of tokens the limits are
        // asked first, by the step that keeps the word of the request's
        // charge. A request that such a limit charged is decided out of
        // line, by the road that keeps the word behind its pair's issue. A
        // request that none charged goes on as under any other document,
        // and its ask asks no limit again.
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
            // A request that is sized by its prefills' column takes its
            // step inside its decision, out of line too. Its ask says so,
            // in the room it is handed: a request of a document that turns
            // no admission on runs nothing for the term.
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
        NoStep,
        &mut answer.decision,
    );
    if shadowed {
        count_sides(own, &said, false);
    }
    // An encode request's pair always takes its lease.
    issued(own, request, answer, None, now, true);
}
