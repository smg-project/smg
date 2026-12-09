//! One `Decide` frame as the engine over worker lists takes a request.
//!
//! That engine asks its caller for a request's maker ([`RequestMaker`]) and
//! makes the request itself, under the document that decides.
//! [`FrameRequest`] is the maker of a controller: a checked frame
//! ([`Checked`]), the worker lists the controller hands for the frame's
//! model, and what a controller alone knows of the decision.
//!
//! **No seed and no block hash is made here.** A frame's routing key, its
//! seed and the block hashes of its prompt were made once, by the gateway
//! that asks, and the frame carries them. They are read by the one reader
//! of a frame ([`Checked::facts`], [`Checked::constraints`]). That reader
//! fingerprints a tenant or a session key the frame carries in the clear,
//! at each read.
//!
//! **What a controller adds.** The block hashes are cut at the depth the
//! deciding document reads of them. The budget is what is left of the
//! frame's at the decision. The places of its list the asking gateway may
//! take, and the positions its standing vetoes hold back, are stated by
//! position ([`FrameRequest::held_to`]). A pair's frame whose decision
//! counts the number its request names its decode by states that number
//! ([`FrameRequest::naming_decode`]). A keyed frame's request says that
//! its key's requests are counted on each worker, and the maker says under
//! what name ([`RequestMaker::session_counted_under`]): the session's
//! number, by the decisions the controller holds on file. A frame that
//! states its request's places on its gateway's hash ring is lent the
//! replica's own lay of that ring, under a document that places the
//! request by them ([`FrameRequest::lending`]). Under a document a binding
//! of which matches by a request's estimated uncached tokens, a single
//! request's frame states the estimate its decider took
//! ([`EntryRequest::estimated`]): no frame carries one.
//!
//! **What the maker does not state.**
//!
//! - The asking gateway's wires. The engine declines a list that is not
//!   dialed whole on the wires a request states. The maker's caller states
//!   them as places instead ([`FrameRequest::held_to`]): a worker that
//!   shares no wire with the gateway is no place.
//! - A positive subset hint. No stage of the crate reads one, and the
//!   engine would decline the request that states it. A hint of 0 is a
//!   decision over no candidates, and the maker keeps it. Its answer is
//!   the caller's to give before it asks the engine
//!   (`GatewayPlaces::taken`), and the engine refuses a frame whose caller
//!   gave none: it declines a single request, and it sheds a pair.
//! - A plain request ([`RequestMaker::plain`]). Every decision of a
//!   controller is a whole one, with the alternates its pass finds. A
//!   gateway's dispatch names a target of the answer by its index, and a
//!   gateway cannot ask again for the price of a call.
//!
//! **What stays the caller's.** The lists are the ones read from the frame
//! itself ([`Lists::of`](super::wire::Lists::of)): the two are handed
//! apart. A frame that carries its prompt as text
//! ([`Checked::has_text`]) is refused before its request is made: the
//! maker makes a request of any checked frame. And the worker lists state
//! the store's ids: a frame names the workers it tried and the ones it
//! excludes by them.

use std::{borrow::Cow, sync::Arc, time::Duration};

use smg_worker::load::state::LoadSnapshot;

use super::wire::{Checked, FrameLists};
use crate::{
    document::spec::AppliedSpec,
    engine::{
        decision_engine::{Request, RequestMaker, TokenKey},
        in_process::{LendsLists, WorkerLists},
        view::{Constraints, Identity, RequestFacts, SessionCountedUnder, WireModes},
    },
    policies::consistent_hashing::LentRing,
};

/// One checked `Decide` frame as a request of the engine over worker
/// lists: the frame, its lists as its decider read them, what is left of
/// its budget, the worker lists of its model, and the places of a single
/// request's list its gateway may take.
///
/// `UNKEYED` says whether the request is made with no routing value and no
/// client's value, whatever its frame states ([`FrameRequest::unkeyed`]).
/// `NAMES_DECODE` says whether it states the number its frame names its
/// worker by ([`FrameRequest::naming_decode`]). Each word is the type's
/// and no field: the maker of every other request is compiled with no
/// test of it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameRequest<'a, const UNKEYED: bool = false, const NAMES_DECODE: bool = false> {
    frame: &'a Checked,
    lists: &'a FrameLists<'a>,
    /// What is left of the frame's budget at the decision, in microseconds.
    budget_micros: u32,
    workers: WorkerLists<'a>,
    /// The load snapshot the request's decision reads; `None` for the one
    /// its engine keeps.
    loads: Option<&'a Arc<LoadSnapshot>>,
    /// The places of its list the request may take; `None` for every place.
    places: Option<&'a [u32]>,
    /// The positions a standing veto of the asking gateway holds back.
    stalled: &'a [u32],
    /// Those of `stalled` whose veto no rule lifts.
    held: &'a [u32],
    /// The hash ring the replica lends the request's decision, with the
    /// places its frame states on it ([`FrameRequest::lending`]); `None`
    /// where it lends none.
    ring: Option<&'a dyn LentRing>,
}

impl<'a> FrameRequest<'a> {
    /// `frame` as a request over `workers`, the lists its controller hands
    /// for the frame's model, with `left` of its budget at the decision.
    /// `lists` are the lists its decider read from this frame
    /// ([`Lists::of`](super::wire::Lists::of)) and from no other: the two
    /// are handed apart, and a request made of one frame and another
    /// frame's lists bears that frame's headers and exclusions.
    ///
    /// The request may take every place of its list, and no position is
    /// held back ([`Self::held_to`]). Its decision reads the load snapshot
    /// its engine keeps ([`Self::reading`]).
    ///
    /// `left` is a microsecond or more. A frame with less left is answered
    /// where its decider takes it, and no request is made of it: a request
    /// that states a budget of 0 says that its frame states none.
    pub(crate) fn new(
        frame: &'a Checked,
        lists: &'a FrameLists<'a>,
        left: Duration,
        workers: WorkerLists<'a>,
    ) -> Self {
        Self {
            frame,
            lists,
            // The engine is told what is left in whole microseconds. More
            // than the field holds reads as its widest.
            budget_micros: u32::try_from(left.as_micros()).unwrap_or(u32::MAX),
            workers,
            loads: None,
            places: None,
            stalled: &[],
            held: &[],
            ring: None,
        }
    }

    /// The request lent `ring`: the replica's own lay of its gateways'
    /// hash ring over the workers of the frame's model
    /// ([`Objects::ring`](crate::worker_host::Objects)), or `None`. Lent
    /// one, its decision is stated the places the frame states on its
    /// gateway's ring ([`Checked::ring_places`]), and a ring stage places
    /// the request where the lent ring's walk reaches from the first: the
    /// worker the gateway's own ring gives the request. Under a
    /// bounded-load rule the stage tries the places in their order.
    ///
    /// The maker's caller lends it where the frame states a place and the
    /// deciding document's word for the request is one list of places: a
    /// value's own place
    /// ([`Engine::states_key_place`](crate::engine::Engine::states_key_place)),
    /// or the places of the request's heads
    /// ([`Engine::states_head_places`](crate::engine::Engine::states_head_places)).
    /// A frame that names its profile states its heads' places where its
    /// own binding in its gateway's document places no value by its own
    /// text. Under any other word the frame's places are not read, and the
    /// stage's own ring places the request.
    ///
    /// A request made with no key states no place, a head's either
    /// ([`Self::unkeyed`]). Under the prefix form a frame's list is its
    /// key's place as a head, or its prompt's heads', and the frame does
    /// not say which. So the stage's own ring places such a request, where
    /// a host's own engine places it by its prompt's heads.
    #[must_use]
    pub(crate) fn lending(self, ring: Option<&'a dyn LentRing>) -> Self {
        Self { ring, ..self }
    }

    /// The request held to what its gateway may take of a single request's
    /// list: `places`, the places of the list it may take, ascending and
    /// each once, and `None` for every place; `stalled`, the positions a
    /// standing veto of the gateway holds back; and `held`, those of them
    /// whose veto no rule lifts. Each is stated as the engine takes it
    /// ([`Constraints::places`], [`Constraints::stalled`],
    /// [`Constraints::held`]).
    #[must_use]
    pub(crate) fn held_to(
        self,
        places: Option<&'a [u32]>,
        stalled: &'a [u32],
        held: &'a [u32],
    ) -> Self {
        Self {
            places,
            stalled,
            held,
            ..self
        }
    }

    /// The request with the load snapshot its decision reads: the newest
    /// its deciding thread holds of the replica's load monitor
    /// ([`FrameLoads::newest`](super::frame_loads::FrameLoads::newest)).
    #[must_use]
    pub(crate) fn reading(self, loads: &'a Arc<LoadSnapshot>) -> Self {
        Self {
            loads: Some(loads),
            ..self
        }
    }

    /// The request made with no routing value and no client's value,
    /// whatever its frame states: a request that names its worker over a
    /// list none of whose workers can be sent to. It leaves its worker's
    /// hold and is decided as one that names none, and the worker a request
    /// names outranks its routing value: that value keeps no worker over a
    /// veto. What the one call does there, in a host's own process
    /// ([`InProcess::place`](crate::engine::in_process::InProcess::place)).
    #[must_use]
    pub(crate) fn unkeyed(self) -> FrameRequest<'a, true> {
        self.typed()
    }

    /// The request that states the number its frame names its worker by
    /// (`DecideRequest.named_worker`), as a pair's decision counts it
    /// ([`Constraints::target_worker`]): the frame of a pair whose decode
    /// side alone reads the number, behind the prefill that decision
    /// picks, and an encode request's frame under such a pair, whose
    /// decision counts it among the decodes its encode pass admits. The
    /// number stands beside the decodes it counts, which the
    /// maker's caller states as the decode side's places
    /// ([`Self::over`]). What the one call states of its own pair there,
    /// in a host's own process
    /// ([`InProcess::place`](crate::engine::in_process::InProcess::place)).
    #[must_use]
    pub(crate) fn naming_decode(self) -> FrameRequest<'a, false, true> {
        self.typed()
    }

    /// The request over `workers` in the place of the lists it was made
    /// over: a pair's two lists with other places beside them, for a frame
    /// whose decision is held to the workers its request names.
    #[must_use]
    pub(crate) fn over(self, workers: WorkerLists<'a>) -> Self {
        Self { workers, ..self }
    }

    /// The request that names its frame's entry in the replica's own tree
    /// of sent prefixes ([`EntryRequest`]): a single request's, made where
    /// its decider has read the document. `depth` is how many of the
    /// frame's block hashes a decision under that document reads
    /// ([`Checked::hashes_read`]), and `block` the document's block size.
    #[must_use]
    pub(crate) fn naming_entry(self, depth: usize, block: u32) -> EntryRequest<'a> {
        EntryRequest {
            request: self,
            depth,
            block,
            held_blocks: 0,
        }
    }

    /// The request as it stands, under other words of its type.
    fn typed<const KEYLESS: bool, const NAMES: bool>(self) -> FrameRequest<'a, KEYLESS, NAMES> {
        let Self {
            frame,
            lists,
            budget_micros,
            workers,
            loads,
            places,
            stalled,
            held,
            ring,
        } = self;
        FrameRequest {
            frame,
            lists,
            budget_micros,
            workers,
            loads,
            places,
            stalled,
            held,
            ring,
        }
    }
}

// `plain` keeps the trait's answer: a controller's request is never plain.
impl<const UNKEYED: bool, const NAMES_DECODE: bool> RequestMaker
    for FrameRequest<'_, UNKEYED, NAMES_DECODE>
{
    fn model(&self) -> &str {
        self.frame.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        self.made(self.frame.hashes_read(spec))
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.loads
    }

    // A controller serves no request, so no guard of its own counts one
    // under its key's text. The decisions it holds on file count a key's
    // requests on each worker, under the session's number.
    fn session_counted_under(&self) -> SessionCountedUnder {
        SessionCountedUnder::SessionNumber
    }
}

impl<const UNKEYED: bool, const NAMES_DECODE: bool> FrameRequest<'_, UNKEYED, NAMES_DECODE> {
    /// The request of the frame, with the first `depth` of its block
    /// hashes: what [`RequestMaker::make`] answers, for the maker that
    /// reads the depth of the deciding document and for the one that was
    /// told it ([`EntryRequest`]). In line in both.
    #[inline(always)]
    fn made(&self, depth: usize) -> Request<'_> {
        let frame = self.frame;
        let facts = frame.facts(self.lists, depth, self.budget_micros);
        // A request made with no key states neither of its frame's keys,
        // nor who handed the first.
        let facts = if UNKEYED {
            RequestFacts {
                session_key: Identity::NONE,
                client_key: 0,
                session_key_from_rid: false,
                ..facts
            }
        } else {
            facts
        };
        // The frame's places go beside the ring its replica lends: the
        // two together, or neither. A request made with no key states no
        // place: a frame's list may be its key's, and nothing says so. A
        // request lent no ring pays 25 to 28 instructions here for the
        // two, counted with Callgrind.
        let (ring, ring_positions) = match self.ring {
            Some(ring) if !UNKEYED => (Some(ring), frame.ring_places()),
            _ => (None, facts.ring_positions),
        };
        Request {
            id: frame.id(),
            facts: RequestFacts {
                // The decisions a controller holds on file count a key's
                // requests on each worker: a keyed frame's count stands.
                session_counted: !facts.session_key.is_none(),
                ring,
                ring_positions,
                ..facts
            },
            constraints: Constraints {
                // The gateway's wires are the caller's to state, as places.
                wire_modes: WireModes::NONE,
                // No stage of the crate reads a positive hint. A hint of 0
                // is kept: the engine refuses a frame whose caller did not
                // answer it.
                subset_hint: frame.subset().filter(|&hint| hint == 0),
                places: self.places,
                stalled: self.stalled,
                held: self.held,
                // A pair's decision counts the number where its maker
                // states it, and no other frame's request states one.
                target_worker: frame.named_worker().filter(|_| NAMES_DECODE),
                ..frame.constraints(self.lists)
            },
        }
    }
}

impl<const UNKEYED: bool, const NAMES_DECODE: bool> LendsLists
    for FrameRequest<'_, UNKEYED, NAMES_DECODE>
{
    fn workers(&self) -> WorkerLists<'_> {
        self.workers
    }
}

/// A single request's frame that names its entry in the replica's own tree
/// of sent prefixes: a [`FrameRequest`] with what its decider read of the
/// deciding document. The engine asks the entry only where the replica
/// lends the request's list its tree ([`RequestMaker::token_key`]): under
/// a tree index, for a single request. Every other decision of it is the
/// frame's request and nothing more.
///
/// The entry is the frame's block hashes as ids ([`Checked::entry_ids`]),
/// made anew for the decision that asks it: no decision that is lent no
/// tree pays for a buffer kept between decisions. Its first page is the
/// frame's cache partition, stated as the key's marker: a frame's hashes
/// leave a partition's extra key out, and the page parts two partitions
/// that carry the same hashes. Each page behind it is one block, and the
/// key states the block's size as the tokens a page stands for. A frame
/// of text is named so too, a page a window: its key states the tokens
/// one window stands for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EntryRequest<'a> {
    request: FrameRequest<'a>,
    /// How many of the frame's block hashes the decision reads: its
    /// request states as many, and its entry holds no more.
    depth: usize,
    /// The deciding document's block size, in tokens: the size of a block
    /// of a frame that states none.
    block: u32,
    /// The estimate its decider took ([`Self::estimated`]): the leading
    /// blocks of the frame's prompt that a worker of its list holds by the
    /// index of cache events. 0 where none was taken, and where no worker
    /// holds a block.
    held_blocks: u16,
}

impl RequestMaker for EntryRequest<'_> {
    fn model(&self) -> &str {
        self.request.model()
    }

    // The depth is the deciding document's: the decider read it there.
    //
    // An estimate counts blocks of the size the frame states. A frame that
    // states none reads the document's, as the wire says of the field, and
    // the request states that size: the estimate's tokens are the blocks by
    // it. A request with no estimate pays one test of the count here.
    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        let mut made = self.request.made(self.depth);
        if self.held_blocks != 0 {
            let facts = &mut made.facts;
            facts.block_size = facts.block_size_or(self.block);
            facts.held_blocks = self.held_blocks;
        }
        made
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.request.loads
    }

    fn session_counted_under(&self) -> SessionCountedUnder {
        self.request.session_counted_under()
    }

    // The tree's page is the replica's own, two ids: an entry is whole
    // hashes whatever the page asked. Its first page is the partition's,
    // which the engine takes off a match's length. Each page behind it is
    // one block, whose size the key states as its unit.
    //
    // In line where a decision asks it: as a function of its own it cost a
    // token frame's decision 32 instructions, counted with Callgrind.
    #[inline(always)]
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        let (ids, block) = self.request.frame.entry_ids(self.depth, self.block)?;
        let mut key = TokenKey::of(Cow::Owned(ids), super::wire::ENTRY_MARKER_IDS);
        key.page_tokens = block;
        Some(key)
    }
}

// The entry adds nothing to the lists: the frame's request lends them.
impl LendsLists for EntryRequest<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.request.workers
    }
}

impl EntryRequest<'_> {
    /// The request that states the estimate its decider took, under a
    /// document a binding of which matches by a request's estimated
    /// uncached tokens (`match.uncached_tokens`). No frame carries an
    /// estimate. The decider takes it of the frame's block hashes, over
    /// its own list and its own index of cache events, and the request
    /// states it ([`RequestFacts::held_blocks`]): so the engine finds the
    /// request's binding by it, and a ticket the request takes keeps it.
    #[must_use]
    pub(crate) fn estimated(self, held_blocks: u16) -> Self {
        Self {
            held_blocks,
            ..self
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/frame_request/tests.rs"]
mod tests;
