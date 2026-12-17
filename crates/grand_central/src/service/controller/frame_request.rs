//! [`FrameRequest`] lets the engine build a request from a checked `Decide` frame.
//! Reuse the gateway's seed, routing key and prompt block hashes. Pass the deciding spec's
//! hash depth to [`Checked::facts`], which fingerprints nonempty plaintext tenant and
//! session keys on each read. [`FrameRequest::unkeyed`] discards the routing key.
//!
//! Keep [`RequestMaker::plain`] at `None`. Include the alternates the pass finds so the
//! gateway can dispatch by target index without another call.
//!
//! When the gateway states wires, filter positions to workers sharing at least one
//! ([`FrameRequest::held_to`] for single requests). Unknown bits alone match no worker
//! in this build. Passing a nonempty wire set to the engine would require it to cover
//! the whole list.
//!
//! A zero subset hint means no candidates. If the gateway can dial any worker on the list
//! before filtering by wire, the caller must answer a zero hint without asking the engine
//! (see [`GatewayPlaces::taken`](super::gateway_places::GatewayPlaces::taken)).
//! Keep zero so the engine declines a single request or sheds a pair if given the lists.
//! Drop positive hints because no stage in this crate reads them and the engine would decline.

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

/// The const flags specialize [`Self::unkeyed`] and [`Self::naming_decode`] so other
/// requests need no runtime checks for those modes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameRequest<'a, const UNKEYED: bool = false, const NAMES_DECODE: bool = false> {
    frame: &'a Checked,
    lists: &'a FrameLists<'a>,
    budget_micros: u32,
    workers: WorkerLists<'a>,
    loads: Option<&'a Arc<LoadSnapshot>>,
    places: Option<&'a [u32]>,
    stalled: &'a [u32],
    held: &'a [u32],
    masked_bits: bool,
    ring: Option<&'a dyn LentRing>,
}

impl<'a> FrameRequest<'a> {
    /// Pass `lists` from [`Lists::of`](super::wire::Lists::of) on this frame. Mixing frames
    /// gives the request another frame's headers, tried workers and exclusions. Use the
    /// model's worker lists with the store IDs the frame uses for attempts and exclusions.
    /// Reject raw prompt text ([`Checked::has_text`]) first. The maker accepts any checked frame.
    ///
    /// Pass the remaining budget at decision time as `left`. With less than one microsecond
    /// left, answer without making a request because zero means no stated budget. The engine
    /// gets whole microseconds capped at `u32::MAX`. By default the maker uses the engine's
    /// snapshot ([`Self::reading`]) and adds no position limits or vetoes ([`Self::held_to`]).
    pub(crate) fn new(
        frame: &'a Checked,
        lists: &'a FrameLists<'a>,
        left: Duration,
        workers: WorkerLists<'a>,
    ) -> Self {
        Self {
            frame,
            lists,
            budget_micros: u32::try_from(left.as_micros()).unwrap_or(u32::MAX),
            workers,
            loads: None,
            places: None,
            stalled: &[],
            held: &[],
            masked_bits: false,
            ring: None,
        }
    }

    /// Lend the replica's ring for this model only with nonempty [`Checked::ring_places`]
    /// and a deciding binding that reads one list for the key's text or the request's heads.
    /// A frame naming a profile may carry head positions if the gateway's binding doesn't
    /// place by key text. The frame doesn't say which binding supplied the positions.
    /// If the controller's own binding places by key text, lend the ring only if the named
    /// profile does too (see `frame_decision::named_ring`).
    ///
    /// The walk starts at the first position to match the gateway's choice. Bounded load
    /// tries positions in order. Without a lent ring or under [`Self::unkeyed`], the stage
    /// ignores frame positions and uses its own ring. A prefix list cannot tell a key
    /// treated as a head from the prompt's heads. A host's own engine places an unkeyed
    /// prefix request by its prompt heads.
    #[must_use]
    pub(crate) fn lending(self, ring: Option<&'a dyn LentRing>) -> Self {
        Self { ring, ..self }
    }

    /// For a single request, supply allowed positions in ascending order, each once, or
    /// `None` for all. Pass positions masked by standing gateway vetoes as `stalled` and
    /// the subset no rule can unmask as `held`. Keep both in order and each held position
    /// unique (see [`Constraints::stalled`] and [`Constraints::held`]).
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

    #[must_use]
    pub(crate) fn masked_by(self, masked_bits: bool) -> Self {
        Self {
            masked_bits,
            ..self
        }
    }

    /// For worker lists, pass [`FrameLoads::newest`](super::frame_loads::FrameLoads::newest)
    /// if no stage keeps reports and the spec reads either load reports or named signals.
    #[must_use]
    pub(crate) fn reading(self, loads: &'a Arc<LoadSnapshot>) -> Self {
        Self {
            loads: Some(loads),
            ..self
        }
    }

    /// If a single request's binding honors its worker number but no worker on the list can
    /// receive it, drop the hold and decide as unnamed. As in `InProcess::place`, the number
    /// outranks the routing key. Drop that key, its source and the client key to respect vetoes.
    #[must_use]
    pub(crate) fn unkeyed(self) -> FrameRequest<'a, true> {
        self.typed()
    }

    /// Only set [`Constraints::target_worker`] for a pair whose decode side alone reads
    /// `DecideRequest.named_worker`, including an encode request over that pair.
    /// Supply the decode places via [`Self::over`]. As in `InProcess::place`, count from zero
    /// in list order among the decodes that open for the chosen prefill. For an encode
    /// request, count only decodes the encode pass admits.
    #[must_use]
    pub(crate) fn naming_decode(self) -> FrameRequest<'a, false, true> {
        self.typed()
    }

    /// Replace a pair's lists to restrict positions for a request that names workers.
    #[must_use]
    pub(crate) fn over(self, workers: WorkerLists<'a>) -> Self {
        Self { workers, ..self }
    }

    /// For a single request, pass the deciding spec's hash depth ([`Checked::hashes_read`])
    /// and block size so the request and its sent-prefix entry use the same hash limit.
    #[must_use]
    pub(crate) fn naming_entry(self, depth: usize, block: u32) -> EntryRequest<'a> {
        EntryRequest {
            request: self,
            depth,
            block,
            held_blocks: 0,
        }
    }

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
            masked_bits,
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
            masked_bits,
            ring,
        }
    }
}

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

    // The controller doesn't serve requests, so no local guard counts them by key text.
    // Decisions on file count keyed requests per worker by session number.
    fn session_counted_under(&self) -> SessionCountedUnder {
        SessionCountedUnder::SessionNumber
    }
}

impl<const UNKEYED: bool, const NAMES_DECODE: bool> FrameRequest<'_, UNKEYED, NAMES_DECODE> {
    #[inline(always)]
    fn made(&self, depth: usize) -> Request<'_> {
        let frame = self.frame;
        let facts = frame.facts(self.lists, depth, self.budget_micros);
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
        let (ring, ring_positions) = match self.ring {
            Some(ring) if !UNKEYED => (Some(ring), frame.ring_places()),
            _ => (None, facts.ring_positions),
        };
        Request {
            id: frame.id(),
            facts: RequestFacts {
                session_counted: !facts.session_key.is_none(),
                ring,
                ring_positions,
                ..facts
            },
            constraints: Constraints {
                wire_modes: WireModes::NONE,
                subset_hint: frame.subset().filter(|&hint| hint == 0),
                places: self.places,
                stalled: self.stalled,
                held: self.held,
                masked_bits: self.masked_bits,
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

/// A single request can name an entry in the replica's sent-prefix tree. The engine asks
/// for the key only when it borrows that tree under a tree index. Build IDs on demand
/// so decisions without a tree need no persistent buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EntryRequest<'a> {
    request: FrameRequest<'a>,
    depth: usize,
    /// The spec's block size in tokens, the wire default when a token frame omits it.
    block: u32,
    /// Estimated leading prompt blocks held by a worker on the list. Zero for none or no estimate.
    held_blocks: u16,
}

impl RequestMaker for EntryRequest<'_> {
    fn model(&self) -> &str {
        self.request.model()
    }

    // A nonzero estimate needs the frame's effective block size to convert blocks to tokens.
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

    // Hashes omit the partition's extra key, so the first page distinguishes partitions.
    // Exclude it from match length. Each later page holds one hash (two IDs) regardless of
    // the requested page size and counts as one block or text window in tokens.
    #[inline(always)]
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        let (ids, block) = self.request.frame.entry_ids(self.depth, self.block)?;
        let mut key = TokenKey::of(Cow::Owned(ids), super::wire::ENTRY_MARKER_IDS);
        key.page_tokens = block;
        Some(key)
    }
}

impl LendsLists for EntryRequest<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.request.workers
    }
}

impl EntryRequest<'_> {
    /// For specs using `match.uncached_tokens`, supply the estimate here. Frames carry none.
    /// Skip it for requests without a list or held to a worker number. Reuse a ticket's count
    /// when available to find the same binding. Otherwise estimate from the frame's hashes,
    /// the decider's list and its cache event index. A new ticket keeps the count.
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
