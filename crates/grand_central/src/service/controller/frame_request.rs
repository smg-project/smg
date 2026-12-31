//! A zero subset hint means no candidates; drop positive hints because no stage in this crate reads
//! them and the engine would decline.

use std::{borrow::Cow, sync::Arc, time::Duration};

use smg_worker::load::state::LoadSnapshot;

use super::wire::{Checked, FrameLists};
use crate::{
    document::spec::AppliedSpec,
    engine::{
        decision_engine::{Request, RequestMaker, TokenKey},
        in_process::{LendsLists, WorkerLists},
        view::{
            Constraints, HardExclusions, Identity, RequestFacts, SessionCountedUnder, WireModes,
        },
    },
    policies::consistent_hashing::LentRing,
};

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
    hard_excluded: Option<&'a HardExclusions<'a>>,
    ring: Option<&'a dyn LentRing>,
    canary_ring: Option<&'a dyn LentRing>,
    held_tokens: u32,
}

impl<'a> FrameRequest<'a> {
    /// Pass `lists` from this frame; mixing frames gives the request another frame's headers. With
    /// less than one microsecond left, answer without a request because zero means no stated
    /// budget.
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
            hard_excluded: None,
            ring: None,
            canary_ring: None,
            held_tokens: 0,
        }
    }

    #[must_use]
    pub(crate) fn lending(self, ring: Option<&'a dyn LentRing>) -> Self {
        Self { ring, ..self }
    }

    #[must_use]
    pub(crate) fn lending_canary(self, canary_ring: Option<&'a dyn LentRing>) -> Self {
        Self {
            canary_ring,
            ..self
        }
    }

    /// Supply allowed positions in ascending order, each once, or `None` for all.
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

    /// Exclude row positions and engine indices independently of optional filters.
    #[must_use]
    pub(crate) fn excluding(self, hard_excluded: Option<&'a HardExclusions<'a>>) -> Self {
        Self {
            hard_excluded,
            ..self
        }
    }

    #[must_use]
    pub(crate) fn reading(self, loads: &'a Arc<LoadSnapshot>) -> Self {
        Self {
            loads: Some(loads),
            ..self
        }
    }

    /// Drop the routing key, its source and the client key to respect vetoes.
    #[must_use]
    pub(crate) fn unkeyed(self) -> FrameRequest<'a, true> {
        self.typed()
    }

    /// Count decode places from zero in list order among the decodes that open for the chosen
    /// prefill.
    #[must_use]
    pub(crate) fn naming_decode(self) -> FrameRequest<'a, false, true> {
        self.typed()
    }

    #[must_use]
    pub(crate) fn over(self, workers: WorkerLists<'a>) -> Self {
        Self { workers, ..self }
    }

    #[must_use]
    pub(crate) fn estimated(self, held_tokens: u32) -> Self {
        Self {
            held_tokens,
            ..self
        }
    }

    #[must_use]
    pub(crate) fn naming_entry(self, depth: usize, block: u32) -> EntryRequest<'a> {
        EntryRequest {
            request: self,
            depth,
            block,
            held_tokens: 0,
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
            hard_excluded,
            ring,
            canary_ring,
            held_tokens,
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
            hard_excluded,
            ring,
            canary_ring,
            held_tokens,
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
        let mut made = self.made(self.frame.hashes_read(spec));
        made.facts.held_tokens = self.held_tokens;
        made
    }

    fn canary_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        canary: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        let ring = (!UNKEYED).then_some(self.canary_ring).flatten()?;
        let places = self.frame.canary_ring_places();
        let (engine, profiles) = (spec.engine(), (Some(usize::from(canary)), None));
        let placed = engine.key_place_of(profiles) || engine.head_rule_of(profiles).is_some();
        (!places.is_empty() && placed).then_some((ring, places))
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.loads
    }

    // The controller doesn't serve requests, so no local guard counts them by key text.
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
                target_worker: frame.named_worker().filter(|_| NAMES_DECODE),
                hard_excluded: self.hard_excluded,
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

#[derive(Clone, Copy, Debug)]
pub(crate) struct EntryRequest<'a> {
    request: FrameRequest<'a>,
    depth: usize,
    /// The spec's block size in tokens, the wire default when a token frame omits it.
    block: u32,
    /// Estimated prompt tokens held by a worker on the list. Zero for none or no estimate.
    held_tokens: u32,
}

impl RequestMaker for EntryRequest<'_> {
    fn model(&self) -> &str {
        self.request.model()
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        let mut made = self.request.made(self.depth);
        if self.held_tokens != 0 {
            let facts = &mut made.facts;
            facts.block_size = facts.block_size_or(self.block);
            facts.held_tokens = self.held_tokens;
        }
        made
    }

    fn canary_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        canary: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        self.request.canary_ring(spec, canary)
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.request.loads
    }

    fn session_counted_under(&self) -> SessionCountedUnder {
        self.request.session_counted_under()
    }

    // Hashes omit the partition's extra key, so the first page distinguishes partitions; exclude it
    // from match length. Each later page holds one hash (two IDs) and counts as one block.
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
    #[must_use]
    pub(crate) fn estimated(self, held_tokens: u32) -> Self {
        Self {
            held_tokens,
            ..self
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/frame_request/tests.rs"]
mod tests;
