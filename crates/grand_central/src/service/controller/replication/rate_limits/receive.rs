use std::time::{Duration, Instant};

use prost::Message as _;
use tonic::metadata::BinaryMetadataValue;

use super::{
    super::{standby::Halt, stream_now, MESSAGE_BYTES},
    grouping, limits, PAGE_ROWS,
};
use crate::{
    document::spec::{AppliedSpec, MAX_ADMISSIONS, MAX_ADMISSION_LIMITS},
    engine::framework::limits::{spending::Replacement, Limit, TENANTS},
    service::{
        controller::workers::worker_wire::Refused,
        proto::{rate_limit_copy::By, RateLimitCopy, ReplicationSnapshot},
        replication::{AdoptionGuard, Log},
    },
    store::{MemoryStore, Position, StoreSnapshot},
};

const LIVE: Halt = Halt::Unread(Refused {
    path: "batch.events.rate_limits",
    why: "an invalid copy or a limit outside the running policy",
});
const UNNEGOTIATED: Halt = Halt::Unread(Refused {
    path: "batch.events.rate_limits.base_seq",
    why: "a delta sent without negotiated delta replication",
});
const PAGE: Refused = Refused {
    path: "batch.snapshot.rate_limits",
    why: "an invalid or incomplete copy of the snapshot's rate limits",
};

fn matches(
    copy: &RateLimitCopy,
    spec: &AppliedSpec,
    (name, index, limit): (&str, usize, &Limit),
) -> bool {
    copy.admission == name
        && copy.limit_index as usize == index
        && copy.generation == spec.generation()
        && copy.by == grouping(limit)
        && copy.amount_mask == limit.amount_mask()
        && limit
            .fixed_budget_digest()
            .is_some_and(|digest| copy.digest == digest)
}

fn prepare(
    copy: &RateLimitCopy,
    limit: &Limit,
    world: &StoreSnapshot,
    received: Instant,
) -> Option<Replacement> {
    Replacement::prepare(
        limit,
        &copy.tenant_fingerprints,
        &copy.spent,
        copy.refund_mask,
        copy.age_micros,
        world.micros(received),
        copy.base_seq != 0,
    )
}

// The sender paid through send time. Refill resumes at receipt, including time spent staging.
fn install(ready: Replacement, limit: &Limit, world: &StoreSnapshot) -> bool {
    ready.install(limit, world.micros(stream_now()))
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Received {
    Missing,
    Installed(u64),
    Pointer { covered: u64, replacement: u64 },
}

impl Received {
    fn through(self, applied: u64) -> u64 {
        match self {
            Self::Missing => 0,
            Self::Installed(_) => applied,
            Self::Pointer { covered, .. } => covered,
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct Progress {
    drained_term: u64,
    term: u64,
    generation: u64,
    pub(in super::super) deltas: bool,
    copies: Vec<Received>,
}

impl Progress {
    pub(crate) fn installed(&self, place: Position) -> Option<BinaryMetadataValue> {
        if self.term != place.term || self.copies.is_empty() {
            return None;
        }
        let positions = self.copies.iter().map(|copy| copy.through(place.seq));
        let report: Vec<_> = std::iter::once(self.generation)
            .chain(positions)
            .flat_map(u64::to_be_bytes)
            .collect();
        Some(BinaryMetadataValue::from_bytes(&report))
    }

    pub(crate) fn can_install(&mut self, store: &MemoryStore, log: &Log) -> bool {
        let led = store.led();
        if led <= self.drained_term {
            return true;
        }
        if store.term() < led
            || (store.term() == led && !log.retired_lead(led))
            || store.longest_on_file(0, None).1
            || !log.finish_before_take(led, || store.finish_term(|| false))
        {
            return false;
        }
        self.drained_term = led;
        true
    }

    pub(crate) fn complete(&self, term: u64, spec: &AppliedSpec) -> bool {
        if (self.term, self.generation) == (term, spec.generation()) {
            self.copies
                .iter()
                .all(|c| matches!(c, Received::Installed(_)))
        } else {
            limits(spec).next().is_none()
        }
    }

    /// Landing ends a leader's word that it owes no copies of the policy before.
    pub(crate) fn landed(&self) -> Self {
        let mut after = self.clone();
        if after.copies.is_empty() {
            after.generation = 0;
        }
        after
    }

    pub(crate) fn restored(&mut self, at: Position, spec: &AppliedSpec, installed: usize) -> bool {
        self.term = at.term;
        self.generation = spec.generation();
        self.copies = vec![Received::Installed(0); installed];
        true
    }

    pub(crate) fn check<'w>(
        &self,
        copy: &RateLimitCopy,
        at: Position,
        head: u64,
        world: &'w StoreSnapshot,
        received: Instant,
    ) -> Result<Checked<'w>, Halt> {
        let spec = world.spec();
        let same = (self.term, self.generation) == (at.term, copy.generation);
        if copy.source_seq != at.seq || at.seq > head || copy.page != 0 || !copy.last_page {
            return Err(LIVE);
        }
        let (index, (_, _, limit)) = limits(spec)
            .enumerate()
            .find(|(_, row)| matches(copy, spec, *row))
            .ok_or(LIVE)?;
        let next = copy.replacement_seq;
        let replacement = if next == 0 {
            if copy.base_seq != 0 {
                if !self.deltas {
                    return Err(UNNEGOTIATED);
                }
                let installed = match self.copies.get(index) {
                    Some(&Received::Installed(seq)) if same => seq,
                    _ => 0,
                };
                if copy.base_seq >= at.seq || installed != copy.base_seq {
                    return Err(Halt::DeltaBase {
                        installed,
                        claimed: copy.base_seq,
                    });
                }
            }
            Some(prepare(copy, limit, world, received).ok_or(LIVE)?)
        } else {
            if next <= at.seq
                || next > head
                || copy.base_seq != 0
                || !copy.tenant_fingerprints.is_empty()
                || !copy.spent.is_empty()
                || !limit.valid_refund_mask(copy.refund_mask)
            {
                return Err(LIVE);
            }
            None
        };
        if same
            && self.copies.iter().enumerate().any(|(other, &due)| {
                let Received::Pointer {
                    replacement: seq, ..
                } = due
                else {
                    return false;
                };
                seq < at.seq
                    || (seq == at.seq && index != other)
                    || (seq > at.seq && index == other && next < seq)
            })
        {
            return Err(LIVE);
        }
        let mut after = self.clone();
        if !same || after.copies.is_empty() {
            after.term = at.term;
            after.generation = copy.generation;
            after.copies = vec![Received::Missing; limits(spec).count()];
        }
        after.copies[index] = if next == 0 {
            Received::Installed(at.seq)
        } else {
            Received::Pointer {
                covered: after.copies[index].through(at.seq - 1),
                replacement: next,
            }
        };
        Ok(Checked {
            after,
            generation: copy.generation,
            index,
            replacement,
            limit,
            world,
        })
    }
}

pub(crate) struct Checked<'w> {
    after: Progress,
    generation: u64,
    index: usize,
    replacement: Option<Replacement>,
    limit: &'w Limit,
    world: &'w StoreSnapshot,
}

impl Checked<'_> {
    pub(crate) fn after(&self) -> &Progress {
        &self.after
    }

    /// False where the place did not land.
    pub(crate) fn land(self, progress: &mut Progress, adopting: &AdoptionGuard<'_>) -> bool {
        let Self {
            after,
            generation,
            index,
            replacement,
            limit,
            world,
        } = self;
        if !adopting.rate_limits(generation, index, || {
            replacement.is_none_or(|ready| install(ready, limit, world))
        }) {
            return false;
        }
        *progress = after;
        true
    }
}

#[derive(Debug, Default)]
pub(crate) struct Incoming {
    copies: Vec<(RateLimitCopy, Instant)>,
    last_page_age: u64,
}

impl Incoming {
    pub(crate) fn is_empty(&self) -> bool {
        self.copies.is_empty()
    }

    pub(crate) fn take(
        &mut self,
        part: &ReplicationSnapshot,
        cut: Position,
        now: Instant,
    ) -> Result<(), Refused> {
        let Some(copy) = part.rate_limits.as_deref() else {
            return if self.copies.last().is_some_and(|(last, _)| !last.last_page) {
                Err(PAGE)
            } else {
                Ok(())
            };
        };
        if part.part == 0
            || !part.workers.is_empty()
            || !part.loads.is_empty()
            || part.generation.is_some()
            || copy.encoded_len() > MESSAGE_BYTES / 2
            || copy.source_seq == 0
            || copy.source_seq > cut.seq
            || copy.replacement_seq != 0
            || copy.base_seq != 0
            || copy.amount_mask == 0
            || copy.amount_mask > 63
            || (part.last && !copy.last_page)
        {
            return Err(PAGE);
        }
        let keys = copy.tenant_fingerprints.len();
        let width = copy.amount_mask.count_ones() as usize;
        match copy.by() {
            By::Tenant
                if keys <= PAGE_ROWS
                    && (copy.spent.len() == keys * width
                        || (copy.last_page && copy.spent.len() == (keys + 2) * width))
                    && (keys != 0 || (copy.page == 0 && copy.last_page)) => {}
            By::Admission
                if keys == 0
                    && copy.page == 0
                    && copy.last_page
                    && (copy.spent.is_empty() || copy.spent.len() == width) => {}
            _ => return Err(PAGE),
        }
        if let Some((last, received)) = self.copies.last_mut().filter(|(last, _)| !last.last_page) {
            if copy.page != last.page + 1
                || copy.source_seq != last.source_seq
                || copy.generation != last.generation
                || copy.digest != last.digest
                || copy.admission != last.admission
                || copy.limit_index != last.limit_index
                || copy.by != last.by
                || copy.amount_mask != last.amount_mask
                || copy.refund_mask != last.refund_mask
                || copy.age_micros < self.last_page_age
                || last.tenant_fingerprints.len() + keys > TENANTS
            {
                return Err(PAGE);
            }
            last.tenant_fingerprints
                .extend_from_slice(&copy.tenant_fingerprints);
            last.spent.extend_from_slice(&copy.spent);
            last.page = copy.page;
            last.last_page = copy.last_page;
            // Pages date one sample. Keep the greater elapsed time without adding overlapping intervals.
            if Duration::from_micros(copy.age_micros - last.age_micros)
                > now.saturating_duration_since(*received)
            {
                last.age_micros = copy.age_micros;
                *received = now;
            }
        } else {
            if copy.page != 0
                || self.copies.len() == MAX_ADMISSIONS * MAX_ADMISSION_LIMITS
                || self
                    .copies
                    .iter()
                    .any(|(earlier, _)| earlier.source_seq == copy.source_seq)
            {
                return Err(PAGE);
            }
            self.copies.push((copy.clone(), now));
        }
        self.last_page_age = copy.age_micros;
        Ok(())
    }

    pub(crate) fn prepare(
        self,
        spec: &AppliedSpec,
        world: &StoreSnapshot,
        copies: bool,
    ) -> Result<Option<Prepared>, Refused> {
        let expected = if copies { limits(spec).count() } else { 0 };
        if self.copies.len() != expected {
            return Err(PAGE);
        }
        if expected == 0 {
            return Ok(None);
        }
        let mut replacements = Vec::with_capacity(expected);
        for ((copy, received), row) in self.copies.into_iter().zip(limits(spec)) {
            if !copy.last_page || !matches(&copy, spec, row) {
                return Err(PAGE);
            }
            replacements.push(prepare(&copy, row.2, world, received).ok_or(PAGE)?);
        }
        Ok(Some(Prepared {
            generation: spec.generation(),
            replacements,
        }))
    }
}

pub(crate) struct Prepared {
    generation: u64,
    replacements: Vec<Replacement>,
}

impl Prepared {
    pub(crate) fn install(
        self,
        world: &StoreSnapshot,
        cut: Position,
        progress: &mut Progress,
    ) -> bool {
        let spec = world.spec();
        if self.generation != spec.generation() {
            return false;
        }
        let installed = self.replacements.len();
        if !self
            .replacements
            .into_iter()
            .zip(limits(spec))
            .all(|(ready, (_, _, limit))| install(ready, limit, world))
        {
            return false;
        }
        progress.restored(cut, spec, installed)
    }
}
