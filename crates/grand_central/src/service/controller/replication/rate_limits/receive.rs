use std::time::Instant;

use prost::Message as _;

use super::{
    super::{stream_now, MESSAGE_BYTES},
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

const LIVE: Refused = Refused {
    path: "batch.events.rate_limits",
    why: "an invalid copy or a limit outside the running policy",
};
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
            .fixed_budget_digest(spec.digest())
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
    )
}

// The sender paid through send time. Refill resumes at receipt, including time spent staging.
fn install(ready: Replacement, limit: &Limit, world: &StoreSnapshot) -> bool {
    ready.install(limit, world.micros(stream_now()))
}

/// A missing baseline has no sequence yet. Zero means the limit is current.
#[derive(Default)]
pub(crate) struct Progress {
    drained_term: u64,
    term: u64,
    generation: u64,
    // A single sample can change several limits and span several frames.
    through: u64,
    waiting: Vec<Option<u64>>,
}

impl Progress {
    /// Finish old refunds and decisions, including those still about to file a lease.
    pub(crate) fn can_install(&mut self, store: &MemoryStore, log: &Log) -> bool {
        let led = store.led();
        if led <= self.drained_term {
            return true;
        }
        if store.term() <= led
            || store.longest_on_file(0, None).1
            || !log.finish_before_take(led, || store.finish_term(|| false))
        {
            return false;
        }
        self.drained_term = led;
        true
    }

    pub(crate) fn complete(&self, term: u64, applied: u64, spec: &AppliedSpec) -> bool {
        if (self.term, self.generation) == (term, spec.generation()) {
            applied >= self.through && self.waiting.iter().all(|seq| *seq == Some(0))
        } else {
            limits(spec).next().is_none()
        }
    }

    pub(crate) fn restored(&mut self, at: Position, spec: &AppliedSpec) -> bool {
        self.term = at.term;
        self.generation = spec.generation();
        self.through = at.seq;
        self.waiting = vec![Some(0); limits(spec).count()];
        true
    }

    pub(crate) fn apply(
        &mut self,
        copy: &RateLimitCopy,
        at: Position,
        head: u64,
        world: &StoreSnapshot,
        received: Instant,
        adopting: &AdoptionGuard<'_>,
    ) -> Result<bool, Refused> {
        let spec = world.spec();
        let same = (self.term, self.generation) == (at.term, copy.generation);
        if copy.source_seq != at.seq
            || at.seq > head
            || (same && head < self.through)
            || copy.page != 0
            || !copy.last_page
        {
            return Err(LIVE);
        }
        let (index, (_, _, limit)) = limits(spec)
            .enumerate()
            .find(|(_, row)| matches(copy, spec, *row))
            .ok_or(LIVE)?;
        let next = copy.replacement_seq;
        let replacement = if next == 0 {
            Some(prepare(copy, limit, world, received).ok_or(LIVE)?)
        } else {
            if next <= at.seq
                || next > head
                || !copy.tenant_fingerprints.is_empty()
                || !copy.spent.is_empty()
                || !limit.valid_refund_mask(copy.refund_mask)
            {
                return Err(LIVE);
            }
            None
        };
        if same
            && self.waiting.iter().enumerate().any(|(other, due)| {
                due.is_some_and(|seq| {
                    seq != 0
                        && (seq < at.seq
                            || (seq == at.seq && index != other)
                            || (seq > at.seq && index == other && next < seq))
                })
            })
        {
            return Err(LIVE);
        }
        if !adopting.rate_limits(copy.generation, index, || {
            replacement.is_none_or(|ready| install(ready, limit, world))
        }) {
            return Ok(false);
        }
        if !same {
            self.term = at.term;
            self.generation = copy.generation;
            self.waiting = vec![None; limits(spec).count()];
        }
        self.through = head;
        self.waiting[index] = Some(next);
        Ok(true)
    }
}

#[derive(Debug, Default)]
pub(crate) struct Incoming(Vec<(RateLimitCopy, Instant)>);

impl Incoming {
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn take(
        &mut self,
        part: &ReplicationSnapshot,
        cut: Position,
        now: Instant,
    ) -> Result<(), Refused> {
        let Some(copy) = part.rate_limits.as_deref() else {
            return if self.0.last().is_some_and(|(last, _)| !last.last_page) {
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
                    && copy.spent.len() == keys * width
                    && (keys != 0 || (copy.page == 0 && copy.last_page)) => {}
            By::Admission
                if keys == 0
                    && copy.page == 0
                    && copy.last_page
                    && (copy.spent.is_empty() || copy.spent.len() == width) => {}
            _ => return Err(PAGE),
        }
        if let Some((last, received)) = self.0.last_mut().filter(|(last, _)| !last.last_page) {
            if copy.page != last.page + 1
                || copy.source_seq != last.source_seq
                || copy.generation != last.generation
                || copy.digest != last.digest
                || copy.admission != last.admission
                || copy.limit_index != last.limit_index
                || copy.by != last.by
                || copy.amount_mask != last.amount_mask
                || copy.refund_mask != last.refund_mask
                || copy.age_micros < last.age_micros
                || last.tenant_fingerprints.len() + keys > TENANTS
            {
                return Err(PAGE);
            }
            last.tenant_fingerprints
                .extend_from_slice(&copy.tenant_fingerprints);
            last.spent.extend_from_slice(&copy.spent);
            last.page = copy.page;
            last.last_page = copy.last_page;
            // Every page projects the same sample. The last one dates the complete copy.
            last.age_micros = copy.age_micros;
            *received = now;
        } else {
            if copy.page != 0
                || self.0.len() == MAX_ADMISSIONS * MAX_ADMISSION_LIMITS
                || self
                    .0
                    .iter()
                    .any(|(earlier, _)| earlier.source_seq == copy.source_seq)
            {
                return Err(PAGE);
            }
            self.0.push((copy.clone(), now));
        }
        Ok(())
    }

    pub(crate) fn prepare(
        self,
        spec: &AppliedSpec,
        world: &StoreSnapshot,
        copies: bool,
    ) -> Result<Option<Prepared>, Refused> {
        let expected = if copies { limits(spec).count() } else { 0 };
        if self.0.len() != expected {
            return Err(PAGE);
        }
        if expected == 0 {
            return Ok(None);
        }
        let mut replacements = Vec::with_capacity(expected);
        for ((copy, received), row) in self.0.into_iter().zip(limits(spec)) {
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
        if !self
            .replacements
            .into_iter()
            .zip(limits(spec))
            .all(|(ready, (_, _, limit))| install(ready, limit, world))
        {
            return false;
        }
        progress.restored(cut, spec)
    }
}
