use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use tonic::Status;

use super::{
    super::{no_longer_leads, Replication, BEAT},
    grouping, limits, PAGE_ROWS,
};
use crate::{
    engine::framework::limits::{spending, TENANTS},
    service::proto::{GenerationEvent, RateLimitCopy, ReplicationSnapshot},
    store::Position,
};

#[derive(Debug, Clone)]
struct Sample {
    at: Instant,
    header: RateLimitCopy,
    keys: Arc<[u64]>,
    spent: Arc<[f64]>,
}

fn age(now: Instant, sampled: Instant) -> u64 {
    u64::try_from(now.saturating_duration_since(sampled).as_micros()).unwrap_or(u64::MAX)
}

impl Sample {
    fn rows(&self, now: Instant, page: u32, bound: usize) -> RateLimitCopy {
        let width = self.header.amount_mask.count_ones() as usize;
        let from = page as usize * bound;
        let end = (from + bound).min(self.spent.len() / width);
        let keys = if self.keys.is_empty() {
            Vec::new()
        } else {
            self.keys[from..end].to_vec()
        };
        RateLimitCopy {
            age_micros: age(now, self.at),
            page,
            last_page: end * width == self.spent.len(),
            tenant_fingerprints: keys,
            spent: self.spent[from * width..end * width].to_vec(),
            ..self.header.clone()
        }
    }
}

/// One complete baseline per leader and policy. The ring keeps just the indices.
#[derive(Debug)]
pub(crate) struct Samples {
    term: u64,
    generation: u64,
    checked: Instant,
    samples: Vec<Sample>,
}

impl Replication {
    pub(in super::super) fn sample(
        &self,
        term: u64,
        now: Instant,
        force: bool,
    ) -> Result<Arc<Samples>, Status> {
        let mut published = self.samples.lock();
        let world = self.store.snapshot();
        let spec = world.spec();
        let generation = spec.generation();
        let before = published
            .as_ref()
            .filter(|set| (set.term, set.generation) == (term, generation));
        if let Some(recent) =
            before.filter(|set| !force && now.saturating_duration_since(set.checked) < BEAT)
        {
            return Ok(Arc::clone(recent));
        }
        let front = world.front();
        let clock = front.clock();
        let micros = clock.micros(now);
        let mut samples = Vec::new();
        let mut changed = Vec::new();
        for (index, (admission, place, limit)) in limits(spec).enumerate() {
            let (keys, spent, refund_mask, projected) = spending::sample(limit, micros)
                .ok_or_else(|| Status::unavailable("the tenant table changed during the sample"))?;
            // A charge during the scan can date the sample past `now`: the
            // copy's age counts from there, so no interval is paid twice.
            let sampled = now + Duration::from_micros(projected - micros);
            if let Some(last) = before
                .and_then(|set| set.samples.get(index))
                .filter(|last| {
                    let elapsed = projected.saturating_sub(clock.micros(last.at));
                    last.keys.as_ref() == keys.as_slice()
                        && last.header.refund_mask == refund_mask
                        && limit.refilled_to(&last.spent, elapsed, &spent)
                })
            {
                samples.push(last.clone());
                continue;
            }
            let digest = spec
                .digest()
                .ok_or_else(|| Status::unavailable("a limit without a policy digest"))?;
            let header = RateLimitCopy {
                generation,
                digest: digest.to_string(),
                admission: admission.to_owned(),
                limit_index: place as u32,
                by: grouping(limit),
                amount_mask: limit.amount_mask(),
                refund_mask,
                ..RateLimitCopy::default()
            };
            samples.push(Sample {
                at: sampled,
                header,
                keys: keys.into(),
                spent: spent.into(),
            });
            changed.push(index);
        }

        if !changed.is_empty() {
            let documents = self
                .documents
                .as_ref()
                .ok_or_else(|| Status::unavailable("rate limits need the policy document"))?;
            let mut first = None;
            documents.observing(|current, digest, _| {
                if (current, digest) == (generation, spec.digest())
                    && self.fence.leader_term(now) == Some(term)
                {
                    first = self.log.publish_limits(term, generation, &changed);
                }
            });
            let first = first.ok_or_else(|| {
                if documents.generation() == generation {
                    no_longer_leads(term)
                } else {
                    Status::unavailable("the policy changed during the sample")
                }
            })?;
            for (index, seq) in changed.into_iter().zip(first..) {
                samples[index].header.source_seq = seq;
            }
        }
        let set = Arc::new(Samples {
            term,
            generation,
            checked: now,
            samples,
        });
        *published = Some(Arc::clone(&set));
        Ok(set)
    }
}

impl Samples {
    pub(crate) fn current(&self, generation: u64) -> bool {
        self.generation == generation
    }

    /// The last position this set's copies were journaled at: a standby
    /// holds its spending once it holds that position.
    pub(crate) fn last_seq(&self) -> u64 {
        self.samples
            .iter()
            .map(|sample| sample.header.source_seq)
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn wake(&self, heartbeat: Instant) -> Instant {
        if self.samples.is_empty() {
            heartbeat
        } else {
            heartbeat.min(self.checked + BEAT)
        }
    }

    pub(crate) fn event(
        &self,
        generation: u64,
        limit: usize,
        at: Position,
        now: Instant,
    ) -> Option<RateLimitCopy> {
        let sample = self.samples.get(limit)?;
        let seq = sample.header.source_seq;
        if (at.term, generation) != (self.term, self.generation) || at.seq > seq {
            return None;
        }
        if at.seq < seq {
            return Some(RateLimitCopy {
                source_seq: at.seq,
                last_page: true,
                replacement_seq: seq,
                ..sample.header.clone()
            });
        }
        Some(sample.rows(now, 0, TENANTS))
    }
}

#[derive(Debug, Default)]
pub(crate) struct Pages {
    generation: Option<Box<GenerationEvent>>,
    samples: Option<Arc<Samples>>,
    limit: usize,
    page: u32,
}

impl Pages {
    pub(crate) fn new(
        generation: Option<GenerationEvent>,
        samples: Option<Arc<Samples>>,
        limited: bool,
    ) -> Result<Option<Self>, Status> {
        let number = generation
            .as_ref()
            .and_then(|event| event.status.as_ref())
            .map(|status| status.generation);
        // The generation is compared before an empty set is let go: an
        // empty set of an older policy says nothing of the document's
        // limits, so the cut waits for the next sample. With no document
        // to send, a standby cannot run the policy the copies count: that
        // is a snapshot only for a leader with no limit (`limited` says
        // whether its policy has one). A document with no set yet waits
        // for one.
        let samples = match (number, samples) {
            (None, _) if limited => {
                return Err(Status::failed_precondition(
                    "the rate limits' policy has no document to send",
                ));
            }
            (None, _) => None,
            (Some(_), None) => return Ok(None),
            (Some(number), Some(set)) if !set.current(number) => return Ok(None),
            (Some(_), Some(set)) => Some(set).filter(|set| !set.samples.is_empty()),
        };
        Ok(Some(Self {
            generation: generation.map(Box::new),
            samples,
            ..Self::default()
        }))
    }

    pub(crate) fn take(&mut self, part: &mut ReplicationSnapshot, now: Instant) -> bool {
        part.generation = self.generation.take();
        let Some(set) = &self.samples else {
            return false;
        };
        if part.part > 0 {
            if let Some(sample) = set.samples.get(self.limit) {
                let copy = sample.rows(now, self.page, PAGE_ROWS);
                if copy.last_page {
                    self.limit += 1;
                    self.page = 0;
                } else {
                    self.page += 1;
                }
                part.rate_limits = Some(Box::new(copy));
            }
        }
        self.limit < set.samples.len()
    }
}
