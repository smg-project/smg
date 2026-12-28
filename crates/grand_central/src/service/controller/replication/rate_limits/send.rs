use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use tonic::{metadata::BinaryMetadataValue, Code, Status};

use super::{
    super::{no_longer_leads, Replication, BEAT},
    grouping, limits, PAGE_ROWS,
};
use crate::{
    document::spec::RateLimitBy,
    engine::framework::limits::{spending, Limit, TENANTS},
    service::proto::{GenerationEvent, RateLimitCopy, ReplicationSnapshot},
    store::{Position, StoreSnapshot},
};

struct Reset<'a>(Option<&'a StoreSnapshot>);
impl Drop for Reset<'_> {
    fn drop(&mut self) {
        if let Some(world) = self.0 {
            limits(world.spec()).for_each(|(_, _, l)| spending::reset_dirty(l));
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Miss {
    Superseded,
    TableChanged,
}

pub(crate) fn table_changed() -> Status {
    Status::unavailable("the tenant table changed during the sample")
}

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
        let end = (from + bound).min(self.keys.len());
        let last_page = end == self.keys.len();
        let spent_end = [end * width, self.spent.len()][usize::from(last_page)];
        let keys = if self.keys.is_empty() {
            Vec::new()
        } else {
            self.keys[from..end].to_vec()
        };
        RateLimitCopy {
            age_micros: age(now, self.at),
            page,
            last_page,
            tenant_fingerprints: keys,
            spent: self.spent[from * width..spent_end].to_vec(),
            ..self.header.clone()
        }
    }

    fn full(&self, limit: &Limit, world: &StoreSnapshot) -> Option<Self> {
        let at = world.micros(self.at);
        let (keys, spent, refund_mask, projected) = spending::sample(limit, at)?;
        let mut full = self.clone();
        full.at += Duration::from_micros(projected.saturating_sub(at));
        (full.header.refund_mask, full.header.base_seq) = (refund_mask, 0);
        (full.keys, full.spent) = (keys.into(), spent.into());
        Some(full)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Samples {
    term: u64,
    generation: u64,
    // The first publication journals every limit in order without interleaving.
    first_copy: u64,
    checked: Instant,
    samples: Vec<Sample>,
}

impl Replication {
    pub(in super::super) fn release_old_samples(&self) {
        if let Some(mut published) = self.samples.try_lock() {
            let generation = self.store.snapshot().spec().generation();
            published.take_if(|set| set.term < self.log.term() || !set.current(generation));
        }
    }

    pub(in super::super) fn sample(
        &self,
        term: u64,
        now: Instant,
        force: bool,
        time: impl Fn() -> Instant,
    ) -> Result<Arc<Samples>, Status> {
        let scan = || self.scan(term, now, force, &time);
        match scan() {
            Err(race) if race.code() == Code::Unavailable => {
                self.leads_at(term, time())?;
                scan()
            }
            result => result,
        }
    }

    fn scan(
        &self,
        term: u64,
        now: Instant,
        force: bool,
        time: impl Fn() -> Instant,
    ) -> Result<Arc<Samples>, Status> {
        // Waiting for the lock or scanning again after a race can outlast the lease.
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
            return self.leads_at(term, time()).map(|()| Arc::clone(recent));
        }
        let mut reset = Reset(Some(&world));
        let front = world.front();
        let clock = front.clock();
        let micros = clock.micros(now);
        let mut samples = Vec::new();
        let mut changed = Vec::new();
        for (index, (admission, place, limit)) in limits(spec).enumerate() {
            let prev = before.and_then(|set| set.samples.get(index));
            let mode = prev.map_or(spending::Track::Restart, |l| {
                let width = l.header.amount_mask.count_ones() as usize;
                let fallbacks = l.spent.get(l.keys.len() * width..).unwrap_or_default();
                spending::Track::Since {
                    base_seq: l.header.source_seq,
                    refund_mask: l.header.refund_mask,
                    at: clock.micros(l.at),
                    fallbacks,
                }
            });
            let got = spending::sample_delta(limit, micros, mode).ok_or_else(table_changed)?;
            let (base_seq, (keys, spent, refund_mask, projected)) = match got {
                spending::Sampled::Unchanged => {
                    samples.extend(prev.cloned());
                    continue;
                }
                spending::Sampled::Whole(rows) => (0, rows),
                spending::Sampled::Delta(base, rows) => (base, rows),
            };
            // A charge during the scan can date the sample past `now`: the
            // copy's age counts from there, so no interval is paid twice.
            let sampled = now + Duration::from_micros(projected - micros);
            if let Some(last) = before
                .and_then(|set| set.samples.get(index))
                .filter(|last| {
                    let elapsed = projected.saturating_sub(clock.micros(last.at));
                    limit.by() == RateLimitBy::Admission
                        && last.keys.as_ref() == keys.as_slice()
                        && last.header.refund_mask == refund_mask
                        && limit.refilled_to(&keys, &last.spent, elapsed, &spent)
                })
            {
                samples.push(last.clone());
                continue;
            }
            let header = RateLimitCopy {
                generation,
                digest: limit.fixed_budget_digest().ok_or_else(|| {
                    Status::failed_precondition("rate-limit copies require a fixed policy budget")
                })?,
                admission: admission.to_owned(),
                limit_index: place as u32,
                by: grouping(limit),
                amount_mask: limit.amount_mask(),
                refund_mask,
                base_seq,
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

        let mut first_copy = before.map_or(0, |set| set.first_copy);
        if !changed.is_empty() {
            let documents = self
                .documents
                .as_ref()
                .ok_or_else(|| Status::failed_precondition("rate limits need a policy source"))?;
            let mut first = None;
            documents.observing(|current, digest, _| {
                if (current, digest) == (generation, spec.digest()) {
                    first = self.log.publish_limits(term, generation, &changed, || {
                        self.leads_at(term, time()).is_ok()
                    });
                }
            });
            let first = first.ok_or_else(|| {
                if documents.generation() == generation {
                    no_longer_leads(term)
                } else {
                    Status::unavailable("the policy changed during the sample")
                }
            })?;
            if before.is_none() {
                first_copy = first;
            }
            for (index, seq) in changed.into_iter().zip(first..) {
                samples[index].header.source_seq = seq;
            }
        }
        let set = Arc::new(Samples {
            term,
            generation,
            first_copy,
            checked: now,
            samples,
        });
        // Stored before the lead is read again: the log may hold its copies.
        *published = Some(Arc::clone(&set));
        reset.0 = None;
        self.leads_at(term, time()).map(|()| set)
    }

    pub(in super::super) fn full_for(
        &self,
        set: &Arc<Samples>,
        term: u64,
        time: impl Fn() -> Instant,
    ) -> Result<Option<Arc<Samples>>, Status> {
        let mut res = set.full_for(&self.store.snapshot());
        if matches!(res, Err(Miss::TableChanged)) {
            self.leads_at(term, time())?;
            res = set.full_for(&self.store.snapshot());
        }
        match res {
            Ok(full) => Ok(Some(full)),
            Err(Miss::Superseded) => Ok(None),
            Err(Miss::TableChanged) => Err(table_changed()),
        }
    }

    fn leads_at(&self, term: u64, at: Instant) -> Result<(), Status> {
        if self.fence.leader_term(at) == Some(term) {
            Ok(())
        } else {
            Err(no_longer_leads(term))
        }
    }
}

impl Samples {
    pub(crate) fn current(&self, generation: u64) -> bool {
        self.generation == generation
    }

    pub(crate) fn full_for(self: &Arc<Self>, world: &StoreSnapshot) -> Result<Arc<Self>, Miss> {
        if self.samples.iter().all(|s| s.header.base_seq == 0) {
            return Ok(Arc::clone(self));
        }
        let spec = world.spec();
        if spec.generation() != self.generation {
            return Err(Miss::Superseded);
        }
        let mut full = (**self).clone();
        for (s, (_, _, l)) in full.samples.iter_mut().zip(limits(spec)) {
            if s.header.base_seq != 0 {
                *s = s.full(l, world).ok_or(Miss::TableChanged)?;
            }
        }
        Ok(Arc::new(full))
    }

    pub(crate) fn positions(&self) -> impl Iterator<Item = u64> + Clone + '_ {
        self.samples.iter().map(|sample| sample.header.source_seq)
    }

    pub(crate) fn coverage(
        &self,
        place: Position,
        reported: &BinaryMetadataValue,
    ) -> Option<Vec<u64>> {
        let bytes = reported.to_bytes().ok()?;
        let (words, tail) = bytes.as_chunks::<8>();
        let (generation, positions) = words.split_first()?;
        if !tail.is_empty()
            || (place.term, u64::from_be_bytes(*generation)) != (self.term, self.generation)
            || positions.len() != self.samples.len()
        {
            return None;
        }
        positions
            .iter()
            .zip(self.first_copy..)
            .map(|(word, first)| {
                let through = u64::from_be_bytes(*word);
                (through == 0 || (first..=place.seq).contains(&through)).then_some(through)
            })
            .collect()
    }

    pub(crate) fn last_seq(&self) -> u64 {
        self.positions().max().unwrap_or(0)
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
        base_seq: u64,
        world: &StoreSnapshot,
    ) -> Result<RateLimitCopy, Miss> {
        let sample = self.samples.get(limit).ok_or(Miss::Superseded)?;
        let seq = sample.header.source_seq;
        if (at.term, generation) != (self.term, self.generation) || at.seq > seq {
            return Err(Miss::Superseded);
        }
        if at.seq < seq {
            return Ok(RateLimitCopy {
                source_seq: at.seq,
                last_page: true,
                replacement_seq: seq,
                base_seq: 0,
                ..sample.header.clone()
            });
        }
        if sample.header.base_seq != 0 && sample.header.base_seq != base_seq {
            let (_, _, l) = (world.spec().generation() == generation)
                .then(|| limits(world.spec()).nth(limit))
                .flatten()
                .ok_or(Miss::Superseded)?;
            return sample
                .full(l, world)
                .map(|full| full.rows(now, 0, TENANTS))
                .ok_or(Miss::TableChanged);
        }
        Ok(sample.rows(now, 0, TENANTS))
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
    /// `None` until a set counts policy `number`, as an empty set of an older one says nothing of
    /// its limits.
    pub(crate) fn new(
        document: Option<GenerationEvent>,
        samples: Option<Arc<Samples>>,
        number: u64,
    ) -> Option<Self> {
        let set = samples.filter(|set| set.current(number))?;
        Some(Self {
            generation: document.map(Box::new),
            samples: Some(set).filter(|set| !set.samples.is_empty()),
            ..Self::default()
        })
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
