//! Recent dispatches are candidates for approximate token routing. They convey no KV guarantee.

use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use bytes::Bytes;
use kv_index::TenantId;
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use smg_mesh::StreamNamespace;
use smg_worker::identity::basic::Worker;

use crate::policies::WorkerRole;

pub(crate) const PREFIX: &str = "th1:";
const MIN_TOKENS: usize = 256;
const ROWS: usize = 2048;
const WAYS: usize = 8;
const TTL: Duration = Duration::from_secs(60);
const REPUBLISH: Duration = Duration::from_secs(1);
const MAX_TRANSIT_MS: u64 = 5_000;
type Id = [u8; 16];

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn id(hash: blake3::Hash) -> Id {
    let mut out = [0; 16];
    out.copy_from_slice(&hash.as_bytes()[..16]);
    out
}

fn low(hash: &Id) -> u64 {
    let mut lo = [0; 8];
    lo.copy_from_slice(&hash[..8]);
    u64::from_le_bytes(lo)
}

// Keep the low 64 bits compatible with kv_index::hash_token_path on both endian variants.
fn extend(hasher: &mut blake3::Hasher, ids: &[u32]) {
    #[cfg(target_endian = "little")]
    hasher.update(bytemuck::cast_slice(ids));
    #[cfg(target_endian = "big")]
    for token in ids {
        hasher.update(&token.to_le_bytes());
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct Scope {
    model: Id,
    page: u32,
    role: u8,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct Tip {
    scope: Scope,
    band: u64,
    len: u32,
    digest: Id,
}

/// Two precomputed bands cover all matches above half the request.
/// For lower thresholds, lookup hashes smaller bands on demand.
/// The aligned input already includes namespace and prefill markers.
pub(crate) struct Probe {
    tip: Tip,
    previous: u64,
    started: u64,
}

impl Probe {
    pub(crate) fn new(
        model: &str,
        role: WorkerRole,
        page: usize,
        aligned: &[u32],
        marker: usize,
    ) -> Option<Self> {
        if aligned.len().saturating_sub(marker) < MIN_TOKENS || page == 0 {
            return None;
        }
        let len = u32::try_from(aligned.len()).ok()?;
        let scope = Scope {
            model: id(blake3::hash(model.as_bytes())),
            page: u32::try_from(page).ok()?,
            role: match role {
                WorkerRole::Single => 0,
                WorkerRole::Prefill => 1,
                WorkerRole::Decode => 2,
            },
        };
        let started = now_ms();
        let boundary = 1usize << len.ilog2();
        let mut h = blake3::Hasher::new();
        extend(&mut h, &aligned[..boundary / 2]);
        let previous = low(&id(h.finalize()));
        extend(&mut h, &aligned[boundary / 2..boundary]);
        let band_digest = id(h.finalize());
        let digest = if boundary == aligned.len() {
            band_digest
        } else {
            extend(&mut h, &aligned[boundary..]);
            id(h.finalize())
        };
        Some(Self {
            tip: Tip {
                scope,
                band: low(&band_digest),
                len,
                digest,
            },
            previous,
            started,
        })
    }

    pub(crate) fn node_hash(&self) -> u64 {
        low(&self.tip.digest).max(1)
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Wire {
    tip: Tip,
    worker: Id,
    sent_ms: u64,
}

#[derive(Clone, Copy)]
struct Record {
    wire: Wire,
    seen: Instant,
    announced: Option<Instant>,
    local: bool,
}

pub(crate) struct Hit {
    pub(crate) units: usize,
    pub(crate) holders: Vec<TenantId>,
    local: u16,
}

impl Hit {
    pub(crate) fn origin(&self, selected: Option<&str>) -> Option<&'static str> {
        let selected = selected?;
        let i = self
            .holders
            .iter()
            .position(|url| url.as_ref() == selected)?;
        Some(if (self.local >> i) & 1 == 1 {
            "local"
        } else {
            "peer"
        })
    }
}

/// One fixed directory per mesh. Reads skip contended buckets and never promote entries.
pub(crate) struct Directory {
    rows: Box<[Mutex<[Option<Record>; WAYS]>]>,
    // Lookups and local dispatches skip hints while a worker is being removed.
    publication: RwLock<()>,
    // Barrier collisions can suppress another worker's hint but never revive a stale one.
    removed: Box<[AtomicU64]>,
}

impl Directory {
    pub(crate) fn new() -> Self {
        Self {
            rows: (0..ROWS).map(|_| Mutex::new([None; WAYS])).collect(),
            publication: RwLock::new(()),
            removed: (0..ROWS).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    fn barrier(&self, model: Option<Id>, worker: Id) -> &AtomicU64 {
        let k = low(&worker) ^ model.as_ref().map_or(0, low);
        &self.removed[k as usize % ROWS]
    }

    pub(crate) fn forget(&self, model: Option<&str>, worker: &str) {
        let _exclusive = self.publication.write();
        self.mark_removed(model, worker);
    }

    pub(super) fn remove_and_forget(
        &self,
        remove: impl FnOnce() -> Option<Arc<dyn Worker>>,
    ) -> Option<Arc<dyn Worker>> {
        let _exclusive = self.publication.write();
        let worker = remove()?;
        self.mark_removed(None, worker.url());
        Some(worker)
    }

    fn mark_removed(&self, model: Option<&str>, worker: &str) {
        let model = model.map(|key| id(blake3::hash(key.as_bytes())));
        let barrier = self.barrier(model, id(blake3::hash(worker.as_bytes())));
        barrier.fetch_max(now_ms(), Ordering::Release);
    }

    fn cutoff(&self, wire: Wire, local: bool) -> u64 {
        let cut = |model| self.barrier(model, wire.worker).load(Ordering::Acquire);
        let removed = cut(None).max(cut(Some(wire.tip.scope.model)));
        if local {
            removed
        } else {
            removed.saturating_add(MAX_TRANSIT_MS)
        }
    }

    fn live(&self, record: &Record, now: Instant) -> bool {
        now.saturating_duration_since(record.seen) < TTL
            && record.wire.sent_ms > self.cutoff(record.wire, record.local)
    }

    fn store(&self, wire: Wire, peer_received_ms: Option<u64>, now: Instant) -> bool {
        let local = peer_received_ms.is_none();
        let cutoff = self.cutoff(wire, local);
        // Drop even fresh peer arrivals for one transit window after removal.
        // An older hint can pass only if both clock lead and delay exceed the window.
        if wire.sent_ms <= cutoff || peer_received_ms.is_some_and(|t| t <= cutoff) {
            return false;
        }
        let Some(mut row) = self.rows[wire.tip.band as usize % ROWS].try_lock() else {
            return false;
        };
        let mut incoming = Record {
            wire,
            local,
            seen: now,
            announced: local.then_some(now),
        };
        let mut target = 0;
        let mut oldest = Some(now);
        for (i, slot) in row.iter().enumerate() {
            if let Some(old) = slot {
                if old.wire.tip == wire.tip && old.wire.worker == wire.worker {
                    // A replay doesn't prolong the lease. A local dispatch
                    // refreshes it, but a hot prefix need not flood the mesh.
                    if !local
                        && (old.wire.sent_ms >= wire.sent_ms
                            || (old.local && now.saturating_duration_since(old.seen) < REPUBLISH))
                    {
                        return false;
                    }
                    if local
                        && old
                            .announced
                            .is_some_and(|t| now.saturating_duration_since(t) < REPUBLISH)
                    {
                        incoming.announced = old.announced;
                        row[i] = Some(incoming);
                        return false;
                    }
                    target = i;
                    break;
                }
            }
            let seen = slot.map(|r| r.seen);
            if seen < oldest {
                target = i;
                oldest = seen;
            }
        }
        row[target] = Some(incoming);
        true
    }

    pub(crate) fn record(&self, probe: &Probe, url: &str, stream: Option<&StreamNamespace>) {
        let wire = Wire {
            tip: probe.tip,
            worker: id(blake3::hash(url.as_bytes())),
            sent_ms: probe.started,
        };
        let Some(_publishing) = self.publication.try_read() else {
            return;
        };
        if !self.store(wire, None, Instant::now()) {
            return;
        }
        if let Some(ns) = stream.filter(|ns| ns.has_hint_receivers()) {
            if let Ok(data) = bincode::serialize(&wire) {
                let _ = ns.try_broadcast_hint(PREFIX, Bytes::from(data));
            }
        }
    }

    pub(crate) fn receive(&self, data: &[u8]) -> Option<(u64, u32)> {
        // The th1: wire format uses fixed integers. A layout change needs a separate prefix.
        if data.len() != 73 {
            return None;
        }
        let wire: Wire = bincode::deserialize(data).ok()?;
        let tip = wire.tip;
        let received_ms = now_ms();
        if tip.scope.page == 0
            || tip.scope.role > 2
            || tip.len < MIN_TOKENS as u32
            || !tip.len.is_multiple_of(tip.scope.page)
            || wire.sent_ms.abs_diff(received_ms) > MAX_TRANSIT_MS
        {
            return None;
        }
        self.store(wire, Some(received_ms), Instant::now())
            .then_some((low(&tip.digest).max(1), tip.len))
    }

    /// Check only eligible URLs and only a full old digest, never just a
    /// boundary. For an exact repeat reuse the already computed digest. For
    /// appends, verify the possible lengths in one incremental pass at most.
    pub(crate) fn lookup<'a>(
        &self,
        probe: &Probe,
        keyed: &[u32],
        marker: usize,
        threshold: f32,
        eligible: impl Iterator<Item = &'a str>,
    ) -> Option<Hit> {
        let input = keyed.len().checked_sub(marker)?;
        let now = Instant::now();
        let mut records = Vec::new();
        let qualifies = |len: usize| {
            let units = len.saturating_sub(marker);
            units >= MIN_TOKENS && units as f32 / input as f32 > threshold
        };
        let mut scan = |band: u64| {
            let Some(row) = self.rows[band as usize % ROWS].try_lock() else {
                return;
            };
            for r in row.iter().flatten() {
                let tip = r.wire.tip;
                if tip.scope == probe.tip.scope
                    && tip.band == band
                    && tip.len <= probe.tip.len
                    && qualifies(tip.len as usize)
                    && self.live(r, now)
                {
                    records.push(*r);
                }
            }
        };
        scan(probe.tip.band);
        if probe.previous != probe.tip.band {
            scan(probe.previous);
        }
        if threshold < 0.5 {
            let page = probe.tip.scope.page as usize;
            let mut h = blake3::Hasher::new();
            let mut pos = 0;
            for power in MIN_TOKENS.ilog2()..probe.tip.len.ilog2() - 1 {
                let boundary = 1usize << power;
                let longest = (2 * boundary - 1) / page * page;
                if qualifies(longest) {
                    extend(&mut h, &keyed[pos..boundary]);
                    scan(low(&id(h.finalize())));
                    pos = boundary;
                }
            }
        }
        if records.is_empty() {
            return None;
        }
        records.sort_unstable_by_key(|r| r.wire.tip.len);
        let mut h = blake3::Hasher::new();
        let mut pos = 0;
        let mut digest = [0; 16];
        records.retain(|r| {
            let tip = r.wire.tip;
            if tip.len == probe.tip.len {
                return tip.digest == probe.tip.digest;
            }
            let end = tip.len as usize;
            if pos != end {
                extend(&mut h, &keyed[pos..end]);
                pos = end;
                digest = id(h.finalize());
            }
            tip.digest == digest
        });
        if records.is_empty() {
            return None;
        }
        let mut candidates: Vec<(&str, &Record)> = Vec::new();
        // The two usual bands are cheaper to scan than to index.
        if records.len() <= 2 * WAYS {
            for url in eligible {
                if candidates.len() == records.len() {
                    continue;
                }
                let worker = id(blake3::hash(url.as_bytes()));
                if candidates.iter().any(|(_, r)| r.wire.worker == worker) {
                    continue;
                }
                for r in records.iter().rev().filter(|r| r.wire.worker == worker) {
                    candidates.push((url, r));
                }
            }
        } else {
            // Each insertion links to the next shorter match without a Vec per worker.
            let mut heads = FxHashMap::with_capacity_and_hasher(records.len(), Default::default());
            let previous: Vec<_> = records
                .iter()
                .enumerate()
                .map(|(i, r)| heads.insert(r.wire.worker, i))
                .collect();
            for url in eligible {
                if heads.is_empty() {
                    continue;
                }
                let mut index = heads.remove(&id(blake3::hash(url.as_bytes())));
                while let Some(i) = index {
                    candidates.push((url, &records[i]));
                    index = previous[i];
                }
            }
        }
        // A removal during matching can leave a shorter prefix as the best live hit.
        let _reading = self.publication.try_read()?;
        let now = Instant::now();
        let mut hit = Hit {
            units: 0,
            holders: vec![],
            local: 0,
        };
        for (url, r) in candidates {
            if !self.live(r, now) {
                continue;
            }
            let units = r.wire.tip.len as usize - marker;
            if units > hit.units {
                hit.holders.clear();
                hit.units = units;
                hit.local = 0;
            }
            if units == hit.units && hit.holders.len() < 2 * WAYS {
                hit.local |= u16::from(r.local) << hit.holders.len();
                hit.holders.push(TenantId::from(url));
            }
        }
        (hit.units > 0).then_some(hit)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/mesh/adapters/placement/tests.rs"]
mod tests;
