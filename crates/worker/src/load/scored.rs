use std::{
    collections::BTreeSet,
    mem::{align_of, size_of},
    num::{NonZeroU32, NonZeroU64},
    ptr,
    sync::{Arc, LazyLock, Weak},
    time::Instant,
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::state::OverlapRank;
use crate::{
    identity::{
        basic::Worker,
        running_window::{StatedWindow, WindowAccumulator},
    },
    worker::{LoadReportSource, WorkerLoadResponse},
};

pub(super) const SCORED_ROW_PAGE: usize = 16;

static LOAD_CLOCK_ANCHOR: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Signed microseconds (high 54 bits) and sub-microsecond nanoseconds `0..1000` (low 10 bits)
/// from the process-wide load-clock anchor to `at`, or `None` outside `i64` range. Subtracting
/// two packed values borrows across bit 10 when the remainder is smaller, so `diff >> 10` gives
/// exact whole microseconds with no division.
#[inline]
pub fn load_clock_packed(at: Instant) -> Option<i64> {
    let anchor = *LOAD_CLOCK_ANCHOR;
    let (micros, rem_ns): (i64, i64) = if at >= anchor {
        let d = at.duration_since(anchor);
        let m = i64::try_from(d.as_micros()).ok()?;
        let r = i64::from(d.subsec_nanos() % 1_000);
        (m, r)
    } else {
        let d = anchor.duration_since(at);
        let m = i64::try_from(d.as_micros()).ok()?;
        let r = i64::from(d.subsec_nanos() % 1_000);
        if r == 0 {
            (m.checked_neg()?, 0)
        } else {
            (m.checked_add(1)?.checked_neg()?, 1_000 - r)
        }
    };
    let min_micros = (i64::MIN >> 10) + 1;
    let max_micros = i64::MAX >> 10;
    if micros < min_micros || micros > max_micros {
        return None;
    }
    Some((micros << 10) | rem_ns)
}

struct UrlSlots {
    by_url: FxHashMap<Arc<str>, Weak<LoadKeyLease>>,
    free: BTreeSet<u32>,
    next: u32,
}

static URL_SLOTS: LazyLock<Mutex<UrlSlots>> = LazyLock::new(|| {
    Mutex::new(UrlSlots {
        by_url: FxHashMap::default(),
        free: BTreeSet::new(),
        next: 0,
    })
});

#[derive(Debug)]
struct LoadKeyLease {
    url: Arc<str>,
    slot: Option<NonZeroU32>,
}

impl Drop for LoadKeyLease {
    fn drop(&mut self) {
        let mut table = URL_SLOTS.lock();
        if let Some(entry) = table.by_url.get(self.url.as_ref()) {
            if entry.strong_count() == 0 && ptr::eq(entry.as_ptr(), self) {
                table.by_url.remove(self.url.as_ref());
            }
        }
        if let Some(slot) = self.slot {
            table.free.insert(slot.get() - 1);
            while table.next > 0 && table.free.last() == Some(&(table.next - 1)) {
                table.free.pop_last();
                table.next -= 1;
            }
        }
        if table.by_url.is_empty() && table.by_url.capacity() > 64 {
            table.by_url.shrink_to_fit();
        }
    }
}

/// Dense slot handle assigned to one worker URL while any worker, pool, or snapshot holds it.
#[derive(Clone, Debug)]
pub struct LoadKey {
    slot: Option<NonZeroU32>,
    lease: Arc<LoadKeyLease>,
}

impl LoadKey {
    /// Return the shared slot handle for `url`, reusing any live handle or lowest freed slot.
    pub fn for_url(url: &str) -> Self {
        let mut table = URL_SLOTS.lock();
        if let Some(lease) = table.by_url.get(url).and_then(Weak::upgrade) {
            return Self {
                slot: lease.slot,
                lease,
            };
        }
        let slot = if let Some(reused) = table.free.pop_first() {
            NonZeroU32::new(reused + 1)
        } else if let Some(next) = table.next.checked_add(1) {
            table.next = next;
            NonZeroU32::new(next)
        } else {
            None
        };
        let shared_url: Arc<str> = Arc::from(url);
        let lease = Arc::new(LoadKeyLease {
            url: Arc::clone(&shared_url),
            slot,
        });
        table.by_url.insert(shared_url, Arc::downgrade(&lease));
        Self { slot, lease }
    }

    /// One-based slot index in [`ScoredRowTable`], or `None` if slots are exhausted.
    #[inline(always)]
    pub const fn slot(&self) -> Option<NonZeroU32> {
        self.slot
    }

    /// Worker URL this key is bound to.
    #[inline]
    pub fn url(&self) -> &str {
        &self.lease.url
    }
}

/// Precomputed per-worker load summary owned by [`super::state::LoadSnapshot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ScoredSummary {
    pub running: u32,
    pub queued: u32,
    pub waiting_uncached_tokens: u32,
    pub gen_rate: u32,
    pub resident_tokens: u32,
    pub max_running: u32,
    pub prefill_rate: u32,
    pub kv_usage_permille: u16,
    pub active_kv_permille: u16,
    pub queue_complete: bool,
    pub resident_counted: bool,
    pub source: LoadReportSource,
    /// How long after the sample instant a placeholder of a worker's only rank was observed, in
    /// milliseconds, if it holds waiting tokens and no count of requests; 0 for any other report.
    pub lone_estimate_lead_ms: u8,
}

impl ScoredSummary {
    /// Summarize `report`'s current ranks with the oldest rank sample instant (or `sampled_at`).
    pub fn from_report(report: &WorkerLoadResponse, sampled_at: Instant) -> (Self, Instant) {
        let mut oldest: Option<Instant> = None;
        let mut counted: usize = 0;
        let mut running: i64 = 0;
        let mut queued: i64 = 0;
        let mut uncached: i64 = 0;
        let mut kv_usage = 0.0f64;
        let mut kv_usage_valid: usize = 0;
        let mut active_kv = 0.0f64;
        let mut active_kv_valid: usize = 0;
        let mut gen_rate = 0.0f64;
        let mut prefill_rate: Option<f64> = Some(0.0);
        let mut resident: Option<i128> = Some(0);
        let mut window = WindowAccumulator::default();
        let mut queue_ranks_ok = true;
        let (mut queue_ranks, mut last_rank) = (0u64, -1i32);
        let (mut queue_ordered, mut queue_distinct) = (true, true);

        for rank in report.current_ranks() {
            counted += 1;
            let own = rank.sampled_at.unwrap_or(sampled_at);
            oldest = Some(oldest.map_or(own, |prev| prev.min(own)));
            if queue_ranks_ok {
                let id = rank.dp_rank;
                queue_ranks_ok = id >= 0
                    && rank.worker.is_none()
                    && !rank.is_placeholder
                    && rank.num_running_reqs >= 0
                    && rank.num_waiting_reqs >= 0
                    && rank.num_waiting_uncached_tokens >= 0
                    // A missing count or token measurement can appear as zero.
                    && (rank.num_waiting_uncached_tokens > 0) == (rank.num_waiting_reqs > 0);
                // Ordinary rows can be reordered. An ordered listing can prove uniqueness
                // at any rank number; unordered listings outside the bitset stay unknown.
                queue_ordered &= last_rank < id;
                last_rank = id;
                if (0..64).contains(&id) {
                    let bit = 1u64 << id;
                    queue_distinct &= queue_ranks & bit == 0;
                    queue_ranks |= bit;
                } else {
                    queue_distinct = false;
                }
            }
            running += i64::from(rank.num_running_reqs.max(0));
            queued += i64::from(rank.num_waiting_reqs.max(0));
            uncached += i64::from(rank.num_waiting_uncached_tokens.max(0));
            window.push(rank.max_running_requests);
            if rank.token_usage.is_finite() {
                kv_usage += rank.token_usage.clamp(0.0, 1.0);
                kv_usage_valid += 1;
            }
            let active = rank.active_token_usage.unwrap_or(rank.token_usage);
            if active.is_finite() {
                active_kv += active.clamp(0.0, 1.0);
                active_kv_valid += 1;
            }
            prefill_rate = prefill_rate
                .zip(
                    rank.prefill_throughput
                        .filter(|rate| rate.is_finite() && *rate > 0.0),
                )
                .map(|(sum, rate)| sum + rate);
            if rank.num_running_reqs > 0 && rank.gen_throughput.is_finite() {
                gen_rate += rank.gen_throughput.clamp(0.0, f64::from(u32::MAX));
            }
            resident = resident
                .zip(rank.num_resident_tokens)
                .map(|(sum, count)| sum + i128::from(count));
        }

        // A rank out of the current ones counts as one the report left out.
        let complete = report.lists_every_rank() && counted == report.loads.len();
        let max_running = if complete {
            match window.finish() {
                StatedWindow::Known(w) => w,
                StatedWindow::None | StatedWindow::Incomplete => 0,
            }
        } else {
            0
        };
        let queue_complete = complete
            && !report.dp_rank_count_unverified
            && usize::try_from(report.dp_rank_count).ok() == Some(counted)
            && queue_ranks_ok
            && (queue_ordered || queue_distinct);
        let resident = if complete { resident } else { None };
        let prefill_rate = if complete {
            clamp_rate(prefill_rate.unwrap_or(0.0))
        } else {
            0
        };
        let summary = Self {
            running: narrow(running),
            queued: narrow(queued),
            waiting_uncached_tokens: narrow(uncached),
            gen_rate: clamp_rate(gen_rate),
            resident_tokens: resident.map_or(0, narrow),
            max_running,
            prefill_rate,
            kv_usage_permille: permille(kv_usage, kv_usage_valid, counted),
            active_kv_permille: permille(active_kv, active_kv_valid, counted),
            queue_complete,
            // Counted when the report is complete and every rank it lists sends it.
            resident_counted: resident.is_some(),
            source: report.source,
            lone_estimate_lead_ms: 0,
        };
        (summary, oldest.unwrap_or(sampled_at))
    }

    /// Sum valid `estimated_running_prefill_tokens` across all ranks, rebasing to the newest sample.
    pub fn running_prefill_tokens(report: &WorkerLoadResponse, sampled_at: Instant) -> Option<u32> {
        Self::running_prefill_tokens_lead(report, sampled_at, 0).map(|(t, _)| t)
    }

    pub(super) fn running_prefill_tokens_lead(
        report: &WorkerLoadResponse,
        sampled_at: Instant,
        margin_ms: u8,
    ) -> Option<(u32, u32)> {
        let n = usize::try_from(report.dp_rank_count).ok()?;
        if report.dp_rank_count_unverified || n == 0 || report.loads.len() != n {
            return None;
        }
        let ok = |x: f64| x.is_finite() && x >= 0.0;
        let (mut seen, mut last, mut ord, mut uniq) = (0u64, -1i32, true, true);
        let first = report.loads[0].sampled_at.unwrap_or(sampled_at);
        let (mut oldest, mut newest) = (first, first);
        for r in &report.loads {
            let (id, w) = (r.dp_rank, r.estimated_running_prefill_tokens?);
            let bad = r.verdict_excluded || r.is_placeholder || r.worker.is_some() || id < 0;
            if bad || !ok(w) || !r.estimated_prefill_token_rate.is_none_or(ok) {
                return None;
            }
            (ord, last) = (ord && last < id, id);
            let b = 1u64.checked_shl(id as u32);
            uniq &= b.is_some_and(|b| seen & b == 0);
            seen |= b.unwrap_or(0);
            let at = r.sampled_at.unwrap_or(sampled_at);
            (oldest, newest) = (oldest.min(at), newest.max(at));
        }
        let cap = f64::from(u32::MAX);
        let sum = report.loads.iter().fold(0.0f64, |sum, r| {
            let dt = newest.saturating_duration_since(r.sampled_at.unwrap_or(sampled_at));
            let rate = r.estimated_prefill_token_rate.unwrap_or(0.0) * dt.as_secs_f64();
            sum + (r.estimated_running_prefill_tokens.unwrap_or(0.0) - rate).clamp(0.0, cap)
        });
        let lead = newest.saturating_duration_since(oldest)
            + std::time::Duration::from_millis(u64::from(margin_ms));
        let us = (lead.as_micros() + u128::from(!lead.subsec_nanos().is_multiple_of(1_000)))
            .min(u128::from(MAX_UNREAD_LEAD_US)) as u32;
        (ord || uniq).then_some((sum.round().min(cap) as u32, us))
    }
}

#[inline]
fn narrow(count: impl Into<i128>) -> u32 {
    u32::try_from(count.into().max(0)).unwrap_or(u32::MAX)
}

#[inline]
fn permille(sum: f64, valid: usize, counted: usize) -> u16 {
    if valid > 0 {
        ((sum / valid as f64) * 1000.0).round().clamp(0.0, 1000.0) as u16
    } else if counted > 0 {
        // Every reported rank carried a non-finite KV ratio: fail closed at max pressure.
        1_000
    } else {
        0
    }
}

#[inline]
fn clamp_rate(rate: f64) -> u32 {
    if rate.is_finite() && rate > 0.0 {
        // Zero says no rate: cut to it, a rate under one token a second
        // would drain its row at the mean rate of the row's peers.
        rate.clamp(1.0, f64::from(u32::MAX)) as u32
    } else {
        0
    }
}

/// One worker's precomputed scored load entry in [`super::state::LoadSnapshot`].
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct ScoredRow {
    pub publication: NonZeroU64,
    /// Packed timestamp since the load-clock anchor ([`load_clock_packed`]), or `i64::MIN` if out
    /// of range.
    pub oldest_packed: i64,
    pub summary: ScoredSummary,
    pub decode_slot: Option<NonZeroU32>,
}

#[derive(Clone, Copy)]
#[repr(align(64))]
pub(super) struct ScoredRowCell {
    pub(super) source_addr: usize,
    pub(super) row: ScoredRow,
}

// Keep every cell in one 64-byte cache line so page indexing shifts by 6 instead of multiplying.
const _: () =
    assert!(size_of::<Option<ScoredRowCell>>() == 64 && align_of::<Option<ScoredRowCell>>() == 64);

impl ScoredRowCell {
    #[inline(always)]
    fn matches_worker(&self, worker: &dyn Worker) -> bool {
        #[cfg(any(test, feature = "test-util"))]
        if self.source_addr == 0 {
            return true;
        }
        self.source_addr == (worker as *const dyn Worker as *const () as usize)
    }

    #[inline(always)]
    fn matches_arc(&self, worker: &Arc<dyn Worker>) -> bool {
        #[cfg(any(test, feature = "test-util"))]
        if self.source_addr == 0 {
            return true;
        }
        self.source_addr == (Arc::as_ptr(worker) as *const () as usize)
    }
}

#[inline(always)]
const fn row_pos(slot: NonZeroU32) -> (usize, usize) {
    let i = (slot.get() - 1) as usize;
    (i / SCORED_ROW_PAGE, i % SCORED_ROW_PAGE)
}

type ScoredRowPage = [Option<ScoredRowCell>; SCORED_ROW_PAGE];
type OverlapRowPage = [Option<Arc<[OverlapRank]>>; SCORED_ROW_PAGE];
type UnreadRowPage = [Option<(usize, NonZeroU64)>; SCORED_ROW_PAGE];
type SparseColumn<T> = Arc<Vec<Option<Arc<[Option<T>; SCORED_ROW_PAGE]>>>>;

fn set_cell<T: Clone>(column: &mut SparseColumn<T>, page_idx: usize, offset: usize, value: T) {
    let pages = Arc::make_mut(column);
    if page_idx >= pages.len() {
        pages.resize(page_idx + 1, None);
    }
    let page = pages[page_idx].get_or_insert_with(|| Arc::new([const { None }; SCORED_ROW_PAGE]));
    Arc::make_mut(page)[offset] = Some(value);
}

fn clear_cell<T: Clone>(column: &mut SparseColumn<T>, page_idx: usize, offset: usize) {
    let present = column
        .get(page_idx)
        .and_then(|page| page.as_deref())
        .is_some_and(|page| page[offset].is_some());
    if !present {
        return;
    }
    let pages = Arc::make_mut(column);
    if let Some(page) = pages[page_idx].as_mut() {
        let cells = Arc::make_mut(page);
        cells[offset] = None;
        if cells.iter().all(Option::is_none) {
            pages[page_idx] = None;
            while pages.last().is_some_and(Option::is_none) {
                pages.pop();
            }
        }
    }
}

pub(super) const MAX_UNREAD_LEAD_US: u32 = (1 << 31) - 1;

/// Packed `(unread_tokens, observe_lead_us)` keeping `Option<UnreadWork>` at 8 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnreadWork(NonZeroU64);

const _: () = assert!(size_of::<Option<UnreadWork>>() == 8);

const UNREAD_SENTINEL: NonZeroU64 = NonZeroU64::MIN.saturating_add((1u64 << 63) - 1);

impl UnreadWork {
    #[inline(always)]
    pub const fn new(tokens: u32, observe_lead_us: u32) -> Self {
        let lead = if observe_lead_us > MAX_UNREAD_LEAD_US {
            MAX_UNREAD_LEAD_US
        } else {
            observe_lead_us
        };
        Self(UNREAD_SENTINEL.saturating_add(((lead as u64) << 32) | (tokens as u64)))
    }

    #[inline(always)]
    pub const fn parts(self) -> (u32, u32) {
        let v = self.0.get();
        (v as u32, ((v >> 32) as u32) & MAX_UNREAD_LEAD_US)
    }
}

/// Sparse copy-on-write column of precomputed scored rows indexed by [`LoadKey::slot`].
#[derive(Clone, Default)]
pub(super) struct ScoredRows {
    pages: SparseColumn<ScoredRowCell>,
    overlaps: SparseColumn<Arc<[OverlapRank]>>,
    /// Kept running windows that no scored row states. Address 0, a test's, is any worker's.
    windows: SparseColumn<(usize, NonZeroU32)>,
    /// Eligible unread `(tokens, observe_lead_us)` packed with `1 << 63` per slot.
    unread: SparseColumn<(usize, NonZeroU64)>,
}

impl ScoredRows {
    pub(super) fn is_empty(&self) -> bool {
        self.pages.is_empty() && self.overlaps.is_empty() && self.windows.is_empty()
    }

    #[inline(always)]
    pub(super) fn table(&self) -> ScoredRowTable<'_> {
        ScoredRowTable { pages: &self.pages }
    }

    #[inline(always)]
    pub(super) fn overlap_table(&self) -> OverlapTable<'_> {
        OverlapTable {
            pages: &self.overlaps,
        }
    }

    #[inline(always)]
    pub(super) fn unread_table(&self) -> UnreadTable<'_> {
        UnreadTable {
            pages: &self.unread,
        }
    }

    #[inline]
    pub(super) fn get_by_slot(&self, slot: Option<NonZeroU32>) -> Option<&ScoredRow> {
        let (page_idx, offset) = row_pos(slot?);
        let page = self.pages.get(page_idx)?.as_deref()?;
        page[offset].as_ref().map(|cell| &cell.row)
    }

    pub(super) fn set(
        &mut self,
        slot: Option<NonZeroU32>,
        cell: ScoredRowCell,
        overlap: Option<Arc<[OverlapRank]>>,
        unread: Option<(u32, u32)>,
    ) {
        let Some(slot) = slot else {
            return;
        };
        let (page_idx, offset) = row_pos(slot);
        let source = cell.source_addr;
        set_cell(&mut self.pages, page_idx, offset, cell);
        clear_cell(&mut self.windows, page_idx, offset);
        match overlap {
            Some(ranks) => set_cell(&mut self.overlaps, page_idx, offset, ranks),
            None => clear_cell(&mut self.overlaps, page_idx, offset),
        }
        match unread.and_then(|(t, us)| {
            NonZeroU64::new(
                (1u64 << 63) | (u64::from(us.min(MAX_UNREAD_LEAD_US)) << 32) | u64::from(t),
            )
        }) {
            Some(packed) => set_cell(&mut self.unread, page_idx, offset, (source, packed)),
            None => clear_cell(&mut self.unread, page_idx, offset),
        }
    }

    pub(super) fn clear(&mut self, slot: Option<NonZeroU32>) {
        let Some(slot) = slot else {
            return;
        };
        let (page_idx, offset) = row_pos(slot);
        clear_cell(&mut self.overlaps, page_idx, offset);
        clear_cell(&mut self.pages, page_idx, offset);
        clear_cell(&mut self.windows, page_idx, offset);
        clear_cell(&mut self.unread, page_idx, offset);
    }

    pub(super) fn keep_window(&mut self, slot: NonZeroU32, kept: (usize, NonZeroU32)) {
        let (page_idx, offset) = row_pos(slot);
        set_cell(&mut self.windows, page_idx, offset, kept);
    }

    pub(super) fn window(&self, slot: NonZeroU32, worker: &dyn Worker) -> Option<NonZeroU32> {
        let (page_idx, offset) = row_pos(slot);
        let (source, window) = self.windows.get(page_idx)?.as_deref()?[offset]?;
        let own = worker as *const dyn Worker as *const () as usize;
        (source == own || source == 0).then_some(window)
    }
}

/// Borrowed view of [`super::state::LoadSnapshot`]'s placeholder overlap column.
#[derive(Clone, Copy, Debug)]
pub struct OverlapTable<'a> {
    pages: &'a [Option<Arc<OverlapRowPage>>],
}

impl<'a> OverlapTable<'a> {
    /// Placeholder overlap ranks for `slot`, if that scored worker holds a mixed placeholder report.
    /// Does not check worker incarnation: pass a slot only from a row verified against the worker
    /// in the same snapshot ([`ScoredRowTable::get`], [`ScoredRowTable::get_arc`], or
    /// [`super::state::LoadSnapshot::scored_row_with_slot_for`]), since a same-URL replacement
    /// shares the URL's slot until it publishes.
    #[inline(always)]
    pub fn get(self, slot: NonZeroU32) -> Option<&'a [OverlapRank]> {
        let (page_idx, offset) = row_pos(slot);
        let page = self.pages.get(page_idx)?.as_deref()?;
        page[offset].as_deref()
    }
}

/// Borrowed view of [`super::state::LoadSnapshot`]'s eligible unread prompt column.
#[derive(Clone, Copy, Debug)]
pub struct UnreadTable<'a> {
    pages: &'a [Option<Arc<UnreadRowPage>>],
}

impl<'a> UnreadTable<'a> {
    /// `(unread_tokens, observe_lead_ms)` for `key`, verified against `worker`.
    #[inline(always)]
    pub fn get(self, key: &LoadKey, worker: &dyn Worker) -> Option<(u32, u8)> {
        self.get_micros(key, worker)
            .map(|(t, us)| (t, us.div_ceil(1_000).min(u32::from(u8::MAX)) as u8))
    }

    /// `(unread_tokens, observe_lead_us)` for `key`, verified against `worker`.
    #[inline(always)]
    pub fn get_micros(self, key: &LoadKey, worker: &dyn Worker) -> Option<(u32, u32)> {
        self.get_by_slot(
            key.slot()?,
            worker as *const dyn Worker as *const () as usize,
        )
    }

    #[inline(always)]
    pub(crate) fn get_by_slot(self, slot: NonZeroU32, own: usize) -> Option<(u32, u32)> {
        self.get_work_by_slot(slot, own).map(UnreadWork::parts)
    }

    #[inline(always)]
    pub(crate) fn get_work_by_slot(self, slot: NonZeroU32, own: usize) -> Option<UnreadWork> {
        let (p, o) = row_pos(slot);
        let (source, packed) = self.pages.get(p)?.as_deref()?[o]?;
        (source == own || source == 0).then_some(UnreadWork(packed))
    }
}

/// Borrowed view of [`super::state::LoadSnapshot`]'s precomputed scored-load column.
#[derive(Clone, Copy)]
pub struct ScoredRowTable<'a> {
    pages: &'a [Option<Arc<ScoredRowPage>>],
}

impl<'a> ScoredRowTable<'a> {
    #[inline(always)]
    pub(crate) fn has_source(self, slot: NonZeroU32, own: usize) -> bool {
        let (p, o) = row_pos(slot);
        self.pages
            .get(p)
            .and_then(|page| page.as_deref())
            .and_then(|page| page[o].as_ref())
            .is_some_and(|c| c.source_addr == own || c.source_addr == 0)
    }
    /// Precomputed scored row for `key`, verified against `worker`'s incarnation.
    #[inline(always)]
    pub fn get(self, key: &LoadKey, worker: &dyn Worker) -> Option<&'a ScoredRow> {
        let (page_idx, offset) = row_pos(key.slot()?);
        let page = self.pages.get(page_idx)?.as_deref()?;
        let cell = page[offset].as_ref()?;
        cell.matches_worker(worker).then_some(&cell.row)
    }

    /// Like [`Self::get`], taking `&Arc<dyn Worker>` so unsourced test snapshots skip dereferencing
    /// the trait-object fat pointer.
    #[inline(always)]
    pub fn get_arc(self, key: &LoadKey, worker: &Arc<dyn Worker>) -> Option<&'a ScoredRow> {
        let (page_idx, offset) = row_pos(key.slot()?);
        let page = self.pages.get(page_idx)?.as_deref()?;
        let cell = page[offset].as_ref()?;
        cell.matches_arc(worker).then_some(&cell.row)
    }
}

#[cfg(test)]
mod tests {
    mod summary_sanitization;

    use std::thread;

    use super::*;

    impl LoadKey {
        /// What [`Self::for_url`] gives once every slot is taken.
        pub(crate) fn without_slot(url: &str) -> Self {
            let (url, slot) = (Arc::from(url), None);
            let lease = Arc::new(LoadKeyLease { url, slot });
            Self { slot, lease }
        }
    }

    #[test]
    fn load_key_shares_slot_reuses_freed_and_survives_concurrent_drop_race() {
        let a1 = LoadKey::for_url("http://scored-key-a:8000");
        let a2 = LoadKey::for_url("http://scored-key-a:8000");
        let b = LoadKey::for_url("http://scored-key-b:8000");
        assert_eq!(a1.slot(), a2.slot());
        assert_ne!(a1.slot(), b.slot());
        assert_eq!(a1.url(), "http://scored-key-a:8000");
        drop(a1);
        let a3 = LoadKey::for_url("http://scored-key-a:8000");
        assert_eq!(a2.slot(), a3.slot());
        drop(a2);
        drop(a3);
        let c = LoadKey::for_url("http://scored-key-c:8000");
        assert_ne!(c.slot(), b.slot());
        drop(b);
        drop(c);

        // Hammer concurrent recreate/drop on the same URL from multiple threads.
        let handles: Vec<_> = (0..4)
            .map(|_| {
                thread::spawn(|| {
                    for _ in 0..500 {
                        let k = LoadKey::for_url("http://scored-key-race:8000");
                        assert!(k.slot().is_some());
                        assert_eq!(k.url(), "http://scored-key-race:8000");
                    }
                })
            })
            .collect();
        for h in handles {
            assert!(h.join().is_ok());
        }
    }

    #[test]
    fn load_clock_packed_matches_duration_since_across_sub_microsecond_boundaries() {
        use std::time::Duration;

        let base = Instant::now();
        let origins: Vec<Instant> = [0u64, 1, 500, 999, 1_000, 1_001, 2_345]
            .into_iter()
            .filter_map(|ns| base.checked_sub(Duration::from_nanos(ns)))
            .chain(
                [1u64, 333, 999, 1_000, 1_500]
                    .into_iter()
                    .map(|ns| base + Duration::from_nanos(ns)),
            )
            .collect();
        let samples: Vec<Instant> = [0u64, 1, 499, 999, 1_000, 1_001, 1_999, 2_000, 3_777]
            .into_iter()
            .filter_map(|ns| base.checked_sub(Duration::from_nanos(ns)))
            .chain(
                [1u64, 500, 999, 1_000, 1_001, 2_500]
                    .into_iter()
                    .map(|ns| base + Duration::from_nanos(ns)),
            )
            .collect();
        for origin in &origins {
            let op = load_clock_packed(*origin).expect("origin in range");
            for sample in &samples {
                let sp = load_clock_packed(*sample).expect("sample in range");
                let diff = sp.checked_sub(op).expect("no overflow");
                let got = if diff <= 0 { 0 } else { (diff as u64) >> 10 };
                let want = u64::try_from(sample.saturating_duration_since(*origin).as_micros())
                    .unwrap_or(u64::MAX);
                assert_eq!(got, want, "origin={origin:?} sample={sample:?}");
            }
        }
    }

    #[test]
    fn scored_rows_cow_preserves_older_snapshot_and_cleans_empty_pages() {
        let k1 = LoadKey::for_url("http://scored-cow-1:8000");
        let now = Instant::now();
        let now_packed = load_clock_packed(now).unwrap_or(0);
        let slot = k1.slot().expect("slot");
        let ov1: Arc<[OverlapRank]> = Arc::from([OverlapRank {
            dp_rank: 0,
            observe_at: now,
            sampled_at: now,
            waiting_tokens: 4_000,
            waiting_reqs: 0,
            is_placeholder: true,
        }]);
        let ov2: Arc<[OverlapRank]> = Arc::from([OverlapRank {
            dp_rank: 0,
            observe_at: now,
            sampled_at: now,
            waiting_tokens: 8_000,
            waiting_reqs: 0,
            is_placeholder: true,
        }]);
        let mut s1 = ScoredRows::default();
        s1.set(
            k1.slot(),
            ScoredRowCell {
                source_addr: 42,
                row: ScoredRow {
                    publication: NonZeroU64::MIN,
                    oldest_packed: now_packed,
                    summary: ScoredSummary {
                        running: 3,
                        ..ScoredSummary::default()
                    },
                    decode_slot: None,
                },
            },
            Some(Arc::clone(&ov1)),
            None,
        );
        let mut s2 = s1.clone();
        s2.set(
            k1.slot(),
            ScoredRowCell {
                source_addr: 42,
                row: ScoredRow {
                    publication: NonZeroU64::MIN.saturating_add(1),
                    oldest_packed: now_packed,
                    summary: ScoredSummary {
                        running: 9,
                        ..ScoredSummary::default()
                    },
                    decode_slot: None,
                },
            },
            Some(Arc::clone(&ov2)),
            None,
        );
        assert_eq!(
            s1.get_by_slot(k1.slot()).map(|r| r.summary.running),
            Some(3)
        );
        assert_eq!(
            s2.get_by_slot(k1.slot()).map(|r| r.summary.running),
            Some(9)
        );
        assert_eq!(
            s1.overlap_table().get(slot).map(|r| r[0].waiting_tokens),
            Some(4_000)
        );
        assert_eq!(
            s2.overlap_table().get(slot).map(|r| r[0].waiting_tokens),
            Some(8_000)
        );
        s2.clear(k1.slot());
        assert!(s2.get_by_slot(k1.slot()).is_none());
        assert!(s2.overlap_table().get(slot).is_none());
        assert!(s2.is_empty());
        assert_eq!(
            s1.get_by_slot(k1.slot()).map(|r| r.summary.running),
            Some(3)
        );
        assert_eq!(
            s1.overlap_table().get(slot).map(|r| r[0].waiting_tokens),
            Some(4_000)
        );
    }

    #[test]
    fn scored_rows_multi_slot_pages_preserve_siblings_and_higher_pages() {
        let now = Instant::now();
        let now_packed = load_clock_packed(now).unwrap_or(0);
        let cell = |running: u32| ScoredRowCell {
            source_addr: running as usize,
            row: ScoredRow {
                publication: NonZeroU64::MIN,
                oldest_packed: now_packed,
                summary: ScoredSummary {
                    running,
                    ..ScoredSummary::default()
                },
                decode_slot: None,
            },
        };
        let overlap = |tokens: u32| -> Arc<[OverlapRank]> {
            Arc::from([OverlapRank {
                dp_rank: 0,
                observe_at: now,
                sampled_at: now,
                waiting_tokens: tokens,
                waiting_reqs: 0,
                is_placeholder: true,
            }])
        };

        let s1 = NonZeroU32::new(1).expect("slot 1");
        let s2 = NonZeroU32::new(2).expect("slot 2");
        let s40 = NonZeroU32::new(40).expect("slot 40");

        let mut rows = ScoredRows::default();
        rows.set(Some(s40), cell(40), Some(overlap(4_000)), None);
        rows.set(Some(s1), cell(1), Some(overlap(1_000)), None);
        rows.set(Some(s2), cell(2), Some(overlap(2_000)), None);

        assert_eq!(
            rows.get_by_slot(Some(s40)).map(|r| r.summary.running),
            Some(40)
        );
        assert_eq!(
            rows.overlap_table().get(s40).map(|r| r[0].waiting_tokens),
            Some(4_000)
        );
        assert_eq!(
            rows.overlap_table().get(s1).map(|r| r[0].waiting_tokens),
            Some(1_000)
        );
        assert_eq!(
            rows.overlap_table().get(s2).map(|r| r[0].waiting_tokens),
            Some(2_000)
        );

        rows.clear(Some(s1));
        assert!(rows.get_by_slot(Some(s1)).is_none());
        assert!(rows.overlap_table().get(s1).is_none());
        assert_eq!(
            rows.get_by_slot(Some(s2)).map(|r| r.summary.running),
            Some(2)
        );
        assert_eq!(
            rows.overlap_table().get(s2).map(|r| r[0].waiting_tokens),
            Some(2_000)
        );
        assert_eq!(
            rows.get_by_slot(Some(s40)).map(|r| r.summary.running),
            Some(40)
        );
        assert_eq!(
            rows.overlap_table().get(s40).map(|r| r[0].waiting_tokens),
            Some(4_000)
        );

        rows.clear(Some(s40));
        assert!(rows.overlap_table().get(s40).is_none());
        assert_eq!(rows.pages.len(), 1);
        assert_eq!(rows.overlaps.len(), 1);
        assert_eq!(
            rows.overlap_table().get(s2).map(|r| r[0].waiting_tokens),
            Some(2_000)
        );

        rows.clear(Some(s2));
        assert!(rows.is_empty());
    }
}
