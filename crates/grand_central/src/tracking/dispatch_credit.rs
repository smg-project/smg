#[cfg(feature = "in-process")]
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Weak,
};
use std::{
    marker::PhantomData,
    sync::{Arc, OnceLock},
};

use arc_swap::Guard;
#[cfg(feature = "in-process")]
use parking_lot::Mutex;

#[cfg(feature = "in-process")]
use crate::engine::view::WorkerId;
#[cfg(feature = "in-process")]
use crate::stages::cost_terms::Coefficients;
#[cfg(feature = "in-process")]
use crate::sync_barrier::SyncArc;
#[cfg(all(test, feature = "in-process"))]
use crate::tracking::rank_credit::SentCredit;
#[cfg(feature = "in-process")]
use crate::tracking::rank_credit::{EndCredit, RankSend};
use crate::{
    engine::{Candidate, RequestFacts, Target},
    sync_barrier::SyncBox,
    tracking::{
        rank_credit::{Credits, DispatchCounts, RankCredit, RankRows, RankTable, SendSize},
        Lease, Membership, Side,
    },
};

/// What the deciding host sent a row that no report of the row reflects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CreditedDispatches {
    pub requests: u32,
    pub tokens: u64,
    pub unsized_requests: u32,
    /// Summed over the sends of no stated size: each its text's bytes over four, none for no text.
    pub estimated_tokens: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SentSettings {
    pub(crate) ttl_ms: Option<u32>,
    pub(crate) report_delay_ms: Option<u32>,
    pub(crate) uncached_floor: Option<u32>,
    pub(crate) credits_text: bool,
}

/// A profile's count of what its host sent each row since the row's last report; profiles of a
/// document with equal `SentSettings` read one count. A send enters at its dispatch, but a pair's
/// decode where its side's issue is told.
#[derive(Debug)]
pub struct DispatchCredit {
    credits: Credits,
    follows: OnceLock<SyncBox<Arc<DispatchCredit>>>,
    /// `u64::MAX` where the profile sets no time limit: no clock reaches a cutoff that far back.
    ttl_micros: u64,
    pub(crate) report_delay_micros: u64,
    limited: bool,
    floor: u32,
    /// The settings as the document writes them: a later profile of the document under equal ones
    /// reads this count, and a later document's count under them takes its entries over.
    pub(crate) settings: SentSettings,
    /// Set once at profile build before `keep_from`; read per generation by `Engine`.
    #[cfg(feature = "in-process")]
    counts_ended: OnceLock<()>,
    /// The first generation whose leases' ends the count takes ([`Self::send_ended`]): zero for a
    /// count that took the end of every send it holds ([`Self::ends_from`] moves it).
    #[cfg(feature = "in-process")]
    ends_since: AtomicU64,
    #[cfg(feature = "in-process")]
    heirs: OnceLock<SyncArc<Heirs>>,
}

#[cfg(feature = "in-process")]
type Heirs = Mutex<Vec<(Weak<DispatchCredit>, u64, Weak<DispatchCredit>)>>;

impl DispatchCredit {
    pub(crate) fn new(settings: SentSettings) -> Self {
        let micros = |ms: u32| u64::from(ms) * 1000;
        Self {
            credits: Credits::default(),
            follows: OnceLock::new(),
            ttl_micros: settings.ttl_ms.map_or(u64::MAX, micros),
            report_delay_micros: settings.report_delay_ms.map_or(0, micros),
            limited: settings.ttl_ms.is_some() || settings.report_delay_ms.is_some(),
            floor: settings.uncached_floor.map_or(0, |floor| floor.max(1)),
            settings,
            #[cfg(feature = "in-process")]
            counts_ended: OnceLock::new(),
            #[cfg(feature = "in-process")]
            ends_since: AtomicU64::new(0),
            #[cfg(feature = "in-process")]
            heirs: OnceLock::new(),
        }
    }

    #[inline]
    pub(crate) fn credits_remainder(&self) -> bool {
        self.floor != 0
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn floor(&self) -> u32 {
        self.floor
    }

    #[inline(always)]
    pub(crate) fn credits(&self) -> &Credits {
        match self.follows.get() {
            Some(leader) => &leader.credits,
            None => &self.credits,
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn follow(&self, leader: &Arc<Self>) {
        let alike = |count: &Self| (count.ttl_micros, count.floor, count.settings.credits_text);
        debug_assert_eq!(alike(self), alike(leader), "one time limit, one size");
        let delay = self.report_delay_micros == leader.report_delay_micros;
        let whole = self.takes_ends() && self.floor == 0;
        debug_assert!(delay || whole, "one delay, but for a whole count");
        debug_assert!(leader.follows.get().is_none(), "its leader follows none");
        debug_assert!(self.credits.tally.load().is_empty(), "no word yet");
        let set = self.follows.set(SyncBox::new(Arc::clone(leader)));
        debug_assert!(set.is_ok(), "a count follows one count");
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn count_ended(&self) {
        debug_assert!(
            self.follows.get().is_none(),
            "marked before the count follows"
        );
        self.counts_ended.get_or_init(|| ());
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn counts_ended(&self) -> bool {
        self.counts_ended.get().is_some()
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn reported(
        &self,
        rank: (WorkerId, u16),
        publication: u64,
        sampled: impl FnOnce() -> u64,
        delay: (u64, u64),
        told_micros: u64,
    ) {
        if let Some(row) = self.credits().tally.load().get(&rank) {
            row.count_behind(publication, sampled, delay, told_micros);
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn completed(
        &self,
        rank: (WorkerId, u16),
        (sent, ended): (u64, u64),
        delay: (u64, u64),
        latest: Option<(u64, u64)>,
        sampled: impl FnOnce() -> u64,
    ) {
        if let Some(row) = self.credits().tally.load().get(&rank) {
            if let Some((publication, told)) = latest {
                row.count_behind(publication, sampled, delay, told);
            }
            row.completed(sent, ended);
        }
    }

    /// The count whose entries this one reads and writes: the count it
    /// follows ([`Self::follow`]), or itself. A count that goes on with
    /// those entries follows that count: no chain of followers grows.
    #[cfg(feature = "in-process")]
    pub(crate) fn leader(self: &Arc<Self>) -> &Arc<Self> {
        self.follows.get().map_or(self, |leader| leader)
    }

    /// A count an engine kept is the standing one itself and takes nothing over: stored over
    /// itself, its map would lose a rank another thread entered meanwhile.
    pub(crate) fn succeed(&self, standing: &Self) {
        debug_assert!(!std::ptr::eq(self, standing), "a count kept takes none");
        debug_assert_eq!(self.settings, standing.settings, "one pair of settings");
        debug_assert!(self.follows.get().is_none(), "an engine's own count");
        debug_assert!(standing.follows.get().is_none(), "an engine's own count");
        self.credits.succeed(&standing.credits);
    }

    pub(crate) fn copy_fullest(&self, standing: &[Arc<Self>]) {
        debug_assert!(self.follows.get().is_none(), "an engine's own count");
        let rows = standing.iter().map(|count| {
            debug_assert!(count.follows.get().is_none(), "an engine's own count");
            &count.credits
        });
        self.credits.copy_fullest(rows);
    }

    /// A push replaces an engine that may still tell a send: behind the push's sweep
    /// ([`Self::ends_from`]) such a send is born ended, as no end of it is taken. The cutoff is
    /// read under the row's lock, which the sweep takes behind its store of the cutoff.
    #[inline(always)]
    #[cfg_attr(
        not(feature = "in-process"),
        expect(clippy::unused_self, reason = "no count of such a build ends a send")
    )]
    fn record(&self, generation: u64, row: &RankCredit, at_micros: u64, size: SendSize) {
        #[cfg(feature = "in-process")]
        let cutoff = || self.ends_since();
        #[cfg(not(feature = "in-process"))]
        let cutoff = || 0;
        row.record_ahead(at_micros, size, || generation < cutoff());
    }

    #[inline(always)]
    pub(crate) fn dispatched(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: impl Into<Option<u32>>,
        present: impl FnOnce() -> bool,
    ) {
        self.credits().dispatched(
            lease,
            target,
            side,
            since_decision_micros,
            present,
            |since, at_micros, size| self.record(lease.generation, since, at_micros, size),
        );
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn sent(&self, teller: u64, sent: RankSend, present: impl FnOnce() -> bool) {
        self.credits()
            .sent(sent, present, |since, at_micros, size| {
                self.record(teller, since, at_micros, size);
            });
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn sent_holding(&self, teller: u64, sent: RankSend, present: impl FnOnce() -> bool) {
        let held = sent.held();
        self.credits()
            .sent(sent, present, |since, at_micros, size| {
                let size = self.remainder(Side::Single, size, held);
                self.record(teller, since, at_micros, size);
            });
    }

    #[inline(always)]
    pub(crate) fn dispatched_holding(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: impl Into<Option<u32>>,
        present: impl FnOnce() -> bool,
        held: u32,
    ) {
        self.credits().dispatched(
            lease,
            target,
            side,
            since_decision_micros,
            present,
            |since, at_micros, size| {
                let size = self.remainder(side, size, held);
                self.record(lease.generation, since, at_micros, size);
            },
        );
    }

    fn remainder(&self, side: Side, size: SendSize, held: u32) -> SendSize {
        let tokens = size.tokens();
        if self.floor == 0 || held == 0 || side == Side::Decode {
            return size;
        }
        if tokens != 0 {
            return size.cut_to(left(tokens, held, self.floor));
        }
        if self.settings.credits_text {
            return size.cut_to(left(size.estimate(), held, self.floor));
        }
        size
    }

    pub(crate) fn membership(&self, change: &Membership<'_>) {
        self.credits().membership(change);
    }

    pub(crate) fn membership_at(&self, change: &Membership<'_>, now: &dyn Fn() -> u64) {
        self.credits().membership_at(change, now);
    }

    /// A count under a time limit lets a send go by that limit, so an end there would be taken out
    /// of sends the count holds no more.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn takes_ends(&self) -> bool {
        self.ttl_micros == u64::MAX
    }

    /// A thread that reads a push's generation here reads what that push and each earlier one
    /// stored ahead of it.
    #[cfg(feature = "in-process")]
    pub(crate) fn ends_since(&self) -> u64 {
        self.ends_since.load(Ordering::Acquire)
    }

    #[cfg(feature = "in-process")]
    fn ends_carried(&self, since: u64) {
        self.ends_since.store(since, Ordering::Release);
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn ends_behind(&self, stood: Option<u64>, generation: u64) {
        match stood {
            Some(since) => self.ends_carried(since),
            None => self.ends_from(generation),
        }
    }

    /// The count's load limits read low by the sends in flight at the push until each has ended,
    /// and the end of none of them takes anything.
    #[cfg(feature = "in-process")]
    pub(crate) fn ends_from(&self, generation: u64) {
        if self.takes_ends() {
            self.ends_since.store(generation, Ordering::Release);
            self.credits().end_held();
        }
    }

    #[cfg(feature = "in-process")]
    #[inline]
    fn took(&self, lease: &Lease, side: Side, held: u32) -> u32 {
        self.remainder(side, SendSize::of(lease), held).read()
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn ahead(&self, lease: &Lease) -> bool {
        lease.generation < self.ends_since()
    }

    /// Where the send is born ended, the row keeps it among its ended sends in the same step, under
    /// the lock that holds the send: no release or membership change comes between.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn dispatched_from<const ENDED: bool>(
        &self,
        told: (u64, u32),
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: impl Into<Option<u32>>,
        present: &impl Fn() -> bool,
    ) {
        let (teller, held) = told;
        let credits = self.credits();
        let mut laid = None;
        let credit = |row: &RankCredit, at_micros: u64, size: SendSize| {
            let size = self.remainder(side, size, held);
            let copied = if ENDED {
                credits.record_told(row, at_micros, size, || true)
            } else {
                credits.record_marked(row, at_micros, size)
            };
            laid = Some((copied, at_micros, size));
        };
        let since = since_decision_micros;
        let rank = credits.dispatched(lease, target, side, since, present, credit);
        if let Some((copied, at_micros, size)) = laid.filter(|laid| laid.0 > teller) {
            let word = move |heir: &Self, row: &RankCredit| {
                heir.credits
                    .record_told(row, at_micros, size, || heir.ahead(lease))
            };
            self.forward((teller, copied), rank, present(), &word);
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn sent_from(
        &self,
        teller: u64,
        sent: RankSend,
        present: &impl Fn() -> bool,
        holding: bool,
    ) {
        let held = if holding { sent.held() } else { 0 };
        let size = self.remainder(Side::Single, sent.size, held);
        let word = |count: &Self, row: &RankCredit| {
            count.credits().record_marked(row, sent.at_micros, size)
        };
        let mut copied = 0;
        self.credits()
            .sent(sent, present, |row, _, _| copied = word(self, row));
        if copied > teller {
            self.forward((teller, copied), sent.rank, present(), &word);
        }
    }

    /// The walk holds the heirs' lock, as a word handed on does: such a word is in the copy's read
    /// or finds the copy named.
    #[cfg(feature = "in-process")]
    pub(crate) fn copy_told(self: &Arc<Self>, copy: &Arc<Self>, generation: u64) {
        debug_assert!(self.follows.get().is_none(), "an engine's own count");
        debug_assert!(copy.follows.get().is_none(), "an engine's own count");
        let list = self.heirs.get_or_init(SyncArc::default);
        let mut heirs = list.lock();
        if copy.heirs.set(list.clone()).is_err() {
            return;
        }
        heirs.retain(|(at, _, heir)| at.strong_count() > 0 && heir.strong_count() > 0);
        let (own, heir) = (Arc::as_ptr(self), Arc::downgrade(copy));
        let above = heirs.iter().filter(|(.., named)| named.as_ptr() == own);
        let above = above.map(|(at, by, _)| (at.clone(), *by, heir.clone()));
        let above: Vec<_> = above.collect();
        heirs.extend(above);
        heirs.push((Arc::downgrade(self), generation, heir));
        copy.ends_carried(self.ends_since());
        self.credits.copy_told(&copy.credits, generation);
    }

    /// `listed` is asked before the heirs' lock, which is held throughout.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    fn forward(
        &self,
        told: (u64, u64),
        rank: (WorkerId, u16),
        listed: bool,
        word: &dyn Fn(&Self, &RankCredit) -> u64,
    ) {
        let (teller, copied) = told;
        let root = self
            .follows
            .get()
            .map_or(self, |leader| Arc::as_ref(leader));
        let heirs = root.heirs.get().map(|heirs| heirs.lock());
        for (at, made, heir) in heirs.iter().flat_map(|heirs| heirs.iter()) {
            let missed = std::ptr::eq(at.as_ptr(), root) && teller < *made && *made <= copied;
            if let Some(heir) = heir.upgrade().filter(|_| missed) {
                if let Some(row) = heir.credits.row_told(rank, listed) {
                    word(&heir, &row);
                }
            }
        }
    }

    /// An end knows the lease's issue alone: a send whose worker's report was sampled between issue
    /// and dispatch ends nothing here and counts to the next report.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn send_ended(
        &self,
        teller: u64,
        rank: (WorkerId, u16),
        lease: &Lease,
        side: Side,
        held: u32,
    ) {
        let decided = (lease.generation, lease.issued_micros);
        self.ended_under(teller, rank, decided, || self.took(lease, side, held));
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn sent_ended(&self, teller: u64, sent: RankSend, held: u32) {
        let took = || self.remainder(Side::Single, sent.size, held).read();
        self.ended_under(teller, sent.rank, (teller, sent.at_micros), took);
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn ended_under(
        &self,
        teller: u64,
        rank: (WorkerId, u16),
        decided: (u64, u64),
        took: impl FnOnce() -> u32,
    ) {
        let (generation, issued) = decided;
        let credits = self.credits();
        if !self.takes_ends() || (generation < self.ends_since() && credits.unmarked()) {
            return;
        }
        let took = took();
        let takes = move |count: &Self| generation >= count.ends_since();
        let tally = credits.tally.load();
        let copied = tally.get(&rank).map_or(0, |row| {
            credits.send_ended(row, took, issued, || takes(self))
        });
        if copied > teller {
            let word = move |heir: &Self, row: &RankCredit| {
                heir.credits.send_ended(row, took, issued, || takes(heir))
            };
            self.forward((teller, copied), rank, false, &word);
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn end_eligibility(&self, rank: (WorkerId, u16), at: (u64, u64, u64)) -> EndCredit {
        if !self.takes_ends() || at.0 < self.ends_since() {
            return EndCredit::default();
        }
        self.credits().end_eligibility(rank, at.1, at.2)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn flying_live(
        &self,
        (id, first, ranks): (WorkerId, u16, u16),
        at: Option<u64>,
    ) -> Option<(f64, f64, bool)> {
        let max = at.map_or(u64::MAX, |at| at.saturating_sub(self.report_delay_micros));
        let tally = self.credits().tally.load();
        let (mut reqs, mut toks, mut saw) = (0.0, 0.0, false);
        for offset in 0..ranks {
            let Some(rank) = first.checked_add(offset) else {
                break;
            };
            if let Some(row) = tally.get(&(id, rank)) {
                let (r, t) = row.flying_live(max)?;
                (reqs, toks, saw) = (reqs + f64::from(r), toks + t as f64, true);
            }
        }
        Some((reqs, toks, saw))
    }
    #[inline(always)]
    pub(crate) fn limited(&self) -> bool {
        self.limited
    }

    /// What the host sent `row` that its reports do not yet show, read at the request's clock.
    pub fn read(&self, facts: &RequestFacts<'_>, row: &Candidate) -> CreditedDispatches {
        self.pass(facts).of(row)
    }

    /// A request clock of zero applies no time limit.
    #[inline]
    pub fn pass<'a>(&'a self, facts: &RequestFacts<'_>) -> DispatchCreditPass<'a> {
        DispatchCreditPass {
            tally: self.credits().tally.load(),
            cutoff: facts.now_micros.saturating_sub(self.ttl_micros),
            delay: self.report_delay_micros,
            credit: PhantomData,
        }
    }

    #[inline(always)]
    pub(crate) fn reads_unlimited(&self) -> UnlimitedPass<'_> {
        debug_assert!(!self.limited(), "the count sets no limit and no delay");
        UnlimitedPass {
            tally: self.credits().tally.load(),
            credit: PhantomData,
        }
    }
}

#[inline(always)]
pub(crate) fn left(tokens: u32, held: u32, floor: u32) -> u32 {
    tokens.saturating_sub(held).max(floor).min(tokens)
}

type Tally = RankTable;

#[inline(always)]
fn released_through(sample: u64, delay: u64, cutoff: u64) -> u64 {
    sample.saturating_sub(delay).max(cutoff)
}

/// A pass over a profile's send tally at one request's clock.
pub struct DispatchCreditPass<'a> {
    tally: Guard<Arc<Tally>>,
    cutoff: u64,
    delay: u64,
    credit: PhantomData<&'a DispatchCredit>,
}

impl DispatchCreditPass<'_> {
    #[inline(always)]
    fn through(&self, sample: u64) -> u64 {
        released_through(sample, self.delay, self.cutoff)
    }

    #[inline(always)]
    pub(crate) fn holds_any(&self) -> bool {
        !self.tally.is_empty()
    }

    /// The sends since the later of the row's sample, less the count's report delay, and the time
    /// cutoff.
    #[inline(always)]
    pub fn of(&self, row: &Candidate) -> CreditedDispatches {
        self.tally
            .get(&(row.id, row.dp_rank))
            .map_or_else(CreditedDispatches::default, |since| {
                let sample = row.load.map_or(0, |_| row.load_sampled_at_micros);
                let (sent, estimated_tokens) = since.credited_through(self.through(sample));
                // Sends of no stated size and their estimates are read apart from the other two:
                // if a send lands between the reads, their count is held to the sends counted.
                CreditedDispatches {
                    requests: sent.requests,
                    tokens: sent.tokens,
                    unsized_requests: sent.unsized_requests.min(sent.requests),
                    estimated_tokens,
                }
            })
    }

    /// The requests of [`Self::of`] and their tokens, stated or estimated: what a document's
    /// `sent.` terms read.
    #[inline(always)]
    pub fn counts(&self, row: &Candidate) -> DispatchCounts {
        self.tally
            .get(&(row.id, row.dp_rank))
            .map_or_else(DispatchCounts::default, |since| {
                let sample = row.load.map_or(0, |_| row.load_sampled_at_micros);
                since.counts_through(self.through(sample))
            })
    }

    /// [`Self::counts`] for a row that holds an estimate of its only rank's queue. The tokens that
    /// the estimate and the sends both hold leave the cheaper of the two terms: `row`'s waiting
    /// tokens, or the count.
    #[cfg(feature = "in-process")]
    pub(crate) fn reconciled(&self, row: &mut Candidate, terms: &Coefficients) -> DispatchCounts {
        let sampled_at = row.load_sampled_at_micros;
        let (waiting, sent) = (terms.waiting_uncached_tokens, terms.sent_tokens);
        // A report older than the clock reads 0, which is no date to count from.
        let counts_both = sampled_at > 0 && waiting > 0.0 && sent > 0.0;
        let since = self.tally.get(&(row.id, row.dp_rank));
        let (Some(load), Some(since)) = (&mut row.load, since.filter(|_| counts_both)) else {
            return self.counts(row);
        };
        let observed_at = sampled_at.saturating_add(u64::from(load.lone_estimate_lead_ms) * 1_000);
        let (mut counts, shared, _) = since.counts_reconciling_single(
            self.through(sampled_at),
            self.through(observed_at),
            load.waiting_uncached_tokens.into(),
            // A report delay dates a send that was counted ahead of its dispatch.
            self.delay > 0,
        );
        if waiting < sent {
            load.waiting_uncached_tokens -= shared as u32;
        } else {
            counts.tokens -= shared;
        }
        counts
    }

    /// Past the row's far bound the ended sends may stand under zero: the row then holds fewer
    /// sends than are in flight.
    #[cfg(feature = "in-process")]
    pub(crate) fn flying(&self, row: &Candidate) -> DispatchCounts {
        let Some(since) = self.tally.get(&(row.id, row.dp_rank)) else {
            return DispatchCounts::default();
        };
        let sample = row.load.map_or(0, |_| row.load_sampled_at_micros);
        let (counts, ended) = since.flying_through(self.through(sample));
        let less = |held: u64, ended: i64| {
            let flying = i128::from(held) - i128::from(ended);
            u64::try_from(flying.max(0)).unwrap_or(u64::MAX)
        };
        let requests = less(u64::from(counts.requests), ended.0);
        DispatchCounts {
            requests: u32::try_from(requests).unwrap_or(u32::MAX),
            tokens: less(counts.tokens, ended.1),
        }
    }

    /// Calls `each` with the instant and the stated prompt tokens of every send that has an entry
    /// of its own: the sends [`Self::of`] counts, one call a send, but for the older sends a row
    /// past 8,192 entries has folded. The instant is the one the count dates the send
    /// by: its lease's issue instant plus the time its host reported from decision to dispatch, in
    /// microseconds of the engine's clock. A send of no stated size states no tokens. Sends come
    /// lane by lane, oldest first within a lane: a stage that wants one order sorts.
    ///
    /// It releases what a report or the time limit reaches, as [`Self::of`] does, and holds the
    /// row's sends still until it returns: a send to the row waits and lands behind the read. So
    /// `each` must not read this row through any count that holds it (one that took over its rows
    /// shares them), report a send or wait. A stage that asks takes the row's locks at every read,
    /// which a total takes only where it releases.
    pub fn sends(&self, row: &Candidate, each: impl FnMut(u64, u32)) {
        if let Some(since) = self.tally.get(&(row.id, row.dp_rank)) {
            let sample = row.load.map_or(0, |_| row.load_sampled_at_micros);
            since.each_through(self.through(sample), each);
        }
    }
}

pub(crate) struct UnlimitedPass<'a> {
    tally: Guard<Arc<Tally>>,
    credit: PhantomData<&'a DispatchCredit>,
}

/// The requests, the stated tokens and the count of the sends of no stated size of
/// [`DispatchCreditPass::of`], for a row that holds a report, in the row loop of a stage that
/// prices such a send itself: three loads, and no estimate. Each of a count's two passes answers
/// it by its own rule, and which pass reads is settled once a pass ([`DispatchCredit::limited`]).
/// A pass makes its reads once ahead of the loop ([`DispatchCreditPass::rows`],
/// [`UnlimitedPass::rows`]). The count of sends of no stated size may differ by a send that lands
/// between the reads.
pub(crate) trait ReportedSends {
    #[cfg(all(test, feature = "in-process"))]
    fn reported(&self, row: &Candidate) -> SentCredit;

    fn entry(&self, row: &Candidate) -> Option<(&RankCredit, u64)>;
}

impl DispatchCreditPass<'_> {
    #[inline(always)]
    pub(crate) fn rows(&self) -> impl ReportedSends + '_ {
        let (delay, cutoff) = (self.delay, self.cutoff);
        RowReads {
            ranks: self.tally.rows(),
            through: move |sample| released_through(sample, delay, cutoff),
        }
    }
}

impl UnlimitedPass<'_> {
    #[inline(always)]
    pub(crate) fn rows(&self) -> impl ReportedSends + '_ {
        RowReads {
            ranks: self.tally.rows(),
            through: |sample| sample,
        }
    }
}

struct RowReads<'a, T> {
    ranks: RankRows<'a>,
    through: T,
}

impl<T: Fn(u64) -> u64> ReportedSends for RowReads<'_, T> {
    #[cfg(all(test, feature = "in-process"))]
    #[inline(always)]
    fn reported(&self, row: &Candidate) -> SentCredit {
        debug_assert!(row.load.is_some(), "the row holds a report");
        self.ranks
            .get(&(row.id, row.dp_rank))
            .map_or_else(SentCredit::default, |since| {
                since.sent_through((self.through)(row.load_sampled_at_micros))
            })
    }

    #[inline(always)]
    fn entry(&self, row: &Candidate) -> Option<(&RankCredit, u64)> {
        let since = self.ranks.get(&(row.id, row.dp_rank))?;
        Some((since, (self.through)(row.load_sampled_at_micros)))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/tracking/dispatch_credit/tests.rs"]
mod tests;
