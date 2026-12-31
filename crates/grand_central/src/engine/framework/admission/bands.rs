use super::percent_of;
use crate::document::spec::{AdmissionQueue, QueueOrder, QueuePreemptible};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BandTerms {
    /// Both ends are inclusive. The upper end is the queue priority.
    pub(crate) bands: (i32, i32),
    pub(crate) queue_timeout_ms: u32,
    /// Zero disables ageing for this band.
    pub(crate) starvation_threshold_ms: u32,
    pub(crate) queue_size: u16,
    pub(crate) queue_order: QueueOrder,
    /// Whole percent (1..=100) of each worker's ceiling under which this queue passes.
    pub(crate) limit_percent: u8,
}

impl Default for BandTerms {
    fn default() -> Self {
        Self::NOTHING
    }
}

impl BandTerms {
    pub(crate) const WHOLE: u8 = AdmissionQueue::WHOLE_LIMIT;

    pub(crate) const NOTHING: Self = Self {
        bands: (0, 0),
        queue_timeout_ms: 0,
        starvation_threshold_ms: 0,
        queue_size: 0,
        queue_order: QueueOrder::Fifo,
        limit_percent: Self::WHOLE,
    };

    pub(crate) const fn names(&self, band: i32) -> bool {
        self.bands.0 <= band && band <= self.bands.1
    }

    pub(crate) const fn passed_until_ms(&self) -> u32 {
        self.queue_timeout_ms.div_ceil(2)
    }

    pub(crate) const fn every_turn(order: QueueOrder) -> bool {
        !matches!(order, QueueOrder::Fifo | QueueOrder::FirstFit)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BandEntries {
    entries: [BandTerms; Self::MOST],
    listed: u8,
    ages: bool,
    passes: bool,
    aged: [u8; Self::MOST],
    level_tops: [i32; Self::MOST],
    lowered: u8,
    percents: [u8; Self::LEVELS],
    chosen: u8,
    rights: u8,
    reaches: [QueuePreemptible; Self::MOST],
    banded: bool,
    apart: bool,
    queues: u8,
    tops: [i32; Self::MOST],
    plain: bool,
}

impl Default for BandEntries {
    fn default() -> Self {
        Self::NONE
    }
}

impl BandEntries {
    pub(crate) const MOST: usize = 8;

    pub(crate) const LEVELS: usize = Self::MOST + 1;

    const CHOOSES: u8 = 1;

    const EVERY_TURN: u8 = 2;

    const OWN_FILING: u8 = 0x80;

    const BY_TENANT: u8 = 0x40;

    const BY_SIZE: u8 = 0x20;

    pub(crate) const NONE: Self = Self {
        entries: [BandTerms::NOTHING; Self::MOST],
        listed: 0,
        ages: false,
        passes: false,
        aged: [u8::MAX; Self::MOST],
        level_tops: [0; Self::MOST],
        lowered: 0,
        percents: [BandTerms::WHOLE; Self::LEVELS],
        chosen: 0,
        rights: 0,
        reaches: [QueuePreemptible::Never; Self::MOST],
        banded: false,
        apart: false,
        queues: 0,
        tops: [i32::MAX; Self::MOST],
        plain: false,
    };

    pub(crate) fn of(listed: impl IntoIterator<Item = BandTerms>) -> Self {
        let mut entries = Self::NONE;
        for (kept, entry) in entries.entries.iter_mut().zip(listed) {
            *kept = entry;
            entries.listed += 1;
            entries.ages |= entry.starvation_threshold_ms != 0;
            if entry.queue_order != QueueOrder::Fifo {
                entries.chosen |= Self::CHOOSES;
            }
            if BandTerms::every_turn(entry.queue_order) {
                entries.chosen |= Self::EVERY_TURN;
            }
            if entry.queue_order == QueueOrder::TenantFair {
                entries.chosen |= Self::OWN_FILING | Self::BY_TENANT;
            }
            if entry.queue_order == QueueOrder::SmallestFirst {
                entries.chosen |= Self::OWN_FILING | Self::BY_SIZE;
            }
        }
        let table = entries.entries;
        let stated = (0_u8..).zip(table).take(usize::from(entries.listed));
        let ageing = stated.filter(|(_, entry)| entry.starvation_threshold_ms != 0);
        let mut aged = 0;
        for (place, (at, _)) in entries.aged.iter_mut().zip(ageing) {
            *place = at;
            aged += 1;
        }
        if let Some(aged) = entries.aged.get_mut(..aged) {
            aged.sort_unstable_by_key(|&at| table.get(usize::from(at)).map(|entry| entry.bands.0));
        }
        entries.apart = entries.chosen != 0;
        entries.passes = entries.ages || entries.chosen != 0;
        let own = table.map(|entry| (entry.bands, entry.limit_percent));
        entries.lowering(own.into_iter().take(usize::from(entries.listed)))
    }

    pub(crate) fn lowering(mut self, ceilings: impl IntoIterator<Item = ((i32, i32), u8)>) -> Self {
        let mut over = [((0, 0), BandTerms::WHOLE); Self::MOST];
        let mut queues = 0;
        for (kept, ceiling) in over.iter_mut().zip(ceilings) {
            *kept = ceiling;
            queues += 1;
        }
        let over = over.get_mut(..queues).unwrap_or_default();
        over.sort_unstable_by_key(|&((least, _), _)| core::cmp::Reverse(least));
        let mut stated = over.iter();
        let mut lowest = BandTerms::WHOLE;
        (self.level_tops, self.lowered) = ([0; Self::MOST], 0);
        let levels = self
            .level_tops
            .iter_mut()
            .zip(self.percents.iter_mut().skip(1));
        for (top, percent) in levels {
            if let Some(&((_, most), own)) = stated.find(|(_, own)| *own < lowest) {
                (*top, lowest) = (most, own);
                self.lowered += 1;
            }
            *percent = lowest;
        }
        self.banded = self.lowered != 0 || self.rights != 0;
        self
    }

    pub(crate) fn over(mut self, tops: impl IntoIterator<Item = i32>) -> Self {
        (self.queues, self.tops) = (0, [i32::MAX; Self::MOST]);
        for (kept, top) in self.tops.iter_mut().zip(tops) {
            *kept = top;
            self.queues += 1;
        }
        if let Some(stated) = self.tops.get_mut(..usize::from(self.queues)) {
            stated.sort_unstable_by_key(|&top| core::cmp::Reverse(top));
        }
        self.plain = self.queues == 1 && self.listed == 0;
        self
    }

    #[inline(never)]
    pub(crate) fn queue_of(&self, band: i32) -> i32 {
        let tops = self.tops.iter().take(usize::from(self.queues));
        let over = tops.take_while(|&&top| top >= band);
        over.last().copied().unwrap_or(band)
    }

    pub(crate) fn queues_from(&self, band: i32) -> usize {
        let tops = self.tops.iter().take(usize::from(self.queues));
        tops.filter(|&&top| top >= band).count()
    }

    pub(crate) const fn plain(&self) -> bool {
        self.plain
    }

    pub(crate) const fn only(&self) -> i32 {
        self.tops[0]
    }

    pub(crate) const fn lowers(&self) -> bool {
        self.lowered != 0
    }

    pub(crate) const fn banded(&self) -> bool {
        self.banded
    }

    pub(crate) const fn files_apart(&self) -> bool {
        self.apart
    }

    pub(crate) fn level_of(&self, band: i32) -> usize {
        if !self.lowers() {
            return 0;
        }
        self.lowered_level(band)
    }

    /// Call only when some queue states a `limit_percent` under 100.
    pub(crate) fn lowered_level(&self, band: i32) -> usize {
        let tops = self.level_tops.iter().take(usize::from(self.lowered));
        tops.filter(|&&top| top >= band).count()
    }

    #[inline(always)]
    pub(crate) fn ceiling_of(&self, level: usize, ceiling: f64) -> f64 {
        if level == 0 {
            return ceiling;
        }
        self.percents
            .get(level)
            .map_or(ceiling, |&percent| percent_of(ceiling, percent))
    }

    pub(crate) fn levels(&self) -> usize {
        usize::from(self.lowered) + 1
    }

    pub(crate) const fn every_level(&self) -> u64 {
        (2 << self.lowered) - 1
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.listed == 0
    }

    pub(crate) const fn ages(&self) -> bool {
        self.ages
    }

    pub(crate) const fn passes(&self) -> bool {
        self.passes
    }

    pub(crate) fn sizes(&self, band: i32) -> bool {
        self.chooses()
            && matches!(
                self.order_of(band).0,
                QueueOrder::FirstFit | QueueOrder::BestFit
            )
    }

    pub(super) fn sizes_tickets(&self) -> bool {
        self.entries
            .iter()
            .take(usize::from(self.listed))
            .any(|entry| {
                matches!(
                    entry.queue_order,
                    QueueOrder::FirstFit | QueueOrder::BestFit
                )
            })
    }

    pub(crate) const fn chooses(&self) -> bool {
        self.chosen != 0
    }

    pub(crate) const fn walks(&self) -> bool {
        self.chosen == Self::CHOOSES
    }

    pub(crate) const fn every_turn(&self) -> bool {
        self.chosen & Self::EVERY_TURN != 0
    }

    pub(crate) const fn own_filing(&self) -> bool {
        self.chosen & Self::OWN_FILING != 0
    }

    pub(crate) const fn by_tenant(&self) -> bool {
        self.chosen & Self::BY_TENANT != 0
    }

    pub(crate) const fn by_size(&self) -> bool {
        self.chosen & Self::BY_SIZE != 0
    }

    #[inline(always)]
    pub(crate) fn order_of(&self, band: i32) -> (QueueOrder, u32) {
        self.of_band(band).map_or((QueueOrder::Fifo, 0), |entry| {
            (entry.queue_order, entry.passed_until_ms())
        })
    }

    /// Rights line up with the original entries, before sorting for preemption.
    pub(crate) fn putting_out(
        mut self,
        words: impl IntoIterator<Item = (bool, QueuePreemptible)>,
    ) -> Self {
        let listed = words.into_iter().take(usize::from(self.listed));
        for ((index, (right, reach)), kept) in listed.enumerate().zip(&mut self.reaches) {
            self.rights |= u8::from(right) << index;
            *kept = reach;
        }
        self.banded |= self.rights != 0;
        self.apart |= self.rights != 0;
        self
    }

    pub(crate) const fn puts_out(&self) -> bool {
        self.rights != 0
    }

    /// A band may only put out requests below the bottom of its own queue.
    pub(crate) fn right_of(&self, band: i32) -> Option<i32> {
        let listed = self.entries.iter().take(usize::from(self.listed));
        let (index, entry) = listed.enumerate().find(|(_, entry)| entry.names(band))?;
        (self.rights & (1 << index) != 0).then_some(entry.bands.0)
    }

    pub(crate) fn ranges(&self) -> ([(i32, i32, QueuePreemptible); Self::MOST], usize) {
        let listed = usize::from(self.listed);
        let mut reach = self.reaches.into_iter();
        let with_reach =
            |BandTerms { bands, .. }| (bands.0, bands.1, reach.next().unwrap_or_default());
        let mut ranges = self.entries.map(with_reach);
        if let Some(stated) = ranges.get_mut(..listed) {
            stated.sort_unstable_by_key(|&(lowest, _, _)| lowest);
        }
        (ranges, listed)
    }

    pub(crate) fn right_over(&self) -> Option<i32> {
        let listed = self.entries.iter().take(usize::from(self.listed));
        let stated = listed.enumerate();
        let rights = stated.filter(|(index, _)| self.rights & (1 << index) != 0);
        rights.map(|(_, entry)| entry.bands.0).max()
    }

    pub(crate) fn ageing(&self) -> impl Iterator<Item = &BandTerms> {
        let aged = self.aged.iter();
        aged.map_while(|&at| self.entries.get(usize::from(at)))
    }

    #[inline(always)]
    pub(crate) fn of_band(&self, band: i32) -> Option<&BandTerms> {
        let mut listed = self.entries.iter().take(usize::from(self.listed));
        listed.find(|entry| entry.names(band))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Hold {
    pub(crate) enforce: bool,
    pub(crate) share: f64,
    pub(crate) queue_timeout_ms: u32,
    pub(crate) queue_size: u16,
    pub(crate) retry_after_s: (u16, u16),
    pub(crate) entries: BandEntries,
}

impl Hold {
    pub(crate) const NONE: Self = Self {
        enforce: false,
        share: 1.0,
        queue_timeout_ms: 0,
        queue_size: 0,
        retry_after_s: (0, 0),
        entries: BandEntries::NONE,
    };

    /// A fixed share is positive. Zero makes the gateway count determine the share.
    pub(crate) const FOLLOWS: f64 = 0.0;

    pub(crate) fn follows(&self) -> bool {
        self.share == Self::FOLLOWS
    }

    pub(crate) fn keeps(&self) -> bool {
        self.enforce || self.share < 1.0
    }
}
