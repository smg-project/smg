use super::view::{AffinityFacts, AffinityHolder, AffinityRows, RequestFacts};

/// A forward cursor over a list the host keeps ascending by row; a row before the cursor restarts
/// it by a search.
#[derive(Debug)]
pub(crate) struct Walk<'a, T> {
    list: &'a [T],
    at: usize,
    last: u32,
}

impl<'a, T: Copy> Walk<'a, T> {
    pub(crate) fn new(list: &'a [T]) -> Self {
        Self {
            list,
            at: 0,
            last: 0,
        }
    }

    #[inline]
    pub(crate) fn find(&mut self, index: u32, row: impl Fn(&T) -> u32) -> Option<T> {
        // `at` is the first entry at or past the last row asked.
        if index < self.last {
            self.at = self.behind(index, &row);
        }
        self.last = index;
        while let Some(entry) = self.list.get(self.at) {
            let at = row(entry);
            if at >= index {
                return (at == index).then_some(*entry);
            }
            self.at += 1;
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn behind(&self, index: u32, row: &impl Fn(&T) -> u32) -> usize {
        self.list.partition_point(|entry| row(entry) < index)
    }
}

#[derive(Debug)]
pub(crate) struct NamedWalk<'a>(Walk<'a, AffinityHolder>, bool);

impl NamedWalk<'_> {
    #[inline]
    pub(crate) fn entry(&mut self, index: u32) -> AffinityFacts {
        let holder = self.0.find(index, |holder| holder.row);
        holder.map_or_else(AffinityFacts::default, |holder| AffinityFacts {
            cut: self.1 & (holder.predicted_blocks > 0),
            ..holder.facts()
        })
    }

    #[inline]
    pub(crate) fn names(&mut self, index: u32) -> bool {
        self.0.find(index, |holder| holder.row).is_some()
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Feed<'a> {
    Column(&'a [AffinityFacts]),
    Named(AffinityRows<'a>),
}

impl Feed<'_> {
    pub(crate) fn is_empty(self) -> bool {
        match self {
            Self::Column(column) => column.is_empty(),
            Self::Named(named) => named.holders.is_empty(),
        }
    }

    pub(crate) fn drawn_mean(self) -> Option<f32> {
        match self {
            Self::Column(_) => None,
            Self::Named(named) => named.mean_in_flight,
        }
    }

    #[inline]
    pub(crate) fn entry(self, index: u32) -> AffinityFacts {
        match self {
            Self::Column(column) => column[index as usize],
            Self::Named(named) => named.entry(index),
        }
    }

    /// A row past a column holds nothing; for what is stated of a pick only, as the decision may
    /// have read no entry of that row.
    #[inline]
    pub(crate) fn entry_or_default(self, index: u32) -> AffinityFacts {
        match self {
            Self::Column(column) => column.get(index as usize).copied().unwrap_or_default(),
            Self::Named(named) => named.entry(index),
        }
    }

    #[inline(always)]
    pub(crate) fn read<const DRAWN: bool>(
        self,
        reads: &mut Reads<'_>,
        index: u32,
    ) -> AffinityFacts {
        if DRAWN {
            self.entry(index)
        } else {
            reads.entry(index)
        }
    }
}

impl<'a> Feed<'a> {
    /// One pass's reads of the feed, taken where the pass starts so no two passes share a cursor.
    pub(crate) fn reads(self) -> Reads<'a> {
        match self {
            Self::Column(column) => Reads::Column(column),
            Self::Named(named) => Reads::Named(named.walk()),
        }
    }
}

#[derive(Debug)]
pub(crate) enum Reads<'a> {
    Column(&'a [AffinityFacts]),
    Named(NamedWalk<'a>),
}

impl Reads<'_> {
    #[inline]
    pub(crate) fn entry(&mut self, index: u32) -> AffinityFacts {
        match self {
            Self::Column(column) => column[index as usize],
            Self::Named(walk) => walk.entry(index),
        }
    }
}

impl<'a> AffinityRows<'a> {
    #[inline]
    pub(crate) fn walk(self) -> NamedWalk<'a> {
        NamedWalk(Walk::new(self.holders), self.cut)
    }
}

impl<'a> RequestFacts<'a> {
    pub(crate) fn feed(&self) -> Feed<'a> {
        match self.named_alone() {
            Some(named) => Feed::Named(named),
            None => Feed::Column(self.affinity),
        }
    }

    /// An index past a non-empty column's end is a host's mistake and fails, never reading as a
    /// default.
    pub fn affinity_at(&self, index: u32) -> AffinityFacts {
        let feed = self.feed();
        if feed.is_empty() {
            AffinityFacts::default()
        } else {
            feed.entry(index)
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine/affinity_feed/tests.rs"]
mod tests;
