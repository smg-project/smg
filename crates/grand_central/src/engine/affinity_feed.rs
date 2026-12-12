//! How a pass reads what the candidates hold: the feed a request hands a
//! pass, its host's affinity column or the rows the host named in the
//! column's place, and one pass's reads of it. Those reads walk the named
//! rows with a forward cursor, and a row asked before the cursor starts
//! it over by a search. A read of one row alone searches the named rows.
//!
//! The picture is the view's ([`super::view`]): the column's entries, the
//! rows a host names and the request. Three methods of its types are
//! written here: [`AffinityRows::walk`] and [`RequestFacts::feed`] beside
//! what they build, and [`RequestFacts::affinity_at`], which reads one
//! row through a feed. The view names nothing of this module.

use super::view::{AffinityFacts, AffinityHolder, AffinityRows, RequestFacts, SpillStats};

/// A forward cursor over a list its host keeps ascending by row, for one
/// pass that asks its rows in order: a read is a compare, and each entry is
/// passed once. A row before the cursor starts it over by a search, so rows
/// asked in any order read as a search reads them.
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

    /// The entry of row `index`, where the list names it; `row` reads an
    /// entry's row.
    #[inline]
    pub(crate) fn find(&mut self, index: u32, row: impl Fn(&T) -> u32) -> Option<T> {
        // The cursor stands at the first entry at or past the last row
        // asked, so a row before that one is looked for again.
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

    /// Where the entries at or past row `index` start: the search a row
    /// behind the cursor costs, out of the walk's own line.
    #[cold]
    #[inline(never)]
    fn behind(&self, index: u32, row: &impl Fn(&T) -> u32) -> usize {
        self.list.partition_point(|entry| row(entry) < index)
    }
}

/// One pass's reads of the rows a host named, in the pass's own order.
#[derive(Debug)]
pub(crate) struct NamedWalk<'a>(Walk<'a, AffinityHolder>);

impl NamedWalk<'_> {
    /// Row `index`'s entry, as [`AffinityRows::entry`] reads it.
    #[inline]
    pub(crate) fn entry(&mut self, index: u32) -> AffinityFacts {
        self.0
            .find(index, |holder| holder.row)
            .map_or_else(AffinityFacts::default, AffinityHolder::facts)
    }

    /// Whether row `index` is named, as [`AffinityRows::names`] answers.
    #[inline]
    pub(crate) fn names(&mut self, index: u32) -> bool {
        self.0.find(index, |holder| holder.row).is_some()
    }
}

/// What a pass reads of what the candidates hold, taken once
/// ([`RequestFacts::feed`]): the host's column, or the rows it named in the
/// column's place.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Feed<'a> {
    Column(&'a [AffinityFacts]),
    Named(AffinityRows<'a>),
}

impl Feed<'_> {
    /// Nobody holds anything: an empty column, or no holder named.
    pub(crate) fn is_empty(self) -> bool {
        match self {
            Self::Column(column) => column.is_empty(),
            Self::Named(named) => named.holders.is_empty(),
        }
    }

    /// The mean in flight the engine set behind a draw
    /// ([`AffinityRows::mean_in_flight`]): the rows named carry it, a
    /// column carries none.
    pub(crate) fn drawn_mean(self) -> Option<f32> {
        match self {
            Self::Column(_) => None,
            Self::Named(named) => named.mean_in_flight,
        }
    }

    /// The pool-level spill baselines the engine set behind a draw
    /// (`AffinityRows::drawn_spill`): the rows named carry them, a column
    /// carries none.
    pub(crate) fn drawn_spill(self) -> Option<SpillStats> {
        match self {
            Self::Column(_) => None,
            Self::Named(named) => named.drawn_spill.copied(),
        }
    }

    /// Row `index`'s entry: a column's own, where an index past the end
    /// fails, or a named row's ([`AffinityRows::entry`]).
    #[inline]
    pub(crate) fn entry(self, index: u32) -> AffinityFacts {
        match self {
            Self::Column(column) => column[index as usize],
            Self::Named(named) => named.entry(index),
        }
    }

    /// Row `index`'s entry behind a decision: a row past a column holds
    /// nothing, as a row no host named. Only what is stated of a pick reads
    /// this way: it orders nothing, and the decision may have read no entry
    /// of that row. A pass reads [`Self::entry`].
    #[inline]
    pub(crate) fn entry_or_default(self, index: u32) -> AffinityFacts {
        match self {
            Self::Column(column) => column.get(index as usize).copied().unwrap_or_default(),
            Self::Named(named) => named.entry(index),
        }
    }

    /// Row `index`'s entry as one pass reads it: by the pass's own `reads`
    /// where the pool is read whole, and by a search behind a draw
    /// (`DRAWN`), where the rows stand in the draw's order and a pass
    /// keeps no cursor. The choice is a constant of the body that reads.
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
    /// One pass's reads of the feed: the column by index, or a walk of the
    /// rows named. Taken where a pass starts, so no two passes share a
    /// cursor.
    pub(crate) fn reads(self) -> Reads<'a> {
        match self {
            Self::Column(column) => Reads::Column(column),
            Self::Named(named) => Reads::Named(named.walk()),
        }
    }
}

/// What one pass reads of what the candidates hold: see [`Feed::reads`].
#[derive(Debug)]
pub(crate) enum Reads<'a> {
    Column(&'a [AffinityFacts]),
    Named(NamedWalk<'a>),
}

impl Reads<'_> {
    /// Row `index`'s entry, as [`Feed::entry`] reads it.
    #[inline]
    pub(crate) fn entry(&mut self, index: u32) -> AffinityFacts {
        match self {
            Self::Column(column) => column[index as usize],
            Self::Named(walk) => walk.entry(index),
        }
    }
}

impl<'a> AffinityRows<'a> {
    /// One pass's reads of the rows, walked beside the rows the pass asks.
    #[inline]
    pub(crate) fn walk(self) -> NamedWalk<'a> {
        NamedWalk(Walk::new(self.holders))
    }
}

impl<'a> RequestFacts<'a> {
    /// What the candidates hold as the host fed this decision: the rows it
    /// named where they answer, else its column. A pass takes it once.
    pub(crate) fn feed(&self) -> Feed<'a> {
        match self.named_alone() {
            Some(named) => Feed::Named(named),
            None => Feed::Column(self.affinity),
        }
    }

    /// The affinity facts of the candidate at `index` of the slice the
    /// decision is made over. An empty column reads as nothing held for
    /// every candidate. Any other column holds the candidate's own entry,
    /// and the read is that entry: an index past its end is a host's
    /// mistake and fails as an index past the candidates does, never as a
    /// default in the entry's place. Where the host named rows in the
    /// column's place ([`AffinityRows`]), a named row reads what the host
    /// said it holds and every other row nothing held. Each read tests the
    /// feed and its bound: a pass over a pool takes the column once
    /// ([`RequestFacts::affinity`]) and walks it beside the rows, as this
    /// crate's stages and its packed plugin fill do.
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
