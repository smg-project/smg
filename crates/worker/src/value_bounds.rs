#[cfg(feature = "runtime")]
use std::fmt;

#[cfg(feature = "runtime")]
use serde::{
    de::{SeqAccess, Visitor},
    Deserializer,
};
#[cfg(feature = "proto")]
pub(crate) use smg_worker_types::value_bounds::{stands, MAX_VALUES};

#[cfg(feature = "runtime")]
use crate::worker::SchedulerLoadSnapshot;

/// Ranks of a worker a report considers: those below it, and the one rank of its engine the worker
/// is registered for. A record or row of any other rank is dropped unread.
#[cfg(feature = "runtime")]
pub(crate) const MAX_RANKS: usize = 64;

#[cfg(feature = "runtime")]
pub(crate) fn considers(pinned: Option<usize>, dp_rank: i32) -> bool {
    usize::try_from(dp_rank).is_ok_and(|rank| rank < MAX_RANKS || pinned == Some(rank))
}

/// Returns how many rows left for their rank; with `one_engine`, a repeat of a kept rank, or of
/// one of the first [`MAX_RANKS`] ranks that left, also leaves, uncounted. Kept rows keep their
/// order.
#[cfg(feature = "runtime")]
pub(crate) fn bound_ranks(
    loads: &mut Vec<SchedulerLoadSnapshot>,
    pinned: Option<usize>,
    one_engine: bool,
) -> usize {
    let mut left = 0;
    let mut gone = [0_i32; MAX_RANKS];
    let mut below = [false; MAX_RANKS];
    let mut past = false;
    loads.retain(|row| {
        if !considers(pinned, row.dp_rank) {
            let again = one_engine && gone[..left.min(MAX_RANKS)].contains(&row.dp_rank);
            if !again {
                if let Some(rank) = gone.get_mut(left) {
                    *rank = row.dp_rank;
                }
                left += 1;
            }
            return false;
        }
        let seen = match usize::try_from(row.dp_rank) {
            Ok(rank) if rank < MAX_RANKS => &mut below[rank],
            _ => &mut past,
        };
        !(std::mem::replace(seen, true) && one_engine)
    });
    loads.shrink_to(MAX_RANKS);
    left
}

/// One row gets room for that row alone (the worker keeps the report until its next poll).
#[cfg(feature = "runtime")]
pub(crate) fn rows<'de, D>(source: D) -> Result<Vec<SchedulerLoadSnapshot>, D::Error>
where
    D: Deserializer<'de>,
{
    struct Rows;

    impl<'de> Visitor<'de> for Rows {
        type Value = Vec<SchedulerLoadSnapshot>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a sequence")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            // A match in place of `?`, as the plain list read has it: `?` moves each row once more.
            let first = match seq.next_element() {
                Ok(Some(row)) => row,
                Ok(None) => return Ok(Vec::new()),
                Err(error) => return Err(error),
            };
            let second = match seq.next_element() {
                Ok(Some(row)) => row,
                Ok(None) => return Ok(vec![first]),
                Err(error) => return Err(error),
            };
            let mut rows = Vec::new();
            rows.push(first);
            rows.push(second);
            loop {
                match seq.next_element() {
                    Ok(Some(row)) => rows.push(row),
                    Ok(None) => return Ok(rows),
                    Err(error) => return Err(error),
                }
            }
        }
    }

    source.deserialize_seq(Rows)
}

#[cfg(test)]
#[cfg(feature = "runtime")]
mod tests {
    use super::*;

    #[test]
    fn one_engines_rank_past_the_bound_leaves_once_however_often_it_is_stated() {
        let mut engine: Vec<_> = [0, 70, 1, 70]
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                ..Default::default()
            })
            .into();
        // A rollup lists a row a worker: each of its rows still counts.
        let mut rollup = engine.clone();
        assert_eq!(
            (
                bound_ranks(&mut engine, None, true),
                bound_ranks(&mut rollup, None, false)
            ),
            (1, 2)
        );
        for kept in [&engine, &rollup] {
            assert!(kept.iter().map(|row| row.dp_rank).eq([0, 1]));
        }
        // The first 64 ranks that leave are remembered: a repeat of the first or 64th leaves
        // uncounted, and each row of a 65th counts.
        let mut long: Vec<_> = (64..128)
            .chain([64, 127, 128, 128])
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                ..Default::default()
            })
            .collect();
        assert_eq!(bound_ranks(&mut long, None, true), 66);
    }
}
