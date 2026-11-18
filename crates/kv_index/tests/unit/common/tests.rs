use std::cell::Cell;

use super::*;

/// [`evict_in_passes`] over scripted passes, the tree over budget
/// throughout; past the script a pass leaves nothing out, which ends it.
fn scripted(max_entries: usize, script: &[Pass]) -> BoundedEviction {
    let next = Cell::new(0);
    evict_in_passes(
        max_entries,
        &|| true,
        || true,
        || {
            next.set(next.get() + 1);
            script.get(next.get() - 1).copied().unwrap_or_default()
        },
    )
}

const EVICTING: Pass = Pass {
    evicted: 1,
    stale: 0,
    pairs: 100,
    truncated: true,
    cancelled: false,
};
const STALE_ONLY: Pass = Pass {
    evicted: 0,
    stale: 1,
    ..EVICTING
};

/// A pass whose kept entries all went stale (a concurrent insert gave
/// them children) evicted nothing, yet the tree is over budget and other
/// leaves were left out: the next pass walks again and finds them.
#[test]
fn a_stale_only_pass_walks_again() {
    let last = Pass {
        truncated: false,
        ..EVICTING
    };
    let done = scripted(10, &[STALE_ONLY, last]);
    assert_eq!((done.passes, done.evicted), (2, 1));
}

/// A pass that kept every leaf has nothing left to find: no other pass,
/// though it evicted and the tree is over budget.
#[test]
fn a_pass_that_left_nothing_out_is_the_last() {
    let whole = Pass {
        truncated: false,
        ..EVICTING
    };
    assert_eq!(scripted(10, &[whole, EVICTING]).passes, 1);
}

/// Stale-only passes in a row end the eviction at the idle bound; an
/// evicting pass between them starts the count again.
#[test]
fn idle_passes_in_a_row_are_bounded() {
    assert_eq!(scripted(10, &[STALE_ONLY; 5]).passes, MAX_IDLE_PASSES);
    let mixed = [STALE_ONLY, EVICTING, STALE_ONLY, STALE_ONLY, STALE_ONLY];
    assert_eq!(scripted(10, &mixed).passes, 1 + MAX_IDLE_PASSES + 1);
}

/// Passes that keep evicting under sustained inserts end at the limit
/// the first walk set: its pairs in `max_entries` steps, plus two.
#[test]
fn the_passes_end_at_the_first_walks_limit() {
    let first = Pass {
        pairs: 5,
        ..EVICTING
    };
    let mut script = vec![first];
    script.extend([EVICTING; 20]);
    assert_eq!(scripted(2, &script).passes, 5_usize.div_ceil(2) + 2);
}
