use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Barrier,
    },
    thread,
};

use super::RefusedSet;
use crate::engine::RefusedPlaces;

type Pattern = Box<dyn Fn(usize) -> bool>;

fn refused_set(places: usize, refused: impl Fn(usize) -> bool) -> RefusedSet {
    let set = RefusedSet::new(places);
    (0..places).filter(|&at| refused(at)).for_each(|at| {
        set.refuse(at);
    });
    set
}

#[test]
fn an_open_place_by_rank_is_the_one_a_count_in_place_order_names() {
    let mut draw = crate::Draw::new(7);
    for places in (1..=200).chain([511, 512, 513, 1024, 1025, 1537, 2049, 4097]) {
        let mut random = vec![false; places];
        random.iter_mut().for_each(|bit| *bit = draw.below(3) == 0);
        let patterns: [(&str, Pattern); 8] = [
            ("none", Box::new(|_| false)),
            ("all", Box::new(|_| true)),
            ("all but the first", Box::new(|at| at != 0)),
            ("all but 63", Box::new(|at| at != 63)),
            ("all but 64", Box::new(|at| at != 64)),
            ("all but the last", Box::new(move |at| at + 1 != places)),
            ("every other", Box::new(|at| at.is_multiple_of(2))),
            ("a third", Box::new(move |at| random[at])),
        ];
        for (name, refused) in patterns {
            let set = refused_set(places, &refused);
            let counted = (0..places).filter(|&at| refused(at)).count();
            assert_eq!(set.refused_count(), counted, "{name} of {places}");
            let open: Vec<usize> = (0..places).filter(|&at| !refused(at)).collect();
            let excepts = [None, open.first().copied(), open.last().copied(), Some(63)];
            for except in excepts {
                let named: Vec<usize> = open
                    .iter()
                    .copied()
                    .filter(|&at| Some(at) != except)
                    .collect();
                for rank in 0..=named.len() {
                    assert_eq!(
                        set.open_at(except, rank),
                        named.get(rank).copied().ok_or(named.len()),
                        "{name} of {places}, except {except:?}, rank {rank}"
                    );
                }
            }
        }
    }
}

#[test]
fn only_places_in_the_list_can_change_the_refused_set() {
    for places in [70, 0, 1, 63, 64, 65, 127, 128, 129, 512, 513, 1025] {
        let set = RefusedSet::new(places);
        if places > 0 {
            assert!(set.refuse(0));
        }
        for at in [places, places + 1, places + 30, places + 63, usize::MAX] {
            assert!(!set.refuse(at), "refused place {at} of {places}");
            assert!(!set.open(at), "opened place {at} of {places}");
            assert_eq!(set.refused_count(), usize::from(places > 0));
        }
        if places > 0 {
            assert!(set.open(0));
            assert!(set.refuse(places - 1));
            assert!(set.open(places - 1));
        }
        assert_eq!(set.refused_count(), 0);
    }
}

#[test]
fn reopening_a_place_restores_its_rank_across_block_boundaries() {
    let set = refused_set(4099, |_| true);
    let mut open = Vec::new();
    for place in [2048, 511, 4098, 0, 1024, 4095, 512, 1536, 3072, 1023] {
        assert!(set.open(place));
        assert!(!set.open(place));
        open.push(place);
        open.sort_unstable();
        for except in [None, Some(place), Some(512), Some(4098)] {
            let expected = open.iter().copied().filter(|&p| Some(p) != except);
            let count = expected.clone().count();
            for (rank, at) in expected.map(Ok).chain([Err(count)]).enumerate() {
                assert_eq!(set.open_at(except, rank), at, "{open:?} except {except:?}");
            }
        }
        assert_eq!(set.refused_count(), 4099 - open.len());
    }
}

#[test]
fn a_set_counts_the_places_whose_bit_it_changed() {
    let set = RefusedSet::new(70);
    assert!(set.refuse(69));
    assert!(!set.refuse(69), "held refused already");
    assert!(!set.refuse(128), "past the set");
    assert!(set.refuse(0));
    assert_eq!(set.refused_count(), 2);
    assert!(set.open(69));
    assert!(!set.open(69), "open already");
    assert!(!set.open(500), "past the set");
    assert_eq!(set.refused_count(), 1);
    assert_eq!(set.open_at(None, 0), Ok(1));
    assert_eq!(set.open_at(None, 68), Ok(69));
    assert_eq!(set.open_at(None, 69), Err(69));
}

#[cfg(target_pointer_width = "64")]
#[test]
#[should_panic(expected = "place count exceeds u32")]
fn place_count_past_u32_panics() {
    let _ = RefusedSet::new(u32::MAX as usize + 1);
}

#[test]
fn concurrent_updates_converge_across_block_boundaries() {
    const PLACES: usize = 1600;
    const WRITERS: usize = 4;
    let set = RefusedSet::new(PLACES);
    let done = AtomicBool::new(false);
    let start = Barrier::new(WRITERS + 1);

    thread::scope(|scope| {
        let reader = {
            let set = &set;
            let done = &done;
            let start = &start;
            scope.spawn(move || {
                start.wait();
                let mut reads = 0usize;
                while !done.load(Ordering::Acquire) {
                    let _ = set.refused_count();
                    let rank = reads % (PLACES + 1);
                    if let Ok(place) = set.open_at(Some(512), rank) {
                        assert!(place < PLACES);
                        assert_ne!(place, 512);
                    }
                    reads += 1;
                }
            })
        };

        let mut writers = Vec::with_capacity(WRITERS);
        for writer in 0..WRITERS {
            let set = &set;
            let start = &start;
            writers.push(scope.spawn(move || {
                start.wait();
                // Contended flips on shared block-boundary places followed by disjoint writes.
                for round in 0..64 {
                    for place in [0, 63, 64, 511, 512, 1023, 1024, PLACES - 1] {
                        if (round + writer).is_multiple_of(2) {
                            set.refuse(place);
                        } else {
                            set.open(place);
                        }
                    }
                }
                for place in (writer..PLACES).step_by(WRITERS) {
                    if place.is_multiple_of(2) {
                        set.refuse(place);
                    } else {
                        set.open(place);
                    }
                }
            }));
        }

        for writer in writers {
            writer.join().unwrap();
        }
        done.store(true, Ordering::Release);
        reader.join().unwrap();
    });

    // Re-apply the final state on the contended boundary places in case writers raced on them.
    for place in [0, 63, 64, 511, 512, 1023, 1024, PLACES - 1] {
        if place.is_multiple_of(2) {
            set.refuse(place);
        } else {
            set.open(place);
        }
    }

    assert_eq!(set.refused_count(), PLACES / 2);
    for rank in 0..PLACES / 2 {
        assert_eq!(set.open_at(None, rank), Ok(2 * rank + 1));
    }
    assert_eq!(set.open_at(None, PLACES / 2), Err(PLACES / 2));
    assert_eq!(set.open_at(Some(513), 256), Ok(515));
}
