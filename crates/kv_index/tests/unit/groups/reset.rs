//! Learning a group as main with no width forgets what an earlier publisher said of its index.

use std::{
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    thread,
};

use super::*;

fn main_blocks(blocks: usize) -> Vec<(SequenceHash, ContentHash)> {
    (0..blocks).map(engine).zip(contents(blocks)).collect()
}

fn reset(view: &WorkerGroups, index: u32) {
    view.learn(index, Some(GroupKind::Main), 0);
}

fn group(index: u32, kind: GroupKind, width: u32, placed: u64, unplaced: u64) -> Group {
    Group {
        index,
        kind,
        width,
        placed,
        unplaced,
    }
}

#[test]
fn a_reset_forgets_one_group_and_leaves_the_others_and_every_membership() {
    let view = WorkerGroups::new();
    view.main_stored(None, &main_blocks(4));
    for (index, kind, width) in [
        (3, GroupKind::State, 16),
        (1, WINDOW, 64),
        (2, GroupKind::State, 32),
    ] {
        view.learn(index, Some(kind), width);
    }
    view.stored(0b1110, &[engine(3), engine(9)]);
    view.group_stored(3, &[engine(1)]);
    let path = prefixes(4);
    assert_eq!(view.cap(&path, 3, 16).by, Some(1));

    reset(&view, 1);
    assert_eq!(
        view.groups(),
        [
            group(3, GroupKind::State, 16, 2, 1),
            group(1, GroupKind::Unknown, 0, 0, 0),
            group(2, GroupKind::State, 32, 1, 1),
        ]
    );
    assert_eq!((view.retained_blocks(), view.pending_blocks()), (2, 1));
    assert_eq!(view.cap(&path, 3, 16).by, Some(2));
    assert_eq!(view.cap(&path, 4, 16), Cap { depth: 4, by: None });

    view.removed(0b1100, &[engine(3), engine(9)]);
    assert_eq!(view.retained_blocks(), 2, "group 1 still holds block 3");
    assert_eq!(view.pending_blocks(), 1, "group 1 still awaits block 9");
    assert_eq!(
        view.cap(&path, 4, 16),
        Cap {
            depth: 0,
            by: Some(2)
        }
    );
    view.group_removed(1, &[engine(3), engine(9)]);
    assert_eq!((view.retained_blocks(), view.pending_blocks()), (1, 0));
}

/// What a publisher says of group 1, and the blocks it stores there.
type Publisher = (Option<GroupKind>, u32, &'static [usize]);

fn publish(view: &WorkerGroups, (kind, width, stored): Publisher) {
    view.main_stored(None, &main_blocks(12));
    view.learn(1, kind, width);
    if !stored.is_empty() {
        let hashes: Vec<SequenceHash> = stored.iter().map(|&at| engine(at)).collect();
        view.group_stored(1, &hashes);
    }
}

#[test]
fn a_reused_index_caps_as_in_a_fresh_view() {
    let path = prefixes(12);
    let kinds = [
        Some(WINDOW),
        Some(GroupKind::State),
        Some(GroupKind::Unknown),
        None,
    ];
    let stores: [&[usize]; 4] = [&[], &[3, 7, 11], &[0, 1, 5], &[40]];
    let news: Vec<Publisher> = kinds
        .into_iter()
        .flat_map(|kind| [0, 16, 24, 64].map(|width| (kind, width)))
        .flat_map(|(kind, width)| stores.map(|stored| (kind, width, stored)))
        .collect();
    let olds: [Publisher; 3] = [
        (Some(WINDOW), 64, &[3, 7, 11]),
        (Some(GroupKind::State), 24, &[0, 1, 5]),
        (Some(GroupKind::State), 0, &[11, 40]),
    ];
    for old in olds {
        for kind in [None, Some(GroupKind::Unknown)] {
            let view = WorkerGroups::new();
            publish(&view, old);
            reset(&view, 1);
            view.learn(1, kind, 0);
            assert_eq!(
                view.groups(),
                [group(1, GroupKind::Unknown, 0, 0, 0)],
                "{old:?} then {kind:?}"
            );
        }
        for &new in news.iter().step_by(if cfg!(miri) { 7 } else { 1 }) {
            let reused = WorkerGroups::new();
            publish(&reused, old);
            reused.clear();
            reset(&reused, 1);
            publish(&reused, new);
            let fresh = WorkerGroups::new();
            publish(&fresh, new);
            assert_eq!(reused.groups(), fresh.groups(), "{old:?} then {new:?}");
            for depth in 0..=12 {
                assert_eq!(
                    reused.cap(&path, depth, 16),
                    fresh.cap(&path, depth, 16),
                    "{old:?} then {new:?} at depth {depth}"
                );
            }
        }
    }
}

#[test]
fn a_reset_of_a_group_never_learned_adds_none() {
    let view = WorkerGroups::new();
    for index in 0..=MAX_GROUPS {
        reset(&view, index);
        assert!(!view.knows(index));
    }
    view.learn(1, Some(GroupKind::State), 32);
    reset(&view, 2);
    assert_eq!(view.groups(), [group(1, GroupKind::State, 32, 0, 0)]);
}

#[test]
fn only_main_without_a_width_resets() {
    let state = GroupKind::State;
    for (kind, width, want) in [
        (Some(GroupKind::Main), 16, (GroupKind::Main, 32)),
        (Some(GroupKind::Main), 64, (GroupKind::Main, 64)),
        (Some(WINDOW), 0, (WINDOW, 32)),
        (Some(GroupKind::Unknown), 0, (state, 32)),
        (None, 0, (state, 32)),
    ] {
        let view = view(1, state, 4, &[3, 9]);
        view.learn(1, None, 32);
        view.learn(1, kind, width);
        assert_eq!(
            view.groups(),
            [group(1, want.0, want.1, 1, 1)],
            "{kind:?} at width {width}"
        );
    }
    let view = WorkerGroups::new();
    view.learn(1, Some(GroupKind::Main), 16);
    assert_eq!(view.groups(), [group(1, GroupKind::Main, 16, 0, 0)]);
}

/// Ends the reader's loop when the writer leaves, also by a panic.
struct Done<'a>(&'a AtomicBool);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[test]
fn a_concurrent_reader_sees_each_step_of_a_reuse_whole() {
    let state = GroupKind::State;
    let laps = if cfg!(miri) { 2 } else { 400 };
    // The width of a publisher's blocks, the block it retains, and the depth that one caps to.
    let publishers = [(32, 1, 2), (16, 2, 3)];
    let turns = || publishers.into_iter().cycle().take(laps * publishers.len());
    let cap = |depth, by| Cap { depth, by };
    // What the view holds after each step, from the start on.
    let mut held = vec![(group(1, state, 16, 1, 0), cap(3, Some(1)))];
    for (width, _, depth) in turns() {
        let old = held[held.len() - 1].0;
        held.extend([
            (old, cap(0, Some(1))),
            (group(1, GroupKind::Unknown, 0, 0, 0), cap(4, None)),
            (group(1, state, width, 0, 0), cap(4, None)),
            (group(1, state, width, 1, 0), cap(depth, Some(1))),
        ]);
    }

    let path = prefixes(4);
    let view = view(1, state, 4, &[2]);
    view.learn(1, None, 16);
    let (taken, seen) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let reader = scope.spawn(|| {
            while !done.load(Ordering::Acquire) {
                let first = taken.load(Ordering::Acquire);
                let groups = view.groups();
                let cap = view.cap(&path, 4, 16);
                // The writer waits until a step is seen, then may take the next before telling.
                let waits = seen.load(Ordering::Relaxed) < first;
                let last = (first + usize::from(!waits)).min(held.len() - 1);
                let steps = &held[first..=last];
                assert!(
                    steps.iter().any(|step| groups == [step.0]),
                    "{groups:?} is of no step in {first}..={last}"
                );
                assert!(
                    steps.iter().any(|step| cap == step.1),
                    "{cap:?} is of no step in {first}..={last}"
                );
                seen.store(first, Ordering::Release);
            }
        });
        let _done = Done(&done);
        let mut step = 0;
        let mut take = |change: &dyn Fn()| {
            change();
            step += 1;
            taken.store(step, Ordering::Release);
            while seen.load(Ordering::Acquire) < step {
                assert!(!reader.is_finished(), "the reader stopped at step {step}");
                thread::yield_now();
            }
        };
        for (width, block, _) in turns() {
            take(&|| view.clear());
            take(&|| reset(&view, 1));
            take(&|| {
                view.learn(1, Some(state), width);
                view.main_stored(None, &main_blocks(4));
            });
            take(&|| {
                view.group_stored(1, &[engine(block)]);
            });
        }
        assert_eq!(step, held.len() - 1);
    });
}
