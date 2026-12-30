use super::*;

#[test]
fn forwards_grown_clamps_to_largest_table_slots_and_refuses_past_cap() {
    let mut arena = WordArena::new();
    // 2 header words + 2 * 8 record words = 18 words -> largest_table_slots() == 8.
    arena.cap_words = 18;
    assert_eq!(arena.largest_table_slots(), 8);

    // Growing from NONE allocates MIN_TABLE_SLOTS.
    let from_none = arena.forwards_grown(NONE).expect("grow from NONE");
    assert_eq!(arena.forwards_shape(from_none), (MIN_TABLE_SLOTS, 0));

    // Full 4-slot table: 2 * (4 + 1) = 10 > 8, so growth clamps to 8 instead of requesting 16.
    let four = arena.alloc_forwards(4).expect("forwards 4");
    for i in 0..4u32 {
        assert!(arena.forwards_push(four, 40 - i * 4, 100 + i, 1 + i));
    }
    let clamped = arena.forwards_grown(four).expect("clamped grow");
    assert_eq!(arena.forwards_shape(clamped), (8, 4));
    assert_eq!(arena.forward_records(clamped).len(), 4);

    // Fill to one below the cap (7 records): growing for the 8th still fits in 8 slots.
    for i in 4..7u32 {
        assert!(arena.forwards_push(clamped, 40 - i * 4, 100 + i, 1 + i));
    }
    assert_eq!(arena.forwards_shape(clamped), (8, 7));
    let one_below = arena.forwards_grown(clamped).expect("one below cap");
    assert_eq!(arena.forwards_shape(one_below), (8, 7));
    assert!(arena.forwards_push(one_below, 4, 107, 8));
    assert_eq!(arena.forwards_shape(one_below), (8, 8));
    assert!(!arena.forwards_push(one_below, 2, 108, 9));

    // At the cap (8 records): requesting room for the 9th (one above) returns None and takes no words.
    let used_before = arena.used();
    assert_eq!(arena.forwards_grown(one_below), None);
    assert_eq!(arena.used(), used_before);
    assert_eq!(arena.forwards_shape(one_below), (8, 8));
    assert_eq!(
        arena.forwards_find(one_below, 4),
        Some((
            BlockRef {
                run: 107,
                offset: 0
            },
            8
        ))
    );

    // Strictly above a lowered cap (9 records > max_slots 8) also returns None without allocating.
    let mut wider = WordArena::new();
    let sixteen = wider.alloc_forwards(16).expect("forwards 16");
    for i in 0..9u32 {
        assert!(wider.forwards_push(sixteen, 90 - i * 4, 200 + i, 1 + i));
    }
    wider.cap_words = 18;
    let wider_used = wider.used();
    assert_eq!(wider.forwards_grown(sixteen), None);
    assert_eq!(wider.used(), wider_used);
}

#[test]
fn forwards_grown_respects_real_word_chunk_cap_without_crossing_chunk() {
    let arena = WordArena::new();
    let max_slots = arena.largest_table_slots();
    assert_eq!(max_slots, 262_144);
    assert!(2 + 2 * max_slots <= WORD_CHUNK);
    assert!(2 + 2 * (max_slots * 2) > WORD_CHUNK);

    // Half-cap full table (131,072 records): 2 * (131,072 + 1) = 262,146 > 262,144.
    let half = max_slots / 2;
    let table = arena.alloc_forwards(half).expect("half-cap forwards");
    for i in 0..half as u32 {
        let at = (max_slots as u32) - i;
        assert!(arena.forwards_push(table, at, 10 + i, 1));
    }
    let grown = arena
        .forwards_grown(table)
        .expect("half-cap table must clamp to max_slots");
    assert_eq!(arena.forwards_shape(grown), (max_slots, half));
    let start = grown as usize;
    let end = start + 2 + 2 * max_slots - 1;
    assert_eq!(
        start >> WORD_CHUNK_BITS,
        end >> WORD_CHUNK_BITS,
        "grown forwarding table must stay inside one arena chunk"
    );

    // Fill to one below the real chunk cap (262,143 records): still grows to max_slots.
    for i in half as u32..(max_slots - 1) as u32 {
        let at = (max_slots as u32) - i;
        assert!(arena.forwards_push(grown, at, 10 + i, 1));
    }
    assert_eq!(arena.forwards_shape(grown), (max_slots, max_slots - 1));
    let one_below = arena
        .forwards_grown(grown)
        .expect("one below real chunk cap must still grow");
    assert_eq!(arena.forwards_shape(one_below), (max_slots, max_slots - 1));
    assert_eq!(
        (one_below as usize) >> WORD_CHUNK_BITS,
        (one_below as usize + 2 + 2 * max_slots - 1) >> WORD_CHUNK_BITS
    );

    // Push the final record to reach the cap (262,144); the next growth (one above) returns None.
    assert!(arena.forwards_push(one_below, 1, 10 + (max_slots - 1) as u32, 2));
    assert_eq!(arena.forwards_shape(one_below), (max_slots, max_slots));
    assert!(!arena.forwards_push(one_below, 0, 999, 3));

    let used_before = arena.used();
    assert_eq!(arena.forwards_grown(one_below), None);
    assert_eq!(arena.used(), used_before);
    assert_eq!(
        arena.forwards_find(one_below, max_slots as u32),
        Some((BlockRef { run: 10, offset: 0 }, 1))
    );
    assert_eq!(
        arena.forwards_find(one_below, 1),
        Some((
            BlockRef {
                run: 10 + (max_slots - 1) as u32,
                offset: 0,
            },
            2,
        ))
    );
}
