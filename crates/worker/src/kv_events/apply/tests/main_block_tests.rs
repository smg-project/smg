use super::*;

fn typed_store(
    group_idx: Option<u32>,
    kind: Option<&str>,
    hash: i64,
    width: i32,
    tokens: &[u32],
) -> KvCacheEvent {
    store_event(KvBlocksStored {
        blocks: vec![KvBlock {
            block_hash: hash,
            token_ids: tokens.to_vec(),
            block_size: width,
            ..Default::default()
        }],
        group_idx,
        kv_cache_spec_kind: kind.map(str::to_owned),
        ..Default::default()
    })
}

#[test]
fn main_block_of_record_distinguishes_confirmed_main_from_signal_and_non_main() {
    let indexer = KvIndex::chain();
    let w1 = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerIndexState::default();
    assert_eq!(wb.block_of_record(), None);
    assert_eq!(wb.main_block_of_record(), None);

    // Provisional window-only `MainSignal` sets `block_of_record`, not `main_block_of_record`.
    let wide: Vec<u32> = (0..32).collect();
    apply_events(
        &[typed_store(Some(1), Some("sliding_window"), 1, 32, &wide)],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.block_of_record(), Some(32));
    assert_eq!(wb.main_block_of_record(), None);
    assert_eq!(wb.counters.window_only_stores, 1);

    // A kind-less continuation on a `MainSignal` group stays provisional, never confirmed main.
    apply_events(
        &[typed_store(Some(1), None, 2, 32, &wide)],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.block_of_record(), Some(32));
    assert_eq!(wb.main_block_of_record(), None);

    // When a narrower real main group (16) arrives later, `main_group_shown` clears the signal
    // record so the 16-token main blocks are indexed and become `main_block_of_record`.
    let main_partial: Vec<u32> = (0..8).collect();
    apply_events(
        &[typed_store(
            Some(0),
            Some("full_attention"),
            10,
            8,
            &main_partial,
        )],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.block_of_record(), Some(8));
    assert_eq!(wb.main_block_of_record(), Some(8));
    assert_eq!(wb.counters.sub_block_stores, 0);

    // Partial -> full growth on main raises both records to 16.
    let main_full: Vec<u32> = (0..16).collect();
    apply_events(
        &[typed_store(
            Some(0),
            Some("full_attention"),
            11,
            16,
            &main_full,
        )],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.block_of_record(), Some(16));
    assert_eq!(wb.main_block_of_record(), Some(16));

    // Wider named non-main AND unnormalized kind-less tokenful store on declared non-main group 1
    // go to `Group(1)` and leave both records at 16.
    apply_events(
        &[
            typed_store(Some(1), Some("sliding_window"), 20, 32, &wide),
            typed_store(Some(1), None, 21, 32, &wide),
        ],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.block_of_record(), Some(16));
    assert_eq!(wb.main_block_of_record(), Some(16));

    // Tokenless wider store on main is never indexed and never poisons either record.
    apply_events(
        &[typed_store(Some(0), Some("full_attention"), 22, 32, &[])],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.block_of_record(), Some(16));
    assert_eq!(wb.main_block_of_record(), Some(16));

    // Clearing resets both records to `None`, while keeping `shown` so non-main stores stay non-main.
    apply_cleared(w1, &indexer, &mut wb);
    assert_eq!(wb.block_of_record(), None);
    assert_eq!(wb.main_block_of_record(), None);
    apply_events(
        &[typed_store(Some(1), Some("sliding_window"), 23, 32, &wide)],
        w1,
        &indexer,
        &mut wb,
    );
    assert_eq!(wb.block_of_record(), None);
    assert_eq!(wb.main_block_of_record(), None);

    // Direct `apply_event` on `(None, None)` and explicit main kind after a signal group confirm main.
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerIndexState::default();
    apply_event(
        &typed_store(None, None, 30, 16, &main_full),
        w2,
        &indexer,
        &mut wb2,
    );
    assert_eq!(wb2.main_block_of_record(), Some(16));

    let w3 = indexer.intern_worker("http://w3:8000").unwrap();
    let mut wb3 = WorkerIndexState::default();
    apply_event(
        &typed_store(Some(1), Some("sliding_window"), 40, 16, &main_full),
        w3,
        &indexer,
        &mut wb3,
    );
    assert_eq!(wb3.main_block_of_record(), None);
    apply_event(
        &typed_store(Some(1), Some("full_attention"), 41, 16, &main_full),
        w3,
        &indexer,
        &mut wb3,
    );
    assert_eq!(wb3.main_block_of_record(), Some(16));
}
