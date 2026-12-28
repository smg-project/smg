use super::*;

fn assert_store_is_skipped(event: KvBlocksStored) {
    let f = Fixture::new();
    f.applied(1, &batch([Data::Stored(event)]));
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_main_store_of_a_namespace_is_indexed_with_its_chain() {
    let f = Fixture::new();
    let parent = block(-1, &[1, 2]);
    let parent_hash = parent.block_hash;
    let mut event = KvBlocksStored {
        blocks: vec![parent],
        group_idx: Some(0),
        kv_cache_spec_kind: Some("full_attention".into()),
        lora_name: Some("adapter".into()),
        cache_salt: Some("tenant".into()),
        ..KvBlocksStored::default()
    };
    f.applied(1, &batch([Data::Stored(event.clone())]));
    event.parent_block_hash = Some(parent_hash);
    event.blocks = vec![block(2, &[3, 4]), block(3, &[5, 6])];
    f.applied(2, &batch([Data::Stored(event)]));
    assert_eq!(f.blocks(), 3);
}

#[test]
fn a_foreign_owners_store_is_passed_over() {
    assert_store_is_skipped(KvBlocksStored {
        ownership: Some("KvCr".into()),
        ..stored(1)
    });
}

#[test]
fn a_remote_store_is_passed_over() {
    assert_store_is_skipped(KvBlocksStored {
        locality: Some(KvCacheLocality::Remote as i32),
        ..stored(1)
    });
}

#[test]
fn a_store_on_an_unindexed_tier_is_passed_over() {
    for (tier, level) in [
        (Some(KvCacheTier::Disk as i32), Some(0)),
        (Some(KvCacheTier::External as i32), None),
        (None, Some(2)),
        (Some(KvCacheTier::Unspecified as i32), Some(3)),
        (Some(99), Some(2)),
    ] {
        let mut event = stored(1);
        event.tier = tier;
        event.blocks[0].cache_level = level;
        assert_store_is_skipped(event);
    }
}

#[test]
fn a_store_uses_the_named_tier_then_the_first_blocks_cache_level() {
    for (tier, level) in [
        (Some(KvCacheTier::Device as i32), Some(2)),
        (Some(KvCacheTier::Host as i32), Some(2)),
        (None, Some(1)),
        (Some(KvCacheTier::Unspecified as i32), Some(1)),
        (Some(99), Some(1)),
    ] {
        let f = Fixture::new();
        let mut event = stored(1);
        event.tier = tier;
        event.blocks[0].cache_level = level;
        event.blocks.push(KvBlock {
            cache_level: Some(2),
            ..block(2, &[3, 4])
        });
        f.applied(1, &batch([Data::Stored(event)]));
        assert_eq!(f.blocks(), 2, "tier {tier:?}, cache level {level:?}");
    }
}

#[test]
fn each_main_attention_kind_is_indexed_with_a_group() {
    for kind in ["full_attention", "mla_attention", "sink_full_attention"] {
        let f = Fixture::new();
        let event = KvBlocksStored {
            group_idx: Some(1),
            kv_cache_spec_kind: Some(kind.into()),
            ..stored(1)
        };
        f.applied(1, &batch([Data::Stored(event)]));
        assert_eq!(f.blocks(), 1, "{kind}");
    }
}

#[test]
fn a_kindless_store_of_a_group_not_shown_as_another_kind_is_the_main_groups() {
    let f = Fixture::new();
    let event = KvBlocksStored {
        group_idx: Some(0),
        ..stored(1)
    };
    f.applied(1, &batch([Data::Stored(event)]));
    assert_eq!(f.blocks(), 1);
}

#[test]
fn a_kindless_store_of_a_group_shown_as_another_kind_is_passed_over() {
    let f = Fixture::new();
    f.applied(
        1,
        &batch([
            Data::Stored(main_store(1, 0)),
            Data::Stored(window_store(&[1], 1, false)),
        ]),
    );
    let event = KvBlocksStored {
        group_idx: Some(1),
        ..stored(2)
    };
    f.applied(2, &batch([Data::Stored(event)]));
    assert_eq!(f.blocks(), 1);
}

#[test]
fn a_window_group_with_tokens_is_the_main_signal_until_a_main_group_shows() {
    let f = Fixture::new();
    f.applied(1, &batch([Data::Stored(window_store(&[1, 2], 1, true))]));
    assert_eq!(f.blocks(), 2);
    f.applied(2, &batch([Data::Removed(group_removal(&[2], 1))]));
    assert_eq!(f.blocks(), 1);
    f.applied(3, &batch([Data::Stored(main_store(7, 0))]));
    assert_eq!(f.blocks(), 1);
    f.applied(
        4,
        &batch([
            Data::Stored(window_store(&[8], 1, true)),
            Data::Removed(group_removal(&[7], 1)),
        ]),
    );
    assert_eq!(f.blocks(), 1);
}

#[test]
fn a_kind_less_group_event_never_reaches_the_main_index() {
    let f = Fixture::new();
    f.applied(
        1,
        &batch([
            Data::Stored(stored(1)),
            Data::Removed(group_removal(&[1], 1)),
            Data::Stored(window_store(&[1], 1, false)),
        ]),
    );
    assert_eq!(f.blocks(), 1, "the main block stays");

    let mut hidden = window_store(&[2], 17, false);
    hidden.kv_cache_spec_kind = Some("mamba".into());
    let second = KvBlocksStored {
        parent_block_hash: Some(1),
        ..stored(2)
    };
    f.applied(2, &batch([Data::Stored(hidden), Data::Stored(second)]));
    assert_eq!(f.blocks(), 2);
    f.applied(3, &batch([Data::Removed(group_removal(&[2], 17))]));
    assert_eq!(f.blocks(), 2, "the main block stays");

    let bare = KvBlocksStored {
        blocks: vec![block(3, &[])],
        ..KvBlocksStored::default()
    };
    f.applied(4, &batch([Data::Stored(bare)]));
    assert_eq!(f.blocks(), 2);
}

#[test]
fn a_window_only_workers_stores_and_removals_are_the_prefix_indexs() {
    let f = Fixture::new();
    let second = KvBlocksStored {
        parent_block_hash: Some(1),
        ..window_store(&[2], 0, true)
    };
    f.applied(
        1,
        &batch([
            Data::Stored(window_store(&[1], 0, true)),
            Data::Stored(second),
        ]),
    );
    assert_eq!(f.blocks(), 2);
    f.applied(2, &batch([Data::Removed(group_removal(&[2], 0))]));
    assert_eq!(f.blocks(), 1);
}

#[test]
fn a_foreign_store_in_a_batch_shows_no_group() {
    let f = Fixture::new();
    let agent_main = KvBlocksStored {
        ownership: Some("kvcr".into()),
        ..main_store(7, 1)
    };
    let remote_window = KvBlocksStored {
        locality: Some(KvCacheLocality::Remote as i32),
        ..window_store(&[8], 2, true)
    };
    f.applied(
        1,
        &batch([
            Data::Stored(agent_main),
            Data::Stored(window_store(&[1], 0, true)),
            Data::Stored(remote_window),
        ]),
    );
    assert_eq!(f.blocks(), 1, "the window store is the prefix index's");

    let f = Fixture::new();
    let remote_window = KvBlocksStored {
        locality: Some(KvCacheLocality::Remote as i32),
        ..window_store(&[9], 2, true)
    };
    f.applied(
        1,
        &batch([Data::Stored(stored(1)), Data::Stored(remote_window)]),
    );
    assert_eq!(f.blocks(), 1);
    f.applied(2, &batch([Data::Removed(group_removal(&[1], 2))]));
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_window_only_workers_snapshot_replay_reads_as_its_stream() {
    let f = Fixture::new();
    f.applied(1, &batch([Data::Stored(window_store(&[1], 0, true))]));
    let second = KvBlocksStored {
        parent_block_hash: Some(1),
        ..window_store(&[2], 0, true)
    };
    f.applied(
        2,
        &batch([
            Data::Cleared(KvCacheCleared::default()),
            Data::Stored(window_store(&[1], 0, true)),
            Data::Stored(second),
        ]),
    );
    assert_eq!(f.blocks(), 2);
    f.applied(
        3,
        &batch([
            Data::Removed(group_removal(&[1], 0)),
            Data::Removed(group_removal(&[2], 0)),
        ]),
    );
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_main_group_shown_later_moves_the_window_group_to_the_view() {
    let f = Fixture::new();
    f.applied(1, &batch([Data::Stored(window_store(&[1], 0, true))]));
    assert_eq!(f.blocks(), 1);

    f.applied(2, &batch([Data::Stored(main_store(1, 1))]));
    assert_eq!(f.blocks(), 1);

    f.applied(3, &batch([Data::Stored(window_store(&[1], 0, false))]));
    f.applied(4, &batch([Data::Stored(main_store(4, 1))]));
    f.applied(
        5,
        &batch([
            Data::Removed(group_removal(&[1], 0)),
            Data::Removed(group_removal(&[4], 0)),
        ]),
    );
    assert_eq!(
        f.blocks(),
        2,
        "the window group's removals leave the index alone"
    );
    f.applied(6, &batch([Data::Removed(group_removal(&[1], 1))]));
    assert_eq!(f.blocks(), 1, "the main group let it go");
}

#[test]
fn a_hybrid_workers_tokenful_window_store_stays_in_the_view() {
    let f = Fixture::new();
    f.applied(
        1,
        &batch([
            Data::Stored(window_store(&[1], 1, true)),
            Data::Stored(main_store(1, 0)),
        ]),
    );
    assert_eq!(f.blocks(), 1);
    f.applied(2, &batch([Data::Removed(group_removal(&[1], 1))]));
    assert_eq!(f.blocks(), 1);
}

#[test]
fn a_nameless_group_store_is_counted_and_a_plain_worker_has_no_view() {
    let f = Fixture::new();
    let nameless = KvBlocksStored {
        kv_cache_spec_kind: Some("sliding_window".into()),
        ..stored(1)
    };
    f.applied(1, &batch([Data::Stored(nameless)]));
    assert_eq!(f.blocks(), 0);
    f.applied(2, &batch([Data::Stored(stored(1))]));
    assert_eq!(f.blocks(), 1);
}

#[test]
fn a_batchs_stores_of_other_groups_are_decoded_last() {
    let f = Fixture::new();
    f.applied(
        1,
        &batch([
            Data::Stored(main_store(1, 0)),
            Data::Stored(window_store(&[1], 1, false)),
        ]),
    );
    let kindless = KvBlocksStored {
        group_idx: Some(1),
        ..stored(2)
    };
    f.applied(
        2,
        &batch([Data::Stored(kindless), Data::Stored(main_store(3, 1))]),
    );
    assert_eq!(f.blocks(), 3);
}

#[test]
fn a_late_batch_that_shows_a_main_group_is_no_restarted_publisher() {
    let f = Fixture::new();
    f.applied(4, &batch([Data::Stored(window_store(&[1], 0, true))]));
    f.applied(5, &batch([Data::Stored(window_store(&[2], 0, true))]));
    let late = batch([Data::Stored(main_store(7, 1))]);
    assert_eq!(
        f.sink.admit(f.row, RANK, facts(4), &late),
        BatchOutcome::Skipped
    );
    assert_eq!(f.blocks(), 2);
    f.applied(6, &batch([Data::Stored(window_store(&[3], 0, true))]));
    assert_eq!(f.blocks(), 3);
}

#[test]
fn a_late_batch_with_an_owned_clear_is_skipped_as_any_late_batch() {
    let f = Fixture::new();
    f.applied(9, &batch([Data::Stored(stored(1))]));
    let second = KvBlocksStored {
        parent_block_hash: Some(1),
        ..stored(2)
    };
    f.applied(10, &batch([Data::Stored(second)]));
    let late = batch([
        Data::Cleared(KvCacheCleared {
            ownership: Some("engine".into()),
        }),
        Data::Stored(main_store(3, 0)),
    ]);
    assert_eq!(
        f.sink.admit(f.row, RANK, facts(9), &late),
        BatchOutcome::Skipped
    );
    assert_eq!(f.blocks(), 2);
}

#[test]
fn an_owned_clear_in_a_late_batch_the_store_takes_wipes_what_stood_ahead_of_it() {
    let f = Fixture::new();
    f.applied(9, &batch([Data::Stored(stored(1))]));
    f.sink.reconnected(f.row);
    let restarted = batch([
        Data::Stored(main_store(5, 0)),
        Data::Cleared(KvCacheCleared {
            ownership: Some("engine".into()),
        }),
        Data::Stored(main_store(6, 0)),
    ]);
    f.applied(3, &restarted);
    assert_eq!(f.blocks(), 1);
    f.applied(4, &batch([Data::Removed(group_removal(&[6], 0))]));
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_repeated_first_batch_with_an_owned_clear_is_skipped() {
    let f = Fixture::new();
    f.applied(0, &batch([Data::Stored(stored(1))]));
    let late = batch([
        Data::Cleared(KvCacheCleared {
            ownership: Some("engine".into()),
        }),
        Data::Stored(main_store(3, 0)),
    ]);
    assert_eq!(
        f.sink.admit(f.row, RANK, facts_of(0, &late), &late),
        BatchOutcome::Skipped
    );
    assert_eq!(f.blocks(), 1);
    f.applied(1, &batch([Data::Removed(removed(&[1]))]));
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_repeated_first_batch_that_shows_a_main_group_is_no_restarted_publisher() {
    let f = Fixture::new();
    f.applied(0, &batch([Data::Stored(window_store(&[1], 0, true))]));
    let late = batch([Data::Stored(main_store(7, 1))]);
    assert_eq!(
        f.sink.admit(f.row, RANK, facts_of(0, &late), &late),
        BatchOutcome::Skipped
    );
    assert_eq!(f.blocks(), 1);
    f.applied(1, &batch([Data::Stored(window_store(&[2], 0, true))]));
    assert_eq!(f.blocks(), 2);
}

#[test]
fn a_first_batch_behind_a_resync_stands_from_its_last_clear() {
    let f = Fixture::new();
    f.applied(4, &batch([Data::Stored(stored(1))]));
    f.sink.resync(f.row, None, ResyncReason::DataLoss);
    assert_eq!(f.blocks(), 0);
    let first = batch([
        Data::Stored(main_store(5, 0)),
        Data::Cleared(KvCacheCleared {
            ownership: Some("engine".into()),
        }),
        Data::Stored(main_store(6, 0)),
    ]);
    f.applied(0, &first);
    assert_eq!(f.blocks(), 1);
    f.applied(1, &batch([Data::Removed(group_removal(&[6], 0))]));
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_first_batch_behind_a_resync_that_shows_a_main_group_stands() {
    let f = Fixture::new();
    f.applied(4, &batch([Data::Stored(window_store(&[1], 0, true))]));
    f.sink.resync(f.row, None, ResyncReason::DataLoss);
    f.applied(0, &batch([Data::Stored(main_store(7, 1))]));
    assert_eq!(f.blocks(), 1);
    f.applied(1, &batch([Data::Stored(window_store(&[2], 0, true))]));
    assert_eq!(f.blocks(), 1);
    f.applied(2, &batch([Data::Removed(group_removal(&[7], 1))]));
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_batch_the_store_does_not_take_shows_nothing() {
    let f = Fixture::new();
    f.applied(1, &batch([Data::Stored(main_store(1, 0))]));
    let late = batch([Data::Stored(window_store(&[1], 0, false))]);
    assert_eq!(
        f.sink.admit(f.row, RANK, facts(1), &late),
        BatchOutcome::Skipped
    );
    f.applied(2, &batch([Data::Removed(group_removal(&[1], 0))]));
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_worker_that_left_takes_what_its_stream_showed_with_it() {
    let f = Fixture::new();
    f.applied(
        1,
        &batch([
            Data::Stored(main_store(1, 0)),
            Data::Stored(window_store(&[1], 1, false)),
        ]),
    );
    f.sink.removed(f.row);
    open_feed(&f.sink, f.row);
    let event = KvBlocksStored {
        group_idx: Some(1),
        ..stored(2)
    };
    f.applied(1, &batch([Data::Stored(event)]));
    assert_eq!(f.blocks(), 1);
}

#[test]
fn a_store_with_a_block_without_tokens_is_passed_over() {
    let mut event = stored(1);
    event.blocks.push(block(2, &[]));
    assert_store_is_skipped(event);
}

#[test]
fn a_store_without_blocks_is_passed_over() {
    let f = Fixture::new();
    let empty = batch([Data::Stored(KvBlocksStored::default())]);
    f.applied(1, &empty);
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_removal_takes_the_blocks_out() {
    let f = Fixture::new();
    let mut event = stored(-1);
    event.blocks.push(block(2, &[3, 4]));
    f.applied(1, &batch([Data::Stored(event)]));
    assert_eq!(f.blocks(), 2);
    let from_host = KvBlocksRemoved {
        tier: Some(KvCacheTier::Host as i32),
        cache_level: Some(2),
        ..removed(&[-1, 2])
    };
    f.applied(2, &batch([Data::Removed(from_host)]));
    assert_eq!(f.blocks(), 2);
    f.applied(3, &batch([Data::Removed(removed(&[-1, 2]))]));
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_block_leaves_the_index_with_its_last_copy() {
    let f = Fixture::new();
    let on_host = KvBlocksStored {
        tier: Some(KvCacheTier::Host as i32),
        ..stored(1)
    };
    f.applied(1, &batch([Data::Stored(stored(1)), Data::Stored(on_host)]));
    assert_eq!(f.blocks(), 1);
    f.applied(2, &batch([Data::Removed(removed(&[1]))]));
    assert_eq!(f.blocks(), 1, "the host still holds a copy");
    let from_host = KvBlocksRemoved {
        tier: Some(KvCacheTier::Host as i32),
        ..removed(&[1])
    };
    f.applied(3, &batch([Data::Removed(from_host)]));
    assert_eq!(f.blocks(), 0);
}

#[test]
fn two_copies_on_a_tier_need_two_removals() {
    let f = Fixture::new();
    f.applied(
        1,
        &batch([Data::Stored(stored(1)), Data::Stored(stored(1))]),
    );
    assert_eq!(f.blocks(), 1);
    f.applied(2, &batch([Data::Removed(removed(&[1]))]));
    assert_eq!(f.blocks(), 1, "the other copy is still cached");
    f.applied(3, &batch([Data::Removed(removed(&[1]))]));
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_rank_the_store_emptied_forgets_the_copies_it_counted() {
    let f = Fixture::new();
    f.applied(
        1,
        &batch([Data::Stored(stored(1)), Data::Stored(stored(1))]),
    );
    f.tables.resync(f.row, Some(RANK), ResyncReason::DataLoss);
    assert_eq!(f.blocks(), 0);
    f.applied(5, &batch([Data::Stored(stored(1))]));
    assert_eq!(f.blocks(), 1);
    f.applied(6, &batch([Data::Removed(removed(&[1]))]));
    assert_eq!(f.blocks(), 0, "one copy stood behind the resync");
}

#[test]
fn a_store_narrower_than_the_block_of_record_is_left_out() {
    let f = Fixture::new();
    f.applied(1, &wide(1, 32));
    assert_eq!(f.blocks(), 1);
    f.applied(2, &wide(77, 4));
    assert_eq!(f.blocks(), 1);
    f.applied(3, &wide(2, 64));
    assert_eq!(f.blocks(), 2);
    f.applied(4, &wide(3, 32));
    assert_eq!(f.blocks(), 2);
}

#[test]
fn a_rank_the_store_emptied_forgets_its_block_of_record() {
    let f = Fixture::new();
    f.applied(1, &wide(1, 32));
    f.tables.resync(f.row, Some(RANK), ResyncReason::DataLoss);
    f.applied(5, &wide(2, 16));
    assert_eq!(f.blocks(), 1, "the narrower block is the row's block now");
}

fn view(f: &Fixture, sequence: u64) -> Arc<WorkerGroups> {
    let mut view = None;
    let outcome = f
        .tables
        .admit_through(f.row, RANK, facts(sequence), &mut |lane| {
            view = Some(lane.groups());
        });
    assert_eq!(outcome, BatchOutcome::Applied);
    view.expect("the body ran")
}

fn hybrid() -> KvEventBatch {
    batch([
        Data::Stored(main_store(1, 0)),
        Data::Stored(window_store(&[1], 1, false)),
    ])
}

#[test]
fn a_group_store_feeds_the_rows_view_in_the_stores_index() {
    let f = Fixture::new();
    f.applied(1, &hybrid());
    assert_eq!(f.blocks(), 1);
    let view = view(&f, 2);
    assert!(view.knows(1), "the window group is the view's");
    assert_eq!(view.named_blocks(), 1, "the main block is named in it");
}

#[test]
fn a_lane_made_again_gives_the_rows_state_the_indexs_new_view() {
    let f = Fixture::new();
    f.applied(1, &hybrid());
    let old = view(&f, 2);
    let facts = f.store.row(f.row).expect("the row").facts;
    let quiet = WorkerFacts {
        signals: Signals::default(),
        ..facts.clone()
    };
    assert_eq!(f.store.upsert(quiet).id(), f.row);
    f.state(f.row);
    assert_eq!(f.store.upsert(facts).id(), f.row);
    f.state(f.row);
    f.applied(1, &hybrid());
    let new = view(&f, 2);
    assert!(!Arc::ptr_eq(&old, &new));
    assert!(new.knows(1), "the new view is the one the row writes");
    assert_eq!(new.named_blocks(), 1);
}

#[test]
fn a_loan_whose_call_unwinds_puts_the_map_back_in_the_lane() {
    let f = Fixture::new();
    f.applied(1, &batch([Data::Stored(stored(1))]));
    let second = batch([Data::Stored(stored(2))]);
    let mut back = None;
    let outcome = f.tables.admit_through(f.row, RANK, facts(2), &mut |lane| {
        let mut state = WorkerIndexState::<Lent>::default();
        let worker = lane.worker();
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut lending = Lending::new(lane);
            let _: ((), usize) = state.holding(&mut lending.map, |state| {
                apply_counted(
                    &second,
                    URL,
                    worker,
                    &Lane(lending.lane),
                    state,
                    "stored",
                    "applied",
                );
                panic!("the call unwinds")
            });
        }));
        assert!(unwound.is_err());
        let map = lane.map();
        let held = [1_i64, 2].map(|hash| map.contains_key(SequenceHash::from(hash)));
        back = Some((map.len(), held));
    });
    assert_eq!(outcome, BatchOutcome::Applied);
    assert_eq!(
        back,
        Some((2, [true, true])),
        "the lane holds its map and both blocks"
    );
}

#[test]
fn a_removal_of_the_main_group_is_taken_under_its_group_number() {
    let f = Fixture::new();
    f.applied(1, &batch([Data::Stored(main_store(1, 0))]));
    f.applied(2, &batch([Data::Removed(group_removal(&[1], 0))]));
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_foreign_remote_or_unindexed_removal_is_passed_over() {
    let f = Fixture::new();
    f.applied(1, &batch([Data::Stored(stored(1))]));
    let options = [
        (Some("KvCr"), None, None, None),
        (None, Some(KvCacheLocality::Remote as i32), None, None),
        (None, None, Some(KvCacheTier::Disk as i32), Some(0)),
        (None, None, None, Some(2)),
    ];
    for (sequence, (owner, locality, tier, cache_level)) in (2..).zip(options) {
        let removal = KvBlocksRemoved {
            ownership: owner.map(str::to_owned),
            locality,
            tier,
            cache_level,
            ..removed(&[1])
        };
        f.applied(sequence, &batch([Data::Removed(removal)]));
        assert_eq!(f.blocks(), 1, "removal at sequence {sequence}");
    }
}

#[test]
fn a_clear_empties_the_rank() {
    let f = Fixture::new();
    f.applied(1, &batch([Data::Stored(stored(1))]));
    assert_eq!(f.blocks(), 1);
    f.applied(2, &batch([Data::Cleared(KvCacheCleared::default())]));
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_foreign_owners_clear_is_passed_over() {
    let f = Fixture::new();
    f.applied(1, &batch([Data::Stored(stored(1))]));
    f.applied(
        2,
        &batch([Data::Cleared(KvCacheCleared {
            ownership: Some("KvCr".into()),
        })]),
    );
    assert_eq!(f.blocks(), 1);
}

#[test]
fn an_event_with_no_data_gives_none() {
    let f = Fixture::new();
    let missing = KvEventBatch {
        events: vec![KvCacheEvent::default()],
        ..KvEventBatch::default()
    };
    f.applied(1, &missing);
    assert_eq!(f.blocks(), 0);
}

#[test]
fn the_order_of_a_batch_of_three_event_kinds_is_kept() {
    let f = Fixture::new();
    f.applied(1, &batch([Data::Stored(stored(1))]));
    let ordered = batch([
        Data::Removed(removed(&[1])),
        Data::Cleared(KvCacheCleared::default()),
        Data::Stored(stored(2)),
    ]);
    f.applied(2, &ordered);
    assert_eq!(f.blocks(), 1);
}

#[test]
fn the_facts_and_the_outcome_cross_as_they_are() {
    let f = Fixture::new();
    f.applied(21, &batch([Data::Stored(stored(1))]));
    let empty = batch([]);
    f.applied(22, &empty);
    assert_eq!(
        f.sink.admit(f.row, RANK, facts(26), &empty),
        BatchOutcome::Gap {
            expected: 23,
            received: 26
        }
    );
    assert_eq!(
        f.sink.admit(f.row, RANK, facts(22), &empty),
        BatchOutcome::Skipped
    );

    let clear = BatchFacts {
        clears: true,
        ..facts(20)
    };
    assert_eq!(
        f.sink.admit(f.row, RANK, clear, &empty),
        BatchOutcome::Applied
    );
    assert_eq!(f.blocks(), 0);
    for (sequence, unknown_before) in [(70, true), (71, false)] {
        let chunk = BatchFacts {
            snapshot: Some(SnapshotChunk { unknown_before }),
            ..facts(sequence)
        };
        assert_eq!(
            f.sink.admit(f.row, RANK, chunk, &empty),
            BatchOutcome::Applied
        );
        assert_eq!(
            f.tables.cursor(f.row, RANK),
            Some(KvCursor {
                applied: sequence,
                degraded: unknown_before,
                replay_pending: false,
                publisher_incarnation: 0,
            })
        );
    }
}

#[test]
fn each_reason_reaches_the_store_under_its_own_name() {
    let f = Fixture::new();
    let store = batch([Data::Stored(stored(1))]);
    for reason in [
        ResyncReason::OutOfRange,
        ResyncReason::DataLoss,
        ResyncReason::SnapshotAbandoned,
        ResyncReason::PublisherRestart,
        ResyncReason::GapCleared,
        ResyncReason::Snapshot,
    ] {
        f.sink.resync(f.row, Some(RANK), reason);
        assert_eq!(f.tables.resyncs(reason), 1, "{reason:?}");

        f.applied(7, &store);
        f.sink.resync(f.row, Some(0), reason);
        assert_eq!(f.blocks(), 1);
        f.sink.resync(f.row, Some(RANK), reason);
        assert_eq!(f.blocks(), 0, "{reason:?}");
        assert_eq!(
            f.tables.cursor(f.row, RANK),
            Some(KvCursor {
                degraded: reason == ResyncReason::SnapshotAbandoned,
                ..KvCursor::default()
            }),
            "{reason:?}"
        );
    }

    f.applied(7, &store);
    f.sink.resync(f.row, None, ResyncReason::OutOfRange);
    assert_eq!(f.blocks(), 0);
}

#[test]
fn an_abandoned_snapshot_degrades_each_rank_its_stream_wrote_and_no_other_engine() {
    use super::ranks::{Ranked, OTHER};

    let f = Ranked::new();
    let (upper, peer) = (f.upper(), f.other(OTHER));
    let admit = |stream, rank, facts, hash| {
        let stores = batch([Data::Stored(stored(hash))]);
        assert_eq!(
            f.sink.admit(stream, rank, facts, &stores),
            BatchOutcome::Applied
        );
    };
    let chunk = |sequence| BatchFacts {
        snapshot: Some(SnapshotChunk {
            unknown_before: false,
        }),
        ..facts(sequence)
    };
    let reads = |row, rank| {
        let degraded = f.tables.cursor(row, rank).map(|cursor| cursor.degraded);
        (f.tables.indexed_blocks(row, rank), degraded)
    };
    admit(peer, 0, facts(1), 3);
    admit(f.lower, 0, chunk(9), 1);
    admit(f.lower, 1, chunk(9), 2);

    f.sink
        .resync(f.lower, None, ResyncReason::SnapshotAbandoned);
    assert_eq!(reads(f.lower, 0), (0, Some(true)));
    assert_eq!(reads(upper, 1), (0, Some(true)));
    assert_eq!(reads(peer, 0), (1, Some(false)));

    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    admit(f.lower, 0, chunk(12), 1);
    admit(f.lower, 1, chunk(12), 2);
    assert_eq!(reads(f.lower, 0), (1, Some(false)));
    assert_eq!(reads(upper, 1), (1, Some(false)));
}

#[test]
fn a_cursor_reads_as_the_stores() {
    let f = Fixture::new();
    assert_eq!(f.sink.cursor(f.row, RANK), None);
    f.tables.admit_through(
        f.row,
        RANK,
        BatchFacts {
            sequence: 41,
            clears: false,
            snapshot: Some(SnapshotChunk {
                unknown_before: true,
            }),
            publisher_incarnation: 0,
        },
        &mut |_| {},
    );
    f.tables.admit_through(
        f.row,
        RANK,
        BatchFacts {
            sequence: 43,
            ..Default::default()
        },
        &mut |_| {},
    );
    let expected = f.tables.cursor(f.row, RANK).expect("the tables' cursor");
    assert!(expected.replay_pending && expected.degraded);
    assert_eq!(f.sink.cursor(f.row, RANK), Some(expected));
    assert_eq!(f.sink.cursor(f.row, 0), None);
}

#[test]
fn a_reconnection_is_reported_to_the_store() {
    let f = Fixture::new();
    f.applied(7, &batch([Data::Stored(stored(1))]));
    f.sink.reconnected(f.row);
    f.applied(6, &batch([]));
    assert_eq!(f.blocks(), 0);
}

#[test]
fn a_worker_reported_gone_loses_its_blocks_and_cursor() {
    let f = Fixture::new();
    f.applied(1, &batch([Data::Stored(stored(1))]));
    assert_eq!(f.blocks(), 1);
    f.sink.removed(f.row);
    assert_eq!(f.blocks(), 0);
    assert_eq!(f.tables.cursor(f.row, RANK), None);
}
