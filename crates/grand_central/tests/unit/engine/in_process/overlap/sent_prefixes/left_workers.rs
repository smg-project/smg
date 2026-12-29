use super::*;

#[test]
fn a_worker_that_leaves_under_its_first_pick_is_given_no_place() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let asked = prompt(1_000, 4);
    let holders_behind = |leave: &dyn Fn()| {
        let decision = decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(&asked, 7, NOW),
            None,
            |_| None,
            || None,
            |_| true,
            |_| {
                leave();
                picked(2, bed.ids[2])
            },
        );
        assert!(decision.pick().is_some());
        bed.holders(&asked, NOW)
    };
    assert!(holders_behind(&|| bed.affinity.forget(bed.ids[2])).is_empty());
    let standing = [bed.ids[0], bed.ids[1], bed.ids[3]];
    assert!(holders_behind(&|| bed.affinity.keep(&standing)).is_empty());
    assert_eq!(holders_behind(&|| ()), [(2, 0, 4)]);
}

#[test]
fn an_answer_made_ahead_of_a_leave_gives_its_worker_no_place() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let asked = prompt(1_000, 4);
    let holders_behind = |leave: &dyn Fn()| {
        let (epochs, made) = (bed.affinity.epochs(), picked(2, bed.ids[2]));
        leave();
        let decision = decide_behind(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(&asked, 7, NOW),
            |_| None,
            || None,
            |_| true,
            || None,
            Instant::now,
            epochs,
            made,
        );
        assert!(decision.pick().is_some());
        bed.holders(&asked, NOW)
    };
    assert_eq!(holders_behind(&|| bed.affinity.forget(bed.ids[2])), []);
    let standing = [bed.ids[0], bed.ids[1], bed.ids[3]];
    assert_eq!(holders_behind(&|| bed.affinity.keep(&standing)), []);
    assert_eq!(holders_behind(&|| ()), [(2, 0, 4)]);
}

#[test]
fn a_record_leaves_behind_its_models_last_worker() {
    let (affinity, _, _) = hosted(false);
    let mut bed = Bed::new(affinity, recorded("cache_aware"), 1);
    let asked = prompt(1_000, 4);
    bed.decide(&request(&asked, 7, NOW), Some(0));
    bed.affinity.records.lock()[MODEL]
        .left_out
        .store(1, Ordering::Relaxed);
    bed.pool = PoolAffinity::default();
    bed.affinity.sweep();
    assert_eq!(bed.holders(&asked, NOW), [(0, 0, 4)]);
    bed.affinity.forget(bed.ids[0]);
    bed.affinity.sweep();
    assert_eq!(bed.affinity.records.lock().len(), 1, "a table reads it");
    bed.pool = PoolAffinity::default();
    bed.affinity.sweep();
    assert!(bed.affinity.records.lock().is_empty());
    assert_eq!(bed.affinity.left_out(), 1);
}

#[test]
fn a_removal_waits_for_no_decider_of_another_model() {
    const READER_MODEL: &str = "model-b";

    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 1);
    let asked = prompt(1_000, 4);
    let facts = request(&asked, 7, NOW);
    bed.decide(&facts, Some(0));
    assert_eq!(bed.holders(&asked, NOW), [(0, 0, 4)]);

    let reader_id = WorkerId(2);
    let reader_workers = [ready_worker(&address(1), READER_MODEL)];
    let reader_pool = PoolAffinity::default();
    decide(
        &bed.affinity,
        &reader_pool,
        &bed.spec,
        &reader_workers,
        &[reader_id],
        &mut RequestFacts {
            model: READER_MODEL,
            ..facts
        },
        None,
        |_| None,
        || None,
        |_| true,
        |_| picked(0, reader_id),
    );

    let record = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(READER_MODEL).expect("the reader's record"))
    };
    let reading = record.predictor.read();
    assert!(!reading.holds(bed.ids[0]), "a worker of the other model");
    // The removal runs on a thread of its own: one that waited for the
    // reader is seen waiting, five seconds at most, and hangs no case.
    let (affinity, gone) = (&bed.affinity, bed.ids[0]);
    let ended = thread::scope(|scope| {
        let removal = scope.spawn(move || affinity.forget(gone));
        for _ in 0..5_000 {
            if removal.is_finished() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        let ended = removal.is_finished();
        assert!(reading.holds(reader_id), "the reader holds its record");
        drop(reading);
        ended
    });
    assert!(ended, "the removal waited for a reader of another model");
    assert!(bed.holders(&asked, NOW).is_empty(), "the placement is gone");
}

#[test]
fn forget_prefixes_purges_only_named_workers_and_stops_in_flight_writes() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let shared = prompt(1_000, 4);
    let ok_only = prompt(2_000, 4);
    let fail_only = prompt(3_000, 4);

    bed.decide(&request(&shared, 7, NOW), Some(0));
    bed.decide(&request(&shared, 7, NOW), Some(1));
    bed.decide(&request(&ok_only, 7, NOW), Some(0));
    bed.decide(&request(&fail_only, 7, NOW), Some(1));

    let seen_before = bed.affinity.epochs();
    bed.affinity.forget_prefixes(&[]);
    assert_eq!(bed.affinity.epochs(), seen_before);
    assert_eq!(bed.holders(&shared, NOW), [(0, 0, 4), (1, 0, 4)]);

    bed.affinity.forget_prefixes(&[bed.ids[0]]);
    assert_eq!(
        bed.affinity.epochs(),
        AffinityEpochs {
            leaves: seen_before.leaves,
            flush: seen_before.flush + 1,
        }
    );
    assert_eq!(bed.holders(&shared, NOW), [(1, 0, 4)]);
    assert!(bed.holders(&ok_only, NOW).is_empty());
    assert_eq!(bed.holders(&fail_only, NOW), [(1, 0, 4)]);

    let stale = prompt(4_000, 4);
    let kept_behind = prompt(5_000, 4);
    let seen = bed.affinity.epochs();
    bed.affinity.forget_prefixes(&[bed.ids[2]]);
    let dropped = decide_behind(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut request(&stale, 7, NOW),
        |_| None,
        || None,
        |_| true,
        || None,
        Instant::now,
        seen,
        picked(2, bed.ids[2]),
    );
    assert!(dropped.pick().is_some());
    assert!(bed.holders(&stale, NOW).is_empty());

    let kept = decide_behind(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut request(&kept_behind, 7, NOW),
        |_| None,
        || None,
        |_| true,
        || None,
        Instant::now,
        seen,
        picked(3, bed.ids[3]),
    );
    assert!(kept.pick().is_some());
    assert_eq!(bed.holders(&kept_behind, NOW), [(3, 0, 4)]);

    bed.decide(&request(&ok_only, 7, NOW), Some(0));
    assert_eq!(bed.holders(&ok_only, NOW), [(0, 0, 4)]);
}

#[test]
fn partial_flush_preserves_queued_writes_of_unflushed_workers() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let flushed_queued = prompt(1_000, 4);
    let kept_queued = prompt(2_000, 4);
    let flushed_held = prompt(3_000, 4);
    let kept_after_held = prompt(4_000, 4);
    let trigger = prompt(5_000, 4);

    assert!(bed.holders(&flushed_queued, NOW).is_empty());
    let elsewhere = |asked: &PromptHashes| {
        thread::scope(|scope| {
            scope
                .spawn(|| bed.holders(asked, NOW))
                .join()
                .expect("a reader")
        })
    };

    thread::scope(|scope| {
        scope
            .spawn(|| {
                let (seen_flushed, seen_kept) = bed.affinity.while_held(|| {
                    bed.decide(&request(&flushed_queued, 7, NOW), Some(0));
                    bed.decide(&request(&kept_queued, 7, NOW), Some(1));
                    bed.affinity.forget_prefixes(&[bed.ids[0]]);
                    (
                        bed.holders(&flushed_queued, NOW),
                        bed.holders(&kept_queued, NOW),
                    )
                });
                assert!(
                    seen_flushed.is_empty(),
                    "flushed worker's queued write must leave Waiting::standing"
                );
                assert_eq!(
                    seen_kept,
                    [(1, 0, 4)],
                    "unflushed worker's queued write must stay visible in Waiting::standing"
                );
                bed.decide(&request(&trigger, 7, NOW), Some(3));
            })
            .join()
            .expect("worker thread");
    });
    assert!(
        elsewhere(&flushed_queued).is_empty(),
        "flushed worker's queued write must not commit"
    );
    assert_eq!(
        elsewhere(&kept_queued),
        [(1, 0, 4)],
        "unflushed worker's queued write must commit after retry"
    );

    bed.decide(&request(&flushed_held, 7, NOW), Some(0));
    assert_eq!(elsewhere(&flushed_held), [(0, 0, 4)]);
    thread::scope(|scope| {
        scope
            .spawn(|| {
                bed.affinity.while_held(|| {
                    bed.decide(&request(&kept_after_held, 7, NOW), Some(1));
                });
                bed.affinity.forget_prefixes(&[bed.ids[0]]);
                assert!(
                    bed.holders(&flushed_held, NOW).is_empty(),
                    "flushed worker must be purged from predictor"
                );
                assert_eq!(
                    bed.holders(&kept_after_held, NOW),
                    [(1, 0, 4)],
                    "unflushed worker's queued write must survive write-path flush"
                );
                bed.decide(&request(&trigger, 7, NOW), Some(3));
            })
            .join()
            .expect("worker thread");
    });
    assert!(elsewhere(&flushed_held).is_empty());
    assert_eq!(elsewhere(&kept_after_held), [(1, 0, 4)]);
    assert_eq!(bed.affinity.left_out(), 0);
}

#[test]
fn model_scoped_flush_preserves_queued_writes_of_other_models_on_same_worker() {
    const OTHER_MODEL: &str = "model-b";

    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let other_workers = [
        ready_worker(&address(0), OTHER_MODEL),
        ready_worker(&address(1), OTHER_MODEL),
    ];
    let other_ids = [bed.ids[0], bed.ids[1]];
    let other_pool = PoolAffinity::default();

    let decide_other = |asked: &PromptHashes, target: u32| {
        let mut facts = request(asked, 7, NOW);
        facts.model = OTHER_MODEL;
        decide(
            &bed.affinity,
            &other_pool,
            &bed.spec,
            &other_workers,
            &other_ids,
            &mut facts,
            None,
            |_| None,
            || None,
            |_| true,
            |_| picked(target, other_ids[target as usize]),
        );
    };
    let holders_other = |asked: &PromptHashes| {
        let mut facts = request(asked, 7, NOW);
        facts.model = OTHER_MODEL;
        let mut found = Vec::new();
        decide(
            &bed.affinity,
            &other_pool,
            &bed.spec,
            &other_workers,
            &other_ids,
            &mut facts,
            None,
            |_| None,
            || None,
            |_| true,
            |facts| {
                if let Some(named) = facts.named {
                    found = Named::of(named).holders;
                }
                shed()
            },
        );
        found
    };
    let elsewhere_other = |asked: &PromptHashes| {
        thread::scope(|scope| {
            scope
                .spawn(|| holders_other(asked))
                .join()
                .expect("a reader")
        })
    };
    let elsewhere_m1 = |asked: &PromptHashes| {
        thread::scope(|scope| {
            scope
                .spawn(|| bed.holders(asked, NOW))
                .join()
                .expect("a reader")
        })
    };

    let m1_queued = prompt(1_000, 4);
    let m2_queued = prompt(2_000, 4);
    let m1_trigger = prompt(3_000, 4);
    let m2_trigger = prompt(4_000, 4);
    assert!(bed.holders(&m1_queued, NOW).is_empty());
    assert!(holders_other(&m2_queued).is_empty());

    thread::scope(|scope| {
        scope
            .spawn(|| {
                let (seen_m1, seen_m2) = bed.affinity.while_held(|| {
                    bed.decide(&request(&m1_queued, 7, NOW), Some(0));
                    decide_other(&m2_queued, 0);
                    bed.affinity
                        .forget_prefixes_for_model(Some(MODEL), &[bed.ids[0]]);
                    (bed.holders(&m1_queued, NOW), holders_other(&m2_queued))
                });
                assert!(
                    seen_m1.is_empty(),
                    "flushed model's queued write on shared worker must leave Waiting::standing"
                );
                assert_eq!(
                    seen_m2,
                    [(0, 0, 4)],
                    "other model's queued write on same worker must stay visible in Waiting::standing"
                );
                bed.decide(&request(&m1_trigger, 7, NOW), Some(1));
                decide_other(&m2_trigger, 1);
            })
            .join()
            .expect("worker thread");
    });
    assert!(
        elsewhere_m1(&m1_queued).is_empty(),
        "flushed model's queued write must not commit"
    );
    assert_eq!(
        elsewhere_other(&m2_queued),
        [(0, 0, 4)],
        "other model's queued write on same worker must commit after retry"
    );

    let m1_behind = prompt(5_000, 4);
    let m2_behind = prompt(6_000, 4);
    let seen = bed.affinity.epochs();
    bed.affinity
        .forget_prefixes_for_model(Some(MODEL), &[bed.ids[0]]);
    let dropped = decide_behind(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut request(&m1_behind, 7, NOW),
        |_| None,
        || None,
        |_| true,
        || None,
        Instant::now,
        seen,
        picked(0, bed.ids[0]),
    );
    assert!(dropped.pick().is_some());
    assert!(
        bed.holders(&m1_behind, NOW).is_empty(),
        "flushed model's in-flight decision must not record"
    );
    let mut m2_facts = request(&m2_behind, 7, NOW);
    m2_facts.model = OTHER_MODEL;
    let kept = decide_behind(
        &bed.affinity,
        &other_pool,
        &bed.spec,
        &other_workers,
        &other_ids,
        &mut m2_facts,
        |_| None,
        || None,
        |_| true,
        || None,
        Instant::now,
        seen,
        picked(0, other_ids[0]),
    );
    assert!(kept.pick().is_some());
    assert_eq!(
        holders_other(&m2_behind),
        [(0, 0, 4)],
        "other model's in-flight decision on same worker must still record"
    );
}

#[test]
fn decide_behind_does_not_spill_flushed_first_target_onto_fallback() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let two_targets = || {
        let mut targets = Targets::new();
        for pos in [2u32, 3] {
            targets.push(Target {
                position: pos,
                id: bed.ids[pos as usize],
                ..Target::default()
            });
        }
        Decision::Pick(Pick {
            targets,
            trace: Trace::default(),
            session_verdict: SessionVerdict::None,
        })
    };

    let stale = prompt(6_000, 4);
    let seen = bed.affinity.epochs();
    bed.affinity.forget_prefixes(&[bed.ids[2]]);
    let asked = RefCell::new(Vec::new());
    let decision = decide_behind(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut request(&stale, 7, NOW),
        |_| None,
        || None,
        |target| {
            asked.borrow_mut().push(target.position);
            true
        },
        || None,
        Instant::now,
        seen,
        two_targets(),
    );
    assert!(decision.pick().is_some());
    assert!(
        bed.holders(&stale, NOW).is_empty(),
        "flushed first target must not store prompt on fallback target"
    );
    assert_eq!(
        *asked.borrow(),
        [2],
        "sends_to must ask the first target and stop once flush refuses it"
    );

    let fallback = prompt(7_000, 4);
    let seen = bed.affinity.epochs();
    bed.affinity.forget_prefixes(&[bed.ids[2]]);
    let asked = RefCell::new(Vec::new());
    let decision = decide_behind(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut request(&fallback, 7, NOW),
        |_| None,
        || None,
        |target| {
            asked.borrow_mut().push(target.position);
            target.position == 3
        },
        || None,
        Instant::now,
        seen,
        two_targets(),
    );
    assert!(decision.pick().is_some());
    assert_eq!(
        bed.holders(&fallback, NOW),
        [(3, 0, 4)],
        "unflushed fallback target must record when maker refuses first target"
    );
    assert_eq!(*asked.borrow(), [2, 3]);

    let left_prompt = prompt(8_000, 4);
    let seen = bed.affinity.epochs();
    bed.affinity.forget(bed.ids[2]);
    let asked = RefCell::new(Vec::new());
    let decision = decide_behind(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut request(&left_prompt, 7, NOW),
        |_| None,
        || None,
        |target| {
            asked.borrow_mut().push(target.position);
            true
        },
        || None,
        Instant::now,
        seen,
        two_targets(),
    );
    assert!(decision.pick().is_some());
    assert!(bed.holders(&left_prompt, NOW).is_empty());
    assert!(asked.borrow().is_empty());
}

#[test]
fn membership_change_reclaims_obsolete_flush_epochs_and_does_not_revive_flushed_writes() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let asked = prompt(9_000, 4);
    assert!(bed.holders(&asked, NOW).is_empty());
    let record = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(MODEL).expect("the model's record"))
    };
    let stale_left = record.left.load(Ordering::Acquire);
    let mut waiting = Waiting::new();
    let mut keys = vec![11, 22, 33, 44];
    let read = RecordRead {
        tick: 0,
        blocks: 0,
        depth: 0,
        cut: false,
        whole: false,
        fresh: false,
        epochs: record.epochs(),
        committed: 0,
        reader: Reader::ALONE,
    };
    waiting.keep(&record, &mut keys, 0, bed.ids[0], read, (None, Vec::new()));

    bed.affinity
        .forget_prefixes(&[bed.ids[0], WorkerId(99_999)]);
    assert!(waiting.standing(&record, stale_left).next().is_none());

    bed.affinity.forget(bed.ids[0]);
    assert!(
        waiting.standing(&record, stale_left).next().is_none(),
        "membership leave after flush must not revive flushed queued write"
    );
    assert!(
        bed.affinity.flushes.by_worker.load().is_none(),
        "membership change must reclaim obsolete flush entries including removed workers"
    );

    bed.affinity.forget_prefixes(&[WorkerId(88_888)]);
    assert!(bed.affinity.flushes.by_worker.load().is_some());
    bed.affinity.keep(&bed.ids);
    assert!(bed.affinity.flushes.by_worker.load().is_none());
}

#[test]
fn rekeying_invalidates_replaced_record_before_membership_clears_flush_epochs() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let asked = prompt(1_000, 4);
    let trigger = prompt(2_000, 4);
    assert!(bed.holders(&asked, NOW).is_empty());
    let old = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(MODEL).expect("the model's record"))
    };

    thread::scope(|scope| {
        scope
            .spawn(|| {
                bed.affinity.while_held(|| {
                    bed.decide(&request(&asked, 7, NOW), Some(0));
                });
                bed.affinity.forget_prefixes(&[bed.ids[0]]);
                let moved = [2 * BLOCK, 4 * BLOCK];
                let new_record = bed
                    .affinity
                    .record_of(MODEL, 8, 1, false, 2, Some(&moved[..]))
                    .expect("replacement record");
                let old_left = old.left.load(Ordering::Acquire);
                let new_left = new_record.left.load(Ordering::Acquire);
                assert!(
                    old_left < new_left,
                    "retired record epoch ({old_left}) must stay strictly below replacement ({new_left})"
                );
                assert!(
                    !new_record.stands(
                        bed.ids[0],
                        RecordEpochs {
                            left: old_left,
                            flush: new_record.flushed_at.load(Ordering::Acquire),
                        },
                    ),
                    "epoch sampled from retired record must not pass replacement stands check"
                );
                bed.affinity.forget(bed.ids[1]);

                assert!(
                    bed.holders(&asked, NOW).is_empty(),
                    "clearing flush epochs must not revive flushed queued write on replaced record"
                );
                with_buffers(|buffers| {
                    buffers.waiting.write_on(tick_of(NOW));
                    assert!(buffers.waiting.writes.is_empty());
                });
                bed.decide(&request(&trigger, 7, NOW), Some(3));
            })
            .join()
            .expect("worker thread");
    });
    assert!(
        !old.predictor.read().holds(bed.ids[0]),
        "flushed queued write must not commit into replaced record"
    );
}

#[test]
fn stale_flushed_writes_are_reclaimed_before_evicting_unflushed_writes() {
    let elsewhere = |bed: &Bed, asked: &PromptHashes| {
        thread::scope(|scope| {
            scope
                .spawn(|| bed.holders(asked, NOW))
                .join()
                .expect("a reader")
        })
    };

    // Unrelated stale flushed slot is evicted before live unflushed slot 0 in Waiting::keep.
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let b_prompts: Vec<PromptHashes> = (1..=8_u32).map(|n| prompt(n * 10_000, 4)).collect();
    let a_stale = prompt(90_000, 4);
    let trigger = prompt(99_000, 4);
    assert!(bed.holders(&b_prompts[0], NOW).is_empty());
    thread::scope(|scope| {
        scope
            .spawn(|| {
                bed.affinity.while_held(|| {
                    for p in &b_prompts[..7] {
                        bed.decide(&request(p, 7, NOW), Some(1));
                    }
                    bed.decide(&request(&a_stale, 7, NOW), Some(0));
                    bed.affinity.forget_prefixes(&[bed.ids[0]]);
                    bed.decide(&request(&b_prompts[7], 7, NOW), Some(1));
                });
                bed.decide(&request(&trigger, 7, NOW), Some(3));
            })
            .join()
            .expect("worker thread");
    });
    assert!(elsewhere(&bed, &a_stale).is_empty());
    for (idx, p) in b_prompts.iter().enumerate() {
        assert_eq!(
            elsewhere(&bed, p),
            [(1, 0, 4)],
            "live unflushed write {idx} must survive stale-first eviction"
        );
    }
    assert_eq!(bed.affinity.left_out(), 0);

    // Stale leading prefix is reclaimed alongside live leading prefix in Waiting::take_leading.
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let a_p3 = prompt(100_000, 3);
    let a_p2 = prompt(100_000, 2);
    let a_p4 = prompt(100_000, 4);
    assert!(bed.holders(&b_prompts[0], NOW).is_empty());
    thread::scope(|scope| {
        scope
            .spawn(|| {
                bed.affinity.while_held(|| {
                    for p in &b_prompts[..6] {
                        bed.decide(&request(p, 7, NOW), Some(1));
                    }
                    bed.decide(&request(&a_p3, 7, NOW), Some(0));
                    bed.affinity.forget_prefixes(&[bed.ids[0]]);
                    bed.decide(&request(&a_p2, 7, NOW), Some(0));
                    bed.decide(&request(&a_p4, 7, NOW), Some(0));
                    bed.decide(&request(&b_prompts[6], 7, NOW), Some(1));
                });
                bed.decide(&request(&trigger, 7, NOW), Some(3));
            })
            .join()
            .expect("worker thread");
    });
    for (idx, p) in b_prompts[..7].iter().enumerate() {
        assert_eq!(
            elsewhere(&bed, p),
            [(1, 0, 4)],
            "live unflushed write {idx} must survive stale leading reclaim"
        );
    }
    assert_eq!(elsewhere(&bed, &a_p4), [(0, 0, 4)]);
    assert_eq!(bed.affinity.left_out(), 0);
}

#[test]
fn rekeyed_cached_table_does_not_route_to_flushed_worker() {
    let asked = prompt(11_000, 4);
    let moved = [2 * BLOCK, 4 * BLOCK];

    // Cached table referencing a retired record rebuilds instead of serving a flushed worker.
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    bed.decide(&request(&asked, 7, NOW), Some(0));
    assert_eq!(bed.holders(&asked, NOW), [(0, 0, 4)]);
    let newer = bed
        .affinity
        .record_of(MODEL, 8, 1, false, 2, Some(&moved[..]))
        .expect("rekeyed record");
    bed.affinity.forget_prefixes(&[bed.ids[0]]);
    assert!(
        bed.holders(&asked, NOW).is_empty(),
        "cached table referencing a retired record must not serve flushed worker"
    );
    bed.decide(&request(&asked, 7, NOW), Some(1));
    assert!(bed.holders(&asked, NOW).is_empty());
    assert!(!newer.retired());

    // Concurrent readers falling back to the standing table while rebuilding also bypass it.
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    bed.decide(&request(&asked, 7, NOW), Some(0));
    let old = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(MODEL).expect("the model's record"))
    };
    bed.affinity
        .record_of(MODEL, 8, 1, false, 2, Some(&moved[..]))
        .expect("replacement record");
    bed.affinity.forget_prefixes(&[bed.ids[0]]);
    bed.pool.reading.store(true, Ordering::Release);
    assert!(
        bed.holders(&asked, NOW).is_empty(),
        "standing table must bypass a retired record during concurrent rebuild"
    );
    bed.decide(&request(&asked, 7, NOW), Some(2));
    assert!(
        !old.predictor.read().holds(bed.ids[2]),
        "retired record must reject new writes during concurrent rebuild"
    );
    bed.pool.reading.store(false, Ordering::Release);

    // Pair column path also drops flushed holders on a retired record.
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, paired(), 4);
    let facts = request(&asked, 7, NOW);
    let (column, read) = bed.column(&facts, Phase::Prefill);
    let read = read.expect("the record speaks for a prefill");
    record_by_column(&bed.pool, Phase::Prefill, &facts, read, &column, bed.ids[0]);
    assert_eq!(
        held(&bed.column(&facts, Phase::Prefill).0),
        [(0, 4), (0, 0), (0, 0), (0, 0)]
    );
    bed.affinity
        .record_of(MODEL, 8, 1, false, 2, Some(&moved[..]))
        .expect("replacement record");
    bed.affinity.forget_prefixes(&[bed.ids[0]]);
    let (after_flush, after_read) = bed.column(&facts, Phase::Prefill);
    assert_eq!(
        held(&after_flush),
        [(0, 0); 4],
        "cached pair table referencing a retired record must not serve flushed worker"
    );
    assert!(
        after_read.is_none(),
        "rebuilt pair table must not bind a superseded record"
    );
}

#[test]
fn delayed_old_generation_lookup_preserves_newer_generation_holder() {
    use crate::document::spec::{IndexKind, IndexSpec};

    let hashed_gen = |generation: u64, boundaries: &[u32], pair: bool| {
        let mut doc = if pair {
            PolicySpec::pair_presets("cache_aware", "cache_aware").expect("pair presets")
        } else {
            PolicySpec::preset("cache_aware").expect("preset")
        };
        doc.generation = generation;
        doc.view.boundaries = boundaries.to_vec();
        doc.index.insert(
            "*".into(),
            IndexSpec {
                kind: IndexKind::Hash,
                ..IndexSpec::default()
            },
        );
        AppliedSpec::validate(&doc).expect("valid hash spec")
    };

    let asked = prompt(15_000, 4);
    let b1 = [BLOCK, 3 * BLOCK];
    let b2 = [2 * BLOCK, 4 * BLOCK];
    let (affinity, _, _) = hosted(false);
    let (workers, ids) = pool(4);
    let run = |pool: &PoolAffinity, spec: &AppliedSpec, now: u64, target: Option<u32>| {
        let mut named = None;
        let decision = decide(
            &affinity,
            pool,
            spec,
            &workers,
            &ids,
            &mut request(&asked, 7, now),
            None,
            |_| None,
            || None,
            |_| true,
            |facts| {
                named = facts.named.map(Named::of);
                match target {
                    Some(pos) => picked(pos, ids[pos as usize]),
                    None => shed(),
                }
            },
        );
        assert_eq!(decision.pick().is_some(), target.is_some());
        named.expect("rows named").holders
    };

    let (spec1, spec2) = (hashed_gen(1, &b1, false), hashed_gen(2, &b2, false));
    let (old_pool, new_pool, cold_old_pool) = (
        PoolAffinity::default(),
        PoolAffinity::default(),
        PoolAffinity::default(),
    );
    assert!(run(&old_pool, &spec1, NOW, Some(0)).is_empty());
    assert_eq!(run(&old_pool, &spec1, NOW, None), [(0, 0, 3)]);
    assert!(run(&new_pool, &spec2, NOW, Some(1)).is_empty());
    assert_eq!(run(&new_pool, &spec2, NOW, None), [(1, 0, 4)]);

    assert!(
        run(&old_pool, &spec1, NOW, None).is_empty(),
        "superseded fresh table must bypass prediction"
    );
    assert_eq!(
        run(&new_pool, &spec2, NOW, None),
        [(1, 0, 4)],
        "delayed old-generation lookup must not discard newer generation holder"
    );
    assert!(run(&old_pool, &spec1, NOW, Some(2)).is_empty());
    assert!(run(&old_pool, &spec1, NOW + 2 * SECOND, None).is_empty());
    assert!(run(&cold_old_pool, &spec1, NOW, None).is_empty());
    assert_eq!(
        run(&new_pool, &spec2, NOW, None),
        [(1, 0, 4)],
        "expired or cold old-generation requests must not discard newer generation holder"
    );

    let (pair_affinity, _, _) = hosted(false);
    let (pair_old, pair_new) = (hashed_gen(1, &b1, true), hashed_gen(2, &b2, true));
    let (pair_old_pool, pair_new_pool) = (PoolAffinity::default(), PoolAffinity::default());
    let fill = |pool: &PoolAffinity, spec: &AppliedSpec| {
        let mut filled = Column::default();
        let facts = request(&asked, 7, NOW);
        let read = column(
            &pair_affinity,
            pool,
            spec,
            &workers,
            &ids,
            Phase::Prefill,
            &facts,
            &mut filled,
        );
        (filled.entries, read)
    };
    let (col, read) = fill(&pair_old_pool, &pair_old);
    record_by_column(
        &pair_old_pool,
        Phase::Prefill,
        &request(&asked, 7, NOW),
        read.expect("gen 1 pair record"),
        &col,
        ids[0],
    );
    let (col, read) = fill(&pair_new_pool, &pair_new);
    record_by_column(
        &pair_new_pool,
        Phase::Prefill,
        &request(&asked, 7, NOW),
        read.expect("gen 2 pair record"),
        &col,
        ids[1],
    );
    assert_eq!(
        held(&fill(&pair_new_pool, &pair_new).0),
        [(0, 0), (0, 4), (0, 0), (0, 0)]
    );
    let (stale_col, stale_read) = fill(&pair_old_pool, &pair_old);
    assert_eq!(held(&stale_col), [(0, 0); 4]);
    assert!(stale_read.is_none());
    assert_eq!(
        held(&fill(&pair_new_pool, &pair_new).0),
        [(0, 0), (0, 4), (0, 0), (0, 0)],
        "delayed old-generation pair lookup must not discard newer generation holder"
    );

    let (rb_affinity, _, _) = hosted(false);
    let (rb_g1, rb_g2, rb_g3) = (
        hashed_gen(1, &b1, false),
        hashed_gen(2, &b2, false),
        hashed_gen(3, &b1, false),
    );
    let (rb_p1, rb_p2, rb_p3) = (
        PoolAffinity::default(),
        PoolAffinity::default(),
        PoolAffinity::default(),
    );
    let run_rb = |pool: &PoolAffinity, spec: &AppliedSpec, target: Option<u32>| {
        let mut named = None;
        decide(
            &rb_affinity,
            pool,
            spec,
            &workers,
            &ids,
            &mut request(&asked, 7, NOW),
            None,
            |_| None,
            || None,
            |_| true,
            |facts| {
                named = facts.named.map(Named::of);
                match target {
                    Some(pos) => picked(pos, ids[pos as usize]),
                    None => shed(),
                }
            },
        );
        named.expect("rows named").holders
    };
    assert!(run_rb(&rb_p1, &rb_g1, Some(0)).is_empty());
    assert_eq!(run_rb(&rb_p3, &rb_g3, None), [(0, 0, 3)]);
    assert!(run_rb(&rb_p2, &rb_g2, None).is_empty());
    assert_eq!(
        run_rb(&rb_p3, &rb_g3, None),
        [(0, 0, 3)],
        "delayed intermediate generation must not replace record kept by newer generation"
    );
}

#[test]
fn snapshot_at_survives_other_model_flushes_past_record_epoch() {
    const OTHER_MODEL: &str = "model-b";

    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let other_workers = [
        ready_worker(&address(0), OTHER_MODEL),
        ready_worker(&address(1), OTHER_MODEL),
    ];
    let other_ids = [bed.ids[0], bed.ids[1]];
    let other_pool = PoolAffinity::default();
    let asked = prompt(1_000, 4);
    assert!(bed.holders(&asked, NOW).is_empty());
    let mut other_facts = request(&asked, 7, NOW);
    other_facts.model = OTHER_MODEL;
    decide(
        &bed.affinity,
        &other_pool,
        &bed.spec,
        &other_workers,
        &other_ids,
        &mut other_facts,
        None,
        |_| None,
        || None,
        |_| true,
        |_| shed(),
    );
    let record_b = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(OTHER_MODEL).expect("other model's record"))
    };
    let epochs = record_b.epochs();
    let left = epochs.left;
    let mut waiting = Waiting::new();
    let read = RecordRead {
        tick: 0,
        blocks: 0,
        depth: 0,
        cut: false,
        whole: false,
        fresh: false,
        epochs,
        committed: 0,
        reader: Reader::ALONE,
    };
    let mut k0 = vec![11, 22, 33, 44];
    let mut k1 = vec![55, 66, 77, 88];
    waiting.keep(&record_b, &mut k0, 0, bed.ids[0], read, (None, Vec::new()));
    waiting.keep(&record_b, &mut k1, 0, bed.ids[1], read, (None, Vec::new()));

    bed.affinity
        .forget_prefixes_for_model(Some(OTHER_MODEL), &[bed.ids[1]]);
    bed.affinity
        .forget_prefixes_for_model(Some(MODEL), &[bed.ids[0]]);
    bed.affinity
        .forget_prefixes_for_model(Some(MODEL), &[bed.ids[1]]);

    assert!(record_b.stands(bed.ids[0], epochs));
    assert!(!record_b.stands(bed.ids[1], epochs));
    let standing: Vec<WorkerId> = waiting
        .standing(&record_b, left)
        .map(|(_, w)| w.target)
        .collect();
    assert_eq!(standing, [bed.ids[0]]);
}
