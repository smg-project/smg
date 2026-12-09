//! A partition stays in the table when its last worker leaves, for the
//! model's next one, and leaves it for the cap on such partitions or as an
//! entry that never listed a worker. Its cases cover what the feed, a
//! later entry and a decider that held it find there.

use super::*;

#[test]
fn a_model_whose_last_worker_left_keeps_its_partition_for_its_next_one() {
    let (scorer, pool) = three_classes();
    let held = of(&scorer, "m");
    // A snapshot that names one of the three keeps the partition.
    scorer.on_membership(&Membership::Snapshot(&[pool[2].id]));
    assert_eq!(loads(&scorer), (vec![3_000], 6_000));
    assert!(!held.lock().has_left());
    // The last worker leaves: the partition stays with its window and
    // its cadence, and no worker's index names it.
    scorer.on_membership(&Membership::Removed(pool[2].id));
    assert!(Arc::ptr_eq(&of(&scorer, "m"), &held));
    assert!(scorer.listed.load().is_empty());
    assert!(!held.lock().has_left());
    assert_eq!(loads(&scorer), (vec![], 6_000));
    // The three are fenced: a view that still shows them lists none,
    // and the kept partition stays as it is.
    assert_eq!(led(&scorer, &pool, 3_000, 16 * SECOND), None);
    assert!(Arc::ptr_eq(&of(&scorer, "m"), &held));
    // The feed names them again, and the model's next decision lists
    // them there. The cut that fell due meanwhile is made from the sizes
    // the window kept, over the three.
    for worker in &pool {
        scorer.on_membership(&Membership::Added(worker.id));
    }
    assert_eq!(led(&scorer, &pool, 3_000, 17 * SECOND), Some(2));
    assert!(Arc::ptr_eq(&of(&scorer, "m"), &held));
    assert_eq!(
        ranges(&scorer),
        [(0, 0, 100), (1, 101, 400), (2, 401, u32::MAX)]
    );
    assert_eq!(loads(&scorer), (vec![0, 0, 0], 6_000));
}

/// The table keeps the partitions of [`EMPTIED_CAP`] models that list
/// nobody. One more leaves the one emptied first out: it is marked for a
/// decider that holds it, and its model starts anew. A partition that
/// lists a worker again is one of them no longer: a model that loses and
/// regains its worker, however often, takes no other model's place.
#[test]
fn the_table_keeps_the_partitions_of_so_many_models_that_list_nobody() {
    let scorer = scorer(NEVER, 1.5, 5);
    let worker = |model: usize| Candidate {
        id: WorkerId(1_000 + model as u64),
        ..pool(1)[0]
    };
    let name = |model: usize| format!("m{model}");
    let empty = |model: usize| {
        let row = [worker(model)];
        assert_eq!(
            led_by(&scorer, &prefill(&name(model), 0, SECOND), &row, &[0]),
            Some(0)
        );
        scorer.on_membership(&Membership::Removed(row[0].id));
    };
    for model in 0..EMPTIED_CAP {
        empty(model);
    }
    let first = of(&scorer, "m0");
    assert_eq!(scorer.partitions.load().len(), EMPTIED_CAP);
    assert!(!first.lock().has_left());
    // One more: the one emptied first leaves.
    empty(EMPTIED_CAP);
    assert_eq!(scorer.partitions.load().len(), EMPTIED_CAP);
    assert!(scorer.partitions.load().get("m0").is_none());
    assert!(
        first.lock().has_left(),
        "a decision that holds it takes the next"
    );
    // The next in turn lists a worker again, and is one of them no more.
    let second = of(&scorer, "m1");
    let third = of(&scorer, "m2");
    let row = [worker(1)];
    let lists_again = || {
        scorer.on_membership(&Membership::Added(row[0].id));
        assert_eq!(
            led_by(&scorer, &prefill("m1", 0, SECOND), &row, &[0]),
            Some(0)
        );
    };
    lists_again();
    // It loses and regains its worker more often than the cap counts, and
    // takes no other model's place among them.
    for _ in 0..2 * EMPTIED_CAP {
        scorer.on_membership(&Membership::Removed(row[0].id));
        lists_again();
    }
    assert!(Arc::ptr_eq(&of(&scorer, "m1"), &second));
    assert!(Arc::ptr_eq(&of(&scorer, "m2"), &third));
    assert!(!third.lock().has_left());
    // So the next emptying takes nothing out, and the one behind it takes
    // the one emptied first of those left.
    empty(EMPTIED_CAP + 1);
    assert_eq!(scorer.partitions.load().len(), EMPTIED_CAP + 1);
    assert!(!third.lock().has_left());
    empty(EMPTIED_CAP + 2);
    assert_eq!(scorer.partitions.load().len(), EMPTIED_CAP + 1);
    assert!(scorer.partitions.load().get("m2").is_none());
    assert!(third.lock().has_left());
    assert!(!second.lock().has_left());
}

/// A partition that listed a worker again and was emptied once more bears
/// a later stamp: the step that retires it by the stamp of its first
/// emptying leaves it in the table.
#[test]
fn a_partition_emptied_once_more_is_not_retired_by_its_first_stamp() {
    let mut pool = Pool::new();
    // The table hands each emptying the stamp one past its last.
    let (first, second) = (1, 2);
    assert_eq!(pool.drop_emptying_stamp(), None, "it bears none yet");
    pool.stamp_emptying(first);
    assert_eq!(
        pool.drop_emptying_stamp(),
        Some(first),
        "it lists a worker again"
    );
    pool.stamp_emptying(second);
    assert!(!pool.leave_if_stamped(first));
    assert!(!pool.has_left());
    assert!(pool.leave_if_stamped(second));
    assert!(pool.has_left());
}

/// The table stamps each emptying of a partition anew. A partition that
/// listed its worker again and was emptied once more is kept by a later
/// stamp, so the entry of its first emptying retires nothing: the
/// partition stays in the table. The entry of the second one retires it.
#[test]
fn the_entry_of_a_first_emptying_retires_no_partition_emptied_once_more() {
    let scorer = scorer(NEVER, 1.5, 5);
    let row = pool(1);
    let lists = || {
        assert_eq!(
            led_by(&scorer, &prefill("m", 0, SECOND), &row, &[0]),
            Some(0)
        );
    };
    // The entry that the table keeps the partition by, as its last
    // emptying made it.
    let entry = || {
        let emptied = scorer.emptied.lock();
        let kept = emptied.kept.back().expect("the table keeps it");
        KeptEmptied {
            model: kept.model.clone(),
            partition: Arc::clone(&kept.partition),
            stamp: kept.stamp,
        }
    };
    lists();
    let held = of(&scorer, "m");
    scorer.on_membership(&Membership::Removed(row[0].id));
    let first = entry();
    // It lists its worker again, and is emptied once more.
    scorer.on_membership(&Membership::Added(row[0].id));
    lists();
    assert!(scorer.emptied.lock().kept.is_empty(), "it lists a worker");
    scorer.on_membership(&Membership::Removed(row[0].id));
    let second = entry();
    assert!(second.stamp > first.stamp, "a later stamp");
    scorer.retire_emptied(&first);
    assert!(!held.lock().has_left());
    assert!(Arc::ptr_eq(&of(&scorer, "m"), &held));
    scorer.retire_emptied(&second);
    assert!(held.lock().has_left());
    assert!(scorer.partitions.load().get("m").is_none());
}

/// The stage's word of a listed worker follows its index: nobody ahead
/// of a first listing, a worker from that listing on and while one of
/// them stays, nobody once the last one left, and a worker again at the
/// model's next listing. A booking at an issue counts wherever the index
/// lists its worker, and the window the partition kept counts on.
#[test]
fn the_word_of_a_listed_worker_follows_the_index() {
    let lists = |scorer: &Bucket| scorer.lists.load(atomic::Ordering::SeqCst);
    let scorer = scorer(NEVER, 1.5, 5);
    let pool = pool(2);
    assert!(!lists(&scorer));
    // An issue ahead of any listing books nothing and lists nobody.
    book(&scorer, &pool, 0, 9, SECOND);
    assert!(!lists(&scorer) && scorer.listed.load().is_empty());
    assert_eq!(led(&scorer, &pool, 0, SECOND), Some(0));
    assert!(lists(&scorer));
    book(&scorer, &pool, 1, 100, SECOND);
    assert_eq!(loads(&scorer), (vec![0, 100], 100));
    // One of the two leaves: the index lists the other.
    scorer.on_membership(&Membership::Removed(pool[0].id));
    assert!(lists(&scorer));
    book(&scorer, &pool, 1, 40, SECOND);
    assert_eq!(loads(&scorer), (vec![140], 140));
    // The last one leaves: the index lists nobody, and the partition
    // waits with its window.
    scorer.on_membership(&Membership::Removed(pool[1].id));
    assert!(!lists(&scorer) && scorer.listed.load().is_empty());
    // The feed names both again, and the model's next decision lists them.
    for worker in &pool {
        scorer.on_membership(&Membership::Added(worker.id));
    }
    assert_eq!(led(&scorer, &pool, 0, 2 * SECOND), Some(0));
    assert!(lists(&scorer));
    book(&scorer, &pool, 1, 70, 2 * SECOND);
    assert_eq!(loads(&scorer), (vec![0, 70], 210));
}

/// The feed's walk takes a partition out where its word emptied the
/// listing, and nowhere else. An entry a decision made and has listed
/// nobody in yet stays, whatever the word, and that decision lists in
/// it.
#[test]
fn a_word_of_the_feed_leaves_an_entry_that_lists_nobody_yet() {
    let scorer = scorer(NEVER, 1.5, 5);
    let pool = pool(2);
    let made = scorer.partition("m");
    let (gone, new) = (WorkerId(7), WorkerId(8));
    for word in [
        Membership::Removed(gone),
        Membership::Replaced { old: gone, new },
        Membership::Left {
            id: gone,
            models: &["m".into()],
        },
        Membership::Snapshot(&[pool[0].id, pool[1].id]),
    ] {
        scorer.on_membership(&word);
    }
    assert!(
        !made.lock().has_left(),
        "the entry's own decision lists in it"
    );
    assert_eq!(led(&scorer, &pool, 0, SECOND), Some(0));
    assert!(Arc::ptr_eq(&of(&scorer, "m"), &made));
    assert_eq!(loads(&scorer), (vec![0, 0], 0));
}

/// A view of fenced rows alone lists nobody. The partition a model keeps
/// for its next worker stays as it is under such a view, and an entry the
/// decision made for it leaves the table again.
#[test]
fn a_view_of_fenced_rows_alone_leaves_no_partition_of_its_own_behind() {
    let scorer = scorer(NEVER, 1.5, 5);
    let pool = pool(2);
    led(&scorer, &pool, 0, SECOND);
    // The model's two workers leave: its partition waits for the next.
    scorer.on_membership(&Membership::Removed(pool[0].id));
    scorer.on_membership(&Membership::Removed(pool[1].id));
    let kept = of(&scorer, "m");
    // A decision whose view was captured before the leaves shows the
    // two alone. Nobody is listed, and no word of the feed takes the
    // kept partition out.
    assert_eq!(led(&scorer, &pool, 300, 2 * SECOND), None);
    scorer.on_membership(&Membership::Snapshot(&[]));
    assert!(Arc::ptr_eq(&of(&scorer, "m"), &kept));
    assert!(!kept.lock().has_left());
    assert!(scorer.listed.load().is_empty());
    // The feed names one of the two again, and the model's next view
    // lists it there.
    scorer.on_membership(&Membership::Added(pool[0].id));
    assert_eq!(led(&scorer, &pool, 300, 3 * SECOND), Some(0));
    assert!(Arc::ptr_eq(&of(&scorer, "m"), &kept));
    assert_eq!(ranges(&scorer), [(0, 0, u32::MAX)]);

    // An entry the decision made lists nobody under such a view, and
    // leaves the table again: no later word of the feed would take it.
    // A decider that took the entry before it left finds it marked, and
    // takes the model's next one.
    let scorer = self::scorer(NEVER, 1.5, 5);
    scorer.on_membership(&Membership::Removed(pool[0].id));
    scorer.on_membership(&Membership::Removed(pool[1].id));
    let held = scorer.partition("m");
    assert_eq!(led(&scorer, &pool, 300, SECOND), None);
    assert!(
        held.lock().has_left(),
        "a decision that holds it takes the next"
    );
    assert!(scorer.partitions.load().is_empty());
}

/// The removal takes a partition out only where it still stands under
/// its model: an entry made since under the same name stays.
#[test]
fn forgetting_a_partition_leaves_an_entry_made_since_under_its_model() {
    let scorer = scorer(NEVER, 1.5, 5);
    let left = scorer.partition("m");
    scorer.forget("m", &left);
    assert!(scorer.partitions.load().is_empty());
    let made = scorer.partition("m");
    scorer.forget("m", &left);
    assert!(Arc::ptr_eq(&of(&scorer, "m"), &made));
    scorer.forget("m", &made);
    assert!(scorer.partitions.load().is_empty());
}

/// A decider that took a partition from the table before it left finds
/// it marked behind its guard and takes the model's next one: nobody is
/// listed in a partition the table no longer holds.
#[test]
fn a_decider_that_took_a_partition_before_it_left_takes_the_next() {
    let scorer = Arc::new(scorer(NEVER, 1.5, 5));
    let pool = pool(2);
    // An entry that lists nobody, under the guard of the one that
    // retires it.
    let left = scorer.partition("m");
    let mut held = left.lock();
    let hands = Arc::strong_count(&left);
    let (tell, decided) = mpsc::channel();
    {
        let (scorer, pool) = (Arc::clone(&scorer), pool.clone());
        std::thread::spawn(move || tell.send(led(&scorer, &pool, 0, SECOND)));
    }
    // The decider has the entry once one more hand holds it: it waits
    // for the guard, or is about to ask for it.
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    while Arc::strong_count(&left) == hands && Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert!(
        Arc::strong_count(&left) > hands,
        "the decider took no entry"
    );
    scorer.retire_if_empty("m", &left, &mut held);
    drop(held);
    // A decider that met a marked entry in the table again would ask
    // for ever: its answer is waited for under a deadline.
    let answer = decided.recv_timeout(std::time::Duration::from_secs(5));
    assert_eq!(answer, Ok(Some(0)), "the decider's answer");
    assert!(left.lock().by_id.is_empty(), "listed in an entry that left");
    assert!(!Arc::ptr_eq(&of(&scorer, "m"), &left));
    assert_eq!(loads(&scorer), (vec![0, 0], 0));
}
