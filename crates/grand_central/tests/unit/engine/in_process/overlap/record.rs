use std::cell::Cell;

use super::*;

#[test]
fn a_list_of_no_worker_keeps_no_record() {
    let (affinity, host, _) = hosted(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 0);
    let asked = prompt(1_000, 4);
    assert!(bed.holders(&asked, NOW).is_empty());
    assert!(bed.affinity.records.lock().is_empty());
    assert_eq!(host.asked.load(Ordering::Relaxed), 0);
}

#[test]
fn a_naming_over_a_list_of_no_worker_asks_for_no_hashes() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 0);
    let empty = PromptHashes::default();
    let asked = Cell::new(0);
    decide_hashed::<Never>(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut request(&empty, 7, NOW),
        None,
        |_| None,
        || None,
        |_| true,
        || {
            asked.set(asked.get() + 1);
            None
        },
        &|_, _, _| None,
        Instant::now,
        |_, _| shed(),
    );
    assert_eq!(asked.get(), 0, "the prompt's hashes are not asked for");
    let standing = bed.pool.table.load();
    let table = standing.as_deref().expect("the list's table");
    assert!(!table.lookup && !table.hashes, "both answers stand false");
}

#[test]
fn a_block_size_of_record_moves_the_records_bound() {
    struct ReportedSize(Mutex<Option<u32>>);

    impl CacheIndexes for ReportedSize {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            None
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            *self.0.lock()
        }
    }

    let reported = Arc::new(ReportedSize(Mutex::new(None)));
    let bed = Bed::new(Affinity::default(), preset("cache_aware"), 1);
    bed.affinity
        .set_indexes(Arc::clone(&reported) as Arc<dyn CacheIndexes>);

    let empty = PromptHashes::default();
    bed.holders(&empty, NOW);
    let record = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(MODEL).expect("the model's record"))
    };
    let bound = || record.predictor.read().bound();
    let original = bound();
    assert!(
        original > 1,
        "the starting bound allows at least two placements"
    );

    *reported.0.lock() = Some(2 * bed.spec.block_size());
    bed.holders(&empty, NOW + SECOND);
    assert_eq!(bound(), original / 2, "the reported size halves the bound");

    *reported.0.lock() = None;
    bed.holders(&empty, NOW + 2 * SECOND);
    assert_eq!(bound(), original, "the document size restores the bound");
}
