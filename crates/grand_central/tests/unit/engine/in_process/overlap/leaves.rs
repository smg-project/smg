use super::*;

#[cfg(debug_assertions)]
impl Affinity {
    /// Writes left-out counts `u64::MAX` and 1 to two models' records, made here for a table that
    /// holds neither, so the sweep that removes them adds the counts and panics in builds that
    /// check overflow.
    pub(in crate::engine::in_process) fn lone_records_past_the_bound(&self) {
        for (model, left_out) in [(MODEL, u64::MAX), ("model-b", 1)] {
            let record = self
                .record_of(model, 8, 1, false, 1, None)
                .expect("test record");
            record.left_out.store(left_out, Ordering::Relaxed);
        }
    }
}

#[test]
fn a_worker_that_left_is_given_no_place_in_a_record_made_anew() {
    let mut document = PolicySpec::preset("least_load").expect("the preset");
    let reader = PolicySpec::preset("cache_aware").expect("the preset");
    let mut binding = reader.bindings[0].clone();
    binding.matcher.model = MODEL.into();
    document.bindings.insert(0, binding);
    document.profiles.extend(reader.profiles);
    for let_go in [false, true] {
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let (affinity, _, _) = hosted(false);
        let bed = Bed::new(affinity, spec, 4);
        let asked = prompt(1_000, 4);
        let facts = request(&asked, 7, NOW);
        let other = RequestFacts {
            model: "model-b",
            ..facts
        };
        if let_go {
            let (column_of, first) = bed.column(&facts, Phase::Single);
            let first = first.expect("the record speaks for the list");
            let (list, id) = (&bed.pool, bed.ids[0]);
            record_by_column(list, Phase::Single, &facts, first, &column_of, id);
        }
        let (column_of, read) = bed.column(&facts, Phase::Single);
        let read = read.expect("the record speaks for the list");
        bed.column(&other, Phase::Single);
        if let_go {
            bed.affinity.let_go(&bed.affinity.unstated(|_| false));
        } else {
            bed.affinity.sweep();
        }
        assert!(bed.affinity.records.lock().is_empty(), "the record left");
        bed.affinity.forget(bed.ids[2]);
        bed.column(&facts, Phase::Single);
        let (list, id) = (&bed.pool, bed.ids[2]);
        record_by_column(list, Phase::Single, &facts, read, &column_of, id);
        let behind = held(&bed.column(&facts, Phase::Single).0);
        assert_eq!(behind, [(0, 0); 4], "let go: {let_go}");
    }
}

#[test]
fn a_record_made_anew_begins_past_the_greatest_count_that_left() {
    for (many, one) in [(MODEL, "model-b"), ("model-b", MODEL)] {
        let (affinity, _, _) = hosted(false);
        drop(affinity.record_of(many, 8, 1, false, 1, None));
        for worker in 1..=3 {
            affinity.forget(WorkerId(worker));
        }
        drop(affinity.record_of(one, 8, 1, false, 1, None));
        affinity.forget(WorkerId(4));
        affinity.sweep();
        assert!(affinity.records.lock().is_empty(), "the two left");
        let anew = affinity
            .record_of(one, 8, 1, false, 1, None)
            .expect("recreated record")
            .left
            .load(Ordering::Relaxed);
        assert_eq!(anew, 5, "{many} left with four");
    }
}
