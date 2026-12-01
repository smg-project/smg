//! The best rows of the trace of a pair's first decision: who reads them,
//! and that none is named where nobody does.

use super::*;

/// The count of best rows of each trace the debug text of a placement
/// prints, in the text's order.
pub(in super::super) fn best_rows(text: &str) -> Vec<&str> {
    let word = "top_len: ";
    let counts = text.match_indices(word).map(|(at, _)| {
        let count = &text[at + word.len()..];
        let end = count.find(|letter: char| !letter.is_ascii_digit());
        &count[..end.unwrap_or(count.len())]
    });
    counts.collect()
}

/// A pair's first decision kept behind a placement, which hands out no
/// trace, names no best row where no stage of the document takes its issue
/// and the document keeps no sample: the debug text of the placement names
/// none. A caller that is handed a pair's decision reads them, right
/// behind such a placement too, and the placement behind that names none
/// again. A stage that takes the issue is handed them, and so is the
/// record of a document that keeps a sample. A pair's trace is its prefill
/// side's: the decode side's pick stands under it and names none of its
/// own.
#[test]
fn a_pairs_trace_names_its_best_rows_for_whoever_can_read_them() {
    let lists = Lists::of(4, 4);
    let classes = lists.every();
    let request = PlaceRequest {
        request_id: Some("pair-1"),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    // The debug text of a placement prints the decision its lease keeps.
    // Each document here takes a word of a pair's lease: `least_load` the
    // dispatch alone, `bucket` the issue too.
    let kept = |engine: &'static InProcess| {
        let placement = engine.place(&request).expect("a placement");
        assert!(placement.owes_events(), "a lease keeps the decision");
        format!("{placement:?}")
    };
    // The best rows of a decision its caller is handed.
    let handed = |engine: &'static InProcess| {
        let handed = engine.decide_at(&Made::new(engine, &request, &[]), Instant::now);
        let handed = handed
            .ok()
            .and_then(Decided::whole)
            .expect("a whole decision");
        handed.0.decision.pick().expect("a pick").trace.top_len
    };
    let under = |presets: &str, change: fn(&mut PolicySpec)| {
        let mut document = PolicySpec::pair_presets(presets, presets).expect("presets");
        document.generation = 1;
        change(&mut document);
        hosted(engine_of(&document))
    };
    let scores = under("least_load", |_| ());
    assert_eq!(best_rows(&kept(scores)), ["0"], "nobody reads them");
    assert_eq!(handed(scores), 3, "a caller reads them");
    assert_eq!(best_rows(&kept(scores)), ["0"], "none again behind it");
    // `bucket` takes the issue. `least-load` orders the rows beside it.
    let books = under("bucket", |document| {
        for profile in document.profiles.values_mut() {
            profile.score.push("least-load".into());
        }
    });
    assert_eq!(best_rows(&kept(books)), ["3"], "a stage is handed them");
    // A document that keeps a sample keeps a placement's decision as it
    // stands: the record names them.
    let sampled = under("least_load", |document| document.explain.sample = 1);
    assert_eq!(best_rows(&kept(sampled)), ["3"], "a sample is kept of them");
    let record = sampled.explained(b"pair-1").expect("the decision is kept");
    let pick = record.decision.pick().expect("a pick");
    assert_eq!(pick.trace.top_len, 3, "the record names them");
}

/// No other public reader of a placement answers differently where its
/// trace names no best row: the debug text alone tells the two apart. One
/// pair is placed under two documents, over lists whose loads leave one
/// worker a side with no request. Nobody reads the best rows under the
/// first document, and the second keeps a sample of them. The two
/// placements name the same workers by `id` and `decode_id`, and they
/// answer `decode_chosen` and `owes_events` alike.
#[test]
fn a_placement_answers_its_readers_alike_where_its_trace_names_no_best_row() {
    let placed = |sampled: bool| {
        let lists = Lists::of(4, 4);
        // The last worker of each list holds no request.
        for list in [&lists.prefills, &lists.decodes] {
            for worker in list.iter().take(3) {
                worker.increment_load();
            }
        }
        let classes = lists.every();
        let mut document = PolicySpec::pair_presets("least_load", "least_load").expect("presets");
        document.generation = 1;
        document.explain.sample = u32::from(sampled);
        let engine = hosted(engine_of(&document));
        let request = PlaceRequest {
            request_id: Some("pair-1"),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        let rows = best_rows(&format!("{placement:?}")).join(",");
        let places = lists.places(&placement);
        assert_eq!(placement.id(), lists.prefill_id(places.0));
        assert_eq!(placement.decode_id(), Some(lists.decode_id(places.1)));
        let answers = (places, placement.decode_chosen(), placement.owes_events());
        (rows, answers)
    };
    let (unread, read) = (placed(false), placed(true));
    assert_eq!((unread.0.as_str(), read.0.as_str()), ("0", "3"));
    assert_eq!(unread.1, read.1, "every reader answers alike");
    assert_eq!(unread.1 .0, (3, 3), "the worker with no request");
}
