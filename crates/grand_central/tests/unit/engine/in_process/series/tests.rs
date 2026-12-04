//! The cases of the engine's series at the door of a gateway's own
//! process: what `InProcess::render_series` appends to a page under a
//! document that turns an admission on, and under one that turns none on.
//! The text's own cases stand with its writer
//! (tests/unit/engine/framework/series), and the cases of what an
//! admission counts with the admission step
//! (tests/unit/engine/in_process/admitted).

use std::sync::Arc;

use serde_json::json;
use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use crate::{
    document::spec::{Admission, AppliedSpec, BindingAdmission, PolicySpec},
    engine::{
        in_process::{
            lists::PublishedList,
            task::tests::{url, MODEL},
            InProcess, WorkerLists,
        },
        PlaceRequest,
    },
    stages::registry::StageRegistry,
    tracking::lease::Side,
};

/// What stood on a page ahead of the engine's text in these cases.
const EARLIER: &str = "# TYPE an_earlier_family counter\nan_earlier_family 1\n";

/// The engine of the stock round-robin document under a host that states
/// each request's priority band. Where `admitting` says so its one binding
/// names the admission `batch`: on, under `log-only`, holding every band
/// under zero by one line, two sends a worker.
fn engine(admitting: bool) -> &'static InProcess {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    if admitting {
        let written = json!({
            "enabled": true,
            "lines": [{ "used": { "sent.requests": 1 }, "capacity": 2 }],
            "queue_timeout_ms": 1000,
            "queue_size": 8,
            "retry_after_s": { "min": 1, "max": 2 },
        });
        let admission: Admission = serde_json::from_value(written).expect("a well-formed one");
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some(BindingAdmission::Named("batch".to_owned()));
    }
    let catalog = StageRegistry::builtin().stating_priorities();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

/// What `engine` appends to a page that holds [`EARLIER`]: what stood
/// there stands, in every case.
fn appended(engine: &InProcess) -> String {
    let mut page = String::from(EARLIER);
    engine.render_series(&mut page);
    assert!(page.starts_with(EARLIER), "{page}");
    page.split_off(EARLIER.len())
}

/// How many rows of `text` read `row`.
fn times(text: &str, row: &str) -> usize {
    text.lines().filter(|line| *line == row).count()
}

/// Under a document that turns no admission on the page is left as it
/// was, to the byte.
#[test]
fn a_page_is_left_as_it_was_with_no_admission_on() {
    assert_eq!(appended(engine(false)), "");
}

/// An admission that is on shows its rows from the first page, ahead of
/// any request: the counts of each band it holds, at zero, and the three
/// families of its tickets, at zero. No model was asked yet, so no line
/// is shown, and the page gains four families.
#[test]
fn an_admission_that_is_on_shows_its_rows_ahead_of_any_request() {
    let told = appended(engine(true));
    for row in [
        r#"smg_policy_admission_requests_total{admission="batch",band="-100",result="passed"} 0"#,
        r#"smg_policy_admission_requests_total{admission="batch",band="other",result="would-hold"} 0"#,
        r#"smg_policy_admission_tickets_total{admission="batch",band="-100",end="turn"} 0"#,
        r#"smg_policy_admission_held{admission="batch"} 0"#,
        r#"smg_policy_admission_wait_seconds_count{admission="batch"} 0"#,
    ] {
        assert_eq!(times(&told, row), 1, "{row}: {told}");
    }
    assert_eq!(told.matches("# TYPE ").count(), 4, "{told}");
    assert!(!told.contains("smg_policy_admission_line_"), "{told}");
}

/// What the engine counted is what its page shows. Behind one request of
/// a held band that was sent, the band's count of the requests that
/// passed reads one, and the line of the request's model shows its use
/// over the limit of its two workers, and those workers. The page holds
/// the six families.
#[test]
fn a_page_shows_what_the_engine_counted() {
    let engine = engine(true);
    let list: Arc<[Arc<dyn Worker>]> = (0..2).map(|at| ready_worker(&url(at), MODEL)).collect();
    let members = PublishedList::new(list);
    let request = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Single);
    let told = appended(engine);
    let labels = format!(r#"{{admission="batch",model="{MODEL}",line="0"}}"#);
    for row in [
        r#"smg_policy_admission_requests_total{admission="batch",band="-100",result="passed"} 1"#,
        &format!("smg_policy_admission_line_use_ratio{labels} 0.25"),
        &format!("smg_policy_admission_line_workers{labels} 2"),
    ] {
        assert_eq!(times(&told, row), 1, "{row}: {told}");
    }
    assert_eq!(told.matches("# TYPE ").count(), 6, "{told}");
    drop(placement);
}
