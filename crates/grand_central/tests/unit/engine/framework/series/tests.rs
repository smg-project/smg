//! The cases of the engine's series as text: what a scrape's page holds of
//! an engine's counts and lines, row for row. Each case hands the text the
//! rows the engine's own readers tell (`Admitted::counts`,
//! `Admitted::uses`), so the text is held apart from what an engine counts.
//! The cases of the counts themselves stand with the engine's own
//! (tests/unit/engine/in_process/admitted), and so does the case that an
//! engine with no admission on leaves a page as it was.
//!
//! No classic policy keeps an admission, so these series have no classic
//! reference: the page is held to the design's table of series, name for
//! name and label for label.

use super::*;

mod limits;

/// One count as the engine tells it.
fn count(
    admission: &str,
    band: Option<i32>,
    result: AdmissionResult,
    count: u64,
) -> AdmissionCount<'_> {
    AdmissionCount {
        admission,
        band,
        result,
        count,
    }
}

/// One line as the engine tells it: the line at `.2` of the admission
/// `.0` in the pool of the model `.1`, what its workers hold over what
/// they can hold, and the workers it counts.
type Line<'a> = ((&'a str, &'a str, usize), (f64, f64), u32);

/// The page of `counts` and `lines`, told in that order behind an earlier
/// family's text: what the writer appends.
fn page(counts: &[AdmissionCount<'_>], lines: &[Line<'_>]) -> String {
    let earlier = "# an earlier family's last line\n";
    let mut text = Text::default();
    counts.iter().for_each(|told| text.count(told));
    for (names, (used, limit), workers) in lines {
        text.line(*names, ratio(*used, *limit), *workers);
    }
    let mut out = String::from(earlier);
    text.write(&mut out);
    assert!(out.starts_with(earlier), "{out}");
    out.split_off(earlier.len())
}

/// The rows of `page` that are no head line of a family.
fn rows(page: &str) -> Vec<&str> {
    page.lines().filter(|row| !row.starts_with('#')).collect()
}

/// An engine that tells nothing writes nothing: its host's page shows
/// none of the six names, and what stood on the page stands.
#[test]
fn nothing_told_writes_nothing() {
    assert_eq!(page(&[], &[]), "");
}

/// One admission that holds one of the contract's bands and every other
/// band as one, with one line: the whole text. Each of the six families
/// stands once, under its help and its type. A count is written as told,
/// a zero too. No ticket is issued under log-only, so each band reads
/// zero under each end of a ticket, and the admission reads zero tickets
/// held and an empty histogram of the wait.
#[test]
fn a_page_holds_each_family_once_with_its_rows() {
    let counts = [
        count("low", Some(-100), AdmissionResult::Passed, 7),
        count("low", Some(-100), AdmissionResult::WouldHold, 2),
        count("low", None, AdmissionResult::Passed, 0),
        count("low", None, AdmissionResult::WouldHold, 0),
    ];
    let lines = [(("low", "sample-model", 0), (3.0, 12.0), 4)];
    let expected = "\
# HELP smg_policy_admission_requests_total Requests of a held band by their first answer.
# TYPE smg_policy_admission_requests_total counter
smg_policy_admission_requests_total{admission=\"low\",band=\"-100\",result=\"passed\"} 7
smg_policy_admission_requests_total{admission=\"low\",band=\"-100\",result=\"would-hold\"} 2
smg_policy_admission_requests_total{admission=\"low\",band=\"other\",result=\"passed\"} 0
smg_policy_admission_requests_total{admission=\"low\",band=\"other\",result=\"would-hold\"} 0
# HELP smg_policy_admission_tickets_total Tickets by their end.
# TYPE smg_policy_admission_tickets_total counter
smg_policy_admission_tickets_total{admission=\"low\",band=\"-100\",end=\"turn\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"-100\",end=\"waited\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"-100\",end=\"closed\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"-100\",end=\"client\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"-100\",end=\"abandoned\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"other\",end=\"turn\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"other\",end=\"waited\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"other\",end=\"closed\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"other\",end=\"client\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"other\",end=\"abandoned\"} 0
# HELP smg_policy_admission_held The tickets held now.
# TYPE smg_policy_admission_held gauge
smg_policy_admission_held{admission=\"low\"} 0
# HELP smg_policy_admission_wait_seconds How long a ticket waited.
# TYPE smg_policy_admission_wait_seconds histogram
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"+Inf\"} 0
smg_policy_admission_wait_seconds_sum{admission=\"low\"} 0
smg_policy_admission_wait_seconds_count{admission=\"low\"} 0
# HELP smg_policy_admission_line_use_ratio A line's use over its limit. At 1 the line is crossed.
# TYPE smg_policy_admission_line_use_ratio gauge
smg_policy_admission_line_use_ratio{admission=\"low\",model=\"sample-model\",line=\"0\"} 0.25
# HELP smg_policy_admission_line_workers The workers a line counts. Zero says its reports are stale.
# TYPE smg_policy_admission_line_workers gauge
smg_policy_admission_line_workers{admission=\"low\",model=\"sample-model\",line=\"0\"} 4
";
    assert_eq!(page(&counts, &lines), expected);
}

/// Two admissions, the second told between two bands of the first: each
/// has its own rows once, whatever the order of the telling, in the order
/// of each one's first `would-hold`. An admission with no line yet has its
/// counts and no row of a line, and a page with no line holds four
/// families.
#[test]
fn each_admission_has_its_own_rows_once() {
    let counts = [
        count("low", Some(-100), AdmissionResult::Passed, 1),
        count("bulk", Some(-100), AdmissionResult::Passed, 0),
        count("low", Some(0), AdmissionResult::Passed, 3),
        count("low", Some(0), AdmissionResult::WouldHold, 0),
        count("bulk", Some(-100), AdmissionResult::WouldHold, 5),
        count("low", Some(-100), AdmissionResult::WouldHold, 0),
    ];
    let told = page(&counts, &[]);
    let of = |family: &str| -> Vec<&str> {
        let own = |row: &&str| row.starts_with(family);
        rows(&told).into_iter().filter(own).collect()
    };
    assert_eq!(
        of("smg_policy_admission_held"),
        [
            "smg_policy_admission_held{admission=\"low\"} 0",
            "smg_policy_admission_held{admission=\"bulk\"} 0",
        ]
    );
    assert_eq!(of("smg_policy_admission_wait_seconds").len(), 6);
    assert_eq!(of("smg_policy_admission_requests_total").len(), 6);
    // Three bands were told, each under the five ends of a ticket.
    assert_eq!(of("smg_policy_admission_tickets_total").len(), 15);
    assert_eq!(told.matches("# TYPE ").count(), 4, "{told}");
    assert!(!told.contains("smg_policy_admission_line_"), "{told}");
}

/// An admission that holds requests answers by four names, and each
/// count is written under its answer's name. It has no row of the three
/// ticket families yet: the engine counts no ticket's end, and a zero
/// there would say that no ticket ended.
#[test]
fn an_admission_that_holds_has_its_answers_and_no_ticket_row() {
    let counts = [
        count("low", Some(0), AdmissionResult::Passed, 4),
        count("low", Some(0), AdmissionResult::Held, 3),
        count("low", Some(0), AdmissionResult::Full, 2),
        count("low", Some(0), AdmissionResult::Closed, 1),
    ];
    let told = page(&counts, &[]);
    assert_eq!(
        rows(&told),
        [
            "smg_policy_admission_requests_total{admission=\"low\",band=\"0\",result=\"passed\"} 4",
            "smg_policy_admission_requests_total{admission=\"low\",band=\"0\",result=\"held\"} 3",
            "smg_policy_admission_requests_total{admission=\"low\",band=\"0\",result=\"full\"} 2",
            "smg_policy_admission_requests_total{admission=\"low\",band=\"0\",result=\"closed\"} 1",
        ]
    );
    assert_eq!(told.matches("# TYPE ").count(), 1, "{told}");
}

/// A line that counts no worker has no limit to stand under. Its pool has
/// no room, so its ratio reads 1, where a crossed line begins, and its
/// workers read zero: the alarm of stale reports. A line over its limit
/// reads above 1.
#[test]
fn a_line_with_no_worker_reads_a_crossed_line() {
    let lines = [
        (("low", "m", 0), (0.0, 0.0), 0),
        (("low", "m", 1), (9.0, 6.0), 3),
    ];
    assert_eq!(
        rows(&page(&[], &lines)),
        [
            "smg_policy_admission_line_use_ratio{admission=\"low\",model=\"m\",line=\"0\"} 1",
            "smg_policy_admission_line_use_ratio{admission=\"low\",model=\"m\",line=\"1\"} 1.5",
            "smg_policy_admission_line_workers{admission=\"low\",model=\"m\",line=\"0\"} 0",
            "smg_policy_admission_line_workers{admission=\"low\",model=\"m\",line=\"1\"} 3",
        ]
    );
}

/// A model's id is any text, and an admission's name is its document's.
/// The three characters the text form escapes in a label's value are
/// escaped in both, so a row stays one line with its labels.
#[test]
fn a_label_value_is_escaped() {
    let odd = "a\"b\\c\nd";
    let lines = [((odd, odd, 0), (1.0, 2.0), 1)];
    let counts = [count(odd, None, AdmissionResult::WouldHold, 1)];
    let told = page(&counts, &lines);
    assert_eq!(
        rows(&told),
        [
            "smg_policy_admission_requests_total{admission=\"a\\\"b\\\\c\\nd\",band=\"other\",result=\"would-hold\"} 1",
            "smg_policy_admission_tickets_total{admission=\"a\\\"b\\\\c\\nd\",band=\"other\",end=\"turn\"} 0",
            "smg_policy_admission_tickets_total{admission=\"a\\\"b\\\\c\\nd\",band=\"other\",end=\"waited\"} 0",
            "smg_policy_admission_tickets_total{admission=\"a\\\"b\\\\c\\nd\",band=\"other\",end=\"closed\"} 0",
            "smg_policy_admission_tickets_total{admission=\"a\\\"b\\\\c\\nd\",band=\"other\",end=\"client\"} 0",
            "smg_policy_admission_tickets_total{admission=\"a\\\"b\\\\c\\nd\",band=\"other\",end=\"abandoned\"} 0",
            "smg_policy_admission_held{admission=\"a\\\"b\\\\c\\nd\"} 0",
            "smg_policy_admission_wait_seconds_bucket{admission=\"a\\\"b\\\\c\\nd\",le=\"+Inf\"} 0",
            "smg_policy_admission_wait_seconds_sum{admission=\"a\\\"b\\\\c\\nd\"} 0",
            "smg_policy_admission_wait_seconds_count{admission=\"a\\\"b\\\\c\\nd\"} 0",
            "smg_policy_admission_line_use_ratio{admission=\"a\\\"b\\\\c\\nd\",model=\"a\\\"b\\\\c\\nd\",line=\"0\"} 0.5",
            "smg_policy_admission_line_workers{admission=\"a\\\"b\\\\c\\nd\",model=\"a\\\"b\\\\c\\nd\",line=\"0\"} 1",
        ]
    );
    assert_eq!(escaped("plain-model"), "plain-model");
}
