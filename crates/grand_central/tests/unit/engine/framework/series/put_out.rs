//! The family of the placed requests that an arrival put out, as text:
//! one row for each pair of bands the engine tells, and no line where it
//! tells none.

use super::*;

/// One pair of bands as the engine tells it.
fn put_out(admission: &str, band: Option<i32>, by: Option<i32>, count: u64) -> PutOutCount<'_> {
    PutOutCount {
        admission,
        band,
        by,
        count,
    }
}

/// Each pair that the engine tells writes one row, by the band of the
/// requests put out and by the band of the arrivals, a count of zero too:
/// under the family's help and its type, once.
#[test]
fn a_pair_of_bands_writes_one_row_of_the_requests_put_out() {
    let mut text = Text::default();
    text.put_out(&put_out("low", Some(-100), Some(0), 3));
    text.put_out(&put_out("low", Some(-100), None, 0));
    let mut out = String::new();
    text.write(&mut out);
    let expected = "\
# HELP smg_policy_admission_preempted_total Placed requests put out ahead of their first byte.
# TYPE smg_policy_admission_preempted_total counter
smg_policy_admission_preempted_total{admission=\"low\",band=\"-100\",by_band=\"0\"} 3
smg_policy_admission_preempted_total{admission=\"low\",band=\"-100\",by_band=\"other\"} 0
";
    assert_eq!(out, expected);
}

/// An engine that tells no pair writes no line of the family: a page of an
/// admission whose entries state no such right reads as it did.
#[test]
fn no_pair_told_writes_no_line_of_the_family() {
    let counts = [count("low", Some(-100), AdmissionResult::Passed, 7)];
    let written = page(&counts, &[], &[]);
    assert!(!written.contains("preempted"), "{written}");
}
