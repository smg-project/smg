use super::*;

fn put_out(admission: &str, band: Option<i32>, by: Option<i32>, count: u64) -> PutOutCount<'_> {
    PutOutCount {
        admission,
        band,
        by,
        count,
    }
}

#[test]
fn a_pair_of_bands_writes_one_row_of_the_requests_put_out() {
    let mut text = Text::default();
    text.put_out(&put_out("low", Some(-100), Some(0), 3));
    text.put_out(&put_out("low", Some(-100), None, 0));
    let mut out = String::new();
    text.write(&mut out);
    let expected = "\
# HELP smg_policy_admission_preempted_total Placed requests that an arrival put out.
# TYPE smg_policy_admission_preempted_total counter
smg_policy_admission_preempted_total{admission=\"low\",band=\"-100\",by_band=\"0\"} 3
smg_policy_admission_preempted_total{admission=\"low\",band=\"-100\",by_band=\"other\"} 0
";
    assert_eq!(out, expected);
}

#[test]
fn no_pair_told_writes_no_line_of_the_family() {
    let counts = [count("low", Some(-100), AdmissionResult::Passed, 7)];
    let written = page(&counts, &[], &[]);
    assert!(!written.contains("preempted"), "{written}");
}
