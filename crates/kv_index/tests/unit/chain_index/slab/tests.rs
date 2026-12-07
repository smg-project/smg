use super::Run;

#[test]
fn run_header_stays_56_bytes() {
    assert_eq!(size_of::<Run>(), 56);
}
