#![cfg(feature = "runtime")]

use smg_worker::metrics::series;

#[test]
fn with_no_store_installed_the_answer_is_no() {
    assert!(!series::keep_histograms());
}
