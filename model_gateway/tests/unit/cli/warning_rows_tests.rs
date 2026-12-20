use tracing_subscriber::fmt::writer::BoxMakeWriter;

use super::warning_rows;
use crate::observability::logging::test_support::{Capture, TestSubscriber};

fn rows(said: impl FnOnce()) -> String {
    let capture = Capture::default();
    let subscriber = TestSubscriber::install(warning_rows(BoxMakeWriter::new(capture.clone())));
    said();
    drop(subscriber);
    capture.text()
}

#[test]
fn a_warning_is_one_row_of_the_word_its_message_and_its_fields() {
    let written = rows(|| {
        tracing::warn!("the spec leaves requests out");
        tracing::warn!(
            plans = 2,
            family = "pd-pair",
            "the spec leaves requests out"
        );
        tracing::error!(family = %"epd", "a line at the error level");
    });
    let expected = "WARNING: the spec leaves requests out\n\
                    WARNING: the spec leaves requests out plans=2 family=\"pd-pair\"\n\
                    WARNING: a line at the error level family=epd\n";
    assert_eq!(written, expected);
}

#[test]
fn a_line_break_in_a_value_is_spelled_out_and_the_warning_stays_one_row() {
    let written = rows(|| {
        tracing::warn!(error = %"no file\nat that path", "the spec\ndoes not read");
    });
    let expected = "WARNING: the spec\\ndoes not read error=no file\\nat that path\n";
    assert_eq!(written, expected);
}

#[test]
fn a_line_below_the_warning_level_is_no_row() {
    let written = rows(|| {
        tracing::info!(plans = 2, "a start says this at its own level");
        tracing::debug!("and this");
    });
    assert_eq!(written, "");
}
