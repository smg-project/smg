//! The running-window label: a width beyond the count's type saturates, a zero or a word reads as
//! none, max_num_seqs still wins, and a label that names no window gives way to the next.

use std::{collections::HashMap, sync::Arc};

use crate::{identity::basic::Worker, test_support::BasicWorkerBuilder};

fn with_labels(pairs: &[(&str, &str)]) -> impl Worker {
    BasicWorkerBuilder::new("http://w:1")
        .labels(
            pairs
                .iter()
                .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
                .collect::<HashMap<_, _>>(),
        )
        .build()
}

/// A window label wider than the count's type (an explicit flag above
/// 65535 on a large engine) saturates, as the widest window the gate and
/// the capacity sum can use, instead of reading as no window at all; a
/// zero or a word still reads as none, and `max_num_seqs` still wins.
#[test]
fn a_window_label_wider_than_the_count_saturates_instead_of_reading_as_none() {
    for (value, expected) in [
        ("8", Some(8)),
        ("65535", Some(65535)),
        ("70000", Some(65535)),
        ("0", None),
        ("none", None),
    ] {
        let worker = with_labels(&[("max_running_requests", value)]);
        assert_eq!(worker.max_running_requests(), expected, "{value}");
    }
    let both = with_labels(&[("max_num_seqs", "16"), ("max_running_requests", "70000")]);
    assert_eq!(both.max_running_requests(), Some(16));
}

/// A label with no count gives way to the next, and each label skipped is logged once.
#[tracing_test::traced_test]
#[test]
fn a_window_label_that_names_no_window_gives_way_to_the_next_label() {
    for first in ["abc", "0"] {
        let worker = with_labels(&[("max_num_seqs", first), ("max_running_requests", "8")]);
        assert_eq!(worker.max_running_requests(), Some(8), "{first}");
    }
    logs_assert(|lines| {
        for first in ["abc", "0"] {
            let value = format!("value={first}");
            let logged = lines
                .iter()
                .filter(|line| line.contains("max_num_seqs") && line.contains(&value))
                .count();
            if logged != 1 {
                return Err(format!("{value} logged {logged} times"));
            }
        }
        Ok(())
    });
}

/// A skipped label's warning names its worker, a 32-character preview and the value's bytes.
#[tracing_test::traced_test]
#[test]
fn a_skipped_window_label_is_logged_with_its_worker_a_bounded_preview_and_its_length() {
    let long = "x".repeat(4096);
    let shown = format!(
        "worker=http://w:1 label=max_num_seqs value={} bytes=4096",
        "x".repeat(32)
    );
    let short_shown = "worker=http://w:1 label=max_num_seqs value=abc bytes=3".to_string();
    for (value, logged) in [("abc", &short_shown), (long.as_str(), &shown)] {
        let worker = with_labels(&[("max_num_seqs", value)]);
        assert_eq!(worker.max_running_requests(), None);
        assert!(logs_contain(logged), "{logged}");
    }
    assert!(!logs_contain(&"x".repeat(33)));
}

/// The window is read where a worker is built: its spec is set once there
/// and not written afterwards. Labels written in place on a built worker
/// leave the window it was built with, and a worker rebuilt from them, as a
/// label update rebuilds one, reads the new window.
#[test]
fn a_rebuilt_worker_reads_a_new_window_and_a_label_written_in_place_moves_none() {
    let mut worker = BasicWorkerBuilder::new("http://w:1")
        .label("max_num_seqs", "8")
        .build();
    Arc::make_mut(&mut worker.metadata.spec)
        .labels
        .insert("max_num_seqs".to_string(), "32".to_string());
    assert_eq!(worker.max_running_requests(), Some(8));

    let rebuilt = BasicWorkerBuilder::carrying(&(Arc::new(worker) as Arc<dyn Worker>)).build();
    assert_eq!(rebuilt.max_running_requests(), Some(32));
}
