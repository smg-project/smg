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
