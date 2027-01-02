#![cfg(feature = "test-util")]

use smg_worker::{
    metrics::{intern_model_label, writers::Metrics},
    test_support::{assert_metric, render_with_recorder},
};

#[test]
fn render_with_recorder_neither_pollutes_nor_fails_under_the_global_model_label_cap() {
    for batch in 0..2 {
        let rendered = render_with_recorder(|| {
            for i in 0..600 {
                Metrics::set_workers_overloaded(&format!("local-only-{batch}-{i}"), 1);
            }
        });
        let last = format!("smg_workers_overloaded{{model=\"local-only-{batch}-599\"}} 1");
        assert!(
            rendered.lines().any(|line| line == last),
            "missing `{last}` in batch {batch}"
        );
    }
    assert_eq!(
        &*intern_model_label("global-still-open-after-1200-local"),
        "global-still-open-after-1200-local"
    );

    for i in 0..1024 {
        let _ = intern_model_label(&format!("global-saturate-{i}"));
    }
    assert_eq!(&*intern_model_label("global-past-cap"), "other");

    let rendered = render_with_recorder(|| {
        Metrics::set_workers_overloaded("isolated-after-1024-global", 1);
    });
    assert_metric(
        &rendered,
        "smg_workers_overloaded",
        &["model=\"isolated-after-1024-global\""],
        "1",
    );
    assert_eq!(&*intern_model_label("isolated-after-1024-global"), "other");
}
