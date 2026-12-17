//! Whether a worker takes images, read of its `supports_vision` label.
#![cfg(feature = "test-util")]

use smg_worker::{
    labels::{worker_language_model_only, SUPPORTS_VISION_LABEL},
    test_support::BasicWorkerBuilder,
};

/// Only a `supports_vision` label of `false` says a worker takes no images.
#[test]
fn a_worker_takes_images_unless_its_label_says_false() {
    for (label, images) in [
        (None, true),
        (Some("false"), false),
        (Some("true"), true),
        (Some("False"), true),
        (Some(""), true),
    ] {
        let mut builder = BasicWorkerBuilder::new("grpc://127.0.0.1:9000");
        if let Some(value) = label {
            builder = builder.label(SUPPORTS_VISION_LABEL, value);
        }
        assert_eq!(
            !worker_language_model_only(&builder.build()),
            images,
            "{label:?}"
        );
    }
}
