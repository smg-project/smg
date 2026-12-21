#![allow(
    clippy::all,
    clippy::absolute_paths,
    clippy::allow_attributes,
    clippy::trivially_copy_pass_by_ref,
    missing_docs,
    unused_qualifications,
    reason = "the generator decides which lints fire, so these allows cannot be expects"
)]

tonic::include_proto!("smg.policy.v1");
