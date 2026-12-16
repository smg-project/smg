//! The controller's protocol as Rust: the messages, the service and its
//! client, generated from the two contract files when the `protocol`
//! feature is on. The engine alone runs nothing here and needs no `protoc`.

#[cfg(not(feature = "protocol"))]
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
}

#[cfg(feature = "protocol")]
mod build_id;

/// One step for the server and the client, so the two cannot drift.
#[cfg(feature = "protocol")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::path::Path;

    println!("cargo:rerun-if-changed=src");
    for file in build_id::inputs() {
        println!("cargo:rerun-if-changed={file}");
    }
    let build = build_id::source_id(Path::new("."))?;
    println!("cargo:rustc-env=GRAND_CENTRAL_BUILD={build:016x}");
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        // A snapshot's part is one case of a batch, and the generation it
        // states one field of a part: boxed, a batch of events carries one
        // pointer for it and not the generation's own size.
        .boxed(".smg.policy.v1.ReplicationSnapshot.generation")
        // proto3 `optional` needs the flag below protoc 3.15, the oldest the
        // repository's build scripts run under.
        .protoc_arg("--experimental_allow_proto3_optional")
        // Every generated message, enum and oneof is non-exhaustive, so a
        // later wire field, value or case breaks no host's build: a host
        // builds a message from its default and matches with a rest arm.
        .type_attribute(".", "#[non_exhaustive]")
        .compile_protos(&build_id::PROTOS, &["contracts"])?;
    Ok(())
}
