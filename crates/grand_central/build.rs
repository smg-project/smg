#[cfg(not(feature = "protocol"))]
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
}

#[cfg(feature = "protocol")]
mod build_id;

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
        .boxed(".smg.policy.v1.ReplicationSnapshot.generation")
        .boxed(".smg.policy.v1.ReplicationSnapshot.rate_limits")
        .boxed(".smg.policy.v1.Decision.refusal")
        .boxed(".smg.policy.v1.Decision.peer_source")
        // proto3 `optional` needs the flag below protoc 3.15, the oldest the
        // repository's build scripts run under.
        .protoc_arg("--experimental_allow_proto3_optional")
        // Every generated type is non-exhaustive, so a later wire field, value or case breaks no
        // host's build.
        .type_attribute(".", "#[non_exhaustive]")
        .compile_protos(&build_id::PROTOS, &["contracts"])?;
    Ok(())
}
