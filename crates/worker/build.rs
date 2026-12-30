//! Copies the proto under `OUT_DIR` and prints that dir, which cargo passes to direct dependents as
//! `DEP_SMG_WORKER_PROTO_DIR`; a source-tree path would not follow moves.

use std::{env, fs, io, path::PathBuf};

const PROTO: &str = "proto/common.proto";

fn main() -> io::Result<()> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed={PROTO}");
    let out_dir = env::var_os("OUT_DIR").ok_or_else(|| io::Error::other("OUT_DIR is not set"))?;
    let proto_dir = PathBuf::from(out_dir).join("proto");
    fs::create_dir_all(&proto_dir)?;
    let copy = proto_dir.join("common.proto");
    fs::copy(PROTO, &copy)
        .map_err(|e| io::Error::new(e.kind(), format!("{PROTO} to {}: {e}", copy.display())))?;
    println!("cargo::metadata=dir={}", proto_dir.display());

    // proto3 `optional` needs the flag below protoc 3.15, the oldest the repository's build scripts
    // run under.
    #[cfg(feature = "proto")]
    {
        println!("cargo::rerun-if-env-changed=PROTOC");
        prost_build::Config::new()
            .protoc_arg("--experimental_allow_proto3_optional")
            .compile_protos(&[PROTO], &["proto"])?;
    }
    Ok(())
}
