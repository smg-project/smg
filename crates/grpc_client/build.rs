fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The shared messages' file belongs to the worker crate, whose build script exports its
    // directory.
    let wire = std::env::var("DEP_SMG_WORKER_PROTO_DIR").map_err(|e| {
        format!("DEP_SMG_WORKER_PROTO_DIR, the worker crate's proto directory: {e}")
    })?;

    println!("cargo:rerun-if-changed=proto/sglang_epd.proto");
    println!("cargo:rerun-if-changed=proto/sglang_encoder.proto");
    println!("cargo:rerun-if-changed={wire}/common.proto");
    println!("cargo:rerun-if-changed=proto/sglang_scheduler.proto");
    println!("cargo:rerun-if-changed=proto/tokenspeed_scheduler.proto");
    println!("cargo:rerun-if-changed=proto/tokenspeed_encoder.proto");
    println!("cargo:rerun-if-changed=proto/vllm_engine.proto");
    println!("cargo:rerun-if-changed=proto/trtllm_service.proto");
    println!("cargo:rerun-if-changed=proto/mlx_engine.proto");

    // The worker crate generates the shared message types; `lib.rs` re-exports its module as
    // `common_proto`. Both passes map the shared package to that path: without it, a pass would
    // write a copy of the shared messages.

    // Pass 1: the EPD encoder proto reuses tokenspeed scheduler message types
    // (MultimodalInputs/TensorData), so the scheduler package is mapped to its already-defined
    // module, not a (nonexistent) sibling one. Run BEFORE pass 2 so the full scheduler output
    // wins over the extern stub this pass emits for the imported package.
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .extern_path(
            ".tokenspeed.grpc.scheduler",
            "crate::tokenspeed_scheduler::tokenspeed_proto",
        )
        .extern_path(".smg.grpc.common", "crate::common_proto")
        // The Encode RPC carries the same pixel tensor as the scheduler's Generate: the same
        // sized codec (see `crate::codec`).
        .codec_path("crate::codec::SizedProstCodec")
        .type_attribute(
            ".smg.sglang.managed.v1.Capabilities",
            "#[derive(serde::Serialize, serde::Deserialize)] #[serde(default)]",
        )
        .protoc_arg("--experimental_allow_proto3_optional")
        .compile_protos(
            &[
                "proto/tokenspeed_encoder.proto",
                "proto/sglang_encoder.proto",
                "proto/sglang_epd.proto",
            ],
            &["proto", wire.as_str()],
        )?;

    // Pass 2: the engine protos.
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .extern_path(".smg.grpc.common", "crate::common_proto")
        // The inline tensor payloads are `Bytes`: every clone of a request that carries a
        // multi-megabyte pixel tensor (a retry attempt's, a disaggregated side's) shares it
        // instead of copying it. The wire encoding is the same `bytes` field.
        .bytes(".tokenspeed.grpc.scheduler.TensorData.inline")
        .bytes(".vllm.grpc.engine.TensorData.inline")
        .bytes(".sglang.grpc.scheduler.TensorData.data")
        // The TRT-LLM raw image files are `Bytes` for the same reason: the frame already holds
        // each file as `Bytes`, so the request shares it.
        .bytes(".trtllm.MultimodalInput.image_data")
        // The SGLang request's two optional multimodal messages are 768 of its 1,232 bytes, and a
        // text request leaves both unset. Boxed, the request is 480 bytes, and so is every copy a
        // generate call holds across its await: the future the dispatch boxes per request drops an
        // allocator size class on every path. The wire encoding is the same; a multimodal request
        // allocates each present message once.
        .boxed(".sglang.grpc.scheduler.GenerateRequest.mm_inputs")
        .boxed(".sglang.grpc.scheduler.GenerateRequest.media_identity")
        // Boxed, the cache partition is 8 bytes of the request, not 48 (two strings); most
        // requests leave it unset.
        .boxed(".sglang.grpc.scheduler.GenerateRequest.cache_partition")
        // Each message is encoded into a buffer reserved to its length once (see
        // `crate::codec`), not into one that doubles under a tensor.
        .codec_path("crate::codec::SizedProstCodec")
        .type_attribute("GetModelInfoResponse", "#[derive(serde::Serialize)]")
        // Some ServerInfo protos contain prost_types::{Struct, Timestamp};
        // those are handled separately at the wrapper layer.
        .type_attribute(
            "vllm.grpc.engine.GetServerInfoResponse",
            "#[derive(serde::Serialize)]",
        )
        .type_attribute(
            "trtllm.GetServerInfoResponse",
            "#[derive(serde::Serialize)]",
        )
        .type_attribute(
            "mlx.grpc.engine.GetServerInfoResponse",
            "#[derive(serde::Serialize)]",
        )
        .protoc_arg("--experimental_allow_proto3_optional")
        .compile_protos(
            &[
                "proto/sglang_scheduler.proto",
                "proto/vllm_engine.proto",
                "proto/trtllm_service.proto",
                "proto/mlx_engine.proto",
                "proto/tokenspeed_scheduler.proto",
            ],
            &["proto", wire.as_str()],
        )?;

    Ok(())
}
