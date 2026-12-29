fn main() -> Result<(), Box<dyn std::error::Error>> {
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
    println!("cargo:rerun-if-changed=proto/realtime.proto");

    // Both passes map the shared package to `crate::common_proto`; without it, a pass would write a
    // copy of the shared messages.

    // Run before pass 2 so the full scheduler output wins over the extern stub this pass emits for
    // the imported package.
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .extern_path(
            ".tokenspeed.grpc.scheduler",
            "crate::tokenspeed_scheduler::tokenspeed_proto",
        )
        .extern_path(".smg.grpc.common", "crate::common_proto")
        .codec_path("crate::codec::SizedProstCodec")
        .type_attribute(
            ".smg.sglang.managed.v1.Capabilities",
            "#[derive(serde::Serialize, serde::Deserialize)] #[serde(default)]",
        )
        .bytes(".smg.grpc.realtime.v1.AudioAppend.pcm")
        .protoc_arg("--experimental_allow_proto3_optional")
        .compile_protos(
            &[
                "proto/tokenspeed_encoder.proto",
                "proto/sglang_encoder.proto",
                "proto/sglang_epd.proto",
                "proto/realtime.proto",
            ],
            &["proto", wire.as_str()],
        )?;

    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .extern_path(".smg.grpc.common", "crate::common_proto")
        // The inline tensor payloads are `Bytes` so every clone of a request shares the tensor
        // instead of copying it.
        .bytes(".tokenspeed.grpc.scheduler.TensorData.inline")
        .bytes(".vllm.grpc.engine.TensorData.inline")
        .bytes(".sglang.grpc.scheduler.TensorData.data")
        .bytes(".trtllm.MultimodalInput.image_data")
        .boxed(".sglang.grpc.scheduler.GenerateRequest.mm_inputs")
        .boxed(".sglang.grpc.scheduler.GenerateRequest.media_identity")
        .boxed(".sglang.grpc.scheduler.GenerateRequest.cache_partition")
        .codec_path("crate::codec::SizedProstCodec")
        .type_attribute("GetModelInfoResponse", "#[derive(serde::Serialize)]")
        .type_attribute(
            "vllm.grpc.engine.GetServerInfoResponse",
            "#[derive(serde::Serialize)]",
        )
        .type_attribute(
            "vllm.grpc.engine.RepetitionDetectionParams",
            "#[derive(serde::Deserialize)] #[serde(default)]",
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
