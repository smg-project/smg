use smg_worker::identity::basic::ConnectionMode;

use super::*;

type Case = (
    Mode,
    WorkerSelectionMode,
    ExecutionPlanKind,
    bool,
    &'static str,
    &'static [RoutingPool],
    WorkerType,
);

#[test]
fn mode_maps_to_stage_params() {
    let cases: [Case; 3] = [
        (
            Mode::Regular,
            WorkerSelectionMode::Regular,
            ExecutionPlanKind::Single,
            false,
            "grpc",
            &[RoutingPool::GrpcPipelineRegular],
            WorkerType::Regular,
        ),
        (
            Mode::PrefillDecode,
            WorkerSelectionMode::PrefillDecode,
            ExecutionPlanKind::PrefillDecode,
            true,
            "grpc_pd",
            &[RoutingPool::GrpcPrefill, RoutingPool::GrpcDecode],
            WorkerType::Prefill,
        ),
        (
            Mode::EncodePrefillDecode,
            WorkerSelectionMode::EncodePrefillDecode,
            ExecutionPlanKind::EncodePrefillDecode,
            false,
            "grpc_epd",
            &[
                RoutingPool::GrpcEncode,
                RoutingPool::GrpcPrefill,
                RoutingPool::GrpcDecode,
            ],
            WorkerType::Encode,
        ),
    ];
    for (m, ws, pk, inject, rt, pools, pixels) in cases {
        assert_eq!(m.worker_selection(), ws, "worker_selection {m:?}");
        assert_eq!(m.plan_kind(), pk, "plan_kind {m:?}");
        assert_eq!(m.inject_pd_metadata(), inject, "inject_pd_metadata {m:?}");
        assert_eq!(
            m.plan_settings(),
            PlanSettings {
                inject_pd_metadata: inject,
                plan_kind: pk,
            },
            "plan_settings {m:?}"
        );
        assert_eq!(m.router_type(), rt, "router_type {m:?}");
        assert_eq!(
            m.multimodal_wire_pools(),
            pools,
            "multimodal_wire_pools {m:?}"
        );
        assert_eq!(m.pixels_go_to(), pixels, "pixels_go_to {m:?}");
    }
}

#[test]
fn grpc_mode_maps_connection_and_routing_modes() {
    let routing_modes: [(&str, RoutingMode, Option<Mode>); 6] = [
        (
            "regular",
            RoutingMode::Regular {
                worker_urls: Vec::new(),
            },
            Some(Mode::Regular),
        ),
        (
            "prefill_decode",
            RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: None,
                decode_policy: None,
            },
            Some(Mode::PrefillDecode),
        ),
        (
            "encode_prefill_decode",
            RoutingMode::EncodePrefillDecode {
                encode_urls: Vec::new(),
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
            Some(Mode::EncodePrefillDecode),
        ),
        (
            "openai",
            RoutingMode::OpenAI {
                worker_urls: Vec::new(),
            },
            None,
        ),
        (
            "anthropic",
            RoutingMode::Anthropic {
                worker_urls: Vec::new(),
            },
            None,
        ),
        (
            "gemini",
            RoutingMode::Gemini {
                worker_urls: Vec::new(),
            },
            None,
        ),
    ];

    for (connection_mode, expects_grpc_pipeline) in [
        (ConnectionMode::Http, false),
        (ConnectionMode::Grpc, true),
        (ConnectionMode::Zmq, true),
    ] {
        for (name, mode, expected_when_grpc_pipeline) in &routing_modes {
            let cfg = RouterConfig {
                connection_mode,
                mode: mode.clone(),
                ..RouterConfig::default()
            };
            let expected = if expects_grpc_pipeline {
                *expected_when_grpc_pipeline
            } else {
                None
            };
            assert_eq!(
                grpc_mode(&cfg),
                expected,
                "connection_mode={connection_mode:?} routing_mode={name}"
            );
        }
    }
}
