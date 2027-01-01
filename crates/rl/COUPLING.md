# Coupling contract with model_gateway (M1)

The RL crate may touch the gateway only through the surfaces below. Any PR
that adds a surface must update this file.

| # | Surface | model_gateway file | Notes |
|---|---|---|---|
| (a) | `RlWorkerView` read-only registry view | `src/rl_adapter.rs`, `src/lib.rs` | `RegistryRlView` over `WorkerRegistry::{get_all,get,get_id_by_url}`; hands the RL crate each HTTP worker's negotiated client through `Worker::{http_client_handle_if_initialized,http_client}`, the same client the gateway's admin ops use, so control calls inherit the worker's HTTP version, TLS identity and roots, and pool tuning; `lib.rs` declares `pub mod rl_adapter;`; for gRPC/ZMQ workers it borrows a control client from `WorkerHttpClientCache::get(&spec.http_pool, false)` (`AppContext.worker_client_cache`) and reads the `rl.control_url` label (`CONTROL_URL_LABEL`), resolving wildcard hosts with `smg_rl::resolve_control_url` |
| (a) | `RlControlCalls` on `RlWorkerInfo.control_calls` | `src/rl_adapter.rs` | `EngineConnectionControl` for a TokenSpeed ZMQ worker: reaches the worker's client through the gateway's `get_backend_client` at call time and runs `ZmqEngineClient::rl_control_ranks` (`BackendClient::Zmq`), reporting confirmed DP ranks through `call_ranks`; used by the proxy and the fan-out for a worker without a `control_url` |
| (a) | `CacheFlushHook` on `RlState` and `RlWorkerView::dp_rank_urls` | `src/server.rs`, `src/app_context.rs`, `src/rl_adapter.rs` | wired in `AppContextBuilder::build()` via `server::rl_flush_hook` (`clear_flushed_caches`, shared with `POST /flush_cache`) to clear local policy/Grand Central prefix caches (live and shadow copies) and notify a remote Grand Central controller after a 2xx, mixed-rank ZMQ reply where any rank succeeded (clearing only confirmed DP ranks when attributed), timed-out, failed-after-connect (HTTP 502 on dropped connection or 2xx body read, ZMQ `CallFailure::Failed`), or cancelled in-flight RL `flush_cache`, `release_memory_occupation` (empty body, or `"tags"` omitted, `null`, empty, or containing `"kv_cache"`), `POST reset_prefix_cache`, `POST sleep` (level omitted, 1, or 2; direct ZMQ rejects explicit query `level` pre-dispatch), or `POST update_weights_*` call unless the last `"flush_cache"` value is `false`; `RegistryRlView::dp_rank_urls` expands DP sibling ranks in O(1) via `RoutingSnapshot::ranks_at`; cleanup failures warn naming affected workers and increment `smg_rl_cache_cleanup_failures_total` |
| (d) | `AppContext.rl: Option<Arc<RlState>>` | `src/app_context.rs` | built in `AppContextBuilder::build()` when `router_config.rl.enabled` |
| (d) | route mount | `src/server.rs` `build_app` | `nest("/v1/rl", smg_rl::router(..))` under `apply_control_plane_auth` |
| (d) | metrics HELP registration | `src/observability/metrics.rs` | `smg_rl::init_rl_metrics()` |
| (d) | config + flags | `src/config/{types,builder,validation}.rs`, `src/cli/mod.rs`, `src/cli/configure.rs`, `bindings/python/src/smg/router_args.py`, `bindings/python/src/lib.rs` | `RouterConfig.rl`, three CLI flags |
| (d) | manifests | `model_gateway/Cargo.toml`, `bindings/python/Cargo.toml` | `smg-rl` pulled in via `workspace = true` (router crate and the pyo3 bindings crate) |

Test-only files that the mount also touches, none of them a new surface:
`model_gateway/integration/tests/http/rl_control_plane_test.rs` (gateway-level `/v1/rl` tests),
`model_gateway/test_harness/src/mock_worker/mod.rs` (engine-native RL routes on the
mock), and the `#[cfg(test)]` `AppContext { .. }` literal in
`src/app_context.rs`, which gains `rl: None`
because the struct grew a field. The gateway-level test relies on
`TestRouterConfig` disabling health checks, so the mock stopped mid-test
stays registered and the fan-out still targets it.

Gateway-side changes that carry RL data but are not crate couplings (the RL
crate does not call into them; they exist so the data plane reports what the
control plane changed): the client crate's label conversions
(`crates/grpc_client/src/engine_labels.rs`), which the gateway's dispatch
client asks, lift `rl.control_url` and the `rl.*` capability keys from
TokenSpeed gRPC server info into worker labels (`TOKENSPEED_GRPC_KEYS`);
`src/routers/grpc/proto_wrapper.rs`,
`src/routers/grpc/common/response_formatting.rs` (`effective_weight_version`),
`src/routers/grpc/regular/{processor,streaming}.rs` and
`src/routers/grpc/pipeline.rs` carry the engine-reported
`meta_info.weight_version`; `src/routers/grpc/router.rs` and
`src/routers/grpc/pipeline.rs` give slime's model-less single-prompt
`/generate` SGLang's shape; `src/routers/http/router.rs` (with
`crates/protocols/src/generate.rs`) stops forwarding the wildcard `model`
placeholder. `model_gateway/integration/tests/http/rl_tokenspeed_control_endpoint_test.rs`
registers a TokenSpeed gRPC mock through `POST /workers`, drives it through
`/v1/rl` via the control endpoint its server info advertised, and checks the
version and the shape the gRPC `/generate` path reports.

Wire types are not a gateway coupling: they live in `crates/protocols/src/rl.rs`
(`openai_protocol::rl`) next to the `/workers` types, and
`clients/openapi-gen/src/lib.rs` lists the `/v1/rl/*` paths as
`RL_CONTROL_PLANE_ROUTES`; the gateway's route-list test reads that list
against `router` here.

## Why the proxy is separate

`crates/rl/src/proxy.rs` re-implements header selection and a bounded body
read rather than calling the data-plane proxy in `routers/http/router.rs`.
The mechanism overlaps; the policy is deliberately different and is what
makes this a control plane:

| Concern | Data-plane proxy | RL proxy |
|---|---|---|
| Retry | `RetryExecutor` per router config | none: a refit is not idempotent |
| Streaming | SSE relayed through a bounded channel | none: control routes answer once |
| Breaker and load accounting | `WorkerLoadGuard`, breaker outcome recorded | none: an engine that is paused or refitting must not trip inference routing |
| Over-cap body | reject with 502 `upstream_response_too_large` | keep the first 1 MiB and flag `body_truncated` |
| Deadline | `request_timeout_secs` on the worker client | `--rl-control-timeout-secs` applied per request on the same client |
| Failure of one target | one request, one status | 207 with every outcome and `failed[]` |
| Forwarded request headers | the router allow-list | `x-request-id`, `traceparent`, `tracestate` only; caller `authorization` never forwarded |

The workspace already compiles with `lto = "fat"` and `codegen-units = 1`,
so the duplicated loop costs nothing at runtime. The shared mechanism (the
header allow-list and one bounded reader for the four readers now in the
tree) is tracked in #2489.

Not touched: policies, routers, worker trait, response pipeline (M2).
