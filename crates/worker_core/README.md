# smg-worker-core

Pure worker wire types, settings, and label primitives shared across the SMG workspace without the worker runtime.

## Why this crate exists

`smg-worker` builds both the worker wire types and the runtime (registry, health manager, load monitor, gRPC/ZMQ connectors, and `proto/common.proto` codegen). Crates that only read or write worker wire types (`openai-protocol`, `smg-external-router`) depend on `smg-worker-core` directly so their builds do not wait on `smg-worker`'s build script, protobuf compilation, or runtime feature unification.

`smg-worker` depends on this crate and re-exports every public module and type at its original path, so existing `smg_worker::*` imports keep working unchanged.

## Features

| Feature | What it adds | Pulls in |
|---|---|---|
| none | The worker wire types, settings, endpoint parser, overload thresholds, label vocabulary, and KV-event port value types. | `bitflags`, `schemars`, `serde`, `serde_json`, `serde_with`, `url` |
| `axum` | `IntoResponse` implementations for admin result types (`FlushCacheResult`, `ProfileResult`). | `axum` |
| `metrics` | Bounded label interning (`BoundedLabels`, `intern_model_label`) and per-thread metric handle caches (`metrics::handles`). | `dashmap`, `rustc-hash` |
| `runtime` | Self-hosting and prefill bootstrap capabilities. | |
| `workflow` | Runtime detection, probing and discovery capabilities. | `runtime` |
| `test-util` | Internal thread-local hooks used by `smg-worker` tests. | |

`tests/default_layer.rs` keeps the default feature set empty at those six crates and verifies that no feature links `openai-protocol`.
