# gRPC router stress bed (CPU only)

A repeatable stress test of the gateway's gRPC request path with no GPU and
no engine: the release gateway (`cache_aware`, KV events on) in front of
`mock-worker --engine realistic` gRPC engines, driven by an open-loop client,
with the gateway's CPU per request and per streamed frame, its memory before
and after each cell with the slope over the cell, its allocation sites, and
the client's latency percentiles and error counts as the output. It answers
the question "what does the router itself cost, and where does it clone,
allocate and copy" for eight traffic shapes.

## Pieces

| file | what |
|---|---|
| `bed.sh up\|down\|status` | the fleet (12 realistic gRPC engines with KV events, an admin API) and the gateway, registered and probed; with `FLEET=prefill-decode` a prefill fleet (`PREFILL_WORKERS`, bootstrap ports, a 1 ms prompt-side answer) and a decode fleet (`WORKERS`, `--max-running` and the `max_running_requests` label at `DECODE_WINDOW`) registered with their roles, the gateway's prefill in-flight bound at `PREFILL_WINDOW`, the prefill pool under `GW_POLICY` and the decode pool under `DECODE_POLICY` (a load policy, `power_of_two`, unless named); with `FLEET=http` the same fleet on the mock's HTTP wire behind the gateway's HTTP regular path; the gateway can be pinned to a cpu list and runs in its own transient systemd user scope when available, so its cgroup memory can be sampled |
| `stress_load` (bin of `crates/mock_worker`) | the client, open loop or closed loop: `--mode chat\|tools\|responses\|image\|messages\|embeddings`, `--json-schema`, `--stream`, `--rate` (or `--closed-loop N`: N callers, each sending its next request when its last one ended; with `--conversation-turns T` each caller holds a conversation of T turns that carry the turns before them, each answered by an assistant message the client makes), deterministic prompts with shared heads, tenants, tool-heavy conversations, `previous_response_id` chains, inline images; TTFB/TTFT/e2e percentiles, frames and inter-frame gaps, status and error counts, the share of a conversation's turns that went to the worker of the turn before (read off `x-smg-routed-worker-id`, which the gateway sends only under `--debug-headers`: start the bed with `GW_ARGS=--debug-headers`) |
| `cell.sh <name> -- <client args>` | one cell: the sampler on the gateway, the client pinned elsewhere, optional `perf record -g` and heap-profile windows inside the sampled window, the metrics before and after |
| `sample.py` | once a second: the gateway's CPU time, RSS (anon/file), threads, fds, cgroup `memory.current`/anon, and every 5 s the allocator gauges and request counters from `/metrics` |
| `run_all.sh [family ...]` | the matrix below, each family on a bed of its own, cells interleaved and repeated |
| `report.py <run dir> [--bounds bounds.toml]` | the tables: CPU ms/request, CPU us/frame, cores, latency percentiles, anon RSS start/end with its slope over the window and over the window's second half (MB/min; the second half's is the steady-state slope the verdict judges, past the warm-up growth), peak RSS, jemalloc live bytes, shed counts; the mean over repeats; and, with bounds, the verdict: a cell outside its bounds, or not reporting a bounded figure, is named with the figure and the bound, and the report exits 3 (2 when the bounds file names a figure the report does not judge) |
| `bounds.toml` | the nightly's bounds per cell (failed and shed counts, the steady-state anon RSS slope, CPU ms/request, TTFT and e2e p99, peak RSS), set from the recorded nights under the nightly's configuration, as the file's header says; `run_all.sh` judges a run against it when `BOUNDS` names the file, as the nightly workflow does, so the nightly is red on a leak, a slower path or new shedding, not only on a bed that failed to run |
| `perf_sites.py` | folds `perf script` output into top self symbols, the share of cycles in the allocator / memcpy / `Clone` impls, and the sites behind them (first frame outside the allocator or libc, with its caller) |
| `heap_sites.py` | diffs two jemalloc heap profiles (`POST /heap_profile` at the window's start and end, `prof_accum:true`) into allocation sites by bytes and by objects, unbiased for the sampling interval, symbolized with `addr2line` |
| `gen_images.py`, `gen_tenants.py` | the 4 MB noise PNGs of the image family and the 200-tenant rate-limit YAML |

## Families (`run_all.sh`)

| family | cells | what it stresses |
|---|---|---|
| `unary` | 1k / 3k / 5k req/s, 64-token prompts, 8 output tokens | the per-request path: parse, template, tokenize, select, dispatch, assemble |
| `stream` | 500 / 1,500 req/s x 64-token SSE streams | the per-frame path: chunk decode, SSE framing, inter-frame gaps |
| `idle`, `idle-default` | 10,000 streams opened against frozen engines, held 30 s, then released (`--max-concurrent-requests 20000`, and the default admission bound) | memory per open stream; shedding at the default bound |
| `long` | 32k and 128k-token prompts at 50 req/s | the clone and copy cost of big bodies, tokenizer throughput |
| `image-router`, `image-worker` | 4 MB inline PNGs at 100 req/s, media preprocessed by the gateway or passed to the worker (needs `LLAVA_TOKENIZER`, a `llava-hf` model directory) | media decode, pixel buffers, body copies |
| `tenants` | 1k req/s over 200 header-resolved tenants with per-tenant limits | tenant resolution and rate-limit accounting |
| `tools` | 500 req/s of 10-turn tool conversations with 8 schemas, unary and streaming, `--tool-call-parser qwen3` | template rendering of tools, tool-call parsing |
| `responses` | 500 req/s of `previous_response_id` chains of 10 (`store: true`, memory backend) | the response store |

Each cell is 120 s after a 10 s warm-up, repeated 3 times, interleaved with
its family's other cells; the second repeat carries a 30 s `perf record -g`
of the gateway. With `HEAP_LG_SAMPLE=<n>` every family runs once more (60 s cells; the idle
cells keep their 20 s opening window) on a gateway built with `--features jemalloc-profiling` and started with
profiling on, and `heap_sites.py` turns the two dumps into allocation sites.

## Running it

```bash
cargo build --release -p smg -p mock-worker --bin smg --bin mock-worker --bin stress_load
TOKENIZER=Qwen/Qwen3-0.6B GW_CORES=0-7 MOCK_CORES=8-23 GEN_CORES=24-39 \
  scripts/bench/grpc_stress/run_all.sh unary stream
python3 scripts/bench/grpc_stress/report.py target/grpc-stress
perf script -i target/grpc-stress/cells/stream-s500-r2/perf.data | scripts/bench/grpc_stress/perf_sites.py
```

For readable profiles build the gateway with frame pointers and line tables
(`RUSTFLAGS="-C force-frame-pointers=yes" CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`,
and `CFLAGS=-fno-omit-frame-pointer` for the allocator), as the nightly
workflow does. The numbers are comparable only between runs on the same host
with the same pinning; compare a change against `main` by running both
binaries through the same cells, interleaved.

Ports: gateway 29600, metrics 29601, admin 29609, workers 29610 and up
(override with `GW_PORT`, `PROM_PORT`, `ADMIN_PORT`, `MOCK_BASE`); the prefill-decode
fleet adds the prefill engines after the decode engines, their bootstrap ports after
those, and the prefill fleet's admin API at 29608 (`PREFILL_BASE`, `BOOTSTRAP_BASE`,
`PREFILL_ADMIN_PORT`).
