# smg-grpc-servicer

gRPC servicer implementations for LLM inference engines. Supports vLLM, MLX, TokenSpeed, and SGLang.

## Installation

For vLLM:

```bash
pip install smg-grpc-servicer[vllm]
```

For MLX:

```bash
pip install smg-grpc-servicer[mlx]
```

For TokenSpeed, install the TokenSpeed runtime first, then install the servicer bridge:

```bash
pip install smg-grpc-servicer
```

For SGLang:

```bash
pip install smg-grpc-servicer[sglang]
```

Prepared-input SGLang EPD (`SMG_SGLANG_EPD=1`) uses the same `[sglang]` extra (no
separate extra is required) together with a compatible SGLang engine and matching
`smg`, `smg-grpc-proto`, and `smg-grpc-servicer` builds (when installing from a
source checkout prior to a PyPI release, install `./bindings/python` or the
matching `smg` wheel, `./crates/grpc_client/python`, and `./grpc_servicer[sglang]`
— or `./grpc_servicer` into an environment that already has a source-installed
SGLang with `pyzmq>=25.0.0` and `msgspec>=0.18.0`).

## Usage

### vLLM

```bash
vllm serve meta-llama/Llama-2-7b-hf --grpc
```

#### Opting into vLLM NIXL Push for prefill and decode

SMG keeps `NixlConnector` on the sequential Pull path by default. To use
Push with vLLM 0.35, configure **both** engines with `NixlPushConnector`.
Use distinct engine IDs, the same tensor parallel size, PP=1 and DP=1.
Set `VLLM_NIXL_SIDE_CHANNEL_HOST` to an IPv4 address or hostname reachable
from the peer and set `VLLM_NIXL_SIDE_CHANNEL_PORT` on each worker. These
are NIXL endpoints, separate from the inference and bootstrap addresses.

For example, run each worker with its corresponding `--kv-transfer-config`.

```sh
# Prefill
export VLLM_NIXL_SIDE_CHANNEL_HOST=p.example.org VLLM_NIXL_SIDE_CHANNEL_PORT=5600
# --kv-transfer-config '{"kv_connector":"NixlPushConnector","kv_role":"kv_producer","engine_id":"p"}'

# Decode (on the second host)
export VLLM_NIXL_SIDE_CHANNEL_HOST=d.example.org VLLM_NIXL_SIDE_CHANNEL_PORT=5600
# --kv-transfer-config '{"kv_connector":"NixlPushConnector","kv_role":"kv_consumer","engine_id":"d"}'
```

With matching SMG servicer, proto and gateway builds, gRPC discovers
the connector, engine ID, side channel and parallel sizes through
`GetServerInfo`. The servicer also recognizes vLLM's `NixlConnector` with
`kv_connector_extra_config.transfer_mode` set to `push`.
For HTTP, declare the effective connector and the endpoint explicitly
at registration. These fields describe the prefill worker at TP=8.

```json
{
  "kv_connector": "NixlPushConnector",
  "kv_role": "kv_producer",
  "kv_engine_id": "p",
  "labels": {
    "nixl_side_channel_host": "p.example.org",
    "nixl_side_channel_port": "5600",
    "nixl_tp_size": "8",
    "nixl_pp_size": "1"
  }
}
```

Use `kv_consumer`, `d` and `d.example.org` on decode. Pair workers of the
same tensor parallel size. A mixed Push/Pull pair, mismatched widths or a
missing endpoint fails before dispatch, even with pairing checks off.
Refresh explicit registration settings after a restart or topology change.
If the gRPC servicer warns that its binding or stubs omit coordinates,
upgrade the named package or register all four `nixl_*` labels explicitly.
The live gRPC report must still identify the connector, role and engine ID.
Explicit labels cannot override a reported parallel size. Re-register a
gRPC worker to change its configured width. After a restart, SMG keeps
the worker out of placement until it can confirm its transfer settings.

Use a single text prompt and one sample per request. HTTP supports
`/v1/completions` and `/v1/chat/completions`. On a Push-only pool, both
transports reject client `kv_transfer_params`, prompt embeddings, media
and multiple samples before dispatch. When a model has both Push and Pull
pairs, SMG excludes Push workers from selection, context checks and
retries for these requests. HTTP Pull sends batched prompts and multiple
samples directly to decode so each prompt owns its KV blocks. SMG removes
caller-provided KV handoffs for these requests. A retry needs another
eligible decoder.

SMG sends both Push requests concurrently with a fresh request ID and
transfer ID per attempt. vLLM matches by base request ID and decode
registers its blocks directly with prefill. A confirmed prefill failure
cancels decode. If the gRPC client leaves while decode is queued or
uploading, SMG cancels the call. Once HTTP/2 accepts the full decode
request, SMG defers the abort until the first response item or the abort
deadline, even if the response headers are still pending.

`smg_pd_kv_connector_mode_total{mode="nixl_push"}` counts dispatched
pair attempts, including retries. Verify external KV tokens and NIXL
bytes on the workers before comparing latency. Engine-side cleanup of
outstanding registrations and blocks depends on vLLM's timeouts.

On the vLLM 0.35 CUDA test lane, `e2e_test/router/test_pd_nixl.py` runs
explicit HTTP and gRPC Push pools alongside the default Pull tests.
The Push cases disable retries and prefix caching. Each checks a retrieval
code and matches the request to a registration, write and successful
receive with positive external tokens on a dedicated TP1 pair.

#### Encoder disaggregation

The Python vLLM servicer accepts opaque `ec_transfer_params_json` on Generate
and returns EC handles and placeholder metadata in the completion, including
encoder-only requests which generate no tokens. EC consumers may receive
pixel-less preprocessed inputs without a remote KV handoff.

Select the Python implementation with `--servicer-impl python` (or
`SMG_VLLM_SERVICER_IMPL=python`); the Rust implementation does not yet carry
this EC contract. Use a matching `smg-grpc-proto` build. Workers advertise
`supports_ec_transfer` through GetServerInfo. Use `--mm-processor inprocess`
on E; its returned media identity preserves the encoder-cache hashes for P/D.

SMG can route these workers directly with `--epd-disaggregation --mm-processing
worker --backend vllm --encode grpc://E:50051 --prefill grpc://P:50052 --decode
grpc://D:50053`. E runs `--mm-processor inprocess`; P and D can keep media
processing off. E returns the expanded prompt and pixel-less media identity
before P runs, and SMG relays P's KV handoff to D. Mooncake consumers advertise
their per-DP EC endpoints through GetServerInfo; PULL EC connectors return
their transfer handles from E instead. Multimodal EPD requests currently
require `n=1`; failed transfers are not replayed onto another P replica.

Image-only reference requests can use multiple E workers within one request.
Register multiple `--encode` workers; `--encode-policy round_robin` distributes
successive images across them (the default policy is consistent hashing).
SMG selects E per image, batches images assigned to the same E, and merges
their metadata and EC handles in the original image order before running P.
Fetching and preprocessing stay on E. Audio/video, mixed-modality requests,
and models whose prompt updates extend beyond their image anchors retain
single-E encoding.

Without `--kv-events-config`, the servicer turns vLLM's ZMQ KV-event publisher
on by itself, under either implementation, before the engine is built, at a
port found free on the host rather than vLLM's fixed default (one per
data-parallel rank), so `SubscribeKvEvents` relays the events a cache-aware
router routes by and workers that share a host do not collide; an explicit
configuration is kept as given, its endpoint and off included, and
`SMG_VLLM_SERVICER_KV_EVENTS=0` leaves the publisher off.

`GenerateRequest.cache_salt` is the request's prefix-cache salt, under either
implementation. Requests with different salts share no cached blocks. A salt
has 1 to 128 characters and none of `@`, `/`, `\` and NUL. The prefix `mm:` is
reserved. The servicer refuses any other salt with `INVALID_ARGUMENT`. The
engine gets the salt verbatim, with one exception: a PD decode side that has
media hashes and no tensors. There it gets `mm:` and a SHA-256 digest of the
salt, if any, and the hashes. The worker advertises
`cache_partition_fields=cache_salt` through `GetServerInfo`.

#### Worker-side multimodal processing (media refs)

By default the smg router fetches and preprocesses images itself and sends
pixel tensors. A vLLM gRPC worker can instead accept media references (URLs)
and run vLLM's own multimodal processor (or, on the Rust request path, smg's
own pipeline with `--mm-processor smg`; see below):

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct --grpc --mm-processor inprocess \
    --allowed-media-domains example.com
```

The `--mm-*` flags come from a vLLM launcher that knows them (it hands an
`MmSettings` to `VllmEngineServicer`), or from this package's general plugin,
which defines them on a gRPC launcher's parser that lacks them: `vllm serve
--grpc` and the stock `python -m vllm.entrypoints.grpc_server` (there the
values also reach a servicer built without the namespace, through the
environment). A flag left out falls back to the matching `SMG_VLLM_MM_*`
variable. Legacy variables log a deprecation line on a launcher that has the
flag; the TurboJPEG policy and download timeout variables remain supported
fallbacks and never log a deprecation warning. A launcher without the flags
(no plugins loaded, a servicer built on its own) takes the variable as its
documented setting and logs nothing. The startup
line `VllmEngineServicer initialized (mm_processor=inprocess, source=flag)` and
the `mm_processor_source` label name where the value came from.

A worker that prepares media itself (`inprocess` or the sidecar) hands a
fetched image to the engine's processor unchanged, so the image costs the
visual tokens the installed engine release counts. The router's own pipeline
sizes an image by the rule of the newest release it follows; a worker on an
older release whose processor sizes a small image by another rule counts that
image differently.

The worker then advertises `mm_processor=inprocess` and `mm_media_ref_schemes`
through `GetServerInfo`; a router with media-reference support forwards
`media_refs` only to workers that advertise, and a router without it ignores the
labels and keeps sending preprocessed tensors. Whatever the processor mode, a
multimodal engine also advertises its resolved `--limit-mm-per-prompt` for
audio, image and video as `mm_item_limits` (`audio=1,image=8,video=2`), so a
router that preprocesses media itself holds requests to the engine's limits,
and its encoder budget as
`mm_encoder_budget` (the `budget of N tokens` of the engine's encoder-cache
start-up line, derived at launch with vLLM's own helper): the most feature
tokens one media item may carry and still be scheduled, so the router refuses
a larger item (a long video sampled at a high rate) with a 400 that names the
item's size and the budget, instead of sending the engine an item it admits
and never schedules. vLLM's `--allowed-media-domains`,
`--allowed-local-media-path`, `--media-io-kwargs`, `--limit-mm-per-prompt` and
`VLLM_*_FETCH_TIMEOUT` govern fetching on the worker; without
`--allowed-media-domains` the worker fetches from any public host the router
forwards. The worker reads that list as the router reads its own, for vLLM's
check of the first URL and for its own check of every redirect: entries are
trimmed and compared case-insensitively (an entry with padding or capitals,
which used to match no host, now matches its host), and an IPv6 address is
listed in brackets (`[2001:db8::1]`). vLLM's check wants the first URL to spell
an IPv6 address as the entry does; on redirects any spelling of the address
matches. A list whose entries are all blank still refuses every host. A media
URL whose host carries an IPv6 zone ID (`[fe80::1%25eth0]`) is refused, as on
the router, and an entry with one is ignored with a warning. A media URL that
names or resolves to a loopback, link-local or
private address is refused on the worker as on the router, redirects included,
unless `--mm-allow-private-media-hosts` (the sidecar's
`--allow-private-media-hosts`, or `SMG_MM_ALLOW_PRIVATE_MEDIA_HOSTS=1`) is set
for a deployment whose media origin is internal.
Related knobs: `--mm-max-inflight` (`SMG_VLLM_MM_MAX_INFLIGHT`, default 64)
bounds concurrent media jobs; `--mm-max-items` (`SMG_VLLM_MM_MAX_ITEMS`, unset
by default) overrides the model's per-modality reference limits;
`--mm-max-item-bytes` (`SMG_VLLM_MM_MAX_ITEM_BYTES`, default 32 MiB) caps inline
`data:` payloads; `SMG_VLLM_MM_MAX_VIDEO_FRAMES` (env only for now; default 0,
meaning vLLM's own `--media-io-kwargs` decide) caps the frames a video is
sampled to, so long clips stay bounded. All nine flag-backed settings are
validated when the servicer starts, whatever the processor mode, so a stale
unreadable value fails loudly. Two layers bound an inline item: the router
refuses a `data:` item above its own per-kind input bound
(`SMG_IMAGE_MAX_INPUT_BYTES`, `SMG_VIDEO_MAX_INPUT_BYTES`,
`SMG_AUDIO_MAX_INPUT_BYTES`; default 256 MiB each) with a 400
`media_ref_too_large` before the worker sees it, and the worker refuses one
above `--mm-max-item-bytes` with a message that names the worker as the flag's
owner, which the router relays as a 400 `media_too_large` with the worker's
message alone. With the defaults a 50 MB item clears the router and stops at
the worker's 32 MiB, so that flag is the one to raise; the router's
`--max-payload-size` (default 512 MiB) must also hold the whole request body.

Media URL download budgets can be set with `--mm-fetch-timeout-ms` (images
and audio, default **10000**) and `--mm-video-fetch-timeout-ms` (video,
default **30000**). Both take positive integer milliseconds and cover one
fetch attempt from connection through the last byte, not decoding or inference.
Opt-in retries for transient HTTP fetch failures (per-attempt timeouts,
transient transport/stream errors, and HTTP 408/429/500/502/503/504) can be
configured with `--mm-fetch-max-retries` (non-negative integer, default **0**
to disable retries for backwards compatibility), `--mm-fetch-initial-backoff-ms` (positive
integer milliseconds, default **50**), and `--mm-fetch-max-backoff-ms`
(positive integer milliseconds `>=` initial backoff, default **5000**), using
exponential backoff with jitter. Set them on the process that downloads the
media:

- **Router preprocessing** (shared by vLLM, SGLang and TokenSpeed): the Rust
  and Python router CLIs accept these flags, with environment fallbacks
  `SMG_MM_FETCH_TIMEOUT_MS`, `SMG_MM_VIDEO_FETCH_TIMEOUT_MS`,
  `SMG_MM_FETCH_MAX_RETRIES`, `SMG_MM_FETCH_INITIAL_BACKOFF_MS`, and
  `SMG_MM_FETCH_MAX_BACKOFF_MS`.
- **vLLM Rust worker**, `--servicer-impl rust --mm-processor smg`: the same
  flags use `SMG_VLLM_MM_FETCH_TIMEOUT_MS`,
  `SMG_VLLM_MM_VIDEO_FETCH_TIMEOUT_MS`, `SMG_VLLM_MM_FETCH_MAX_RETRIES`,
  `SMG_VLLM_MM_FETCH_INITIAL_BACKOFF_MS`, and
  `SMG_VLLM_MM_FETCH_MAX_BACKOFF_MS` as environment fallbacks.
- **SGLang Rust media worker** (`SMG_SGLANG_MM_PROCESSOR=smg`) and **managed
  EPD encoder**: configured via `SMG_SGLANG_MM_FETCH_TIMEOUT_MS`,
  `SMG_SGLANG_MM_VIDEO_FETCH_TIMEOUT_MS`, `SMG_SGLANG_MM_FETCH_MAX_RETRIES`,
  `SMG_SGLANG_MM_FETCH_INITIAL_BACKOFF_MS`, and
  `SMG_SGLANG_MM_FETCH_MAX_BACKOFF_MS`, falling back to the corresponding
  `SMG_MM_FETCH_*` variables when unset or blank.

An explicit flag takes precedence over its environment variable. Unset
values retain the defaults above. These settings do not change downloads
performed by vLLM's own `inprocess` or `redis` processors; configure those
through the engine's media loader settings. Default SGLang workers (without
`SMG_SGLANG_MM_PROCESSOR=smg` or managed EPD) and TokenSpeed use the Router's
media pipeline, so set the budgets on the Router for them.

Media the request got wrong as it sent it (a data URL that is malformed or not
base64, a payload that is not the media it claims to be, a URL that does not
parse or names a host the policy refuses, an `fps` or `max_long_side_pixel`
out of range) is a 400 `invalid_multimodal_request`, the media stage's own
code, on the Router's pipeline and the vLLM Rust worker's alike (the hints
reach that worker under `--mm-processor smg` only, which bounds them as the
Router's pipeline does). A fetch that
was attempted and failed is answered under `media_fetch_failed` by whose fault
it is: a host that cannot be resolved, refuses the connection or answers 4xx
is a 400; a host that does not deliver within the budget, answers 5xx or
breaks the transfer is a 502, so a client knows whether to retry. None of
these counts against the worker's circuit breaker, and the Router replays
none of them on another worker, which would meet the same media. The vLLM Rust
worker answers the same way for the media vLLM's own fetcher refuses under
`--mm-processor inprocess`, by where it failed: a reference refused before
the download (a host the policy refuses, a URL or data URL the fetcher does
not take) or bytes that do not decode (an image the loader cannot read, bad
base64) is a 400 `invalid_multimodal_request`; a download the origin refuses
(a 4xx) or redirects to a host the policy refuses is a 400
`media_fetch_failed`; a download over vLLM's size cap or an
inline payload over `--mm-max-item-bytes` is a 400 `media_too_large`. A
timeout, a refused connection or an origin 5xx stays retryable there.

For `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`, the router can preprocess
audio from `/v1/chat/completions` with `--mm-processing router`. Use a vLLM
engine with native `Nemotron3_5TranscribeForConditionalGeneration` support;
the worker's `--mm-processor off` accepts the router's prepared tensors.
SMG downmixes and resamples to 16 kHz, expands each `<|audio|>` placeholder,
and sends padded `audio_signal` rows with their true CPU `audio_signal_length`
values. Mel extraction stays in the model's audio tower. This path supports
`input_audio` and `audio_url` content parts, including multiple clips.
`/v1/audio/transcriptions` serves the model too (not on a PD or EPD router),
as a chat request with the uploaded file in an `input_audio` part. The Rust
worker's `smg` mode still has the audio-reference limitation described below.

On the router side, `--mm-processing` selects `auto` (default: forward when
every registered worker of the model — or, on an EPD router whose encode
workers take references (a push handoff with `supports_ec_transfer`, or the
SGLang prepared-input handoff), every registered encode worker —
advertises `mm_processor` and the model's spec opts in, or every one of those
reference-target workers runs the router's own pipeline, `mm_processor=smg`,
which expands any spec's image or video anchor itself), `router` (always
preprocess) or `worker` (strict: 400 when a request cannot be forwarded, and
`503 no_media_ref_capable_worker` for a model none of whose registered workers
advertises `mm_processor`, answered before any worker is chosen, except a model
with an encode worker among them: on an EPD pool whose encode workers take no
references (a rendezvous handoff, or no `mm_processor`), media references do not
travel and a request that would forward them is answered its own 400
`multimodal_not_supported`, and
such a model is not named under `models_without_media_processing` either; a
family without the opt-in forwards when every media-processing worker
references reach — encode workers only on an EPD router, otherwise every
media-processing worker of the model — runs `smg`, and its requests are placed
on `smg` workers only, so a worker on the engine's own processor never receives
an anchor it cannot expand; while a model whose workers report a vision encoder
has no worker advertising `mm_processor`, the ready body of `/readiness` names
the model under `models_without_media_processing`, the pod staying ready for
its text requests and its other models, and each vision worker without a media
processor is warned about once at registration); the outcome is counted in
`smg_mm_processing_total{model,mode,reason}` (`pipeline_workers` and
`auto_pipeline` name the forwarded-by-the-pipeline case, `hints_forwarded` a
request whose per-item hints or detail rode its references on a uniform fleet,
`detail_steered` a detail-only request on a mixed worker-only or
audio-carrying fleet steered to its `mm_item_detail` subset, `hint_fallback`
one the router preprocessed for sizing hints, `detail_fallback` one the router
preprocessed because a detail-resizing family's image or video set non-default
`detail` on a fleet lacking uniform `mm_item_detail` / `PreparedInput` detail
support, and `detail_dropped` a detail-only request on a worker-only or
audio-carrying model forwarded without `detail` because neither the router nor
any worker/compatible pair in the fleet can apply it), and the startup line
`multimodal processing mode` names the value and its source (`flag`, `env` or
`default`). `SMG_MM_PROCESSING` is the deprecated env fallback: it applies only
when the flag is absent, logs a deprecation line, and goes away in the next
minor release. Any other value stops the router at startup instead of quietly
reverting to `auto`. On the worker path the
router never expands placeholders, so routing decisions that weigh the prompt's token
count (cache-aware policies, load estimates) see one token per media item where
the worker will schedule the full placeholder run. The `E2E_MM_PROCESSING=worker`
e2e lanes run the multimodal suites in this mode, and
`crates/multimodal/scripts/check_worker_anchor_parity.py` checks that a spec's
anchor is the token vLLM expands.

Both pipelines (the router's own and `--mm-processor smg` on the worker)
decode JPEGs through libjpeg-turbo's TurboJPEG library when `libturbojpeg.so.0`
loads, so their pixels are the ones an engine that decodes with Pillow sees.
Without the library they fall back to a pure-Rust decoder whose pixels differ
by a few levels on up to a fifth of a JPEG's bytes (no JPEG of the parity
corpus decodes identically), and the only marks of that state are the start-up
line `libturbojpeg not found: JPEGs decode with the pure-Rust decoder ...` and
the gauge `smg_mm_turbojpeg_available` at 0. The TurboJPEG policy makes the
state fatal instead: `--mm-turbojpeg require` on the router (`SMG_MM_TURBOJPEG`
for a process without the flag, `mm_turbojpeg` in a config file) stops the
router at start-up, and `--mm-turbojpeg require` on the worker
(`SMG_VLLM_MM_TURBOJPEG`, a supported spelling beside the flag, not a
deprecated one) refuses to build smg's pipeline at launch, each with an error
naming the library and the gauge. The router checks the policy once at
start-up, in every routing mode, before anything binds; a worker whose
launcher was not given the setting reads `SMG_MM_TURBOJPEG` as the router
does. The default, `prefer`, keeps the fallback; an unreadable value stops
start-up as an unreadable `SMG_MM_PROCESSING` does.

To move fetching and processing out of the vLLM process, run the GPU-free
sidecar next to a private Redis and point the worker at it
(`pip install smg-grpc-servicer[vllm,vllm-redis]`):

```bash
python -m smg_grpc_servicer.vllm.mm_sidecar --model Qwen/Qwen3-VL-8B-Instruct \
    --redis-url redis://127.0.0.1:6379/0 --allowed-media-domains example.com
vllm serve Qwen/Qwen3-VL-8B-Instruct --grpc --mm-processor redis \
    --mm-redis-url redis://127.0.0.1:6379/0
```

The sidecar and the worker must agree on model, vLLM version, dtype, video
backend, media/processor kwargs and `--limit-mm-per-prompt` (pass the flag to
both processes; the sidecar's limit is the one that applies, the limit is
resolved per modality before hashing so equivalent spellings match, and the key
namespace is derived from all of these): the worker advertises
`mm_processor=redis` only while a sidecar with a matching fingerprint keeps its
`hello` key alive, and rejects results that disagree. Jobs and results travel over Redis lists under
`smg:mm:v1:{namespace}`; results carry full tensors keyed by a per-attempt job
id and expire after 120 s. Knobs: `--mm-sidecar-timeout-ms`
(`SMG_VLLM_MM_SIDECAR_TIMEOUT_MS`, 30000), `--mm-sidecar-max-queue`
(`SMG_VLLM_MM_SIDECAR_MAX_QUEUE`, 256, fail fast when the queue is deeper),
`--mm-sidecar-namespace` (`SMG_VLLM_MM_SIDECAR_NAMESPACE`, override the derived
namespace). The sidecar resolves `--redis-url` and `--namespace` the same way,
so the two processes cannot disagree on the namespace; the timeout travels
with each job as its deadline.
On the sidecar, `SMG_VLLM_MM_MAX_RESULT_BYTES` (default 512 MiB, lowered to
Redis's `proto-max-bulk-len` when that is smaller) caps an encoded result and
`SMG_VLLM_MM_MAX_VIDEO_FRAMES` caps video sampling as above. A result over the
cap is answered as a 400 `media_too_large` instead of being pushed, and a result
Redis refuses is reported to the worker at once; a sidecar timeout is not
retried by the router, since the worker already spent the whole budget on it.

#### Rust request path (`SMG_VLLM_SERVICER_IMPL=rust`)

The same `vllm.grpc.engine.VllmEngine` contract can be served from Rust, with
Python keeping only the lifecycle. The switch is a flag inside this package,
not a second server, and it needs no vLLM change: vLLM's gRPC launcher imports
this package's servicer classes before it defines `serve_grpc`, and that
import installs the switch over `serve_grpc` (`launcher_switch.py`), so the
launcher asks the package which implementation to run before it builds an
AsyncLLM and hands the process to `smg_grpc_servicer.vllm.serve_rust` when
the answer is `rust`. That function launches the engine headless (`vllm serve
--headless`), which dials a same-host ZMQ handshake, and serves the gRPC
contract from `smg.servicer.VllmGrpcServer` on a Rust-owned thread. The
Router cannot tell the two apart.

```bash
# Rust request path (the default), same entrypoint as upstream's gRPC server.
vllm serve Qwen/Qwen3-0.6B --grpc --port 50051

# The deprecated Python servicer (upstream's gRPC server, AsyncLLM in-process),
# selected explicitly; the launcher logs its deprecation.
# The flag is this package's: vLLM loads it as a general plugin while it builds
# the parser (smg_grpc_servicer/vllm/plugin.py); the stock launcher's own parser
# (`python -m` below) takes it too.
vllm serve Qwen/Qwen3-0.6B --grpc --port 50051 --servicer-impl python

# The environment form, as a deployment sets it, works for every entry: `vllm serve --grpc`,
# and `python -m` on the launcher module (`vllm.entrypoints.grpc_server` is the launcher itself
# on vLLM 0.28 and 0.29, and from 0.30 a shim importing `vllm.entrypoints.launchers.grpc_server`).
SMG_VLLM_SERVICER_IMPL=python python -m vllm.entrypoints.grpc_server --model Qwen/Qwen3-0.6B --port 50051
```

What the switch runs ahead of `serve_grpc` is the check a launcher could also
carry in its own source:

```python
from smg_grpc_servicer.vllm import resolve_servicer_impl, serve_rust

if resolve_servicer_impl(args) == "rust":
    raise SystemExit(await serve_rust(args))
```

##### Metrics (`--metrics-port`)

The Rust servicer serves Prometheus metrics on a listener of its own when
asked: `--metrics-port <port>` (`--metrics-host` picks the interface; it
defaults to the gRPC `--host`), or the environment form
`SMG_VLLM_SERVICER_METRICS_PORT` / `SMG_VLLM_SERVICER_METRICS_HOST` that the
flags override. Without either, no endpoint. The families are the same on every
engine (`smg_servicer_*`, labels `model`, `rank`, `wire`): requests by finish
reason, refusals, errors, in-flight requests, prompt / cached / generated
tokens, and the time-to-first-token, inter-token, per-request-mean and
end-to-end latency histograms (vLLM's own bucket edges), plus the servicer's
lifecycle state and start time. The listener binds beside the gRPC one, before
the engine connects (a scrape during the engine's start answers
`smg_servicer_state{state="starting"} 1`; a readiness hold (admission open to
the warm-up's own requests only) reads `warming_up`, a drain `draining`), runs
on its own thread, and closes
with the servicer; a port equal to `--port` is refused before the engine
starts. The endpoint is the Rust servicer's (the default); the deprecated
Python servicer (`--servicer-impl python`) exposes none, and the flag (or its
variable) is refused under it the same way. A planned warm-up's own requests
go through the request path and are counted like any other, so the first
scrapes include them.

On vLLM, `smg_servicer_prompt_tokens_cached_by_source_total` (label `source`)
counts the prompt tokens the engine found cached when it admitted a request, by
the cache tier that supplied them, as vLLM's own
`vllm:prompt_tokens_cached_by_source` does. `device` is the engine's own prefix
cache; a KV connector (`--kv-transfer-config`) names the other tiers. As of
vLLM 0.35, `OffloadingConnector` reports `host` for its CPU tier, `disk` for a
file-system tier and `p2p` for a peer tier; `SimpleCPUOffloadConnector` reports
`host` or `disk`; NIXL, Mooncake and MoRI-IO report `p2p` (another instance,
under disaggregated prefill). `external_unspecified` takes a connector that
names no tier, a tier this servicer does not know, and every connector hit of a
vLLM before 0.32. A cache record or count of a shape it does not expect is
skipped without a log, rather than failing the step. The first unknown tier
name, or split that is no map or has a key that is no name, is logged once. The
family needs the engine's statistics, so it is absent under
`--disable-log-stats`, unless `--otlp-traces-endpoint` keeps them on. It counts
at admission and leaves out a preempted request's re-admission, as vLLM does,
so it need not match `smg_servicer_prompt_tokens_cached_total`, which counts at
each request's first output. Each scrape adds what the engine reported since
the one before.

Under the same statistics guard, the vLLM Rust servicer also exports per-rank
`smg_servicer_preemptions_total` (from `EngineCoreEventType::Preempted`),
`smg_servicer_eager_steps_total` (from `cudagraph_stats.runtime_mode` `NONE` /
eager fallback; requires vLLM's `--cudagraph-metrics` and is registered only
after the engine reports `cudagraph_stats`), the KV-connector transfer families
`smg_servicer_kv_transfer_duration_seconds`,
`smg_servicer_kv_transfer_bytes_total`,
`smg_servicer_kv_transfer_failures_total`, and
`smg_servicer_kv_transfer_expired_total` (with duration samples dropped past
the per-rank drain cap counted in
`smg_servicer_metrics_dropped_total{family="kv_transfer_duration"}`), and
publishes matching numeric signals on `SchedulerLoad.values` /
`EngineLoad.values` (`preemptions_total`, and once reported by the engine,
`eager_steps_total`, `eager_step`, `kv_transfer_latency_ms`,
`kv_transfer_bytes_total`, `kv_transfer_failures_total`, and
`kv_transfer_expired_total`, with `age_ms` tracking the observation instant of
`eager_step` and `kv_transfer_latency_ms`).

```bash
vllm serve Qwen/Qwen3-0.6B --grpc --port 50051 --metrics-port 29100
curl -s http://127.0.0.1:29100/metrics | grep smg_servicer_requests_total
```

##### Supported vLLM releases

The switch binds `serve_grpc` in the launcher module of the installed release
(`launcher_switch.LAUNCHERS`, newest first):

| vLLM | launcher module | what `python -m vllm.entrypoints.grpc_server` runs |
|---|---|---|
| 0.30 and later | `vllm.entrypoints.launchers.grpc_server` | a shim importing the launcher, which is bound as it loads |
| 0.28 and 0.29 | `vllm.entrypoints.grpc_server` | the launcher itself, as `__main__` |

Verified on 0.28 through 0.31 (`launcher_switch.SUPPORTED_VLLM_RELEASES`),
for every entry. `vllm serve <model> --grpc` imports the launcher under its
name after the parse, and the import-time hook (or the finder) binds it.
`python -m` on the launcher module itself runs it as `__main__`, where no
import hook reaches it, so it is bound in its own namespace from the two
moments this package runs inside the launcher's `main()` once `serve_grpc`
exists: vLLM loads the plugin while the launcher builds its parser
(`AsyncEngineArgs.add_cli_args`), and the plugin's parse step runs on the
launcher's own parse. A main-branch build between two releases carries the
next release's layout under the earlier version; the binding goes by what is
loaded, never by the version. A launcher run as a file path, or with the
plugin left out of `VLLM_PLUGINS`, is not reached; the Python servicer then
refuses the flag with one line.

The CPU smoke behind that table (`scripts/launcher_switch_smoke.py`) runs each
launcher through to the servicer construction against a stub engine, in a
fresh interpreter per case, and checks that Rust takes the process before any
engine exists and that the Python servicer, chosen explicitly, still constructs
the servicer:

```bash
# The vendored upstream launchers (tests/launchers/, one per layout); no vLLM needed.
pytest -q grpc_servicer/tests/test_vllm_launcher_switch_main.py
# A launcher tree extracted from a wheel (vllm/entrypoints/**/grpc_server.py), the rest stubbed.
python -I grpc_servicer/scripts/launcher_switch_smoke.py --launcher-tree <dir> --servicer-root grpc_servicer
# The installed vLLM (a CPU-only container with the engine image is enough): its real launcher,
# CLI, parser and plugin loading, with only the engine stubbed; no model is read.
python -I grpc_servicer/scripts/launcher_switch_smoke.py --installed
```

The switch verifies its hook at start-up: once the Rust implementation is
selected, the launcher's own argument parse (the plugin's parse step) checks
that the switch is bound over the launcher (the table above; a launcher run
as `__main__` is checked in its own namespace), importing the module under
its known names where the CLI has not yet, and a launcher the switch cannot
bind (one without `serve_grpc`, a release that moved the module) is refused
with one ERROR line naming the installed vLLM version and the launchers the
switch binds, exit code 2, before the engine is built, rather than by the
Python servicer's guard after the model has loaded.

`smg serve --backend vllm --connection-mode grpc --servicer-impl rust` sets
the flag in each worker's environment, after checking that the installed
vLLM's launcher will consult it (`smg_grpc_servicer.vllm.rust.upstream_hook_installed`:
a launcher at a module path the switch binds imports this package at module
level, or a launcher anywhere carries the check itself); the
Python servicer refuses to start when the flag asks for Rust, so a launcher
that reaches it anyway fails loudly instead of silently running Python. The
headless engine is launched from the parsed namespace through vLLM's own
`run_headless`, so both entrypoints above work unchanged.

Rust mode needs the `smg` wheel (for the binding) and serves the whole
contract the Python servicer serves: text generation, PD disaggregation
(`--kv-transfer-config`: connector params pass through both ways and
`GetServerInfo` carries the pairing identity), Router-preprocessed media
(inline and `/dev/shm` tensors), worker-side media processing (`media_refs`,
below), `Embed`, `FlushCache`, `StartProfile` and `StopProfile` (the engine's own
torch profiler as its launch configured it, started and stopped on every rank;
a start that sets per-request options is refused, since the engine takes its
profiler's directory and options at launch; the same on the Python servicer),
`GetTokenizer` (which answers
FAILED_PRECONDITION when the launcher could not resolve a local tokenizer
directory) and `SubscribeKvEvents` (vLLM's ZMQ publisher, which the servicer
turns on by itself, on this path as on the Python one, when the launcher is
given no `--kv-events-config`, at a port found free on the host rather than
vLLM's fixed default, so two engines on one host do not collide; an explicit
one is kept as given, its endpoint included, and
`SMG_VLLM_SERVICER_KV_EVENTS=0` leaves the publisher off). Tuning:
`SMG_VLLM_SERVICER_HANDSHAKE_PORT` (default: a free port),
`SMG_VLLM_SERVICER_DRAIN_SECS` (default 30: the most a shutdown signal waits
for in-flight streams; it stops as soon as none is left; see the shutdown note
below),
`SMG_VLLM_SERVICER_STARTUP_TIMEOUT_SECS` (default 1800: how long the servicer
waits for a sign of life from the engine during its handshake; the launcher
reports the engine process alive each time it polls it, and the handshake's
own messages count too, so a healthy start that takes longer, a large
checkpoint streaming in for an hour, still completes, while an engine that
exits fails fast regardless), `SMG_VLLM_SERVICER_STARTUP_CEILING_SECS`
(default 14400: the most a start may take however alive the engine is; 0
lifts the ceiling), `SMG_VLLM_SERVICER_SILENCE_TIMEOUT_SECS` (default 300: how
long the connected engine may hold requests in flight, in total since its last
output, with nothing pending prefill, before the servicer treats it as dead,
fails them and closes the link for the launcher to restart the pair; a hard
engine death sends nothing over the wire, so silence is the only sign of it),
`SMG_VLLM_SERVICER_PREFILL_TOKENS_PER_SEC` (default 2000: the prompt tokens
pending prefill, those of the requests the engine has accepted and produced
nothing for yet, extend that bound by the time they take at this rate, 500 s
per million tokens; a wire that says nothing until a prompt's first token is
silent through a whole prefill, and a batch of long prompts prefills for
longer than any fixed bound; a KV event the engine publishes
(`--kv-events-config`) counts as a sign of life the way an output does, so
an engine that stores the blocks of a chunked prefill chunk by chunk is not
silent through it while its publisher runs; a low rate is a bound on how
slowly a healthy engine may prefill, not an estimate of how fast it does; 0
allows nothing),
`SMG_ZMQ_SOCKET_DIR`, `SMG_SERVICER_WORKER_THREADS`
(default 1, for the one runtime `server.rs` builds for the vLLM, SGLang and
TokenSpeed Rust servicers alike: one runtime worker carries about 100k output
tokens/s on one connection with its lock uncontended; raise it to 2-4 when one
engine serves more than about 512 concurrent streams and their inter-token p99
matters more than the servicer's CPU).

**Shutdown (Rust mode).** On SIGTERM or SIGINT the servicer turns NOT_SERVING
and drains: in-flight streams get up to `SMG_VLLM_SERVICER_DRAIN_SECS` to
finish with the engine still up, and a second signal ends the drain at once.
Once no stream is left the engine stays up
`SMG_VLLM_SERVICER_DRAIN_LINGER_SECS` longer, within the drain bound: default
5 when `--kv-transfer-config`'s `kv_role` is `kv_producer` or `kv_both`
(the decode worker pulls a prefill's KV after its stream ended, which the
servicer does not see), else 1. A busy decode worker can pull the KV later
than that: NIXL reads it when the decode scheduler admits the request, so
raise `SMG_VLLM_SERVICER_DRAIN_LINGER_SECS` for a decode tier that queues.
Then the server stops (up to 5 s) and the engine is terminated: vLLM's own
process manager first gives the engine cores vLLM's `--shutdown-timeout`
(5 s when it is 0, the default) before force-killing them, then the launcher
waits up to 30 s for them to exit. The pod's `terminationGracePeriodSeconds`
must cover the drain bound + 5 + 5 + 30 s with a margin: 70 s by default,
against Kubernetes' default grace of 30 s; a `--shutdown-timeout N` puts N in
place of the second 5. The smg chart's `workers[].terminationGracePeriodSeconds`
defaults to 90; raise it with the drain bound and the shutdown timeout.

##### Prefill/decode over NIXL on one host: restarting a side in place

A prefill and a decode side on one host (or one NVLink domain) move KV over
UCX's CUDA IPC: the importing side opens the peer's allocations and keeps the
mappings in a process-wide cache that lives as long as the importer does, and
an imported mapping keeps the exporter's allocation alive after the exporter
died. A side that crashes therefore cannot restart on its own GPU until its
peers let go: its startup memory check sees the dead process's memory as still
in use ("Free memory on device ... is less than desired GPU memory
utilization") and the pod crash-loops until the peers restart too. Two of the
engine's own settings bound the hold, and they work only together:

- `UCX_CUDA_IPC_CACHE=n` in the engine's environment: a mapping ends with its
  transfer instead of staying cached.
- `kv_connector_extra_config.engine_ttl` (seconds) in `--kv-transfer-config`:
  a peer idle longer than this is dropped the next time the connector runs
  its sweep, which it does when it handshakes a new peer and when it sends a
  heartbeat; an hour by the connector's default. A restarted side counts as a
  new peer only for the peers that do not hold its memory: the side whose
  memory a peer still holds fails its startup memory check before it
  handshakes anyone, so its own restart cannot run the sweep that would
  release it. The heartbeat goes out on a known peer's requests as well, at
  most once per sixth of the connector's lease (five seconds at its default)
  while any request is waiting for its KV, so a busy decode runs the sweep
  every few seconds; the peer a request reads from is stamped active before
  the sweep, so a pair's own traffic never drops the pair. A single pair
  whose prefill died sends no heartbeat either; its
  decode lets go of the dead side's memory only when another peer turns up or
  a live peer's requests run the sweep. Dropping the peer releases its
  transfer state, the transfers that were in flight when it died included;
  with the cache off their mappings go with them, with the cache on the
  mappings outlive the peer either way.

Neither is free, which is why the servicer does not set them for you. With
the cache off, every request's transfer opens and closes each of the peer's
allocations it touches (about one per layer, the way the engine allocates its
KV cache). Measured on one host, two tensor-parallel-2 sides over CUDA IPC,
prompts of about 5100 tokens, 40 sequential requests per arm: the first token
came 2 % later at the median (885 to 903 ms) and 5 % later at the 90th
percentile (900 to 943 ms), with one three-second outlier in forty, in the
cache-off arm. A short TTL costs a quiet pair nothing by itself, since the
sweep runs only when a new peer turns up or a heartbeat goes out on a
request; when either happens, a healthy pair that had been idle longer than
the TTL (other than the pair whose own request ran the sweep) is dropped
with the dead ones and runs its handshake again on its next request (the
peer's metadata plus a descriptor list over every one of its KV blocks:
seconds on a large cache). Sides on different hosts are not
affected: over TCP or RDMA nothing of the peer's memory is imported, and a
restart passes the memory check at once. The repository's end-to-end harness
runs its NIXL pairs with the cache off and a TTL of 3 s because it restarts
sides on purpose; a production pair on one host wants a TTL of a few minutes,
longer than any gap a busy pair leaves, shorter than the restart back-off a
crashed side would otherwise sit through.

##### Prefill/decode over NIXL across hosts on TCP: the UCX segment size

Sides on different hosts without an RDMA device move the KV over UCX's TCP
transport, and the decode side's read of a remote block list is UCX's
software-emulated GET: the data travels as active-message fragments of the
TCP transport's send segment, 8 KiB by UCX's default, each one staged through
host memory on both ends. For a hybrid checkpoint the per-request pull is
large (the linear-attention state is moved whole; a 1,300-token prompt of a
checkpoint with 34 linear-attention and 11 full-attention layers, TP 2 per
side, moves about 100 MB per rank), so the fragment count, not the link, sets
the rate: the default moves about 2.2 Gbit/s per rank stream where a plain
socket between the same pods moves 14 Gbit/s, pulls queue FIFO on the decode
side, and one decode side tops out near 2.7 requests/s with first tokens of
30 s and more behind the queue. A 1 MiB segment on both sides removes most of
the per-fragment cost and puts the stream at the single-socket rate, so the
engine image ships it: `docker/ucx.conf`, copied to `/etc/ucx/ucx.conf` by
the image build, holds

```
UCX_TCP_TX_SEG_SIZE=1m
UCX_TCP_RX_SEG_SIZE=1m
```

(the receive segment, 64 KiB by default, must be at least the send segment;
UCX refuses the pair otherwise). Measured on one prefill + one decode side over TCP, text
prompts of 1,000-1,500 tokens, 64-128 output tokens, open-loop arrivals,
UCX 1.22 as bundled with NIXL 1.4:

| offered | setting | completed req/s | first token p50 / p90 / p99 | per-rank pull, unqueued | pull wait p50 / p90 |
|---|---|---|---|---|---|
| 2 req/s | UCX's default (8 KiB) | 1.89 | 1.49 / 4.46 / 7.94 s | 0.36 s = 2.2 Gbit/s | 1.15 / 3.36 s |
| 2 req/s | 1 MiB (the image's file) | 1.89 | 0.31 / 0.50 / 2.63 s | 0.073 s = 11 Gbit/s | 0.13 / 0.18 s |
| 4 req/s | UCX's default (8 KiB) | 2.7 (the ceiling; 503 overload sheds) | 33.9 / 39.0 / 41.7 s | 0.37 s | 8.9 / 12.0 s |
| 4 req/s | 1 MiB (the image's file) | 3.93 | 0.35 / 0.58 / 0.75 s | 0.074 s | 0.15 / 0.28 s |
| ramp 1/2/4/8/12 req/s, 60 s each, image prompts, the router's default 3 s first-token bound | UCX's default (8 KiB) | 0.62 (181 first-token verdicts, 1,527 refusals from 4 req/s on) | - | 0.38 s | 1.13 / 3.82 s |
| the same ramp | 1 MiB | 5.68 (steps served at 1.0 / 2.07 / 3.53 / 9.0 / 11.83; no verdict, no refusal) | 2.46 / 10.1 / 11.7 s over the whole ramp | 0.075 s | 0.76 / 2.10 s |

Why a file and not an environment variable: UCX reads its settings in the
process that creates the UCX context, that is the engine's tensor-parallel
worker processes, and a deployment whose workers do not inherit the
container's environment (the pair above was one: the workers saw a third of
the container's variables, the `UCX_*` ones not among them) loses a pod-level
`UCX_*` setting on the way. `/etc/ucx/ucx.conf` is the config directory
compiled into the UCX that NIXL bundles, read by every process regardless of
its environment or working directory. To override the shipped values, write
the keys to a `ucx.conf` in a directory named by `UCX_CONFIG_DIR` or in the
process's working directory (`/vllm-workspace` in the stock vLLM image), or
set the variables in the workers' environment: UCX reads the files in that
order and the environment last, each layer overriding the one before, so the
image's file is the lowest layer and a working-directory file wins over
`UCX_CONFIG_DIR`. `UCX_PROTO_INFO=y` in
any of them prints UCX's protocol selection once per peer at the first
transfer and is the quick check of what is in force. 256 KiB segments already
give most of the gain and segments larger than 1 MiB buy nothing on one socket
(the stream already sits at the socket's rate). The two keys configure the
TCP transport only: a pair on one host over CUDA IPC, or over RDMA, does not
use it and is not affected. Which engines read the file follows from their
UCX: the pip NIXL wheels (1.0.0, 1.4.1) compile `/etc/ucx` in as the config
directory, so vLLM's NIXL connector and SGLang's NIXL transfer backend read
it; Mooncake (SGLang's default transport, TokenSpeed's only one) and MoRI-IO
do not use UCX; TensorRT-LLM's release images build their own UCX under
`/usr/local/ucx` with no system config directory, so that UCX looks in
`/usr/local/ucx/etc/ucx` and never opens this file (a pair on that engine
sets the keys through one of the layers above). The cost is host memory, not GPU memory: UCX
stages TCP sends and receives through buffers of the segment size, pooled per
process in chunks of eight (8 MiB of send and 16 MiB of receive buffers per
chunk at 1 MiB segments, against 64 KiB and 1 MiB with the defaults), one
send and one receive buffer in use per connected peer at a time.

##### Planned warm-up before SERVING (`SMG_VLLM_SERVICER_WARMUP`)

The engine selects and compiles kernels lazily: the first scheduler step at a
token count it has not seen (a new prefill length class, a new running-batch
size, a count off the alignment its compiler specialised on) pays a kernel
search or a compile of up to several seconds, and every request in flight
during that step waits. The engine's own start warms a fixed set of shapes
(its graph-capture sizes, one tuning pass at the admission step's full token
count), so the shapes a traffic ramp reaches first were paid for by the ramp's
requests, on every engine of a fleet at once. Both servicers now run a planned
warm-up over the engine before they report SERVING: a decode staircase (as
many concurrent requests as the running window holds, each asking for one more
token than the last, so every running-batch size runs once), a prefill ladder
(one request per 128-token length class up to `--max-num-batched-tokens`, the
graph-capture sizes, lengths one above the tuners' bucket grid), a second
pass over the bucket grid whose timings show what the first pass paid, and,
where the engine's module asks for it (TokenSpeed, below), every remaining
prompt length up to the step, last, in an order whose every prefix is a
uniform spread of the range, so a budget cut leaves an even coverage. The
longest prompt is what the engine's scheduler admits with one output token:
the context less the positions the engine keeps back (none on vLLM, where a
prompt and an output budget may fill the context; two on TokenSpeed, or its
speculative draft window when wider; six on SGLang), never the context
itself. Every request carries its own token ids, so prefix caching never
hides a prefill, and the engine's prefix cache is flushed at the end (over gRPC, SGLang and
vLLM get up to 5 s to become idle first, for example to finish copies to a host cache). One
INFO line per shape
with its time (a chunk remainder's at DEBUG, with an INFO progress line every
500 remainders and one at their end); readiness (the gRPC health service, so the startup and
readiness probes) stays NOT_SERVING until the pass ran, and flips SERVING
whatever the pass returned (a failed request is a logged line, never a worker
kept out of rotation). `SMG_VLLM_SERVICER_WARMUP` = `full` (the default:
every 128-token class; about a minute on a 16k step), `fast` (the tuners'
bucket grid only: seconds), `off`, a budget in seconds (`120`) or
`<level>:<seconds>` (`fast:30`); the budget (default 300 s; 900 s for
TokenSpeed, whose plan holds the chunk remainders, below) bounds the pass:
it ends between shapes, the remaining ones named in the log, and each
request's timeout is clamped to what is left of it (one second at least), so
a shape that hangs cannot hold readiness past the budget. On the Rust path the
pass runs over the servicer's own gRPC port between the engine's handshake and
SERVING, once the KV-event relay's subscription has reached the engine's
publisher (the warm-up's batches are the engine's first, and a subscription
that landed after them would leave the relay's history starting late for the
engine's life; the relay dials the publisher every second from the servicer's
start, so the subscription is normally in place before the handshake, and the
wait is bounded at 30 s with a logged fall-through); the Python servicer runs
it over its in-process engine with its health service holding NOT_SERVING
meanwhile. Under data parallelism every
rank is a scheduler of its own: the plan runs the staircase once per rank and
every prefill shape on every rank at once, each request pinned to its rank
(`data_parallel_rank`), so the log's step count is per rank. The SGLang prefill side skips the
decode staircase. With `SMG_SGLANG_SERVICER_WARMUP_PREFILL_STEP=auto` (default),
it runs the prefill ladder when the stand-in sender accepts an empty final
chunk. This warms aligned and unaligned batches and input logprobs before
SERVING. Other senders get one short text request per rank to limit held KV.
Use `off` for that minimal plan or `on` to force the ladder only on engines that
release stand-in KV. The optional media step follows either plan.

Worker-side media processing uses the same `--mm-processor` /
`SMG_VLLM_MM_PROCESSOR` setting as the Python servicer, with one more choice:

- `inprocess` (vLLM's MediaConnector and the engine's renderer) and `redis`
  (the sidecar) are the Python servicer's backends, so the media is fetched and
  processed by vLLM's own code on either servicer. The Rust server hands a
  request's `media_refs` to the Python bridge
  (`smg_grpc_servicer.vllm.rust_media`), which runs the processor and vLLM's
  input processor on the launcher's asyncio loop and returns the expanded
  prompt and `mm_features` as vLLM's own encoder writes them; Rust relays the
  encoded features to the engine untouched and sends the tensor frames
  straight from the memory Python lent it, without a copy.
- `smg` is smg's own media pipeline, the one the Router runs for
  `--mm-processing router`, run inside the Rust servicer with no Python on the
  request path: fetch, decode, preprocess, placeholder expansion, and the
  batches a Router-preprocessed request would carry, translated for the engine
  the same way. It serves the model families that pipeline supports
  (`crates/multimodal`), takes `http`, `https` and `data` references, reads
  the model's `config.json` and preprocessor configs from the tokenizer
  directory the launcher resolved, lays the engine's `--mm-processor-kwargs`
  over those preprocessor configs as the engine's own processor would take
  them (less `device`, which only says where that processor would run; a key
  the pipeline has no field for is refused at launch), refuses a request
  above the engine's own `--limit-mm-per-prompt` as the engine's server does
  (`--mm-max-items` and `SMG_*_MAX_COUNT` tighten those limits, never loosen
  them), refuses a media item whose features exceed the engine's encoder
  budget (`mm_encoder_budget` above) before it reaches the engine, as the
  engine's own front end does, with the item's feature tokens and the budget
  in the same message, and samples a
  video to the engine's own frame budget (`--media-io-kwargs`
  `video.num_frames`, else its loader's default) where the family's processor
  takes the loader's frames, so a clip costs the same tokens as on the engine's
  own server; the budget is read under the same `SMG_VLLM_MM_MAX_VIDEO_FRAMES`
  cap the in-process and Redis processors apply, so an unbounded count stays
  bounded in `smg` mode too (a cap below the engine's count then samples fewer
  frames than the engine's own server would, as intended), and a loader rule
  the pipeline cannot follow (an explicit `video_backend` in the engine's media
  kwargs, else a `VLLM_VIDEO_LOADER_BACKEND` other than `opencv`, and every
  sampling key of the video kwargs that an engine loader reads: `fps`,
  `max_frames`, `min_frames`, `temporal_patch_size`) is refused at launch, per
  family, for a worker that serves video at all: for a family that samples the
  way the engine's default loader does (Gemma 4), the rules that loader reads
  (a kwarg naming `opencv` is that loader, a non-positive `fps` is no rate to
  it, and it never reads the three keys of the per-class loaders, so those
  pass); for a family whose loader the engine registers for its processor
  class (the Qwen2-VL line, Qwen3-Omni, the GLM-5 family and the Qwen3-VL
  family: `VLLM_VIDEO_LOADER_BACKEND` never reaches that loader, while an
  explicit kwarg, `opencv` included, swaps it), the `--media-io-kwargs` rules
  alone; and none for the families with a sampler of their own, which never
  followed the loader and start as before, but for the interval walk, which
  takes a `video.fps` kwarg from 0.2 to 5 as its rate. An engine that
  normalizes pixels on device
  (vLLM's `mm_device_do_normalize`, on by default for the Qwen-VL family)
  takes raw `uint8` pixels, and the pipeline writes those for it; a model
  whose processor cannot emit raw pixels is refused at startup under that
  setting (start the engine with `--mm-device-do-normalize=false` or use
  `inprocess`). The Python servicer refuses `smg`: it has no such processor, and
  the launcher's switch refuses it before the engine is built and the model
  loaded (one configuration-error line, exit code 2), not after.

An audio reference (a family whose audio the engine's own processor takes)
reaches `inprocess` and `redis` on the Rust servicer as it does on the Python
servicer; the `smg` pipeline takes image and video references and refuses an
audio one before any work, naming the modes that take it.

A reference may carry its item's per-item hints (`max_long_side_pixel`, an
image's or each video frame's long-side cap; a video's `fps`; and an image's or
video's `detail`, `"low"` or `"high"`). The `smg` pipeline applies them as the
router's own pipeline does and says so in `GetServerInfo`: `mm_item_hints` and
`mm_item_detail` are true, and the worker labels of the same names read
`"true"`. `inprocess`, `redis` and the Python servicer apply none, report both
false, and refuse a hinted or detailed reference with `INVALID_ARGUMENT`
naming the reason. Every vLLM worker carries both labels: they read `"false"`
for those processors and for an older servicer that drops the fields as
unknown. Under `--mm-processing worker` the router forwards sizing hints only
to a model whose media-processing workers all report `mm_item_hints="true"`,
and for detail-resizing families (such as MiniMax-M3) or worker-only models
forwards non-default `detail` only when workers report `mm_item_detail="true"`
(or an unhinted SGLang `PreparedInput` encode pool carries it via
`ImageOption.detail`), placing those requests on capable workers alone (first
attempt and retries). Known-spec families whose spec does not resize by
`detail` clear the ignored `detail` and forward regardless. Requests pinned to
SGLang (a LoRA adapter, scoring) stay with the router when the router can
serve them. Otherwise the router preprocesses the request itself
(`hint_fallback` when sizing hints triggered fallback, `detail_fallback` when
`detail` alone did), or refuses sizing hints it cannot preprocess with
`multimodal_hint_unsupported_in_worker_mode`. For a detail-only request on a
worker-only or audio-carrying model that the router cannot preprocess either,
the gateway preserves `detail` whenever a mixed fleet includes a capable
worker or compatible PD pair to steer to (`detail_steered`, concentrating
`detail` traffic onto the upgraded subset during rolling upgrades until the
fleet is uniform), and otherwise clears `detail` and forwards
(`detail_dropped`). Under `auto`, requests with sizing hints stay on the
router (`plan_not_forwardable`), `detail` or not; for an unhinted `detail`
request on a detail-resizing family, an unopted-in model still records
`model_not_opted_in` first and a model with no workers records `auto_none`,
while otherwise it forwards when the fleet uniformly advertises
`mm_item_detail="true"` (or is an SGLang `PreparedInput` encode pool), records
`detail_fallback` on a fleet that would otherwise forward it, and `auto_mixed`
or `auto_epd` on any other (or `detail_steered` / `detail_dropped` when the
router cannot preprocess the plan).

The in-flight cap, the saturation refusal, the advertised `mm_processor` /
`mm_media_ref_schemes` / `mm_processor_source` and the PD prefill side's
`media_identity` behave as on the Python servicer whichever processor runs;
the engine-side contract does not change.

Known difference: under `--structured-outputs-config.backend auto` (the
default) vLLM's frontend validates each constraint with xgrammar and falls
back to guidance when xgrammar rejects it. Rust mode applies the same static
rules (JSON-schema features xgrammar lacks go to guidance, a `choice` becomes
the grammar xgrammar compiles), but it cannot run xgrammar's parser, so a regex
or grammar that only guidance accepts fails that request at the engine's
grammar compile instead of falling back. Pin `guidance` (or `xgrammar`)
explicitly when that matters; the engine keeps the backend of its first
structured request either way, as it does behind vLLM's own frontend. A pinned
`guidance` serves no tool call the gateway constrains by a structural tag, and
it refuses more than tool calls (see the refusals below).

A constraint the engine's backend cannot enforce is refused before the engine,
the same way on every Rust servicer: a JSON-schema feature xgrammar drops
(`multipleOf`, `uniqueItems`, a string `format` it lacks, ...) wherever
xgrammar is the backend, whether the schema is a `response_format`'s or inside
a constrained tool call's structural tag; bounds that leave no value (a `minimum`
above its `maximum`, or at it where one of the two is exclusive, an integer
range with no whole number in it, `minItems` above `maxItems`; read where
the converter compiles a schema, not inside a `const`, `enum`, `default` or
`examples` value, a place it never reads or a definition)
wherever xgrammar is the backend, in either place, as its converter throws on
them at compile; every kind
of constraint on an engine with
no grammar backend; a kind the backend does not compile; a structural tag
without top-level `structures` and `triggers` where guidance is the backend
(`guidance` pinned on vLLM, `llguidance` on SGLang), which reads a tag by those
two keys alone. The gateway writes a tool call's tag under a `format` key, so
under that backend a tool call it constrains by a tag (`tool_choice` `required`
or a named function, for one) is refused, not served. The refusal takes more
than tool calls. It takes a JSON answer the gateway wraps in a tag with more
than the answer's schema: the way into the answer, its close, or a thought
ahead of it. It takes a caller's own `structural_tag` too, where the servicer
receives that tag without one of the two top-level keys, unless the tag goes
to the engine as a schema (the next sentence). A structural tag that
holds nothing but a JSON answer's schema goes to the engine as that schema
where the backend is pinned to another name than `xgrammar`, or compiles a
JSON schema and no structural tag. The vLLM servicer
reads the backend off `--structured-outputs-config`, the SGLang and TokenSpeed
servicers off their engine's `--grammar-backend` (see their sections); a
backend the servicer does not know is left to the engine. The refusal is
`INVALID_ARGUMENT` with the trailer `smg-constraint-refused: worker`, the
message naming the constraint and why the engine cannot enforce it (for a
JSON-schema feature xgrammar drops, the keyword and where it stands; for bounds
that leave no value, the pair with its values and where it stands).
`propertyNames` beside an `additionalProperties` schema is refused only for an
engine release that may run an xgrammar before 0.2.7: vLLM before 0.31, SGLang
before 0.5.21, TensorRT-LLM before 1.4.0. Behind the servicers a router answers
the client a 400 under the code `unsupported_constraint` with the servicer's
message alone (not `start_generation_failed`, nor on a disaggregated pair the
side's `prefill_worker_failed_to_start`), replays nothing and samples no
circuit breaker against the worker. It replays nothing on the premise that
every worker of the kind refuses the request alike. That need not hold in a
pool that mixes backends or engine releases for one model: the refusal of
whichever worker an attempt picks is the client's answer, though another worker
of the pool could serve the request. Run one backend and one engine
release across a model's workers where that matters. On
`/v1/messages` the answer is the request's `invalid_request_error`, whose
envelope carries no code (it rides in `X-SMG-Error-Code`). A router that
predates the trailer answers a 400 under the code of whatever failed to start.
A grammar vLLM's engine core fails to compile ends its request with the
engine's `validation_error` (`Invalid structured outputs: ...`), which both
vLLM servicers refuse the same way, in the engine's words naming the grammar
(`Invalid structured outputs: the grammar failed to compile: ...`), cleaned as
vLLM's own frontend cleans an error's words (no file paths, addresses or
tracebacks). vLLM words every exception of the compile so, not only a schema
it cannot compile: a compile that fails for a reason of that worker's own is
refused as the request's too, and not replayed on another worker.

A constraint the engine admitted and then could not continue the request under
(a sampled token the grammar rejects, as speculative decoding can produce) is
one status on every servicer that can tell it apart, Rust and Python:
`FAILED_PRECONDITION` with the trailer `smg-constraint-failed: engine`, the
message naming the constraint and keeping the engine's own words. Behind the
servicers a router answers the client a 422 under the code `constraint_failed`,
replays nothing (the same tokens fail the same way, each replay a prefill), and
samples no circuit breaker against the worker; a router that predates the
trailer answers a 400 for the code and retries nothing. The status is raised
only on the engine's own attribution, never inferred from the request carrying
a constraint: an engine aborts or fails requests for other reasons too (a pause
or an abort-all, a decode side's failed KV handoff, a capacity abort), and
those keep the status they have on any request. Per engine:

- SGLang: the scheduler's grammar paths end such a request with a bare
  `FINISH_ABORT()` (message `Aborted`, no status, no `err_type`), the finish an
  abort-all gives every running request too. This package's SGLang plugin
  (`smg_grpc_servicer.sglang.zmq_plugin`, loaded in every scheduler rank)
  hooks those paths (`SchedulerBatchResultProcessor._accept_grammar_tokens`,
  `_apply_prefill_grammar`, and the PD decode side's `process_prebuilt`) and
  stamps the finish they set with `err_type` `GrammarRejectedToken`; the ZMQ
  wire carries it in the slim batch's `finished_err_types` column, the Python
  servicer reads it off the finish dict. The hooks register under the ZMQ
  handshake and under `SMG_SGLANG_ATTRIBUTE_GRAMMAR_ABORTS=1`, which the Python
  servicer sets for the ranks it spawns; a release without one of the paths
  keeps that path's aborts bare, which the servicers answer as before.
- vLLM: the engine finishes a grammar rejection, a grammar compile error, a
  failed KV load, an encoder-cache miss and a pre-processing fault alike with
  `error`, and a pause or shutdown with `abort`; nothing on its wire names the
  cause, so an `error` stays the engine's own report (retried, charged and
  probed as such) and an `abort` keeps its shape.
- TokenSpeed: the engine's abort codes name transfer, numerical and capacity
  failures and the pause's abort, none the grammar (a rejected token is dropped
  on the speculative path); the slim wire carries the finish type alone. Its
  finishes keep their shapes.

Both vLLM servicers also advertise the engine's reasoning parser
(`engine_reasoning_parser`; `reasoning_parser` is the per-model parser override
a router reads off a worker's labels) and where its grammar starts on a prompt
that ends inside the model's thinking block (`constrained_decoding_start`): `after_reasoning` when
a reasoning parser is set and `enable_in_reasoning` is off, since vLLM then
holds a request's grammar back until the parser has seen the thought's end,
`first_token` otherwise. A router shapes a forced tool call's grammar by it as
the engine's own server would: the bare calls behind the parser's gate, so the
call is forced right there; the thought and then the calls from the first
token.

The Rust servicer's launcher also advertises the vocabulary of structural-tag
nodes the engine's grammar compiler takes (`GetServerInfo.structural_tag_vocabulary`,
the `structural_tag_vocabulary` label): `older` when the xgrammar installed
beside the engine predates 0.1.34 (0.1.33 added `optional`, `plus`, `star` and
`token`, and 0.1.34 is the first release that also accepts an unlimited element
before the end of a sequence) under `xgrammar` or `auto`, read off
the distribution's metadata at start-up without importing it;
`xgrammar-0.2.7` from that release on; absent for one in between, for another
backend, and for a vLLM engine without a tokenizer or with a diffusion model.
The deprecated Python servicer does not pin xgrammar under `auto`, so it reports
`xgrammar-0.2.7` under `xgrammar` alone. Under `constrained_decoding:
requested`, a router sends a strict tool's grammar under `tool_choice: "auto"`
only to a worker that reports `xgrammar-0.2.7`. It spells an `older` worker's
structural tags without `optional`, `plus`, `star` or words after an unlimited
element,
instead of a compile-time refusal per request; a `token` node stays as
derived, so a table that writes single-token markers still meets the older
compiler's refusal.

#### Start settings for vLLM

When the operator leaves `--max-num-seqs` unstated on a single-node gRPC launch
(`vllm serve --grpc` or the stock gRPC launcher), the vLLM servicer plugin caps
an oversized engine default before deriving the CUDA-graph capture cap and logs
one INFO line naming the applied cap and how to override it:

- `--max-num-seqs 160` on single-GPU (`--tensor-parallel-size 1`) launches and
  `--max-num-seqs 256` on multi-GPU (`--tensor-parallel-size >= 2`) launches,
  only when vLLM's own unstated default is higher (`1024` on CUDA GPUs with
  `>= 160 GiB` or `>= 70 GiB` non-A100, and `256` on A100-80GB and smaller CUDA
  GPUs). Smaller defaults (such as `128`, non-CUDA platforms, failed device
  probes, or `--max-num-batched-tokens` at or below the cap) are never raised.
  When this cap applies, the CUDA-graph capture-cap derivation below sees the
  capped window rather than an unset `--max-num-seqs`.
- Left untouched on SM10x / data-center Blackwell GPUs (so vLLM keeps its 1024
  CUDA-graph capture ceiling), prefill-only disaggregated workers
  (`kv_role=kv_producer`), encoder-only workers (`ec_role=ec_producer`), eager
  launches (`--enforce-eager` or `cudagraph_mode=NONE`), explicitly nonpositive
  `--max-cudagraph-capture-size` (preserved for engine validation), speculative
  decoding (`--speculative-config`), pipeline-parallel launches
  (`--pipeline-parallel-size > 1`), pooling/embedding runners (including
  auto-selected checkpoints with `--runner auto`), and HTTP `vllm serve`
  launches.
- Multi-node launches (`--nnodes > 1`, `--node-rank > 0`, split or externally
  ranked data-parallel `--data-parallel-size-local < --data-parallel-size`,
  `--data-parallel-start-rank > 0`, `--data-parallel-rank`,
  `--data-parallel-hybrid-lb`, `--data-parallel-external-lb`,
  `--distributed-executor-backend external_launcher`, and any
  `vllm serve --headless` pod) stay uncapped under the default `auto` mode so
  HTTP leaders, ranked DP peers, and `--headless` worker pods never diverge.

Pass an explicit `--max-num-seqs` (any value, `1024` included) to override, or
set `SMG_VLLM_SERVICER_DEFAULTS=off` (or `0`/`false`/`no`/`engine`; default
`auto`) to leave vLLM's own defaults unchanged. To enable the cap on a
multi-node gRPC deployment, set `SMG_VLLM_SERVICER_DEFAULTS=on` on every pod
(leader and `--headless` workers); do not set `=on` on the `--headless` pods of
an HTTP cluster, whose leader ignores the variable. If a device or runner probe
fails on an opted-in multi-node or unconfirmed `--headless` launch, startup
exits with code 2 rather than risking rank divergence; confirmed single-node
loopback `--headless` workers warn and preserve the engine default. Pass a
shared explicit `--max-num-seqs` on every pod or set
`SMG_VLLM_SERVICER_DEFAULTS=off` to bypass probing.

#### CUDA-graph capture cap

The engine replays a captured CUDA graph for a step that fits one of its
capture sizes and runs a larger step eagerly, kernel by kernel from Python.
Its default for the largest size (`max_cudagraph_capture_size`) is twice
`--max-num-seqs`, at most 512 (1024 on one newer GPU platform): with a window
of 32 that is 64 tokens, so a step that admits a prefill chunk beside the
decodes runs eagerly, and an engine whose eager step is expensive (a
sparse-attention or MoE model: hundreds of launches per rank) is host-bound at
every admission. A gRPC launch (`vllm serve --grpc`, the stock launcher, and
`vllm serve --headless` for the engine-only ranks of a multi-node engine)
therefore derives the cap from the admission step when the operator set none:
`--max-num-batched-tokens` (unset: unbounded, the engine's own step-size
defaults are 2048 or more), at most 1024 on single-node non-SM-10.x SM 9.0+ CUDA
GPUs and 512 on single-node pre-SM 9.0 CUDA or non-CUDA (e.g., ROCm) platforms
(and on legacy non-split configs for multi-node or undetected/failed-probe CUDA
launches), applied only where it raises the engine's default, for both servicer
implementations, and logged once at start (`CUDA-graph capture cap: ...`).
Multi-node launches (`--nnodes > 1`, `--headless`, multi-node DP including
`--data-parallel-size-local 0` API-only heads, explicit `--data-parallel-rank`,
hybrid/external LB, or `external_launcher`) skip per-process GPU probing (and
runner probing, except confirmed single-node loopback `--headless` workers) so
ranks never diverge on asymmetric probes; on legacy configs they use
the deterministic 512 default ceiling (pass `--max-cudagraph-capture-size N` or
set `SMG_VLLM_CUDAGRAPH_CAPTURE_CAP=N` on every node to raise them together). On
vLLM releases that expose split `max_prefill_cudagraph_capture_tokens` and
`max_decode_cudagraph_capture_requests` fields (vLLM 0.35.0+), the launch writes
both instead of the deprecated `max_cudagraph_capture_size`: single-node
pre-SM 9.0 CUDA and known non-CUDA (ROCm) launches still derive up to the 512
ceiling (or any positive knob ceiling), while SM 10.x and unknown-capability
(multi-node, failed-probe, or undetected-CUDA) launches require the derived cap
to reach at least `min(8192, --max-num-batched-tokens)` and `--max-num-seqs` so
SM 10.x split defaults are never lowered. Consequently, on split-field releases
a multi-node or undetected launch keeps the engine's default whenever the step
exceeds 512 (or is unset) unless a knob reaches that 8192/window floor; to
restore a 512 (or 1024) cap on non-SM-10.x multi-node launches, set
`max_prefill_cudagraph_capture_tokens` and
`max_decode_cudagraph_capture_requests` explicitly in `--compilation-config` on
every rank. The engine's rule is kept: the value is the
step size itself or a value of the engine's capture grid (1, 2, 4, multiples
of 8 to 248, multiples of 16 from 256), which the engine neither clamps nor
truncates.

| setting | engine default | launch default (< SM 9.0 or ROCm / SM 9.0+ non-SM 10.x) | multi-node or undetected (split fields) |
|---|---|---|---|
| `--max-num-seqs 32 --max-num-batched-tokens 16384` | 64 | 512 / 1024 | the engine's |
| `--max-num-seqs 32 --max-num-batched-tokens 300` | 64 | 300 / 300 | 300 |
| `--max-num-seqs 32`, step size unset | 64 | 512 / 1024 | the engine's |
| `--max-num-seqs 32 --max-num-batched-tokens 48` | 48 | the engine's | the engine's |
| `--max-num-seqs 256` | 512 | the engine's / 1024 | the engine's |
| `--max-num-seqs` above 256 | 512, or twice the window up to 1024 on one platform | the engine's / 1024 | the engine's |
| `--max-num-seqs` unset | 512 or 1024 by platform (the engine's window defaults) | the engine's / 1024 | the engine's |
| `--max-num-seqs` unset, `--max-num-batched-tokens 16384`, `SMG_VLLM_CUDAGRAPH_CAPTURE_CAP=2048` | 512 or 1024 by platform | 2048 / 2048 | the engine's |

Kept as given: an explicit `--max-cudagraph-capture-size`,
`--cudagraph-capture-sizes`, the split vLLM 0.35.0 capture-cap/size fields, or
the same keys of `--compilation-config`;
`--enforce-eager` and a `cudagraph_mode` of `NONE` (no graphs); a
`--speculative-config` (the engine's default adds the uniform-decode sizes an
explicit cap drops); non-generate / pooling runners (`--runner pooling`,
pooling `--task`/`--convert`, or single-node `--runner auto` checkpoints whose
`runner_type` is not `generate`); an HTTP `vllm serve`, which is not this
package's launch.

`SMG_VLLM_CUDAGRAPH_CAPTURE_CAP` is the knob: `auto` (the default: 1024 on
single-node SM 9.0+ CUDA GPUs, 512 on pre-SM 9.0, ROCm/non-CUDA, multi-node, or
undetected GPUs; on split-field multi-node or undetected launches, `auto` only
derives when `--max-num-batched-tokens <= 512`), `engine`
(the opt-out: the engine's own default, as before this derivation), or a
positive integer, the ceiling in place of the default, rounded down to the capture
grid. A ceiling applies only where it does not lower the engine's default on
any platform (twice the window, at most 512, or at most 1024 on one newer GPU
platform the launch cannot tell apart, each as the engine's list ends it; and on
split vLLM 0.35.0 configs with SM 10.x or unknown CUDA capability — multi-node,
failed probe, or undetected CUDA, excluding known non-CUDA/ROCm platforms — at
least `min(8192, --max-num-batched-tokens)` and `--max-num-seqs`):
with `--max-num-seqs` left to the engine or set to 512 or more, a ceiling of
1024 or more applies (it raises the 512 default and, on the platform whose
default is already 1024, matches it); for a window between 257 and 511, a
ceiling of twice the window (on the capture grid) or more applies; a smaller
one is kept out, the line saying why. Each captured size costs capture time at start and
graph memory per rank: 11 sizes at the engine's 64, 51 at 512, 83 at 1024,
147 at 2048.

##### Per recipe: what a ceiling above 512 buys, and what it costs

The ceiling of 512 is the engine's own default ceiling, so the launch default
never spends more on graphs than the engine does for itself at a large window,
and it is the right cap where the admitted step stays under it. Under
open-loop arrivals with chunked prefill and prefix caching, the step that
decides capacity holds up to `--max-num-seqs` decode tokens plus the prefill
chunks admitted beside them, so on a large running window that step is above
512 and runs eagerly at every arrival. Measured on three recipes (the same
build and recipe on both arms, one engine per arm, open-loop Poisson ramps of
150 s per step; SLO-1 = TTFT p99 under 1 s at goodput >= 0.9, SLO-2 = TTFT
p99 under 400 ms and TPOT p99 under 25 ms at goodput >= 0.95; capacity = the
highest offered rate at which the SLO holds, in requests per second per
engine; the costs are per engine against the 512 arm: KV-cache tokens,
container memory at the ramp's end, start-up time):

| recipe | 512 (the launch default) | 1024 | 2048 |
|---|---|---|---|
| `--max-num-seqs 32 --max-num-batched-tokens 16384`, a 1M-context model (the engine's own 64); 8k prompts, 4k shared prefix | SLO-1 12, SLO-2 11 | SLO-1 12, SLO-2 8; -0.5 % KV, +2.0 GiB, +45 s | SLO-1 12, SLO-2 10; -1.5 % KV, +6.1 GiB, +93 s |
| `--max-num-seqs 128 --max-num-batched-tokens 16384`, a sparse-attention MoE (the engine's own 256); 4k prompts, 1k shared prefix | SLO-1 28-34, SLO-2 20-22; collapses from 36 | SLO-1 40 (the ramp's top), SLO-2 24; -0.3 % KV, +1.7 GiB, +38 s | SLO-1 38, SLO-2 28; -0.9 % KV, +4.9 GiB, +126 s |
| `--max-num-seqs 256 --max-num-batched-tokens 16384`, a 3B-active MoE (the engine's own 512: the derivation changes nothing); 8k prompts, 4k shared prefix | SLO-1 11-12, SLO-2 5-6 | SLO-1 13-14, SLO-2 7-8; -0.15 % KV, +1.5 GiB, +27 s | SLO-1 20 (the ramp's top), SLO-2 14; -0.5 % KV, +4.7 GiB, +60 s |

The rows are same-build pairs on the engine release before the shipped one.
On the shipped release the 128-sequence recipe was run at 1024 only: SLO-1 24
req/s (22.9 achieved, TTFT p99 394 ms, TPOT p99 38 ms), no SLO-2, a collapse
from 28 with the running window full and the decode step near 75 ms at 127
running. That release's step at a full window bounds the bed below the
previous release's 512 knee, and without a 512 arm on it the ceiling's own
effect on the shipped release is not separated from the release's step time
(that arm is owed); the rows above are the measured basis of the rule, not a
reading of the shipped release.

The cap that captures a recipe's gain follows its running window (about eight
times `--max-num-seqs` on these three), not one ceiling: with a window of 128,
1024 buys the whole of 2048's gain at a third of the memory; with 256 the gain
needs 2048; with 32 nothing above the launch default buys anything (on the
128-window recipe, 8k prompts at a 94 % cache hit held the ramp's top on 512
and 2048 alike: that shape's knee lay above the ramp, which is why the wide
shape is the one in the table). On single-node pre-SM 9.0 CUDA or ROCm/non-CUDA
platforms the launch default ceiling stays at the memory-neutral 512 on both
legacy and split configs; on multi-node or undetected/failed-probe CUDA launches
the default ceiling is 512 on legacy configs, while split-field vLLM 0.35.0+
configs keep the engine's default whenever the step exceeds 512 (preserving SM
10.x's 8192-token prefill and `--max-num-seqs` decode defaults); and single-node
non-SM-10.x SM 9.0+ CUDA GPUs default to 1024. A recipe that needs a specific
cap (including restoring 512 or 1024 on multi-node split-field launches) sets
explicit `max_prefill_cudagraph_capture_tokens` and
`max_decode_cudagraph_capture_requests` in `--compilation-config` (or
`--max-cudagraph-capture-size N` on legacy configs) among the recipe's flags
(they travel with the command line to every rank of a multi-node engine),
or `SMG_VLLM_CUDAGRAPH_CAPTURE_CAP=N` in the environment of every rank's
process, a ceiling the derivation still bounds by the admission step and applies
where it raises the engine's default without lowering any platform. Graph memory per captured size was
0.011-0.021 GiB per rank on these three models, which is how the KV-cache
cost above scales with the capture list.

#### Multi-node engines: the worker pod's liveness

An engine whose tensor-parallel ranks span pods runs its EngineCore and the
gRPC servicer on a leader pod (`--nnodes N --node-rank 0 --master-addr <its
own address> --master-port <port>`) and the other ranks on worker pods
(`vllm serve <model> --headless --nnodes N --node-rank <k> --master-addr
<the leader>`, the same engine flags). Every rank joins the process group
through the leader's TCP store at `--master-port` and keeps that connection
for its lifetime. When the leader's engine goes away (the pod restarts, or
the servicer gives up on a start), the ranks on the worker pods are not
told: their store connection is dead and they wait on it, the next leader
waits for ranks that never join, and a worker probe that only asks whether
the engine process exists (`grep vllm /proc/1/cmdline`) keeps those orphans
running until someone deletes the pod. A leader restart must restart its
workers: ranks cannot re-join a store they were not started against.

`python -m smg_grpc_servicer.vllm.worker_probe` is the worker pod's probe.
It passes while at least one TCP connection from the pod to the leader's
store port is established and fails otherwise, so the kubelet restarts the
worker and its fresh ranks join the new leader within `periodSeconds x
failureThreshold`. Without arguments it reads `--master-addr` and
`--master-port` off the worker's own command line (`/proc/1/cmdline`);
`--leader <name>` names the leader by its stable DNS name instead,
re-resolved on every run, so that a recreated leader pod at a new address
fails the probe even while the stale connections to the old one linger, and
`--port` names the store port. The ranks connect to the store early in
their start, before the model loads, so the same command serves as the
startup probe, with a budget that covers waiting for the leader. Run it
with `python3 -I`: the probe itself needs only the standard library, but
the engine's `PYTHONPATH` may carry site customizations that import the
engine, and an interpreter start on a node saturated by the weight stream
takes seconds; `-I` leaves both out, and `timeoutSeconds` of 30 or more
keeps a slow start from counting as a failure:

```yaml
# the worker pod's container; LEADER_HOST is the leader's stable DNS name
startupProbe:
  exec: {command: [/bin/sh, -c, 'python3 -I -m smg_grpc_servicer.vllm.worker_probe --leader "$LEADER_HOST"']}
  periodSeconds: 30
  timeoutSeconds: 30
  failureThreshold: 480
livenessProbe:
  exec: {command: [/bin/sh, -c, 'python3 -I -m smg_grpc_servicer.vllm.worker_probe --leader "$LEADER_HOST"']}
  periodSeconds: 30
  timeoutSeconds: 30
  failureThreshold: 3
```

### MLX

```bash
python -m smg_grpc_servicer.mlx --model meta-llama/Llama-2-7b-hf --host 0.0.0.0 --port 50051
```

### TokenSpeed

```bash
# Rust request path (the default)
python -m smg_grpc_servicer.tokenspeed --model meta-llama/Llama-2-7b-hf --host 0.0.0.0 --port 50051

# The deprecated Python servicer, same entrypoint (the launcher logs the deprecation)
python -m smg_grpc_servicer.tokenspeed --model meta-llama/Llama-2-7b-hf --host 0.0.0.0 --port 50051 --servicer-impl python

# The environment form, overridden by the flag when both are given
SMG_TOKENSPEED_SERVICER_IMPL=python python -m smg_grpc_servicer.tokenspeed --model meta-llama/Llama-2-7b-hf --port 50051
```

Without `--kv-events-config`, the servicer turns TokenSpeed's ZMQ KV-event
publisher on by itself, under either implementation, before the engine is
built, at a free `dp_size`-wide port block on the host (kept clear of `--port`,
`--grpc-port`, `--disaggregation-bootstrap-port`, `--peer-prefix-port`,
`--metrics-port`, `--servicer-metrics-port`, leader `--dist-init-addr`, and the
handshake port) rather than TokenSpeed's fixed default, so `SubscribeKvEvents`
relays the events a cache-aware router routes by and workers that share a host
do not collide; an explicit configuration is kept as given (and rejected with
exit code 2 before startup if a fixed TCP `endpoint` or `replay_endpoint`
range `[base, base + dp_size)` exceeds 65535, overlaps the other endpoint, or
collides with any reserved launch port; non-TCP/IPC and port-0 endpoints are
left untouched), and `SMG_TOKENSPEED_SERVICER_KV_EVENTS=0`
leaves the publisher off. An encode worker (`--disaggregation-mode encode`) has
no KV cache and is left as given. TokenSpeed's KV-event publisher requires a
continuous full-history cache group (matching `validate_kv_events_cache_groups`):
State-only, SWA-only, and State + SWA layouts leave the publisher off on every
engine. Hybrid Full + State models (such as Gated DeltaNet or Mamba with
full-attention layers) get KV events by default when `tokenspeed_engine.scheduler`
is installed (or when an older scheduler's `KVEvent.BlockStored` carries
`group_idx`); older engines without either keep Full + State off and log why
once (`KV event publishing left off: ...`); `--kv-events-config` turns it on
anyway.

This is the process `ts serve` spawns for its gRPC worker; `--servicer-impl`
is this package's flag (listed first by `--help`, ahead of TokenSpeed's own
flags), and `SMG_TOKENSPEED_SERVICER_IMPL` is the fallback the flag overrides
(flag, then the environment, then `rust`; the launcher logs which one
decided, and a `python` chosen by either logs the deprecation line). On the
default, `rust`, the same process serves the
`tokenspeed.grpc.scheduler.TokenSpeedScheduler` contract from Rust
(`smg.servicer.TokenSpeedGrpcServer`, which needs the `smg` wheel): the
launcher computes the model and server facts from TokenSpeed's own config,
runs the scheduler(s) headless in a spawned child over the msgpack ZMQ wire,
and supervises both. What that wire does not carry is reported, not emulated:
`FlushCache` and profiling ride the wire's control call on a scheduler whose
handshake declares its control reply (the control-wire revision) and answer
UNIMPLEMENTED, naming the gap, on one that does not; ranked `top_logprobs` and
prompt logprobs are refused, and the RL control-plane extras (the `rl.*`
advertisement, the live `weight_version` on generate responses, `is_paused`)
stay with the Python implementation; the Rust server redacts credentials from
`server_args` the same way. Prefill/decode disaggregation is served on this
path: a request's `kv_bootstrap_info` rides the wire in the scheduler's own
bootstrap slots as the Python servicer forwards it, a prefill launch starts
the engine's KV bootstrap server in the launcher process before the ranks (as
the engine's own frontend does), and under attention data parallelism the
servicer places a disaggregated request on the rank of its room's residue,
the engine's own dispatch rule, and an aggregated one on its
`data_parallel_rank` pin. The EPD prefill side is served the same way (each
item's `encode_bootstrap_info` entry rides on the item); the EPD encode role
(`--disaggregation-mode encode`) is served on an engine whose handshake lists
the encode request: the servicer mounts the encoder service next to the
scheduler's discovery surface, hands each `Encode` to the worker over the wire
(the worker's own rendezvous address rides in every request, as the Python
encoder servicer fills it) and refuses `Generate` and the scheduler's control RPCs there by name; an engine whose wire
predates the encode request is refused before anything starts (its encode rank
never dials the handshake, so the launch would otherwise wait in silence), one
that lists no encode request fails the start by name, and the Python servicer
serves the role on either. `SubscribeKvEvents` relays
TokenSpeed's ZMQ KV-event publisher, which the servicer turns on by itself, on
this path as on the Python one, when the launcher is given no
`--kv-events-config`, at a free `dp_size`-wide port block on the host clear of
reserved launch ports rather than TokenSpeed's fixed default (an explicit one
is kept as given when its TCP rank range does not collide with reserved launch
ports or its replay range; `SMG_TOKENSPEED_SERVICER_KV_EVENTS=0` leaves the
publisher off; layouts without a full-history cache group, or Full + State on
older engines, leave it off, as above).
Tuning:
`SMG_TOKENSPEED_SERVICER_HANDSHAKE_PORT` (default: a
free port), `SMG_TOKENSPEED_SERVICER_DRAIN_SECS` (default 30: the most a shutdown signal
waits for in-flight streams; it stops as soon as none is left, a second signal
at once; the pod's termination grace must cover it as for vLLM above),
`SMG_TOKENSPEED_SERVICER_DRAIN_LINGER_SECS` (default 1: how long the scheduler
stays up after the last stream, within the drain bound),
`SMG_TOKENSPEED_SERVICER_WARMUP` (the planned warm-up before SERVING, as for
vLLM above: `full` by default, `fast`, `off`, a budget in seconds or
`<level>:<seconds>`; planned from `--max-num-seqs` and the chunk size or
`--max-prefill-tokens`; at the `full` level, on an engine of more than one
process (its parallel layout off the server arguments; a one-process engine
plans the classes alone, like the other engines, since the hang below needs
a collective waiting on a peer), this engine's plan also visits
every prompt length up to the chunk size the class ladder leaves out, last,
in an order whose every prefix is a uniform spread (`fast` plans the classes
alone and leaves the hazard below open, which the start log says): a chunked prefill's last chunk is any count
below the chunk size, a prefill chunk reaches two cuBLAS GEMMs here (the
compressor's fp32 router projection above 32 tokens, the grouped output
projection's batched GEMM) whose kernels the library picks per token count
and loads on first use, and such a first use during serving, with the
overlapped previous chunk's TP collective in flight, has deadlocked the
forward; at a 4,096-token chunk that is 4,042 one-token requests after the
ladder's 54, about 0.17 s each on a four-GPU node (692 s measured for the
whole pass, inside this engine's 900 s default budget; with no chunk size set
the engine's default step of 8,192 tokens gives about 8,140 remainders, about
1,380 s, which the budget cuts about halfway, evenly: set a chunk size or a
larger budget to cover every count); the Python servicer runs the same plan
over its own port after its first warm-up request, and both skip it on a
disaggregation role; under attention data parallelism the servicer routes a
request by load, not by rank, so each prefill shape, the chunk remainders
included, warms one rank and the log says so: there the remainder hazard
stays open on the ranks a count did not reach until the wire can pin a rank),
`SMG_TOKENSPEED_SERVICER_WARMUP_REMAINDERS` (whether the `full` level plans
those remainders: `auto`, the default, on an engine of more than one process
or of an unknown layout, as above; `on` whatever the layout; `off` never, for
an engine that loads those kernels itself before it reports ready, with a
WARNING at start on an engine of more than one process or of an unknown
layout; any other value refuses to start, on either servicer and whatever
the warm-up level or the role: one ERROR line and exit code 2 before the
engine starts; the engine's prefill graphs do not cover the remainders,
since those library GEMMs run eagerly, in the attention graph break or the
eager narrowing layer, at each forward's real token count),
`SMG_TOKENSPEED_SERVICER_STARTUP_TIMEOUT_SECS` (default 1800) and
`SMG_TOKENSPEED_SERVICER_STARTUP_CEILING_SECS` (default 14400; the two startup
bounds as for vLLM above: the launcher reports the scheduler process alive each
time it polls it, so a slow but living start completes, under the ceiling, and
0 lifts the ceiling), `SMG_TOKENSPEED_SERVICER_SILENCE_TIMEOUT_SECS` (default
300) and `SMG_TOKENSPEED_SERVICER_PREFILL_TOKENS_PER_SEC` (default 2000; the
connected scheduler's silence bound and its prefill allowance as for vLLM
above: this wire carries token batches only, so a batch of long prompts is
silent for as long as its prefill takes; the KV events the scheduler
publishes through it (`--kv-events-config`) count as signs of life, and the
allowance, 500 s per million pending prompt tokens at the default rate, is
what keeps a prefill from reading as a dead scheduler when it publishes
none), `SMG_ZMQ_SOCKET_DIR`, `SMG_SERVICER_WORKER_THREADS`
(default 1, for the one runtime `server.rs` builds for the vLLM, SGLang and
TokenSpeed Rust servicers alike: one runtime worker carries about 100k output
tokens/s on one connection with its lock uncontended; raise it to 2-4 when one
engine serves more than about 512 concurrent streams and their inter-token p99
matters more than the servicer's CPU).

Both TokenSpeed servicers advertise, as `server_args` keys, the engine's
reasoning parser (`engine_reasoning_parser`; `reasoning_parser` is the
per-model parser override a router reads off a worker's labels) and where its
grammar starts on a prompt that ends inside the model's thinking block
(`constrained_decoding_start`): always `first_token`, since this engine's grammar
manager has no reasoning gate and starts every grammar at the first generated
token (`--reasoning-parser` only has a JSON-schema constraint rewritten into a
structural tag that lets the thought precede the JSON). A router shapes a
forced tool call's grammar by it as the engine's own server would: the thought
and then the calls, so the call is not forced into the thought.

They also carry the grammar backend the engine runs as the `grammar_backend`
key, resolved: `--grammar-backend` as given (`xgrammar` or `none`), else the
checkpoint's default once the engine has read it (`none` for most checkpoints;
the key is absent until it has). The Rust servicer refuses a constraint that
backend cannot enforce before the scheduler, as the vLLM servicer does: every
kind under `none` (the scheduler itself would admit the request and abort it
with a 400 that its slim wire reports as a bare `abort`, an empty answer to the
caller), and a JSON-schema feature xgrammar drops or bounds that leave no value
under `xgrammar`; with no key
it judges nothing ahead of the engine.

The Rust servicer's launcher also writes the `structural_tag_vocabulary` key
(`older`) when the xgrammar installed beside the engine predates 0.1.34
(0.1.33 added `optional`, `plus`, `star` and `token`, and 0.1.34 is the first
release that also accepts an unlimited element before the end of a sequence),
under `xgrammar` or a backend not yet resolved, and
`xgrammar-0.2.7` from that release on under `xgrammar`; a router spells an `older`
worker's structural tags without `optional`, `plus`, `star` or words after an
unlimited element (a `token` node stays as derived).

Both TokenSpeed servicers also report the engine's constrained-decoding policy,
when it declares one, as `GetServerInfo.constrained_decoding` (a field of its
own, not a `server_args` key): `always` for a model that takes a grammar on
every turn, `requested` for one only when the request asks. The servicers read
it as `constrained_decoding` off TokenSpeed's `ServerArgs`, else its
`ModelConfig`. A router turns the field into the worker's `constrained_decoding`
label, and its gRPC request building follows the selected worker's policy (under
PD the decode worker's). `requested`, the default, constrains what a request asks
for. `always`, on an engine that starts the grammar at the first token, gives
every turn the grammar of the model's response template table where that table
spells whole turns; otherwise it constrains the calls a tool request allows under
`auto`.

#### Start settings for TokenSpeed

When the operator omits it on the CLI, the TokenSpeed servicer sets this engine start default on single-node aggregated generation launches (`--disaggregation-mode` unset or `null`, `--nnodes 1`) and logs one `INFO` line naming the chosen setting:

- `--prefill-decode-interval 2` (runs two decode steps between prefill chunks to shorten mid-answer pauses; a long prompt that arrives while answers are running starts answering later, so pass `--prefill-decode-interval 0` where time to first token matters more; explicit `--prefill-decode-interval` values, direct programmatic `ServerArgs` with `0`, disaggregated `prefill`/`decode`/`encode` roles, the prefill-delay gate `--prefill-attempt-interval`/`--prefill-any-attempt-interval`, multi-node launches, and TokenSpeed builds without the field are left untouched).

Pass an explicit `--prefill-decode-interval` flag to override, or set `SMG_TOKENSPEED_SERVICER_DEFAULTS=off` (or `0`/`engine`) to leave servicer start defaults off. Multi-node launches (`--nnodes > 1`) keep the engine default (`0`) so leader and headless worker rank schedulers agree, unless `--prefill-decode-interval` is passed explicitly on every pod.

#### Metrics (`--servicer-metrics-port`)

On the Rust servicer (the default), `--servicer-metrics-port <port>` (and
`--servicer-metrics-host`, defaulting to the gRPC `--host`) serves its Prometheus metrics
on a listener of its own; `SMG_TOKENSPEED_SERVICER_METRICS_PORT` /
`SMG_TOKENSPEED_SERVICER_METRICS_HOST` are the environment forms the flags
override, and without either there is no endpoint. The families and labels are
the ones every engine's Rust servicer exposes (see the vLLM section above):
requests by finish reason, refusals, errors, in-flight requests, prompt /
cached / generated tokens, the latency histograms, the lifecycle state. A port
equal to `--port` is refused before the engine starts, and the flag is refused
under the Python servicer, which exposes no endpoint.

```bash
python -m smg_grpc_servicer.tokenspeed --model <model> --port 50051 --servicer-metrics-port 29100
```

TokenSpeed's `--metrics-port` and `--metrics-host` configure the engine's own
endpoint and are forwarded unchanged under either servicer implementation.
Use `--servicer-metrics-port` and `--servicer-metrics-host` for the servicer
endpoint previously selected by those flags. The environment variable names
remain unchanged.

#### Multi-node engines: the worker pod's liveness

An engine whose tensor-parallel ranks span pods is launched on every pod with
the same flags, `--nnodes N --dist-init-addr <the leader>:<port>` among them,
and the pod's own `--node-rank <k>`: the launcher above on the leader pod
(`--node-rank 0`, where the gRPC servicer runs), the scheduler ranks alone on
the worker pods. Every rank joins the process group through the TCP store at
`--dist-init-addr`, which rank 0 on the leader pod hosts, and keeps that
connection for its lifetime, so the contract of the vLLM section above holds
here too: a leader restart must restart its workers, and
`python -m smg_grpc_servicer.tokenspeed.worker_probe` is the worker pod's
probe. It passes while at least one TCP connection from the pod to the
leader's store port is established and fails otherwise; without arguments it
reads the leader and the port off `--dist-init-addr` on the worker's own
command line (`/proc/1/cmdline`), `--leader <name>` names the leader by its
stable DNS name instead, re-resolved on every run, and `--port` names the
store port (both are needed when TokenSpeed derives the flag from a multi-node
Slurm step's environment rather than the command line). Run it with
`python3 -I` and a `timeoutSeconds` of 30 or more, as above:

```yaml
# the worker pod's container; LEADER_HOST is the leader's stable DNS name
startupProbe:
  exec: {command: [/bin/sh, -c, 'python3 -I -m smg_grpc_servicer.tokenspeed.worker_probe --leader "$LEADER_HOST"']}
  periodSeconds: 30
  timeoutSeconds: 30
  failureThreshold: 480
livenessProbe:
  exec: {command: [/bin/sh, -c, 'python3 -I -m smg_grpc_servicer.tokenspeed.worker_probe --leader "$LEADER_HOST"']}
  periodSeconds: 30
  timeoutSeconds: 30
  failureThreshold: 3
```

### SGLang

```bash
python -m smg_grpc_servicer.sglang --model-path meta-llama/Llama-2-7b-hf --port 50051
```

On SGLang `< 1.0`, `sglang serve --model-path meta-llama/Llama-2-7b-hf --grpc-mode`
also launches the servicer. SGLang `1.0+` restricts `--grpc-mode` to
`--encoder-only`, so use `python -m smg_grpc_servicer.sglang` directly.

With an object storage source (`s3://`, `gs://`, or `az://`), the frontend
prepares SGLang's metadata cache before reading model configuration. Weights
keep streaming from the original URI; only metadata is downloaded to disk.
Both servicers use that local cache for `GetTokenizer`, so the gateway can
fetch the tokenizer, chat templates, generation and processor configs from
the worker without object storage credentials or a shared filesystem.
The checkpoint must include those files. An explicit `--tokenizer-path`
selects its own tokenizer source, including a local directory or Hub ID.
Metadata download errors stop startup before the gRPC server binds.

Without `--kv-events-config`, the servicer turns SGLang's ZMQ KV-event
publisher on by itself, under either implementation, before the schedulers are
started, at a port found free on the host rather than SGLang's fixed default,
so `SubscribeKvEvents` relays the events a cache-aware router routes by and
workers that share a host do not collide; an explicit configuration is kept as
given, its endpoint and off included, and `SMG_SGLANG_SERVICER_KV_EVENTS=0`
leaves the publisher off.

Both SGLang servicers advertise the engine's `--limit-mm-data-per-request` as
the flat `mm_item_limits` label (`image=1,video=1`) in `GetServerInfo`'s
`server_args`, so a router that preprocesses media itself holds requests to
the engine's limits: the precomputed inputs it sends bypass the tokenizer
manager's own check. Without the flag the engine has no such limit and the
label is absent.

They also advertise, as `server_args` keys, the engine's reasoning parser
(`engine_reasoning_parser`; `reasoning_parser` is the per-model parser override
a router reads off a worker's labels) and where its grammar starts on a prompt
that ends inside the model's thinking block (`constrained_decoding_start`):
`after_reasoning` with `--reasoning-parser`, since the scheduler then wraps its
grammar backend in a reasoner that holds a request's grammar back until the
parser's thought-end sequence has been generated (for a request that asks for
reasoning, which a router does on a thinking prompt), `first_token` without
one. A router shapes a forced tool call's grammar by it as the engine's own
server would: the bare calls behind the parser's gate, so the call is forced
right there; the thought and then the calls from the first token.

They also carry the grammar backend the scheduler runs as the `grammar_backend`
key, resolved: `--grammar-backend` as given (`xgrammar`, `outlines`,
`llguidance` or `none`), `xgrammar` when it was not given, and `none` under
`--skip-tokenizer-init`, since the scheduler builds no grammar backend without
its tokenizer. The Rust servicer refuses a constraint that backend cannot
enforce before the scheduler, as the vLLM servicer does: every kind under
`none` (the scheduler itself would admit the request and abort it with a 400),
an EBNF grammar or a structural tag under `outlines`, which compiles JSON
schemas and regular expressions only (a tag that holds nothing but a JSON
answer's schema goes to it as that schema), a structural tag without
top-level `structures` and `triggers` under `llguidance`, which reads a tag by
those two keys alone (so it serves no tool call the gateway constrains by a
tag, nor the JSON answers and the caller's own tags the vLLM section above
names), and a JSON-schema feature xgrammar drops or bounds that leave no value
under `xgrammar`; a backend it
does not know (a plugin of the scheduler's) is left to the engine.

The Rust servicer's launcher also writes the `structural_tag_vocabulary` key
(`older`) when the xgrammar installed beside the engine predates 0.1.34
(0.1.33 added `optional`, `plus`, `star` and `token`, and 0.1.34 is the first
release that also accepts an unlimited element before the end of a sequence),
under `xgrammar` or an unresolved backend, and
`xgrammar-0.2.7` from that release on under `xgrammar`; a router spells an `older`
worker's structural tags without `optional`, `plus`, `star` or words after an
unlimited element (a `token` node stays as derived).

#### Start settings for SGLang

When the operator leaves them unstated, the SGLang servicer sets these engine start defaults and logs one line per chosen setting:

- `--prefill-decode-interval 2` on aggregated generation launches (runs two decode steps between prefill chunks to shorten mid-answer pauses; a long prompt that arrives while answers are running starts answering later, so pass `--prefill-decode-interval 0` where time to first token matters more; explicit values, including `0`, and SGLang's own model-specific intervals are kept).
- `--mamba-radix-cache-strategy extra_buffer_lazy` on aggregated launches of hybrid models where SGLang resolves `extra_buffer` with overlap enabled and `--pp-size 1` (reserves fewer recurrent-state slots per request, raising `max_running_requests`).
- `--max-running-requests` capped at SGLang's resolved decode CUDA-graph batch ceiling (`cuda_graph_config.decode.max_bs * attn_dp_width`) on aggregated launches with radix cache on and on disaggregated decode launches, when decode CUDA graphs are enabled and `--pp-size 1`, so a server neither runs nor states more places than its fast path can serve (smaller KV-cache bounds still apply, as do state-cache bounds when radix cache is on, and an explicit `--max-running-requests` or `--cuda-graph-max-bs-decode` is respected). Disaggregated decode includes default decode, where SGLang disables radix cache and sizes the recurrent-state pool from this cap; it excludes state-free decode radix launches and, when radix cache is off, non-compressed hybrid sliding-window models unless `--disable-hybrid-swa-memory` is set.

Pass an explicit flag to override any of these settings, or set `SMG_SGLANG_SERVICER_DEFAULTS=off` (or `0`/`engine`) to leave all servicer start defaults off. On a multi-node launch, set it the same way on every pod and run the same servicer build on every pod: follower pods apply these defaults too, and ranks that disagree on them can hang.

Two things remain for the operator to configure:

- **Host-memory cache (`--enable-hierarchical-cache`)**: left opt-in because SGLang's host-memory auto-sizing still fails at startup when pod memory headroom after its 10 GiB reserve is exhausted or cgroup limits cannot be read, and pinning host memory adds about a minute to startup. When the pod reserves host memory, pass `--enable-hierarchical-cache` (leave `--hicache-ratio` unset so SGLang scales down from 2 to fit the pod, or pass `--hicache-ratio 2` when the pod reserves twice each server's GPU KV-cache room, about 70 GB per server in the runs below). Grand Central's prefix index tracks host-tier blocks too.
- **Gateway admission bound (`--max-concurrent-requests`)**: when unset (`-1`), standalone single-model gateways automatically derive this 90 % bound from healthy servers' reported `max_running_requests` divided across gateways and export it as `smg_admission_inflight_limit` (multi-model, labeled-pool and controller-following fleets keep the host-derived fallback of 1024 per available core, at least 4096; an explicit value pins one bound that every pool and model shares). Do not use a Grand Central admission `load_limits` rule with `scheduler` ([the admission step](../crates/grand_central/docs/admission.md)) for this bound: per-server limits let held requests drain onto any server with room while `not-overloaded` excludes a full server that holds the prefix. The gateway's `--queue-size` holds requests globally so cache-aware routing still picks the server holding the prefix (default `10` when `--max-concurrent-requests` is `-1` on a standalone gateway without `--grand-central-address` or `--priority-scheduler-enabled`, including multi-model, labeled-pool, and holding-policy fleets, and `100` otherwise; explicit values including `0` and `100` are kept).

To verify the setup, check `max_running_requests` in SGLang's startup log and `smg_admission_queue_depth` on the gateway (0 except during bursts). For host-cache hits, pass `--enable-metrics` and read `sglang:prefill_effective_tokens_total{mode="host_hit"}` from `GET /metrics` on `--smg-http-sidecar-port` or `--port + 1`, not `--metrics-port` (see [Metrics](#metrics---metrics-port-1)).

Measured on real single-GPU servers running Qwen4-35B-A3B FP8 with SGLang 1.0.1 behind the Rust servicer (with all three settings and the 90 % gateway bound): chats beside long documents rose from 76–79 % to 96–97 % of answers in time; mixed chat, coding, and agent traffic rose from 4.3 to 5.1 requests/s per server with 99th-percentile mid-answer pauses falling from 1.3–1.9 s to 0.24–0.27 s. Only all three settings together were measured, on one hybrid model and SGLang 1.0.1; plain transformer models, other traffic mixes, or other SGLang versions may behave differently.

#### Preloaded LoRA adapters

Both SGLang gRPC servicers support inference with adapters loaded at startup:

```bash
python -m smg_grpc_servicer.sglang --model-path BASE_MODEL \
    --enable-lora --lora-paths adapter=/weights/adapter
```

For `/v1/chat/completions` and `/v1/completions`, select the adapter with
`"model":"BASE_MODEL:adapter"`, as on SGLang's OpenAI-compatible API.
SMG routes and tokenizes using the registered base model (aliases are
accepted), then forwards the adapter to the SGLang gRPC worker. Responses
report the canonical base model with the adapter suffix. Exact registered
model names or aliases containing `:` take precedence over this syntax.
The extension `"lora_path":"adapter"` with a separate base `model` is also
accepted; if both selectors are supplied, they must agree.

For native `/generate`, send `"lora_path":"adapter"` or `lora_id`. If both
are supplied, they must match. For example, with `SMG_URL` set to the gateway's URL:

```bash
curl "$SMG_URL/generate" -H 'Content-Type: application/json' \
    -d '{"model":"BASE_MODEL","text":"Hello","lora_path":"adapter","sampling_params":{"max_new_tokens":16}}'
```

The worker resolves adapter names to SGLang's preloaded internal IDs; direct
gRPC callers can supply either in `GenerateRequest.lora_id` and inspect them
with `ListLoadedLoRAAdapters`. Unknown adapters and requests to a worker
without LoRA enabled fail with `INVALID_ARGUMENT`. Omitting the selector
uses the base model. Streaming and multiple choices use the same adapter.
Preload the selected adapter on every eligible worker, including both sides
of a prefill/decode pair. Runtime `LoadLoRAAdapter` and `UnloadLoRAAdapter`
remain unimplemented; changing adapters requires restarting the worker.
LoRA requests stay on SGLang gRPC workers in a mixed-runtime pool. Adapter
names also partition cache affinity to match SGLang's KV events. Internal
IDs use their own isolated routing partition but do not match name-keyed
KV events; use adapter names for cache-aware placement.
Media-bearing gateway EPD requests remain unsupported for SGLang and are
refused rather than falling back to another runtime's base model.

#### Cache partition

Both SGLang gRPC servicers give `GenerateRequest.cache_partition` to the
scheduler as its two separate fields, `cache_salt` and `extra_key`. Two
requests share prefix-cache blocks only when both values are equal. An empty
string is unset. Send the same two values to both sides of a prefill/decode
pair. The servicers advertise the fields they read as the
`cache_partition_fields` key of `server_args` (`cache_salt,extra_key`). The
Python servicer does not write the key when the installed `smg-grpc-proto` does
not have the field.

#### KV-event recovery

To retain cache knowledge across a recoverable event gap, configure SGLang's
`--kv-events-config` with both a PUB endpoint and a replay endpoint, for example:

```json
{"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:5558","buffer_steps":10000}
```

The bridge subscribes to live events before requesting missed batches from the
replay endpoint, preserves publisher sequence numbers, and removes overlap at
handoff. Both subscriptions currently use DP rank 0; allocate non-overlapping
port ranges if multiple DP ranks publish events. The Rust servicer's relay
uses the same replay endpoint (the vLLM, SGLang and TokenSpeed launchers all
pass `replay_endpoint` from the engine's kv-events config) for gaps in flight
and for the batches published before its subscription joined the publisher;
without one those are counted as lost or unknown, never silently skipped. The
relay dials the publisher every second from the servicer's start, so its
subscription lands within a second of the engine binding the socket, and the
launcher starts its planned warm-up only after that, so the warm-up's batches
(the engine's first) are the first the relay's history records.

Without replay, or when history is expired, empty, malformed, or unavailable
(timeout: five seconds), the bridge reports `OUT_OF_RANGE` before streaming or
`DATA_LOSS` after streaming starts. SMG discards that worker's stale mappings and
resubscribes with zero. A zero cursor rebuilds knowledge from subsequent live
events; it is not a complete cache snapshot: this bridge relays per call and
keeps no history or block record between calls, so it has nothing older to
serve. The Rust servicer's relay (`crates/engine_servicer`, the vLLM servicer
and `SMG_SGLANG_SERVICER_IMPL=rust`) does: it keeps a bounded history and the
engine's live blocks for the servicer's lifetime, serves the history to a
subscription from zero while it is complete, and a state snapshot
(`KvSnapshotChunk`) before live events once the window has rolled. An empty
replay is conservatively reset because it cannot distinguish an idle publisher
from a restarted one.

The load record on the stream differs the same way while the publisher is
quiet: the Python servicers repeat one record, that of the rank whose batch
went out last, and the Rust servicer's relay repeats every rank's record on
the rank's own clock. An engine with several data-parallel ranks behind one
address wants the Rust servicer.

#### Rust request path (`--servicer-impl rust`)

`python -m smg_grpc_servicer.sglang` (and `sglang serve --grpc-mode` on
SGLang `< 1.0`) hands the process to this package's `serve_grpc`. With `--servicer-impl rust`
that entry serves the `sglang.grpc.scheduler.SglangScheduler` contract from
Rust (`smg.servicer.SglangGrpcServer`, which needs the `smg` wheel) instead:
the scheduler runs headless in a spawned child over the msgpack ZMQ wire
below, the Rust server speaks the gRPC contract on top of it, and Python keeps
the lifecycle only. The flag is this package's, as it is for vLLM: SGLang
loads it as an `sglang.srt.plugins` entry point while it builds its parser
(`smg_grpc_servicer/sglang/plugin.py`), and `SMG_SGLANG_SERVICER_IMPL` is the
fallback the flag overrides (flag, then the environment, then `rust`; the
servicer logs which one decided, and a `python` chosen by either logs the
deprecation line). A `SGLANG_PLUGINS` whitelist without
`smg-servicer` removes the flag, not the environment form.

```bash
# Rust request path (the default)
python -m smg_grpc_servicer.sglang --model-path Qwen/Qwen3-0.6B --port 30000

# The deprecated Python servicer, same entrypoint (the launcher logs the deprecation)
python -m smg_grpc_servicer.sglang --model-path Qwen/Qwen3-0.6B --port 30000 --servicer-impl python

# The environment form, overridden by the flag when both are given
SMG_SGLANG_SERVICER_IMPL=python python -m smg_grpc_servicer.sglang --model-path Qwen/Qwen3-0.6B --port 30000
```

`python -m smg_grpc_servicer.sglang --help` (and `python -m sglang.launch_server --help`)
list the flag; `sglang serve --help` prints SGLang's help before it loads plugins, so the
flag is missing from that listing but accepted. The Router cannot tell the two implementations apart: text
generation with sampled and prompt logprobs, reasoning-token counts, LoRA ids
and custom logit processors forwarded as the Python servicer forwards them,
`Embed`, `FlushCache` and profiling (the scheduler's own control requests,
carried by the wire's control call) all answer as the Python servicer does.
Hidden states (`return_hidden_states`) are served on this path, and on this
path only: the final hidden layer's vector per position a forward ran on (the
prompt positions the prefill computed, then each generated token fed back:
(prompt - cached prefix) + generated - 1 rows, with absolute positions anchored
from the engine's counters), the prefill block on the first chunk, a decode
step's rows on each later one and the whole list on the completion, within the
scheduler's `--return-hidden-states-mode` cap, which both servicers keep ahead
of the scheduler with the engine's own words; the Python servicer then refuses
the request by name (`INVALID_ARGUMENT`, pointing at `--servicer-impl rust`),
where it once accepted the flag and returned nothing.
Prefill/decode disaggregation (`--disaggregation-mode prefill|decode`) works as
on the Python servicer: a request's bootstrap fields (host, port, room) ride
the scheduler's own request struct over the wire, the prefill side's bootstrap
server starts in the servicer process before the ranks, and `GetServerInfo`
carries the server args the Router pairs on. Multimodal inputs reach the
scheduler as its own processor output: the preprocessed tensors the Router's
media pipeline sends ride the wire as SGLang's own tensor encoding, and the
scheduler hashes, pads and positions them as it does behind the Python
servicer; `supports_vision` is advertised as SGLang's model config decides it.
The language side of encode/prefill disaggregation (`--language-only`) works as
behind SGLang's own frontend: the servicer process runs SGLang's own encoder
bootstrap server and receiver (`--encoder-bootstrap-port`, `--encoder-urls`,
the receiver's transport by `SGLANG_ENCODER_MM_RECEIVER_MODE`), a request's
image references (`mm_inputs.image_urls`, with the prompt tokenized but not
expanded and no tensors) go to the encoders through them before the request
reaches the scheduler, the scheduler's request carries what the dispatch set
(its wait flag, the per-encoder assignment, the encoder list) and the prompt
text the scheduler rebuilds from once the embeddings arrive, and a dispatch
that fails afterwards reaches the scheduler as its own failure notice. A
request of references on any other worker, or on a language-only worker with
no encoder registered, is refused (`FAILED_PRECONDITION`) rather than answered
as text. A request the Router pins to a data-parallel rank (`--dp-size` above one
behind a dp-aware Router) goes to that rank's scheduler, as the engine's
data-parallel controller sends it behind SGLang's own frontend; a pin past the
connected ranks is refused as the caller's error. On the prefill side of a disaggregated pair a request runs on
the rank of its room's residue instead (`bootstrap_room % dp_size`: SGLang's
prefill side follows the room and its KV sender fails a request placed
elsewhere, and the decode side looks for the KV on that rank), the Router's pin
yielding to it (a warning on the connection's first such request, a debug line
on each later one); the decode side keeps the pin. A prefill side of
several plain data-parallel replicas (`--dp-size N` without attention DP) is
served when it follows the room (the engine's default on a prefill side, or
`--load-balance-method follow_bootstrap_room`): every replica reports
attention-DP rank 0 to the engine's KV sender, so each request names the
replica it runs on, and the decode side, which must run without
`SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK`, finds that replica by the
room. Under any other load-balance method, or with that variable on in the
prefill side's environment (it stands in for the decode side's, which the
launcher cannot see), the launch is refused: the decode side would wait for a
rank the sender never registers for a request that names its rank; attention
DP (`--tp-size N --attn-dp-size N`) serves those launches. The planned
warm-up pins each of its requests to a rank (on a prefill or decode side with a
stand-in room of that rank's residue), so every rank is warm before the Router
sends anything. What the wire does not carry is reported, not emulated: an `--encoder-only` launch is refused (SGLang's entrypoint runs
that role on its own encoder server, never on a servicer), a `--language-only`
launch on the `zmq_to_tokenizer` transfer backend is refused (the frontend
itself receives and processes the embeddings there, which neither servicer
runs), and LoRA loading answers UNIMPLEMENTED, as it does on the Python
servicer.
`SubscribeKvEvents` relays SGLang's ZMQ KV-event publisher, which the servicer
turns on by itself, on this path as on the Python one, when the launcher is
given no `--kv-events-config`, at a port found free on the host rather than
SGLang's fixed default (an explicit one is kept as given, its endpoint
included; `SMG_SGLANG_SERVICER_KV_EVENTS=0` leaves the publisher off). SGLang's
HTTP sidecar is not started on this path: its admin and profiling endpoints are
off, and the launcher serves its scheduler metrics (see Metrics below).
Tuning: `SMG_SGLANG_SERVICER_HANDSHAKE_PORT` (default: a
free port), `SMG_SGLANG_SERVICER_DRAIN_SECS` (default 30: the most a shutdown
signal waits for in-flight streams; it stops as soon as none is left, a second
signal at once; the pod's termination grace must cover it as for vLLM above),
`SMG_SGLANG_SERVICER_DRAIN_LINGER_SECS` (default 1: how long the scheduler
stays up after the last stream, within the drain bound),
`SMG_SGLANG_SERVICER_WARMUP` (the planned warm-up before SERVING, as for vLLM
above: `full` by default, `fast`, `off`, a budget in seconds or
`<level>:<seconds>`; planned from `--max-running-requests` and
`--chunked-prefill-size` or `--max-prefill-tokens`, the engine's defaults
where unset; the Python servicer runs the same plan over its own port after
its first warm-up request and skips it on a disaggregation role; the Rust
path plans a prefill or decode side as a single engine, its requests carrying
the engine's stand-in bootstrap so the side warms up without its peer, and the
language side of an encode-disaggregated deployment (`--language-only`) plans
as a single engine, so the first forward of its fresh scheduler is paid before
SERVING rather than by its first request, as the engine's own frontend warms
that role on the text path, and where its
frontend dispatches to the encoders the plan ends its shapes with one image
through them (the prompt the model's chat template renders around the
engine's own minimal warm-up image; a template without an image placeholder
leaves the media step out, a media step the encoders cannot serve yet is a logged step), so
the scheduler's first media forward is paid before SERVING too — except on managed EPD
Prefill/Decode workers, which have no frontend encoder dispatch and whose managed fence
refuses raw `mm_inputs`, so they plan text-only stand-in warm-up; a managed
encoder (`--encoder-only`) runs one minimal image through Rust preprocessing
and the encoder forward before SERVING under the same knob; under
data parallelism the Rust path (including managed EPD) pins each shape to every rank
(dividing `--max-running-requests` by the attention-DP width), whereas the Python servicer
routes a request by load, not by rank, so each prefill shape warms one rank and the log says so;
on a prefill side, `SMG_SGLANG_SERVICER_WARMUP_PREFILL_STEP` selects the prefill
ladder automatically by default, with explicit `on` and `off` overrides),
`SMG_SGLANG_SERVICER_STARTUP_TIMEOUT_SECS` (default 1800) and
`SMG_SGLANG_SERVICER_STARTUP_CEILING_SECS` (default 14400; the two startup
bounds as for vLLM above: the launcher reports the scheduler process alive each
time it polls it, so a slow but living start completes, under the ceiling, and
0 lifts the ceiling), `SMG_SGLANG_SERVICER_SILENCE_TIMEOUT_SECS` (default 300)
and `SMG_SGLANG_SERVICER_PREFILL_TOKENS_PER_SEC` (default 2000; the connected
scheduler's silence bound and its prefill allowance as for TokenSpeed above:
this wire too carries token batches only, and the scheduler's KV events count
as signs of life the same way), `SMG_ZMQ_SOCKET_DIR`,
`SMG_SERVICER_WORKER_THREADS`.

#### Metrics (`--metrics-port`)

Under the Rust servicer (the default), `--metrics-port <port>` (and
`--metrics-host`, defaulting to the gRPC `--host`) serves its Prometheus
metrics on a listener of its own; `SMG_SGLANG_SERVICER_METRICS_PORT` /
`SMG_SGLANG_SERVICER_METRICS_HOST` are the environment forms the flags
override, and without either there is no endpoint. The flags are this package's
(the same plugin that adds `--servicer-impl`); a `SGLANG_PLUGINS` whitelist
without `smg-servicer` removes them, not the environment form. The families
and labels are the ones every engine's Rust servicer exposes (see the vLLM
section above); the scheduler matches string stops itself, so this servicer
has no `smg_servicer_string_stops_total` series. A port equal to `--port` is
refused before the scheduler starts, and the flag is refused under the Python
servicer, which exposes no endpoint of its own. `python -m smg_grpc_servicer.sglang`
also refuses `--enable-metrics` under the Python servicer, which has no HTTP sidecar
on this entrypoint.

Under `--enable-metrics` the scheduler ranks record SGLang's scheduler series
(running and queued requests, KV cache usage, generation throughput, queue
time, cache hit rate) into Prometheus's multiprocess directory
(`PROMETHEUS_MULTIPROC_DIR`), and the launcher serves them where SGLang's HTTP
sidecar would: `GET /metrics` on `--host` at `--smg-http-sidecar-port`, else
`--port + 1`, under SGLang's own names. The sidecar's frontend series
(requests, aborts, time to first token, inter-token latency) are not recorded
on this path; the families above are their counterparts. A listener that
cannot start is logged, and the servicer runs on.

```bash
python -m smg_grpc_servicer.sglang --model-path Qwen/Qwen3-0.6B --port 30000 --metrics-port 29100
```

#### Headless over ZMQ (no SGLang change)

SMG can drive SGLang's scheduler directly over ZMQ, the same same-host lane it
has for vLLM and TokenSpeed, without a gRPC server or SGLang's tokenizer
manager in between:

```bash
python -m smg_grpc_servicer.sglang.headless \
    --zmq-handshake-address tcp://127.0.0.1:<port> --zmq-engine-index 0 \
    --model-path Qwen/Qwen3-0.6B [any SGLang server args]
```

`smg serve --backend sglang --connection-mode zmq` runs exactly this for each
worker, with the handshake port SMG derives from the worker's `ipc://` URL.
The gateway binds its `ipc://` sockets in a directory it must own: it creates
the directory itself (mode 0700) when it is missing, and refuses an existing
one that is not a real directory owned by its own uid (`ipc socket dir ... is
owned by uid 0 (expected 65532); refusing to bind unauthenticated ZMQ sockets
in a directory owned by another user`). The check is on the socket path's
parent, so a pod that shares an `emptyDir` (created by the kubelet, owned by
root) between the gateway and a headless scheduler has two shapes that pass
it: point the worker's `ipc://` URL into a subdirectory of the mount that does
not exist yet (mount at `/run/smg`, register `ipc:///run/smg/zmq/worker0`),
which the gateway creates itself at 0700 under its own uid and which lives as
long as the pod (this needs the mount writable by the gateway's uid, as an
`emptyDir` is when the kubelet creates it, mode 0777); or, when the mount
point itself is the socket directory or the mount is not writable by that uid,
an init container that creates the socket directory if needed and `chown`s it
to the gateway's uid (65532 in the published router image) before either
container starts. With both, the scheduler connects to the sockets in that
directory, so it runs as the same uid.
SMG's wait for the scheduler's HELLO, and for the READY and the registration
that follow it, is bounded per stage by the router's
`--zmq-startup-timeout-secs` (default 3600 s; `--router-zmq-startup-timeout-secs`
from `smg serve`): the scheduler dials in only after its model is loaded, so the
bound has to cover that load.
The launcher spawns the scheduler ranks the way SGLang's engine does; the
scheduler keeps its tokenizer (SMG tokenizes prompts, but SGLang's grammar
backend for constrained decoding only exists alongside a tokenizer). Inside
each rank, SGLang loads
this package's plugin (`smg_grpc_servicer.sglang.zmq_plugin`, registered under
the `sglang.srt.plugins` entry point and inert unless the launcher's
`SMG_SGLANG_ZMQ_HANDSHAKE` is set), which hooks the scheduler's own ingress
and egress seams: the rank that owns request I/O dials SMG's handshake once
its model is loaded, registers its geometry, decodes SMG's requests (the
scheduler's native `TokenizedGenerateReqInput` or `TokenizedEmbeddingReqInput`,
normalized and verified as the tokenizer manager would, and control calls
that become the scheduler's own `FlushCacheReqInput` or `ProfileReq`) and
answers with slim positional structs: a per-step token batch (token ids,
finish reason with message, matched stop and abort status, counts including
reasoning tokens, sampled-token and prompt logprobs with ranked top logprobs
when asked, and a scheduler-load tail), an embedding batch, and a control
reply under the call id. Requests the scheduler cannot serve, `n > 1` for
example (SMG fans out itself), are answered with a terminal abort rather than
dropped. SGLang itself is unchanged. The plugin declares the field order of
the structs it decodes in its ready response, and the Rust servicer checks the
prefixes it encodes against it once, at the handshake: a release that moves a
field inside them fails the engine link with the struct and the field named,
instead of refusing every request. The sampling parameters go out as their API
prefix (through `custom_params`), so a release that adds a field after it
decodes them unchanged; a struct change upstream otherwise shows up in
`grpc_servicer/tests/test_sglang_zmq_msgpack.py`.


#### Multi-node engines: the worker pod's liveness

An engine whose tensor-parallel ranks span pods is launched on every pod with
the same flags, `--nnodes N --dist-init-addr <the leader>:<port>` among them,
and the pod's own `--node-rank <k>`: the gRPC servicer (`python -m
smg_grpc_servicer.sglang`, or `sglang serve --grpc-mode` on SGLang `< 1.0`) or the headless launcher above on the leader pod (`--node-rank
0`), the scheduler ranks alone on the worker pods. Every rank joins the
process group through the TCP store at `--dist-init-addr`, which rank 0 on
the leader pod hosts, and keeps that connection for its lifetime, so the
contract of the vLLM section above holds here too: a leader restart must
restart its workers, and `python -m smg_grpc_servicer.sglang.worker_probe` is
the worker pod's probe. It passes while at least one TCP connection from the
pod to the leader's store port is established and fails otherwise; without
arguments it reads the leader and the port off `--dist-init-addr` on the
worker's own command line (`/proc/1/cmdline`), `--leader <name>` names the
leader by its stable DNS name instead, re-resolved on every run, and `--port`
names the store port. Run it with `python3 -I` and a `timeoutSeconds` of 30
or more, as above:

```yaml
# the worker pod's container; LEADER_HOST is the leader's stable DNS name
startupProbe:
  exec: {command: [/bin/sh, -c, 'python3 -I -m smg_grpc_servicer.sglang.worker_probe --leader "$LEADER_HOST"']}
  periodSeconds: 30
  timeoutSeconds: 30
  failureThreshold: 480
livenessProbe:
  exec: {command: [/bin/sh, -c, 'python3 -I -m smg_grpc_servicer.sglang.worker_probe --leader "$LEADER_HOST"']}
  periodSeconds: 30
  timeoutSeconds: 30
  failureThreshold: 3
```


### TensorRT-LLM

The engine's own Python servicer lives in the TensorRT-LLM tree
(`tensorrt_llm.grpc.smg`, what `trtllm-serve <model> --grpc --grpc-protocol smg`
runs, in-process over the LLM API). This package adds the Rust request path
for it, behind one switch.

#### Rust request path (`SMG_TRTLLM_SERVICER_IMPL=rust`)

With `SMG_TRTLLM_SERVICER_IMPL=rust`, the engine's gRPC entrypoint hands the
process to this package's `serve_rust_from_engine` before an LLM or a Python
gRPC server exists, and `python -m smg_grpc_servicer.trtllm --servicer-impl
rust` reaches the same path: the `trtllm.TrtllmService` contract is served by
`smg.servicer.TrtllmGrpcServer` (the `smg` wheel) on a Rust-owned thread, and
the engine runs behind the wire shim beside its LLM API
(`tensorrt_llm.grpc.smg.shim` in the engine's tree, or the same package
installed beside it as `trtllm_smg_shim`; the launcher finds it by import),
started from this process as a spawned child that dials the servicer's
same-host msgpack ZMQ handshake. The shim declares the field order of the
structs it decodes in its ready response and the Rust servicer checks the
prefixes it encodes against it once, at connect time. Python keeps the
lifecycle only; the Router cannot tell the two implementations apart.

```bash
# Python (default): the engine's own servicer
trtllm-serve org/model --grpc --grpc-protocol smg --port 50051

# Rust request path, same entrypoint
SMG_TRTLLM_SERVICER_IMPL=rust trtllm-serve org/model --grpc --grpc-protocol smg --port 50051

# This package's launcher; --llm-args carries the LLM API's keywords (JSON text, or @file)
python -m smg_grpc_servicer.trtllm --model org/model --port 50051 --servicer-impl rust \
    --llm-args '{"tensor_parallel_size": 2}'
```

Text generation with sampled, ranked and prompt logprobs, string and token
stops matched by the engine (`matched_stop` from its `stop_reason`), images as
raw bytes decoded by the engine's own loader, guided decoding (the five kinds,
refused before the engine when its `guided_decoding_backend` cannot enforce
them), LoRA by task id and the disaggregated parameters pass through as the
Python servicer forwards them; `num_return_sequences > 1` fans out to one
engine request per sample with derived seeds. What the wire does not carry is
refused by name instead of dropped: beam search, the logits-returning flags,
KV-cache retention, prompt-tuning and lookahead configs. `Embed` and
`SubscribeKvEvents` answer UNIMPLEMENTED, as the Python servicer answers them;
`GetTokenizer` serves the local tokenizer directory. The launcher's knobs are
the shared ones under the `SMG_TRTLLM_SERVICER_*` names (handshake port, drain
and its linger, start-up and silence bounds, prefill allowance); `--metrics-port` (and
`--metrics-host`, `SMG_TRTLLM_SERVICER_METRICS_PORT/_HOST`) serves the Rust
servicer's Prometheus metrics, the families every engine's Rust servicer
exposes (see the vLLM section above), with `wire="trtllm"`.

Its launcher also advertises the vocabulary of structural-tag nodes the
engine's guided-decoding backend takes
(`GetServerInfo.structural_tag_vocabulary`, the `structural_tag_vocabulary`
label): `older` when the xgrammar installed beside the engine predates 0.1.34
(0.1.33 added `optional`, `plus`, `star` and `token`, and 0.1.34 is the first
release that also accepts an unlimited element before the end of a sequence)
under `guided_decoding_backend: xgrammar`, read off the distribution's
metadata at start-up; `xgrammar-0.2.7` from that release on; absent otherwise. A router
spells an `older` worker's
structural tags without `optional`, `plus`, `star` or words after an unlimited
element (a `token` node stays as
derived). The engine's own servicer does not report the field.

The Rust servicer also says where the engine starts a request's grammar on a
prompt that ends inside the model's thinking block
(`GetServerInfo.constrained_decoding_start`, the `constrained_decoding_start`
label): `first_token` under `guided_decoding_backend: xgrammar` or
`llguidance`, since the engine's guided decoder builds a request's matcher
before the first generated token and no reasoning parser gates it; absent
under `none` (the engine refuses a guided request) and when the launcher could
not name the backend. A router shapes a forced tool call's grammar by it: the
thought and then the calls, so the call is not forced into the thought. The
engine's own servicer does not report the field.

## Architecture

```
smg-grpc-servicer[vllm]    ──optional dep──>  vllm       (lazy import)
smg-grpc-servicer[mlx]     ──optional dep──>  mlx-lm     (lazy import)
smg-grpc-servicer          ──external runtime──>  tokenspeed (lazy import)
smg-grpc-servicer[sglang]  ──optional dep──>  sglang     (lazy import)
smg-grpc-servicer          ──external runtime──>  tensorrt_llm (the shim beside its LLM API, lazy)
smg-grpc-servicer          ──depends on────>  smg-grpc-proto  (hard dependency)
vllm                       ──optional──────>  smg-grpc-servicer (via vllm serve --grpc)
sglang                     ──optional──────>  smg-grpc-servicer (via python -m smg_grpc_servicer.sglang or --grpc-mode on SGLang < 1.0)
```

Backend dependencies are isolated via extras or runtime installs to avoid conflicts between vLLM, MLX, TokenSpeed, SGLang, and TensorRT-LLM.

## Development

See [DEVELOPMENT.md](DEVELOPMENT.md) for local development setup, CI, and release workflows.
